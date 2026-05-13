"""Convert the G1 goalkeeper mocap clips into K1-format motion data.

For each .pt in resources/datasets/goalkeeper/:
- Lower body 12 joints are mapped directly G1 -> K1 (axis-compatible).
- Upper body 8 arm joints are solved via damped-least-squares IK that targets
  G1's left/right hand world positions (with K1-vs-G1 arm-length scale).
- Head 2 joints have no mocap source and are zeroed.

The output goes to resources/datasets/goalkeeper_k1/ with the same filenames
and a `joint_id.txt` mapping K1's 22 URDF joint names to dataset columns 0-21.

Run:
    MUJOCO_GL=osmesa uv run python preprocess_k1_motions.py
"""
import os

import mujoco
import numpy as np
import torch

REPO = os.path.dirname(os.path.realpath(__file__))
SRC_DIR = os.path.join(REPO, "legged_gym/resources/datasets/goalkeeper")
DST_DIR = os.path.join(REPO, "legged_gym/resources/datasets/goalkeeper_k1")
K1_XML = os.path.join(REPO, "../booster_assets/robots/K1/K1_22dof.xml")

# G1 dataset columns (matches src joint_id.txt):
#   0-11  : 12 leg joints (hip x3, knee, ankle x2 per side)
#   12    : waist_yaw
#   13-16 : left shoulder pitch/roll/yaw + elbow
#   17-20 : right shoulder pitch/roll/yaw + elbow
LEG_MAPPING = {  # K1 joint name -> G1 dataset column
    "Left_Hip_Pitch": 0, "Left_Hip_Roll": 1, "Left_Hip_Yaw": 2,
    "Left_Knee_Pitch": 3, "Left_Ankle_Pitch": 4, "Left_Ankle_Roll": 5,
    "Right_Hip_Pitch": 6, "Right_Hip_Roll": 7, "Right_Hip_Yaw": 8,
    "Right_Knee_Pitch": 9, "Right_Ankle_Pitch": 10, "Right_Ankle_Roll": 11,
}
G1_LEFT_HAND_LINK = 12   # in link_position (17 links)
G1_RIGHT_HAND_LINK = 16

K1_LEFT_ARM = ["ALeft_Shoulder_Pitch", "Left_Shoulder_Roll",
               "Left_Elbow_Pitch", "Left_Elbow_Yaw"]
K1_RIGHT_ARM = ["ARight_Shoulder_Pitch", "Right_Shoulder_Roll",
                "Right_Elbow_Pitch", "Right_Elbow_Yaw"]
K1_HEAD = ["AAHead_yaw", "Head_pitch"]

# K1 URDF joint ordering (matches Isaac Gym's get_asset_dof_names output)
K1_DOF_ORDER = [
    "AAHead_yaw", "Head_pitch",
    "ALeft_Shoulder_Pitch", "Left_Shoulder_Roll",
    "Left_Elbow_Pitch", "Left_Elbow_Yaw",
    "ARight_Shoulder_Pitch", "Right_Shoulder_Roll",
    "Right_Elbow_Pitch", "Right_Elbow_Yaw",
    "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw",
    "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
    "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw",
    "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
]

REST_ARM = {
    "ALeft_Shoulder_Pitch": 0.2, "Left_Shoulder_Roll": -1.25,
    "Left_Elbow_Pitch": 0.0, "Left_Elbow_Yaw": -0.5,
    "ARight_Shoulder_Pitch": 0.2, "Right_Shoulder_Roll": 1.25,
    "Right_Elbow_Pitch": 0.0, "Right_Elbow_Yaw": 0.5,
}

ARM_SCALE = 0.74   # K1 arm reach / G1 arm reach (measured in default pose)


def retarget_clip(clip_path, model, mdata, qpos_idx, left_dofs, right_dofs,
                  left_qpos, right_qpos, left_hand_bid, right_hand_bid):
    data = torch.load(clip_path, map_location="cpu")
    base_pos = data["base_position"].numpy().astype(np.float64).copy()
    base_pose = data["base_pose"].numpy().astype(np.float64)
    g1_joint_pos = data["joint_position"].numpy().astype(np.float64)
    link_pos = data["link_position"].numpy().astype(np.float64)

    # Ground offset so the lowest link in the clip touches z=0.
    z_min = float(link_pos[..., 2].min())
    base_pos[:, 2] -= z_min
    link_pos[..., 2] -= z_min

    n_frames = base_pos.shape[0]
    # Build IK targets (relative to base, scaled, then re-added to base).
    left_rel = link_pos[:, G1_LEFT_HAND_LINK, :] - base_pos
    right_rel = link_pos[:, G1_RIGHT_HAND_LINK, :] - base_pos
    left_target = base_pos + ARM_SCALE * left_rel
    right_target = base_pos + ARM_SCALE * right_rel

    def ik_step(target, dof_ids, qpos_ids, body_id, n_iter=60, lam=0.05, step=0.7):
        for _ in range(n_iter):
            mujoco.mj_forward(model, mdata)
            ref_pt = mdata.xipos[body_id]
            err = target - ref_pt
            if np.linalg.norm(err) < 1e-3:
                break
            jacp = np.zeros((3, model.nv))
            mujoco.mj_jac(model, mdata, jacp, None, ref_pt, body_id)
            Ja = jacp[:, dof_ids]
            JJt = Ja @ Ja.T + lam * lam * np.eye(3)
            dq = step * Ja.T @ np.linalg.solve(JJt, err)
            mdata.qpos[qpos_ids] += dq

    # K1 dof_pos buffer in K1_DOF_ORDER.
    n_k1 = len(K1_DOF_ORDER)
    out_dof_pos = np.zeros((n_frames, n_k1), dtype=np.float64)

    # Build name -> column index in K1 output.
    name_to_col = {name: i for i, name in enumerate(K1_DOF_ORDER)}

    # Track previous arm qpos as warm-start.
    prev_arm = {n: v for n, v in REST_ARM.items()}
    res_l, res_r = [], []

    for f in range(n_frames):
        # ---- Direct mapping for legs ----
        for k1_name, g1_col in LEG_MAPPING.items():
            out_dof_pos[f, name_to_col[k1_name]] = g1_joint_pos[f, g1_col]

        # ---- IK for arms ----
        mujoco.mj_resetData(model, mdata)
        mdata.qpos[0:3] = base_pos[f]
        x, y, z, w = base_pose[f]
        mdata.qpos[3:7] = [w, x, y, z]
        # Legs at retargeted values so the kinematic chain matches.
        for k1_name in LEG_MAPPING:
            mdata.qpos[qpos_idx[k1_name]] = out_dof_pos[f, name_to_col[k1_name]]
        # Warm-start arms from previous frame (or rest).
        for n, v in prev_arm.items():
            mdata.qpos[qpos_idx[n]] = v

        ik_step(left_target[f], left_dofs, left_qpos, left_hand_bid)
        ik_step(right_target[f], right_dofs, right_qpos, right_hand_bid)

        # Residual diagnostics.
        mujoco.mj_forward(model, mdata)
        res_l.append(np.linalg.norm(left_target[f] - mdata.xipos[left_hand_bid]))
        res_r.append(np.linalg.norm(right_target[f] - mdata.xipos[right_hand_bid]))

        # Read back arm qpos.
        for n in (K1_LEFT_ARM + K1_RIGHT_ARM):
            v = float(mdata.qpos[qpos_idx[n]])
            out_dof_pos[f, name_to_col[n]] = v
            prev_arm[n] = v
        # Head left at zero.

    # Compute joint velocities by finite diff.
    fps = 30.0
    out_dof_vel = np.zeros_like(out_dof_pos)
    out_dof_vel[:-1] = (out_dof_pos[1:] - out_dof_pos[:-1]) * fps
    out_dof_vel[-1] = out_dof_vel[-2]

    out = {
        "base_pose": data["base_pose"],          # xyzw, unchanged
        "base_position": torch.tensor(base_pos),  # z-shifted
        "base_velocity": data["base_velocity"],
        "base_angular_velocity": data["base_angular_velocity"],
        "joint_position": torch.tensor(out_dof_pos, dtype=torch.float64),
        "joint_velocity": torch.tensor(out_dof_vel, dtype=torch.float64),
        # MotionLib indexes link_position only when keyframe_names is non-empty;
        # K1 cfg has no keyframes, but keep the original tensor as a fallback.
        "link_position": data["link_position"],
        "link_orientation": data["link_orientation"],
        "link_velocity": data["link_velocity"],
        "link_angular_velocity": data["link_angular_velocity"],
    }
    return out, np.mean(res_l), np.max(res_l), np.mean(res_r), np.max(res_r)


def main():
    os.makedirs(DST_DIR, exist_ok=True)

    # Write K1 joint_id.txt (22 entries, direct mapping).
    with open(os.path.join(DST_DIR, "joint_id.txt"), "w") as f:
        for i, name in enumerate(K1_DOF_ORDER):
            f.write(f"{i} {name}\n")
    print(f"Wrote {DST_DIR}/joint_id.txt")

    print(f"Loading MuJoCo K1: {K1_XML}")
    model = mujoco.MjModel.from_xml_path(K1_XML)
    mdata = mujoco.MjData(model)
    qpos_idx = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            qpos_idx[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)] = int(model.jnt_qposadr[j])

    def dof_ids(joint_names):
        return np.array([
            int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in joint_names
        ], dtype=np.int64)

    left_dofs = dof_ids(K1_LEFT_ARM)
    right_dofs = dof_ids(K1_RIGHT_ARM)
    left_qpos = np.array([qpos_idx[n] for n in K1_LEFT_ARM], dtype=np.int64)
    right_qpos = np.array([qpos_idx[n] for n in K1_RIGHT_ARM], dtype=np.int64)
    left_hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_hand_link")
    right_hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_hand_link")

    clips = [fn for fn in os.listdir(SRC_DIR) if fn.endswith(".pt")]
    print(f"Processing {len(clips)} clips...")
    for fn in sorted(clips):
        src = os.path.join(SRC_DIR, fn)
        out, lm, lx, rm, rx = retarget_clip(src, model, mdata, qpos_idx,
                                            left_dofs, right_dofs,
                                            left_qpos, right_qpos,
                                            left_hand_bid, right_hand_bid)
        dst = os.path.join(DST_DIR, fn)
        torch.save(out, dst)
        print(f"  {fn}: IK residual L mean={lm:.3f} max={lx:.3f} | R mean={rm:.3f} max={rx:.3f} -> {dst}")


if __name__ == "__main__":
    main()
