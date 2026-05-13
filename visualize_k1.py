"""Render preprocessed K1 motion clips (goalkeeper_k1/) as MP4 for visual QA.

The .pt files here are already 22-DoF K1-format (lower body direct-mapped,
upper body IK-retargeted from G1's hand positions). This script does NO IK —
it just plays back joint_position frame by frame on the K1 MuJoCo model.

Run:
    MUJOCO_GL=osmesa uv run python visualize_k1.py [clip_name]
or render all 6:
    MUJOCO_GL=osmesa uv run python visualize_k1.py --all
"""
import argparse
import os
import subprocess
import sys

import mujoco
import numpy as np
import torch
from PIL import Image


REPO = os.path.dirname(os.path.realpath(__file__))
DATASET_DIR = os.path.join(REPO, "legged_gym/resources/datasets/goalkeeper_k1")
K1_XML = os.path.join(REPO, "../booster_assets/robots/K1/K1_22dof.xml")
JOINT_ID_FILE = os.path.join(DATASET_DIR, "joint_id.txt")
ALL_CLIPS = ["lefthand", "righthand", "leftjump", "rightjump", "leftstep", "rightstep"]


def load_joint_id(path):
    """Return list of joint names in column order (column index -> name)."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, name = line.split()
            rows.append((int(idx), name))
    rows.sort()
    return [name for _, name in rows]


def render_clip(clip, model, mdata, qpos_idx, joint_names, args):
    clip_path = os.path.join(DATASET_DIR, f"{clip}.pt")
    if not os.path.exists(clip_path):
        print(f"WARN: {clip_path} missing, skipping")
        return

    data = torch.load(clip_path, map_location="cpu")
    base_pos = data["base_position"].numpy().astype(np.float64)
    base_pose_xyzw = data["base_pose"].numpy().astype(np.float64)
    joint_pos = data["joint_position"].numpy().astype(np.float64)
    n_frames = base_pos.shape[0]

    print(f"=== {clip}: frames={n_frames}, joint_pos shape={joint_pos.shape}")

    out_path = os.path.join(REPO, f"k1_retargeted_{clip}.mp4")
    frames_dir = out_path + ".frames"
    os.makedirs(frames_dir, exist_ok=True)

    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.distance = 3.0
    cam.elevation = -15.0
    cam.azimuth = 130.0

    for f in range(n_frames):
        mdata.qpos[0:3] = base_pos[f]
        x, y, z, w = base_pose_xyzw[f]
        mdata.qpos[3:7] = [w, x, y, z]
        # Direct joint replay (joint_pos is column-aligned to joint_id.txt).
        for col, name in enumerate(joint_names):
            mdata.qpos[qpos_idx[name]] = joint_pos[f, col]
        mujoco.mj_kinematics(model, mdata)
        cam.lookat[:] = mdata.qpos[0:3]
        renderer.update_scene(mdata, camera=cam)
        img = renderer.render()
        Image.fromarray(img).save(os.path.join(frames_dir, f"f_{f:05d}.png"))

    cmd = ["ffmpeg", "-y", "-framerate", str(args.fps),
           "-i", os.path.join(frames_dir, "f_%05d.png"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_path]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not args.keep_frames:
        for fn in os.listdir(frames_dir):
            os.remove(os.path.join(frames_dir, fn))
        os.rmdir(frames_dir)
    print(f"  -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("clip", nargs="?", default=None,
                   help="Clip name; omit when using --all")
    p.add_argument("--all", action="store_true", help="Render every clip")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--keep-frames", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.all and args.clip is None:
        print("Pass a clip name or --all", file=sys.stderr)
        sys.exit(1)

    print(f"Loading model: {K1_XML}")
    model = mujoco.MjModel.from_xml_path(K1_XML)
    mdata = mujoco.MjData(model)

    qpos_idx = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            qpos_idx[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)] = int(model.jnt_qposadr[j])

    joint_names = load_joint_id(JOINT_ID_FILE)
    print(f"joint_id.txt has {len(joint_names)} entries; "
          f"K1 model has {len(qpos_idx)} hinge joints")
    missing = [n for n in joint_names if n not in qpos_idx]
    if missing:
        print(f"WARN: names in joint_id.txt not present in model: {missing}", file=sys.stderr)

    clips = ALL_CLIPS if args.all else [args.clip]
    for c in clips:
        render_clip(c, model, mdata, qpos_idx, joint_names, args)


if __name__ == "__main__":
    main()
