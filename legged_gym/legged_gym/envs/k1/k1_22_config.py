from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class K122Cfg(LeggedRobotCfg):
    class env(LeggedRobotCfg.env):
        # Must be a multiple of 6 (official legged_robot.py allocates 6 region
        # buckets via `self.num_envs // 6`).
        num_envs = 4092

        num_actor_history = 10

        num_actions = 22
        num_dofs = 22
        num_ballobs = 3
        num_one_step_observations = 6 + num_ballobs + num_dofs * 2 + num_actions
        num_privileged_obs = 6 + num_ballobs + num_dofs * 2 + num_actions + 3 + 1 + 6 + 6 + 1

        num_observations = num_actor_history * num_one_step_observations

        env_spacing = 5.
        send_timeouts = True
        episode_length_s = 3
        ball_gravity = True
        play = False

    class commands:
        class ranges_0:
            height = [0.45, 1.15]
            width  = [0.2, 0.95]
            maxh   = [0.35, 1.35]
            maxw   = [0.0, 1.25]
            evalh  = [0.35, 1.35]
            evalw  = [0.0, 1.15]

        class ranges_1:
            height = [0.45, 1.15]
            width  = [-0.95, -0.2]
            maxh   = [0.35, 1.35]
            maxw   = [-1.25, 0.0]
            evalh  = [0.35, 1.35]
            evalw  = [-1.15, 0.0]

        class ranges_2:
            height = [1.05, 1.45]
            width  = [0.0, 0.75]
            maxh   = [1.0, 1.6]
            maxw   = [0.0, 1.05]
            evalh  = [1.0, 1.6]
            evalw  = [0.0, 1.0]

        class ranges_3:
            height = [1.05, 1.45]
            width  = [-0.75, 0.0]
            maxh   = [1.0, 1.6]
            maxw   = [-1.05, 0.0]
            evalh  = [1.0, 1.6]
            evalw  = [-1.0, 0.0]

        class ranges_4:
            height = [0.15, 0.35]
            width  = [0.2, 0.95]
            maxh   = [0.1, 0.45]
            maxw   = [0.0, 1.25]
            evalh  = [0.1, 0.45]
            evalw  = [0.0, 1.15]

        class ranges_5:
            height = [0.15, 0.35]
            width  = [-0.95, -0.2]
            maxh   = [0.1, 0.45]
            maxw   = [-1.25, 0.0]
            evalh  = [0.1, 0.45]
            evalw  = [-1.15, 0.0]

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.8]
        default_joint_angles = {
            "AAHead_yaw": 0.0,
            "Head_pitch": 0.0,
            "ALeft_Shoulder_Pitch": 0.2,
            "ARight_Shoulder_Pitch": 0.2,
            "Left_Shoulder_Roll": -1.25,
            "Right_Shoulder_Roll": 1.25,
            "Left_Elbow_Pitch": 0.0,
            "Right_Elbow_Pitch": 0.0,
            "Left_Elbow_Yaw": -0.5,
            "Right_Elbow_Yaw": 0.5,
            "Left_Hip_Pitch": -0.15,
            "Right_Hip_Pitch": -0.15,
            "Left_Hip_Roll": 0.0,
            "Right_Hip_Roll": 0.0,
            "Left_Hip_Yaw": 0.0,
            "Right_Hip_Yaw": 0.0,
            "Left_Knee_Pitch": 0.3,
            "Right_Knee_Pitch": 0.3,
            "Left_Ankle_Pitch": -0.15,
            "Right_Ankle_Pitch": -0.15,
            "Left_Ankle_Roll": 0.0,
            "Right_Ankle_Roll": 0.0,
        }

        # 22-element standing posture used in legged_robot.py as `init_pos`
        # (matches URDF joint order returned by Isaac Gym).
        init_pos = [
            0.0, 0.0,                                    # head: yaw, pitch
            0.2, -1.25, 0.0, -0.5,                       # left arm
            0.2,  1.25, 0.0,  0.5,                       # right arm
            -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,            # left leg
            -0.15, 0.0, 0.0, 0.3, -0.15, 0.0,            # right leg
        ]

    class control(LeggedRobotCfg.control):
        control_type = 'P'
        # Substrings; matched against URDF joint name via `key in joint_name`.
        stiffness = {
            "Head": 20.0,
            "Shoulder_Pitch": 20.0,
            "Shoulder_Roll": 20.0,
            "Elbow_Pitch": 20.0,
            "Elbow_Yaw": 20.0,
            "Hip_Pitch": 100.0,
            "Hip_Roll": 100.0,
            "Hip_Yaw": 100.0,
            "Knee_Pitch": 100.0,
            "Ankle_Pitch": 50.0,
            "Ankle_Roll": 50.0,
        }
        damping = {
            "Head": 0.5,
            "Shoulder_Pitch": 2.0,
            "Shoulder_Roll": 2.0,
            "Elbow_Pitch": 2.0,
            "Elbow_Yaw": 2.0,
            "Hip_Pitch": 2.0,
            "Hip_Roll": 2.0,
            "Hip_Yaw": 2.0,
            "Knee_Pitch": 2.0,
            "Ankle_Pitch": 1.0,
            "Ankle_Roll": 1.0,
        }
        action_scale = 0.25
        decimation = 4
        curriculum_joints = ['Left_Shoulder_Roll', 'Left_Elbow_Yaw',
                             'Right_Shoulder_Roll', 'Right_Elbow_Yaw']
        left_leg_joints  = ['Left_Hip_Yaw', 'Left_Hip_Roll', 'Left_Hip_Pitch',
                            'Left_Knee_Pitch', 'Left_Ankle_Pitch', 'Left_Ankle_Roll']
        right_leg_joints = ['Right_Hip_Yaw', 'Right_Hip_Roll', 'Right_Hip_Pitch',
                            'Right_Knee_Pitch', 'Right_Ankle_Pitch', 'Right_Ankle_Roll']
        knee_joints = ['Left_Knee_Pitch', 'Right_Knee_Pitch']
        left_arm_joints  = ['ALeft_Shoulder_Pitch', 'Left_Shoulder_Roll',
                            'Left_Elbow_Pitch', 'Left_Elbow_Yaw']
        right_arm_joints = ['ARight_Shoulder_Pitch', 'Right_Shoulder_Roll',
                            'Right_Elbow_Pitch', 'Right_Elbow_Yaw']
        elbow_joints = ['Left_Elbow_Pitch', 'Left_Elbow_Yaw',
                        'Right_Elbow_Pitch', 'Right_Elbow_Yaw']
        wrist_joints = []
        upper_body_link = "Trunk"
        torso_link = "Trunk"
        left_hip_joints  = ['Left_Hip_Yaw', 'Left_Hip_Roll', 'Left_Hip_Pitch']
        right_hip_joints = ['Right_Hip_Yaw', 'Right_Hip_Roll', 'Right_Hip_Pitch']

    class terrain:
        static_friction = 1.0
        dynamic_friction = 1.0
        restitution = 0.

    class normalization:
        class obs_scales:
            lin_vel = 2.0
            ang_vel = 0.25
            dof_pos = 1.0
            dof_vel = 0.05
            ball_vel = 0.2
            ball_pos = 0.3
            height_measurements = 5.0
        clip_observations = 100.
        clip_actions = 100.

    class noise:
        add_noise = True
        noise_level = 1.0
        class noise_scales:
            ball = 0.08
            dof_pos = 0.01
            dof_vel = 1.5
            lin_vel = 0.1
            ang_vel = 0.2
            gravity = 0.05
            height_measurements = 0.1

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/k1/urdf/K1_22dof.urdf'
        ballfile = '{LEGGED_GYM_ROOT_DIR}/resources/gymassets/urdf/ball.urdf'
        name = "k1"

        foot_name = "foot_link"
        contact_foot_names = "foot_link"
        hand_name = "hand_link"
        penalize_contacts_on = ["Hip", "Shank", "Arm", "Head"]
        terminate_after_contacts_on = []

        waist_joints = []
        ankle_joints = ["Left_Ankle_Pitch", "Left_Ankle_Roll",
                        "Right_Ankle_Pitch", "Right_Ankle_Roll"]
        imu_link = "Trunk"
        knee_names = ["Left_Shank", "Right_Shank"]
        keyframe_name = "__no_keyframe__"

        disable_gravity = False
        collapse_fixed_joints = False
        fix_base_link = False
        default_dof_drive_mode = 3
        self_collisions = 0
        replace_cylinder_with_capsule = True
        flip_visual_attachments = False

        density = 0.001
        angular_damping = 0.01
        linear_damping = 0.01
        max_angular_velocity = 1000.
        max_linear_velocity = 1000.
        armature = 0.01
        thickness = 0.01

    class domain_rand(LeggedRobotCfg.domain_rand):
        randomize_joint_injection = True
        joint_injection_range = [-0.01, 0.01]
        randomize_actuation_offset = True
        actuation_offset_range = [-0.01, 0.01]
        randomize_payload_mass = True
        payload_mass_range = [-1, 3]
        randomize_com_displacement = True
        com_displacement_range = [-0.03, 0.03]
        randomize_link_mass = True
        link_mass_range = [0.9, 1.1]
        randomize_friction = True
        friction_range = [0.6, 1.5]
        randomize_restitution = True
        restitution_range = [0.0, 0.4]
        randomize_kp = True
        kp_range = [0.9, 1.1]
        randomize_kd = True
        kd_range = [0.9, 1.1]
        randomize_initial_joint_pos = True
        continue_keep = False
        initial_joint_pos_scale = [0.85, 1.15]
        initial_joint_pos_offset = [-0.05, 0.05]
        push_robots = True
        push_interval_s = 15
        max_push_vel_xy = 1.5
        ball_interval_s = 0.5
        max_ball_vel = 0.2
        delay = True

    class rewards:
        class scales:
            eereach = 12.0
            hand_dist_progress = 30.0
            success = 12.0
            stopball = 160.0
            stayonline = -2.0
            noretreat = -2.0
            successland = 6.0
            feetorientaion = 3.0
            penalize_sharpcontact = -100.
            penalize_kneeheight = -100.
            feet_slippage = 3.0
            postorientation = 3.0
            postangvel = 3.0
            postupperdofpos = 1.0
            postlinvel = 1.0
            ang_vel_xy = -0.1
            dof_acc = -2.5e-7
            smoothness = -0.1
            torques = -1e-5
            dof_vel = -5e-4
            dof_pos_limits = -2.0
            dof_vel_limits = -2.0
            torque_limits = -2.0
            # K1 has no waist DoF — drop waist-pitch deviation penalty.

        only_positive_rewards = False
        catch_th = 0.5
        handheight_th = 1.0
        reach_th = 0.2
        strict_th = 0.15
        target_dof_pos_sigma = -20
        tracking_sigma = 0.25
        catch_sigma = 5.0
        progress_clip = 0.05
        soft_dof_pos_limit = 0.9
        soft_dof_vel_limit = 0.9
        soft_torque_limit = 0.95
        max_contact_force = 1000.

    class dataset:
        folder = "{LEGGED_GYM_ROOT_DIR}/resources/datasets/goalkeeper_k1"
        joint_mapping = "{LEGGED_GYM_ROOT_DIR}/resources/datasets/goalkeeper_k1/joint_id.txt"
        frame_rate = 30
        min_time = 0.1

    class amp:
        obs_type = 'dof'
        # K1 has 22 DoFs; AMP discriminator gets full body x 2 stacked frames.
        num_obs = 22 * 2
        amp_coef = 0.15
        num_steps = 2


class K122CfgPPO(LeggedRobotCfgPPO):
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01

    class runner(LeggedRobotCfgPPO.runner):
        policy_class_name = 'ActorCritic'
        algorithm_class_name = 'HIMPPO'
        num_steps_per_env = 100
        max_iterations = 200000

        save_interval = 200
        run_name = 'goalkeepper'
        experiment_name = 'k1'
        wandb_project = "goalkeepper"
        logger = 'tensorboard'

        resume = False
        load_run = -1
        checkpoint = -1
        resume_path = None

    amp = K122Cfg.amp
