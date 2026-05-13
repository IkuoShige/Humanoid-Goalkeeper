# K1 Goalkeeper Training — Progress Analysis

**Run ID**: `k1_official_20260513_0213`
**Started**: 2026-05-13 02:13:01 JST
**Latest sample**: 2026-05-13 17:11 JST (~15 h wall time)
**Iterations**: 3,749 / 200,000 (1.9 %)
**Hardware**: 1× RTX 3090 (24 GB)
**Throughput**: ~36 k env-steps/s, 11.3 s/iter (collection 8.7 s + learning 2.7 s)

![training curves](k1_training_plots/training_curves.png)

---

## 1. Setup

| Item | Value |
|---|---|
| Base repo | `Humanoid-Goalkeeper` (official, **not** -huan fork) |
| Reason | huan fork's `amp_lower_dof_indices` filter + stale `num_obs` makes G1 training crash with shape mismatch (26 vs 58). The official code returns full `dof_pos` and matches the paper. |
| Robot | K1 (Booster Robotics, 22 DoF — same URDF as `../booster_assets/robots/K1/`, hip-pitch z-offset differs by 1.5 cm) |
| Env count | `num_envs = 4092` (multiple of 6 required by `legged_robot.py:917` region bucketing) |
| Episode length | 3 s × 50 Hz = 150 steps; current mean ≈ 75 steps |
| Algorithm | HIMPPO + AMP (1 discriminator, full-body 22 DoF × 2 steps = 44-dim) |
| AMP coefficient | `amp_coef = 0.4` → `total = 0.4 × amp + 0.6 × task` |
| Motion data | `resources/datasets/goalkeeper_k1/*.pt` — IK-retargeted from G1 mocap (lower body direct map, upper body 4-DoF damped-least-squares IK targeting `xipos[left/right_hand_link]`, arm-length scale 0.74) |

---

## 2. Reward trajectory (quartile sampling)

| Metric | iter 0 | ~937 (25 %) | ~1874 (50 %) | ~2811 (75 %) | ~3749 (100 %) | Trend |
|---|---|---|---|---|---|---|
| `Train/mean_reward` | -11.94 | 3.08 | 3.29 | 4.69 | **4.88** | ↑ |
| `Train/mean_amp_reward` | 0.29 | 6.33 | 6.48 | 8.53 | **8.98** | ↑ |
| `Train/mean_raw_reward` (task only, ×1) | -20.10 | 0.91 | 1.16 | 2.13 | **2.15** | ↑ flat-ish |
| `Train/mean_episode_length` | 43 | 53 | 59 | 70 | **76** | ↑ |
| `Loss/amp_loss` | 1826 | 1.13 | 1.29 | 1.34 | **1.62** | converged |
| `Loss/amp_expert_loss` | 86.4 | 0.13 | 0.18 | 0.20 | **0.24** | converged |
| `Loss/amp_policy_loss` | 140.7 | 0.27 | 0.37 | 0.35 | **0.42** | converged |
| `Loss/region` | 1.78 | 0.99 | 0.64 | 0.52 | **0.50** | converged |
| `Loss/value_function` | 12.34 | 1.46 | 1.56 | 1.72 | **1.52** | converged |

### Task-specific reward components

| Reward | iter 0 | ~937 | ~1874 | ~2811 | ~3749 | Verdict |
|---|---|---|---|---|---|---|
| `rew_eereach` (hand → ball, soft) | 2.62 | 5.42 | 5.36 | 5.13 | **5.24** | **saturated** at ~5.3 |
| `rew_stopball` (deflect ball, sparse) | 0.062 | 0.137 | 0.155 | 0.142 | **0.149** | **stagnant** ≤0.16 |
| `rew_success` (hand within 15 cm) | 0.025 | 0.073 | 0.069 | 0.091 | **0.096** | weak growth |
| `rew_successland` (safe landing after jump) | 0.000 | 0.000 | 0.000 | 0.000 | **0.000** | **never fires** |
| `rew_postorientation` | 0.14 | 0.62 | 0.76 | 0.83 | **0.90** | ↑ healthy |
| `rew_feetorientaion` | 0.56 | 1.27 | 1.39 | 1.42 | **1.50** | ↑ healthy |
| `rew_penalize_kneeheight` | -3.45 | -0.05 | -0.03 | -0.05 | -0.04 | converged (good) |
| `rew_penalize_sharpcontact` | 0 | 0 | 0 | 0 | 0 | always 0 (good) |
| `rew_smoothness` (penalty) | -7.91 | -6.15 | -6.24 | -6.26 | -6.06 | flat (acceptable) |
| `rew_torque_limits` (penalty) | -6.00 | -2.23 | -2.89 | -3.49 | -3.68 | slight worsening |

---

## 3. Reward composition at the latest iteration

```
total_reward(4.88) = 0.4 × amp_reward(8.98) + 0.6 × raw_reward(2.15)
                   ≈ 3.59 (AMP, 74 %)        +  1.29 (task, 26 %)
```

The total-reward curve is rising **mostly because of AMP**. The raw task reward has been hovering around 1–2 since iter ~1000 with only small drift.

---

## 4. Findings

### 4.1 What is working

- **AMP discriminator is healthy**. Both `expert_loss` and `policy_loss` settled at ~0.2/0.4 — the discriminator clearly distinguishes expert (G1-retargeted mocap) from policy yet still gives a learnable gradient. `mean_amp_reward` keeps creeping upward (0.29 → 8.98), meaning the policy is getting more mocap-like.
- **Whole-body 22-DoF AMP** matches the paper's design (vs the huan fork's 13-DoF filter).
- **Stability rewards converged**. `rew_penalize_kneeheight`, `rew_penalize_sharpcontact`, `rew_feet_slippage`, `rew_postorientation`, `rew_feetorientaion` all reached healthy values. Robot stays upright, doesn't slide, doesn't make harsh contacts.
- **Episode length nearly doubled** (43 → 76 steps), so the robot survives the episode longer.
- **Region classifier** (`Loss/region`) converged from 1.78 → 0.50, meaning the policy correctly infers which of the 6 ball-landing regions an environment was assigned.

### 4.2 What is failing

- **The robot is not actually catching balls.**
  - `rew_eereach` saturated at ~5.3 (out of theoretical max ~10).
  - `rew_success` (hand within `strict_th = 0.15 m`) sits at 0.096 → in a 76-step episode with scale `5.0 × dt(0.02) = 0.1 / step`, the "very close" condition fires for ≈1 step per episode. Most episodes never get the hand within 15 cm of the ball.
  - `rew_stopball` (ball-velocity-change ≥2 m/s) sits at 0.15 → with scale `100 × dt = 2.0 / step`, the condition fires for ≈0.07 steps per episode. The robot almost never deflects the ball.
- **Successful landings never happen.** `rew_successland` is exactly 0.0 throughout. Either:
  - the robot never lifts above z=1.0 (`has_in_air` never set), so the reward gate `has_in_air ∧ both-feet-contact` never opens, or
  - it lifts off but doesn't put both feet down again before the episode ends.
- **AMP-vs-task imbalance**. The policy gets a strong, dense gradient from the AMP discriminator (which only asks "do you move like a goalkeeper?"). The task gradient comes from sparse, conditional events (ball deflection, narrow distance) that require precise contact timing — much harder to credit-assign.
- **Plateau / slight degradation on `rew_success`**. Looking at finer sampling:
  - peak ~iter 1900: 0.091
  - later (iter ≈ 3000): 0.084
  - now (iter 3749): 0.096
  Within noise, but no clear sustained growth since iter ~1500. Combined with rising AMP reward, this is a classic *mode collapse onto motion imitation* signature.

### 4.3 Plausible root causes

1. **AMP coefficient too high for K1.** With `amp_coef = 0.4` and the AMP-reward magnitude now ~9, AMP contributes ~3.6 to total reward vs. task's ~1.3. The policy learns to chase AMP because that gradient is denser and easier.
2. **K1 arm reach (≈0.23 m) is ~26 % shorter than G1's (≈0.31 m).** The `commands.ranges_*` were copied from G1 cfg verbatim (max width ±1.8 m, max height 1.8 m). Some ball targets may be physically out of reach even with a perfect dive. That would cap `rew_eereach` exactly where we see it saturating.
3. **Curriculum-controlled `vel_sigma` and `jump_scale`.** `_reward_eereach` multiplies the base reward by 1–10× depending on root velocity and region. Once the policy gets the base reach pose, increasing curriculum difficulty can offset improvements — explaining the flat-after-warmup behavior.
4. **K1 motion data quality.** The 8 arm DoFs were IK-solved with mean residuals 0.5–7 cm (acceptable visually) but the *velocity* field was reconstructed by finite difference, which can be noisy and may produce AMP-discriminator-friendly but physics-implausible expert trajectories.

---

## 5. Decision points (not yet executed)

These are the next options that have been discussed but not actioned. Listed here for documentation; action will be decided separately.

| Option | Cost | Expected effect |
|---|---|---|
| Reduce `amp_coef` 0.4 → 0.15 and resume | restart from `model_2000.pt` or so | Task gradient dominates again; might bring `rew_success`/`rew_stopball` off the plateau. |
| Shrink `commands.ranges_*` to match K1 reach | small cfg change | Reduces unreachable balls; lifts `rew_eereach` ceiling. May regress generality. |
| Run `play.py` to inspect current behavior | minutes | Diagnostic; could confirm "mocap pose chasing" hypothesis. |
| Continue current run to 20 k iter (paper target) | ~63 h | Risky: task reward already plateaued. Cheap because just wait. |
| Tune `success_init` / `stop_init` reward magnitudes | small change | More signal from sparse rewards. |

---

## 6. Artefacts

| File | Purpose |
|---|---|
| `legged_gym/envs/k1/k1_22_config.py` | K1 task config (`K122Cfg`, `K122CfgPPO`) |
| `legged_gym/envs/__init__.py` | K1 task registered as `"k1_22"` |
| `legged_gym/resources/robots/k1/{urdf,meshes}/` | K1 URDF + STL meshes (copied from `../booster_assets`, hip-pitch z-offset retained from the original goalkeeper repo) |
| `legged_gym/resources/datasets/goalkeeper_k1/*.pt` | 22-DoF K1-format motion (IK-retargeted from G1's `joint_position` + hand link positions). 6 clips: lefthand/righthand/leftjump/rightjump/leftstep/rightstep. |
| `legged_gym/resources/datasets/goalkeeper_k1/joint_id.txt` | Identity mapping K1 joint name → column 0–21 |
| `preprocess_k1_motions.py` | Script to regenerate the K1 dataset from G1's `goalkeeper/*.pt` |
| `visualize_k1.py` | MuJoCo-osmesa MP4 renderer for the K1 retargeted clips (no IK; replays joint_position directly) |
| `legged_gym/logs/k1/k1_official_20260513_0213/` | TensorBoard events + `model_<N>.pt` every 200 iter (latest `model_2400.pt`) |
| `tmux session gk_k1_off` | Running training process (still alive at time of analysis) |

To reproduce:
```bash
# from official repo root
WANDB_MODE=disabled uv run python legged_gym/legged_gym/scripts/train.py \
    --task k1_22 --exptid <new-id> --headless
```

To resume from latest checkpoint:
```bash
uv run python legged_gym/legged_gym/scripts/train.py --task k1_22 \
    --exptid <new-id> --resume --resumeid k1_official_20260513_0213 \
    --load_run -1 --headless
```
