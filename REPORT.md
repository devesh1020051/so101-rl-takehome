# RL on a simulated SO-101 arm: report

<!-- DRAFT SKELETON. Every <<FILL>> is a number or sentence only you can supply from your own runs. Rewrite in your own words; you must be able to explain each line on the call. Target: 4 pages. -->

**Summary.** MuJoCo simulation of the SO-101 (Part A), goal-conditioned reaching with PPO (B1), and robust trajectory tracking under servo imperfections (B2, Track 4). B1 reaches the 1 cm goal in 99.3 ± 0.3 % of held-out episodes (3 seeds). In Track 4, domain randomisation keeps tracking error near 3 mm up to the nominal perturbation level, where the same policy trained without randomisation is at 55 mm. Beyond the randomised range the policy fails, and command latency is the cause. An attempted push-to-pose task did not learn; it is reported as a negative result (section 5).

## 1. Part A: simulation
- **Engine:** MuJoCo 4.0.1 on CPU, Menagerie `robotstudio_so101` model. Gymnasium API.
- **Timing:** physics 500 Hz (dt 2 ms), policy 50 Hz (10 substeps). Upstream used 200 Hz; at the measured tip speeds the 1.5 mm gripper-tip spheres could be crossed in one step, so I raised it.
- **Actions:** delta joint-position targets, ±0.05 rad per step, clipped to joint limits. Gripper held fixed.
- **Changes to the upstream model** (found by auditing it, not assumed):

| Finding | Evidence | Action |
|---|---|---|
| Force limit 2.94 N·m is the 12 V servo variant; the standard follower is ~1.9 N·m | LeRobot docs and servo listings | set to ±1.912 N·m |
| Servos underdamped (kv 2.73 vs kp 998) | 0.3 rad step overshoot 32 % (shoulder_lift, arm stretched) | kv = 22: overshoot 8.6 % worst case (same joint and pose), 0.1 % at the home pose; time to 90 % about 130 ms |
| 5 ms timestep | tip up to 1.4 m/s | 2 ms |
| 0.75 mm gripper-tip collision spheres | tunnelling risk | not changed; relevant to the push task |
| Self-contact in 12.9 % of random configs | audit script | contact-free resets and IK-verified targets |

- **Unverified assumptions:** kp comes from upstream's conversion and was not re-derived; kv is my own tuning, not a measured servo value; supply voltage (torque) is assumed. All three need system identification on hardware.
- **Sanity script:** `sanity_sweep.py` drives every joint through its range and checks the force limit and reach (output in `sanity_output.txt`).

## 2. B1: goal-conditioned reaching
**Design.**
- *Observation (21-d):* normalised joint positions and velocities, previous action, target, target minus tip. Fixed scalings, no running statistics.
- *Reward:* `-5·dist + 1·[dist < 1 cm] − c·|Δa|`. Success = within 1 cm for 25 consecutive steps (0.5 s). Episodes are 5 s.
- *Targets:* sampled in a box and kept only if IK finds a collision-free pose. Train and eval pools come from different seeds.
- *Algorithm:* PPO (Stable-Baselines3 `MlpPolicy`, two hidden layers of 128 units), 1 M environment steps, 4096 samples per update, batch 512, 10 epochs, learning rate 3e-4, gamma 0.99, GAE lambda 0.95, entropy coefficient 0, CPU. Same settings for B1 and Track 4. Seeds 0, 1, 2. 4 parallel environments (1024 steps each per update).

**Results** (500 held-out random targets, fixed seed, deterministic policy, 3 seeds).

| Metric | mean ± std (sample std, n-1) |
|---|---|
| Success rate | 99.3 ± 0.3 % |
| Final error (mm) | 2.9 ± 0.6 |
| Time to first reach (s) | 0.57 ± 0.03 (5–9 of 500 episodes per seed never reached) |
| Smoothness mean abs(Δa) | 0.017 ± 0.006 (seed 2 is less smooth: 0.024 vs 0.014) |

Learning curves: `learning_curves.png` <<insert>>.

**Ablation (smoothness coefficient c).** Re-evaluated on a fresh seed (99999, 500 targets), one training seed per value:

| c | Success | Final error (mm) | Time to first reach | Smoothness |
|---|---|---|---|---|
| 0.1 | 97.4 % | 4.6 | 0.62 s | 0.688 |
| **0.3** | **99.6 %** | **2.3** | 0.58 s | **0.014** |
| 0.5 | 72.6 % | 18.9 (median 3.8) | 0.65 s | 0.059 |
| 1.0 | 2.0 % | 32.8 (median 24.7) | 0.87 s | 0.069 |

The effect is non-monotonic: a small c leaves the policy jittery (0.688), c = 0.3 improves everything, and larger c breaks learning (the policy fails to reach the target in 129 episodes at c = 0.5 and 160 at c = 1.0). *Hypothesis, untested:* the penalty outweighs the distance reward so the policy stops moving. Caveat: one seed per value. c = 0.3 was first picked by looking at evaluation results; the fresh-seed numbers agree with the earlier ones within about 2 points.

**Failures.** <<FILL from find_failures.py: episode 168 drifted 444 mm; failures at 29/74/79/381 are near the workspace edge. Say what you observed in the video; mark any cause as a hypothesis.>>

## 3. B2: Track 4, robust tracking
**Task.** The tip follows a moving target (circle or figure-8, in the xy, xz or yz plane, period 2–4 s, 8 s episodes). Observation adds target velocity and the target 0.1 s and 0.2 s ahead. Metrics ignore the first 2 s while the arm reaches the path.

**Perturbation model, strength s (s = 1 nominal).**
- command latency: 3 steps (60 ms) × s
- backlash: 0.5° × s, modelled on the command side as a play operator
- per-joint kp/kv scaling: ±30 % × s

**Comparison.** PPO with domain randomisation (s ~ U[0,1] per episode), the same PPO trained at s = 0 only, and a classical Jacobian pseudo-inverse tracker with feed-forward (no learning). 3 seeds per learned policy, deterministic held-out evaluation, 200 episodes per strength, fixed seed 12345.

**Results: mean tracking error in mm (± std over seeds).**

**Mean error (mm)**

| s | DR | No DR | Classical |
|---|---|---|---|
| 0 | 2.9 ± 0.3 | 3.2 ± 0.9 | 1.7 |
| 0.5 | 2.8 ± 0.3 | 29.8 ± 6.5 | 3.8 |
| 1.0 | 3.0 ± 0.4 | 54.9 ± 4.8 | 6.3 |
| 1.5 | 13.8 ± 5.6 | 71.9 ± 4.2 | 8.4 |
| 2.0 | 60.1 ± 6.1 | 103.2 ± 4.0 | 15.1 |

**Time within 1 cm (%)**

| s | DR | No DR | Classical |
|---|---|---|---|
| 0 | 99.9 ± 0.0 | 99.9 ± 0.1 | 99.2 |
| 0.5 | 99.9 ± 0.1 | 22.2 ± 16.1 | 98.4 |
| 1.0 | 99.7 ± 0.2 | 1.0 ± 0.2 | 93.6 |
| 1.5 | 63.6 ± 14.6 | 0.4 ± 0.0 | 82.0 |
| 2.0 | 0.8 ± 0.5 | 0.1 ± 0.0 | 54.5 |

**Smoothness mean abs(Δa)**

| s | DR | No DR | Classical |
|---|---|---|---|
| 0 | 0.015 ± 0.004 | 0.017 ± 0.004 | 0.008 |
| 0.5 | 0.016 ± 0.004 | 0.180 ± 0.023 | 0.008 |
| 1.0 | 0.024 ± 0.003 | 0.185 ± 0.027 | 0.009 |
| 1.5 | 0.079 ± 0.022 | 0.160 ± 0.023 | 0.010 |
| 2.0 | 0.131 ± 0.012 | 0.123 ± 0.014 | 0.012 |

(Sample std over 3 seeds; the classical tracker has no seeds.) The classical tracker is smoother than either learned policy at every strength, and beyond s = 1 it also spends more time within 1 cm than DR (82 vs 64 % at s = 1.5).

Figures: `track_robustness.png`, `track_learning_curves.png` <<insert>>. Training curves are not directly comparable: DR trains on random strengths, no-DR at s = 0, and training episodes use the stochastic policy.

**Ablation: domain randomisation.** Removing it costs about 52 mm at s = 1 with the seed spread small compared with the gap. Inside its randomised range the DR policy also beats the classical tracker (3.0 vs 6.3 mm at s = 1). Outside the range it loses (60 vs 15 mm at s = 2).

## 4. Failure analysis
Perturbations switched on one at a time (`diag_track.py`, 50 episodes per cell, seed 0 of each group; mean error in mm).

| Policy | perturbation | s=1 | s=1.5 | s=2 | s=3 |
|---|---|---|---|---|---|
| DR | latency | 2.7 | 12.3 | 60.5 | 108.6 |
| DR | backlash | 2.8 | 2.8 | 2.9 | 3.1 |
| DR | gain | 2.8 | 2.8 | 2.8 | 2.8 |
| No DR | latency | 47.0 | 63.8 | 94.6 | 140.9 |
| No DR | backlash | 4.2 | 4.3 | 4.3 | 4.3 |
| No DR | gain | 4.4 | 4.3 | 4.3 | 4.2 |

1. **DR beyond its range (s = 2).** All 200 episodes exceed 10 mm (mean 67 mm for seed 0), independent of trajectory type and target speed. Latency alone reproduces it; backlash and gain mismatch alone do not. The policy never saw more than 3 steps of delay. *Hypothesis, untested:* the feedback loop becomes unstable above some delay.
2. **No DR at mild perturbation (s = 0.5).** 143 of 200 episodes exceed 10 mm. Latency alone accounts for nearly all of it (47 mm at s = 1); backlash and gain add about 1 mm. The three worst episodes were all vertical (xz) circles; I did not isolate why.
3. **DR inside its range (s = 1).** No episode exceeds 10 mm (worst 5.9 mm). Error rises with target speed (3.1 mm for the faster half vs 2.3 mm for the slower half, correlation 0.63): residual tracking lag.

Videos: `track_video.mp4` (32 s; DR success, no-DR failure, DR failure at s = 2, DR at s = 1.5). `b1_video.mp4` <<FILL: describe the failure shown>>.

## 5. Negative result: push-to-pose
I first chose a push-to-pose task (push a block to a target pose with the gripper closed). A scripted pusher solves 40 % of cases on position alone, so the task is feasible. PPO did not learn it with four reward designs (distance, progress, potential-based, funnel shaping): trained policies ended at 130–131 mm mean error against 118–121 mm for a do-nothing policy, and penetration events (tip passing through the block) occurred in 54–57 of 200 episodes in the first two versions. I did not diagnose the cause further. I switched to Track 4 rather than keep tuning. Pick-and-lift was ruled out earlier because the upstream gripper geometry did not hold a cube in my tests.

## 6. Sim-to-real notes
- *First to break on the real arm:* command latency. It is the dominant failure here and real bus latency is unmeasured; the DR policy is only safe up to ~4 steps (80 ms) of delay.
- *Unverified model values:* kp, kv, torque limit (supply voltage), the 12 mm tip offset from the wrist-roll axis. Backlash is modelled approximately on the command side, not at the joint.
- *Not modelled:* sensor noise and quantisation, calibration offsets, cable forces, temperature-dependent torque.
- *First hardware experiment:* identify latency and step responses per joint, then re-fit kp/kv and set the randomisation ranges from measurements, not guesses.

## 7. With another week
1. Widen the DR range (strength up to 2) and show the failure cliff moves.
2. Give the policy a short history of past commands so it can infer the delay.
3. Re-run the B1 ablation with several seeds per value and a fresh evaluation seed.
4. Find out why PPO fails at pushing (curriculum from a pre-contact start, demonstrations) before trying reward variants.

## 8. Time log
<<FILL: hours per part, honestly>>

## 9. AI usage
I used Claude as a coach: it explained concepts, reviewed my outputs and wrote scaffolding code that I ran, modified and checked. <<FILL: list which files you wrote yourself vs. adapted, and confirm you can explain each.>>
