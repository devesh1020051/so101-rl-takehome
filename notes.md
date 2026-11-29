# Part A notes

## Setup
- Engine: MuJoCo 4.0.1 (upstream model is MuJoCo-native; CPU is enough for reaching)
- Physics 500 Hz (dt 0.002 s), policy 50 Hz (10 substeps per step)

## Changes to the upstream SO-101 model
| Change | From | To | Why |
|---|---|---|---|
| timestep | 0.005 | 0.002 | finer physics |
| forcerange | 2.94 | 1.912 N·m | follower servo is 19.5 kg·cm (2.94 is the 12 V variant) |
| kv | 2.731 | 22 | step test (0.3 rad, shoulder_lift, stretched pose); 25 was also tried |

## kv sweep (shoulder_lift, 0.3 rad step, stretched pose, force 1.912, dt 0.002)
| kv | overshoot | time to 90% |
|---|---|---|
| 2.73 | 32.0% | 128 ms |
| 5 | 29.4% | 128 ms |
| 10 | 23.4% | 128 ms |
| 15 | 16.3% | 128 ms |
| 25 | 5.3% | 132 ms |
| 40 | 0.2% | 154 ms |

kv = 22 (the value in model_patched/so101.xml and used for all results) lies between the 15 and 25 rows.
kv acts as a brake only near the target; very high kv slows the move.

## Assumptions not verified on hardware
- kp = 998.22 comes from upstream, not re-derived. kv = 22 is tuned in simulation only.
- Supply voltage assumed to give the 7.4 V torque rating.

## Observations
- The tip point is about 1.2 cm off the wrist-roll axis.
- Five sweep waypoints stop early because of table/self contact.

## B1 notes
- Smoothness-coefficient ablation: one training seed per value; evaluated on a fresh seed (99999).
- The coefficient 0.3 was first picked by looking at evaluation results, then re-checked on a fresh seed.
