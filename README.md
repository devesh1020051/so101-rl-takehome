# RL on a simulated SO-101 arm (MuJoCo)

RL project on a simulated SO-101 arm. Report: [REPORT.md](REPORT.md). Time log and AI usage are at the end of the report.

* **Part A**: SO-101 simulation (MuJoCo 4.0.1, 500 Hz physics / 50 Hz policy, patched servo model).
* **B1**: goal-conditioned reaching with PPO.
* **B2**: Track 4, robust tracking of a moving target under latency, backlash and gain mismatch.
* Also in the repo, reported as a negative result: a push-to-pose attempt (`so101_push_env.py`, `train_push.py`, `eval_push.py`).

## Videos
* `b1_video.mp4`: B1 reaching, successes and the failures analysed in the report.
* `track_video.mp4`: Track 4, domain randomisation vs no randomisation, including two failures.
* `push_video.mp4`: the push-to-pose attempt (negative result), trained policy vs do-nothing baseline.
* `python view_policy.py --task b1|track|push` watches a policy live in the MuJoCo viewer.

## Setup (Windows PowerShell; tested with Python 3.12)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
The model is vendored in `model_patched/` (copied from MuJoCo Menagerie `robotstudio_so101`, Apache-2.0, with the changes listed in the report and in `notes.md`). Nothing else needs downloading.

## One-command reproduction of the headline results
Checkpoints are included in `checkpoints/`.
```
python eval.py --checkpoint checkpoints/b1s03_seed0.zip --seed 99999
python eval_track.py --checkpoint checkpoints/track_dr_seed0.zip
```
* `eval.py`: 500 held-out reaching targets, deterministic policy. Prints success rate (1 cm held 0.5 s), mean final error, time to first reach, smoothness. Checkpoints for the other two seeds are `b1s03_seed1.zip` and `b1s03_seed2.zip`.
* `eval_track.py`: 200 held-out trajectories per perturbation strength, fixed seed 12345. `--checkpoint classical` runs the non-learned baseline. `--out file.csv` saves the table.

## Reproduce the rest
| What | Command |
|---|---|
| Sanity script for Part A | `python sanity_sweep.py` (output saved in `sanity_output.txt`) |
| Servo step response (kv check) | `python measure_kv.py` |
| Train B1 (seed 0, c = 0.3) | `python train.py --seed 0 --steps 1000000 --smooth 0.3 --name b1s03` |
| B1 learning curves | `python plot_curves.py` |
| B1 failure analysis | `python find_failures.py`, `python diag_b1.py` |
| B1 video | `python record_video.py` |
| Train Track 4, with / without domain randomisation | `python train_track.py --seed 0 --name track_dr` / `python train_track.py --seed 0 --no-dr --name track_nodr` |
| Track 4 tables and plots | `python summarize_track.py`, `python plot_track.py`, `python plot_track_curves.py` |
| Track 4 failure analysis | `python diag_track.py --checkpoint checkpoints/track_dr_seed0.zip`, `python find_track_failures.py --checkpoint checkpoints/track_dr_seed0.zip --strength 2.0` |
| Track 4 video | `python record_track_video.py` |

Training one policy takes about 60 minutes on my CPU for 1 M steps with 4 parallel environments.

## Layout
* `model_patched/`: MuJoCo model and scenes. `so101_env.py`, `so101_track_env.py`, `so101_push_env.py`: Gymnasium environments. `workspace.py`: reachable-target sampling with IK.
* `train_targets.npy`, `eval_targets.npy`, `train_tracks.npy`, `eval_tracks.npy`: train and held-out evaluation sets (different seeds).
* `checkpoints/`, `logs/` (training logs), `results/` (evaluation CSVs).
* `step1_...` to `step12_...`, `test_*.py`, `diag_push.py`: exploration scripts from Part A and the push attempt, kept for transparency.

## Use of AI
I used Claude (Anthropic) as an interactive coach: it explained concepts, suggested or wrote most of the scripts in this repository and helped interpret outputs. I ran every command and experiment myself, and the numbers in the report come from my own runs. Details are in the AI usage section of REPORT.md.
I used Claude (Anthropic) as a coach while working through the task: it explained concepts, proposed code that I ran and modified, and helped interpret outputs. I ran every experiment myself, and I can explain every line in this repository.
