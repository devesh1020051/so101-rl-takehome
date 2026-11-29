"""B1 failure diagnosis: what does the arm do in a failed episode? Prints one line per second.
Usage: python diag_b1.py --episodes 29 74 79 168 381
(Same checkpoint, seeds and env as find_failures.py: seed 12345 + episode number.)"""
import argparse
import numpy as np
import mujoco
from stable_baselines3 import PPO
from so101_env import SO101Env

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="checkpoints/b1s03_seed1.zip")
p.add_argument("--episodes", type=int, nargs="+", default=[29, 74, 79, 168, 381])
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

model = PPO.load(args.checkpoint, device="cpu")
env = SO101Env(split="eval")
lo, hi = env.model.jnt_range[:5, 0], env.model.jnt_range[:5, 1]
names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(5)]

for ep in args.episodes:
    obs, info = env.reset(seed=args.seed + ep)
    print(f"\nepisode {ep}: target {np.round(info['target'], 3)}   start distance {1000*info['dist']:.0f} mm")
    print(" t(s) | dist(mm) | tip speed (mm/s) | mean|action| | joints within 0.03 rad of a limit | contacts")
    prev_tip, acts, speeds, best = info["tip"].copy(), [], [], 1e9
    for t in range(250):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(action)
        acts.append(np.abs(action).mean()); speeds.append(np.linalg.norm(info["tip"] - prev_tip) * 50 * 1000)
        prev_tip = info["tip"].copy(); best = min(best, info["dist"])
        if (t + 1) % 50 == 0:
            q = env.data.qpos[:5]
            at = [names[j] for j in range(5) if q[j] < lo[j] + 0.03 or q[j] > hi[j] - 0.03]
            print(f"  {(t+1)/50:3.0f} | {1000*info['dist']:8.1f} | {np.mean(speeds[-50:]):16.1f} | {np.mean(acts[-50:]):12.3f} | {', '.join(at) or '-':33s} | {env.data.ncon}")
    print(f"  closest approach {1000*best:.1f} mm, final {1000*info['dist']:.1f} mm, success={info['is_success']}")
