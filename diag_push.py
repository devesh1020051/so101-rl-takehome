import numpy as np
from stable_baselines3 import PPO
from so101_push_env import SO101PushEnv

model = PPO.load("checkpoints/push_seed0.zip", device="cpu")
env = SO101PushEnv()
rows = []
for ep in range(200):
    obs, info = env.reset(seed=12345 + ep)
    start = info["block"][:2].copy()
    target = env.target_xy.copy()
    e0 = np.linalg.norm(target - start)
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(action)
        done = te or tr
    end = info["block"][:2]
    moved = np.linalg.norm(end - start)
    if moved > 0.01:
        cos = np.dot((end - start) / moved, (target - start) / e0)
        rows.append((ep, 1000 * moved, cos, 1000 * (e0 - np.linalg.norm(target - end))))

print(f"block moved more than 1 cm in {len(rows)}/200 episodes")
if rows:
    a = np.array(rows)
    print(f"  mean distance moved: {a[:, 1].mean():.0f} mm")
    print(f"  mean direction toward target (cosine): {a[:, 2].mean():.2f}   (1 = straight at target, 0 = sideways, -1 = away)")
    print(f"  episodes where the block ended closer to the target: {(a[:, 3] > 0).sum()}/{len(rows)}   mean gain {a[:, 3].mean():.0f} mm")