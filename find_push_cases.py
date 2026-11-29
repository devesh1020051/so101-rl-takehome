import numpy as np
from stable_baselines3 import PPO
from so101_push_env import SO101PushEnv

model = PPO.load("checkpoints/push2s1_seed0.zip", device="cpu")
env = SO101PushEnv()
rows = []
for ep in range(60):
    seed = 12345 + ep
    res = []
    for who in ("policy", "zero"):
        obs, info = env.reset(seed=seed)
        done = False
        while not done:
            a = model.predict(obs, deterministic=True)[0] if who == "policy" else np.zeros(5, dtype=np.float32)
            obs, r, te, tr, info = env.step(a)
            done = te or tr
        res.append(1000 * info["pos_err"])
    if abs(res[0] - res[1]) > 5:
        rows.append((seed, res[0], res[1]))
print("seeds where the policy moved the block (seed, policy error mm, do-nothing error mm):")
for s, a, b in rows[:12]:
    print(f"  {s}: {a:6.1f} vs {b:6.1f}  ({'worse' if a > b else 'better'} than doing nothing)")