import numpy as np
from so101_env import SO101Env

env = SO101Env(split="eval")
env.action_space.seed(0)

n = 100
successes, final_dists, changes = 0, [], []
for ep in range(n):
    obs, info = env.reset(seed=ep)
    done = False
    while not done:
        obs, r, terminated, truncated, info = env.step(env.action_space.sample())
        changes.append(info["action_change"])
        done = terminated or truncated
    successes += info["is_success"]
    final_dists.append(info["dist"])

print(f"random policy over {n} eval targets")
print(f"  success rate        : {100 * successes / n:.0f} %")
print(f"  mean final error    : {1000 * np.mean(final_dists):.0f} mm")
print(f"  mean |delta action| : {np.mean(changes):.3f}")