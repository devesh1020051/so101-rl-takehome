import time, warnings
import numpy as np
from gymnasium.utils.env_checker import check_env
from so101_push_env import SO101PushEnv

env = SO101PushEnv()
check_env(env, skip_render_check=True)
print("gymnasium check_env: PASSED  | obs size", env.observation_space.shape[0])

# same seed -> same episode
a, _ = env.reset(seed=5); b, _ = env.reset(seed=5); c, _ = env.reset(seed=6)
print("same seed identical:", np.array_equal(a, b), "| different seed differs:", not np.array_equal(a, c))

# random policy baseline + fault counts + penetration + speed
n, succ, faults, pens, changes, errs = 100, 0, {}, [], [], []
t0 = time.time(); total_steps = 0
for ep in range(n):
    env.reset(seed=ep); done = False
    while not done:
        o, r, te, tr, info = env.step(env.action_space.sample()); total_steps += 1
        changes.append(info["action_change"]); done = te or tr
    succ += info["is_success"]; pens.append(info["max_pen"]); errs.append(info["pos_err"])
    faults[info["fault"] or "none"] = faults.get(info["fault"] or "none", 0) + 1
print(f"random policy, {n} episodes: success {100*succ/n:.0f}%  mean block-target error {1000*np.mean(errs):.0f} mm")
print("  episode endings:", faults)
print(f"  worst block penetration seen: {1000*max(pens):.1f} mm (median over episodes {1000*np.median(pens):.2f} mm)")
print(f"  mean |delta a| {np.mean(changes):.3f}   speed {total_steps/(time.time()-t0):.0f} control steps/s")

# a static arm should never fling or move the block
env.reset(seed=1); p0 = env.block_pos()
for _ in range(400): o, r, te, tr, info = env.step(np.zeros(5))
print("arm still for 8 s: block moved", round(1000*np.linalg.norm(env.block_pos()-p0), 3), "mm, fault:", repr(info["fault"]))

# randomisation really changes things
sizes = []
for s in range(50):
    env.reset(seed=s); sizes.append(env.model.geom_size[env.block_geom][0] * 2)
print(f"block length over 50 resets: min {1000*min(sizes):.0f} mm, max {1000*max(sizes):.0f} mm (nominal 60)")
