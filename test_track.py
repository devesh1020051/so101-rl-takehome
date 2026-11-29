import numpy as np, mujoco, warnings
from gymnasium.utils.env_checker import check_env
from so101_track_env import SO101TrackEnv, SETTLE_STEPS, MAX_STEPS

env = SO101TrackEnv(split="eval")
check_env(env, skip_render_check=True)
print("gymnasium check_env: PASSED | obs size", env.observation_space.shape[0])
a, _ = env.reset(seed=3); b, _ = env.reset(seed=3); c, _ = env.reset(seed=4)
print("same seed identical:", np.array_equal(a, b), "| different seed differs:", not np.array_equal(a, c))

# perturbation machinery: strength -> latency / backlash / gains
for s in (0, 0.5, 1.0, 2.0):
    env.reset(seed=1, options={"strength": s})
    print(f"strength {s}: latency {env.latency} steps, backlash {np.degrees(env.backlash):.2f} deg, kp factors {(env.model.actuator_gainprm[:5,0]/env.nom_gain).round(2)}")
env.reset(seed=1, options={"strength": 0.0})
print("after strength 0 reset, gains back to nominal:", np.allclose(env.model.actuator_gainprm[:5, 0], env.nom_gain))

# classical baseline: Jacobian tracker with feed-forward preview (no learning)
jac = np.zeros((3, env.model.nv))
def classical(env, kp=6.0):
    mujoco.mj_comPos(env.model, env.data); mujoco.mj_jacSite(env.model, env.data, jac, None, env.site_id)
    J = jac[:, :5]; tip = env.tip_pos()
    tgt = env.target_at(env.steps); vel = (env.target_at(env.steps + 1) - tgt) / env.dt
    v = vel + kp * (tgt - tip)
    dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(3), v) * env.dt
    return np.clip(dq / 0.05, -1, 1).astype(np.float32)

def evaluate(policy, s, n=40):
    errs, within, chg = [], [], []
    for ep in range(n):
        env.reset(seed=500 + ep, options={"strength": s}); d = []
        for t in range(MAX_STEPS):
            o, r, te, tr, info = env.step(policy(env) if policy else np.zeros(5, np.float32)); d.append(info["dist"]); chg.append(info["action_change"])
        d = np.array(d[SETTLE_STEPS:]); errs.append(d.mean()); within.append((d < 0.01).mean())
    return 1000 * np.mean(errs), 100 * np.mean(within), np.mean(chg)
print("\ntracking error after the first 2 s (40 eval trajectories): mean error mm | time within 1 cm | |delta a|")
for s in (0, 0.5, 1.0, 2.0):
    e0 = evaluate(None, s) if s == 0 else None
    e1 = evaluate(classical, s)
    print(f"  strength {s:3.1f}: classical tracker {e1[0]:5.1f} mm | {e1[1]:5.1f}% | {e1[2]:.3f}" + (f"      do-nothing arm {e0[0]:.0f} mm" if e0 else ""))
