"""Watch a trained policy in the interactive MuJoCo viewer (for screen recording). The viewer's side panels stay visible.
Examples (run from the project folder, venv active):
  python view_policy.py --task b1 --seeds 12345 12346 12347     # B1 episodes 0, 1, 2 (seed = 12345 + episode number)
  python view_policy.py --task b1 --checkpoint checkpoints/b1s03_seed1.zip --seeds 12513    # episode 168 (a failure)
  python view_policy.py --task track --strength 1.0 --seeds 12345 12346
  python view_policy.py --task track --checkpoint checkpoints/track_nodr_seed0.zip --strength 1.0     # failure
  python view_policy.py --task track --strength 2.0                                                    # failure (latency)
  python view_policy.py --task push --seeds 12345 12346
  add --zero to run the do-nothing baseline instead of the policy.
Close the viewer window to stop. Episodes repeat with the next seed; the overlay shows live numbers."""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer
from stable_baselines3 import PPO

p = argparse.ArgumentParser()
p.add_argument("--task", choices=["b1", "track", "push"], required=True)
p.add_argument("--checkpoint", default=None)
p.add_argument("--seeds", type=int, nargs="+", default=[12345, 12346, 12347])
p.add_argument("--strength", type=float, default=1.0)      # track only: perturbation strength
p.add_argument("--zero", action="store_true")              # do-nothing baseline
p.add_argument("--speed", type=float, default=1.0)         # 1.0 = real time
p.add_argument("--pause", type=float, default=2.0)        # seconds to hold between episodes
args = p.parse_args()

DEFAULT_CKPT = {"b1": "checkpoints/b1s03_seed1.zip", "track": "checkpoints/track_dr_seed0.zip", "push": "checkpoints/push2s1_seed0.zip"}
ckpt = args.checkpoint or DEFAULT_CKPT[args.task]
if args.task == "b1":
    from so101_env import SO101Env
    env = SO101Env(split="eval")
elif args.task == "track":
    from so101_track_env import SO101TrackEnv
    env = SO101TrackEnv(split="eval")
else:
    from so101_push_env import SO101PushEnv
    env = SO101PushEnv()
model = None if args.zero else PPO.load(ckpt, device="cpu")
who = "do-nothing baseline" if args.zero else ckpt.replace("\\", "/").split("/")[-1]
dt = 1.0 / env.control_hz if hasattr(env, "control_hz") else 0.02


def reset(seed):
    return env.reset(seed=seed, options={"strength": args.strength}) if args.task == "track" else env.reset(seed=seed)


def numbers(info):
    if args.task == "push":
        return f"block position error {1000*info['pos_err']:.0f} mm   yaw error {np.degrees(abs(info['yaw_err'])):.0f} deg"
    if args.task == "track":
        return f"tip-to-target error {1000*info['dist']:.1f} mm   strength {args.strength:g}"
    return f"tip-to-target error {1000*info['dist']:.1f} mm   success {bool(info['is_success'])}"


def show(handle, title, line):
    try:
        handle.set_texts([(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_TOPLEFT, title, line)])
    except Exception:
        pass                                                # overlay is optional


def run(handle):
    k = 0
    while handle.is_running():
        seed = args.seeds[k % len(args.seeds)]
        k += 1
        obs, info = reset(seed)
        with handle.lock():
            handle.sync()
        t, done = 0, False
        while handle.is_running() and not done:
            t0 = time.time()
            action = np.zeros(5, dtype=np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            with handle.lock():
                obs, r, te, tr, info = env.step(action)
                handle.sync()
            done = te or tr
            t += 1
            if t % 5 == 0:
                show(handle, f"{args.task}  |  {who}  |  seed {seed}", f"t = {t*dt:4.1f} s   " + numbers(info))
            time.sleep(max(0.0, dt / args.speed - (time.time() - t0)))
        print(f"seed {seed}: " + numbers(info))
        end = time.time() + args.pause
        while handle.is_running() and time.time() < end:
            time.sleep(0.05)


with mujoco.viewer.launch_passive(env.model, env.data) as handle:
    handle.cam.azimuth, handle.cam.elevation, handle.cam.distance = 140, -30, 1.0
    handle.cam.lookat[:] = [0.25, 0.0, 0.1]
    run(handle)
