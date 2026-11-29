"""Video for the push-to-pose attempt (negative result): trained policy vs do-nothing baseline, same episodes.
Usage: python record_push_video.py            -> push_video.mp4
Each clip shows the block (to be pushed) and the flat target-pose marker, with live position / yaw error."""
import argparse
import numpy as np
import imageio
import mujoco
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from so101_push_env import SO101PushEnv

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="checkpoints/push2s1_seed0.zip")
p.add_argument("--yaw-range", type=float, default=90.0)
args = p.parse_args()

# (caption, policy or None for do-nothing, episode seed)
CLIPS = [
    ("Trained push policy, seed 12371", "policy", 12371),
    ("Do-nothing baseline, same seed 12371", None, 12371),
    ("Trained push policy, seed 12360", "policy", 12360),
    ("Do-nothing baseline, same seed 12360", None, 12360),
]
model = PPO.load(args.checkpoint, device="cpu")
env = SO101PushEnv(yaw_range_deg=args.yaw_range)
renderer = mujoco.Renderer(env.model, 480, 640)
cam = mujoco.MjvCamera()                              # free camera, so no camera is needed in the XML
cam.lookat[:] = [0.25, 0.0, 0.0]; cam.distance = 0.9; cam.azimuth = 140; cam.elevation = -35
frames = []
for caption, who, seed in CLIPS:
    obs, info = env.reset(seed=seed)
    done, t = False, 0
    while not done:
        action = model.predict(obs, deterministic=True)[0] if who == "policy" else np.zeros(5, dtype=np.float32)
        obs, r, te, tr, info = env.step(action)
        done = te or tr
        if t % 2 == 0:
            renderer.update_scene(env.data, camera=cam)
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 640, 44], fill=(0, 0, 0))
            dr.text((8, 6), caption, fill=(255, 255, 255))
            dr.text((8, 26), f"t = {t/50:4.1f} s   block position error = {1000*info['pos_err']:5.1f} mm   yaw error = {np.degrees(abs(info['yaw_err'])):5.1f} deg", fill=(255, 255, 0))
            frames.append(np.array(im))
        t += 1
    print(f"{caption}: final position error {1000*info['pos_err']:.1f} mm, yaw error {np.degrees(abs(info['yaw_err'])):.1f} deg, success={info['is_success']}")
imageio.mimsave("push_video.mp4", frames, fps=25)
print(f"saved push_video.mp4 ({len(frames)/25:.0f} s)")
