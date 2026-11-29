import argparse
import numpy as np
import imageio
import mujoco
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from so101_env import SO101Env

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="checkpoints/b1s03_seed1.zip")
p.add_argument("--out", default="b1_video.mp4")
args = p.parse_args()

model = PPO.load(args.checkpoint, device="cpu")
env = SO101Env(split="eval")
renderer = mujoco.Renderer(env.model, 480, 640)

# 4 successes, then 2 failures: ep 74 (typical corner stall) and ep 168 (worst case)
episodes = [0, 1, 2, 3, 74, 168]
frames = []
for ep in episodes:
    obs, info = env.reset(seed=12345 + ep)
    done = False
    ep_frames = []
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(action)
        if env.steps % 2 == 0:                        # 25 fps video from 50 Hz control
            renderer.update_scene(env.data, camera="front")
            ep_frames.append(renderer.render().copy())
        done = te or tr
    label = "SUCCESS" if info["is_success"] else "FAILURE"
    text = f"B1 reaching | eval episode {ep} | {label} | final error {1000 * info['dist']:.1f} mm"
    for f in ep_frames:
        img = Image.fromarray(f)
        ImageDraw.Draw(img).text((10, 10), text, fill=(255, 255, 255))
        frames.append(np.array(img))
    print(text)

imageio.mimsave(args.out, frames, fps=25)
print("saved", args.out, f"({len(frames) / 25:.0f} s)")