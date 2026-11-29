"""Video for Track 4: four captioned clips (8 s each), including failures.
Usage: python record_track_video.py            -> track_video.mp4 (~32 s)
Edit CLIPS below to change which cases are shown."""
import numpy as np
import imageio
import mujoco
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from so101_track_env import SO101TrackEnv, SETTLE_STEPS, MAX_STEPS

# (caption, checkpoint, strength, episode seed)
CLIPS = [
    ("DR policy, nominal perturbations (s=1): tracks well", "checkpoints/track_dr_seed0.zip", 1.0, 12345),
    ("No-DR policy, same perturbations (s=1): FAILURE", "checkpoints/track_nodr_seed0.zip", 1.0, 12345),
    ("DR policy beyond training range (s=2, 6 steps latency): FAILURE", "checkpoints/track_dr_seed0.zip", 2.0, 12345),
    ("DR policy, just outside training range (s=1.5, 5 steps latency): still OK", "checkpoints/track_dr_seed0.zip", 1.5, 12346),
]
env = SO101TrackEnv(split="eval")
renderer = mujoco.Renderer(env.model, 480, 640)
frames = []
for caption, ckpt, s, seed in CLIPS:
    model = PPO.load(ckpt, device="cpu")
    obs, info = env.reset(seed=seed, options={"strength": s})
    d = []
    for t in range(MAX_STEPS):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, te, tr, info = env.step(action)
        d.append(info["dist"] * 1000)
        if t % 2 == 0:                                    # 25 fps = real time
            renderer.update_scene(env.data, camera="front")
            im = Image.fromarray(renderer.render().copy())
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 640, 44], fill=(0, 0, 0))
            dr.text((8, 6), caption, fill=(255, 255, 255))
            dr.text((8, 26), f"t = {t/50:4.1f} s   tip-to-target error = {d[-1]:6.1f} mm   (episode mean after 2 s so far: {np.mean(d[SETTLE_STEPS:]) if t > SETTLE_STEPS else float('nan'):.1f} mm)", fill=(255, 255, 0))
            frames.append(np.array(im))
    print(f"{caption}: mean error after 2 s = {np.mean(d[SETTLE_STEPS:]):.1f} mm")
imageio.mimsave("track_video.mp4", frames, fps=25)
print(f"saved track_video.mp4 ({len(frames)/25:.0f} s)")
