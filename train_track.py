import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from so101_track_env import SO101TrackEnv


def make_env(rank, perturb, smooth, log_dir):
    def _init():
        env = SO101TrackEnv(split="train", perturb=perturb, smooth_coef=smooth)
        return Monitor(env, filename=str(log_dir / f"env{rank}"), info_keywords=("mean_dist", "strength"))
    return _init


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--smooth", type=float, default=0.3)
    p.add_argument("--no-dr", action="store_true")       # ablation: train with no perturbation (strength 0) instead of domain randomisation
    p.add_argument("--name", type=str, default="track_dr")
    args = p.parse_args()

    log_dir = Path("logs") / f"{args.name}_seed{args.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    perturb = 0.0 if args.no_dr else None                # None = draw a random strength in [0, 1] every episode
    fns = [make_env(i, perturb, args.smooth, log_dir) for i in range(args.envs)]
    venv = SubprocVecEnv(fns) if args.envs > 1 else DummyVecEnv(fns)

    model = PPO(
        "MlpPolicy", venv,
        n_steps=4096 // args.envs,
        batch_size=512,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=args.seed,
        device="cpu",
        verbose=1,
    )
    model.learn(total_timesteps=args.steps)
    model.save(f"checkpoints/{args.name}_seed{args.seed}")
    print("saved checkpoints/" + f"{args.name}_seed{args.seed}.zip")
