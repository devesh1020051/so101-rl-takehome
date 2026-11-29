import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from so101_env import SO101Env


def make_env(rank, smooth, log_dir):
    def _init():
        env = SO101Env(split="train", smooth_coef=smooth)
        # Monitor writes one csv per env: episode reward, length, and the info keys below
        return Monitor(env, filename=str(log_dir / f"env{rank}"), info_keywords=("is_success", "dist"))
    return _init


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--smooth", type=float, default=0.1)     # smoothness penalty weight (ablation: 0)
    p.add_argument("--name", type=str, default="b1")
    args = p.parse_args()

    log_dir = Path("logs") / f"{args.name}_seed{args.seed}"
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    fns = [make_env(i, args.smooth, log_dir) for i in range(args.envs)]
    venv = SubprocVecEnv(fns) if args.envs > 1 else DummyVecEnv(fns)

    model = PPO(
        "MlpPolicy", venv,
        n_steps=4096 // args.envs,          # 4096 samples collected per update in total
        batch_size=512,
        n_epochs=10,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        seed=args.seed,                     # seeds torch, numpy and the environments
        device="cpu",
        verbose=1,
    )
    model.learn(total_timesteps=args.steps)
    model.save(f"checkpoints/{args.name}_seed{args.seed}")
    print("saved checkpoints/" + f"{args.name}_seed{args.seed}.zip")