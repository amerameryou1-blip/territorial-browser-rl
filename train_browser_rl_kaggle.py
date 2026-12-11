"""
train_browser_rl_kaggle.py
--------------------------
Pure Vision-and-Mouse PPO Trainer for Kaggle (Parallel Headless Chromium via SubprocVecEnv).

Run these setup cells once at the top of your Kaggle Notebook before executing:
-------------------------------------------------------------------------------
!pip install -q gymnasium "stable-baselines3[extra]" playwright pillow numpy
!playwright install chromium
!playwright install-deps chromium
-------------------------------------------------------------------------------
"""

from __future__ import annotations

import argparse
import os
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from browser_tio_env import BrowserTerritorialEnv


# Default Kaggle training configuration
DEFAULT_HTML_PATH = "territorial_deobfuscated_full.html"
N_ENVS = 6  # 4-8 parallel headless Chromium tabs on Kaggle
TOTAL_TIMESTEPS = 500000
CHECKPOINT_FREQ = 25000
OBS_SIZE = 84
FRAME_STACK = 4
GRID_SIZE = 16
STEP_INTERVAL_MS = 250
MAX_EPISODE_STEPS = 600


class EpisodeMetricsCallback(BaseCallback):
    """Prints rolling episode reward, episode length, and real browser FPS."""

    def __init__(self, log_every_steps: int = 1024, verbose: int = 1) -> None:
        super().__init__(verbose)
        self.log_every_steps = log_every_steps
        self._start_time = 0.0
        self._recent_rewards: Deque[float] = deque(maxlen=25)
        self._recent_lengths: Deque[int] = deque(maxlen=25)
        self._last_logged_step = 0

    def _on_training_start(self) -> None:
        self._start_time = time.perf_counter()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode")
            if ep is not None:
                self._recent_rewards.append(float(ep["r"]))
                self._recent_lengths.append(int(ep["l"]))

        if self.num_timesteps - self._last_logged_step >= self.log_every_steps:
            elapsed = max(1e-6, time.perf_counter() - self._start_time)
            fps = self.num_timesteps / elapsed
            mean_rew = float(np.mean(self._recent_rewards)) if self._recent_rewards else 0.0
            mean_len = float(np.mean(self._recent_lengths)) if self._recent_lengths else 0.0
            print(
                f"[PPO] steps={self.num_timesteps:,} | "
                f"fps={fps:.1f} | "
                f"mean_ep_reward={mean_rew:+.3f} | "
                f"mean_ep_len={mean_len:.1f} | "
                f"episodes={len(self._recent_rewards)}",
                flush=True,
            )
            self._last_logged_step = self.num_timesteps
        return True


def make_env(html_path: str, rank: int, seed: int = 42) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        env = BrowserTerritorialEnv(
            html_path=html_path,
            obs_size=OBS_SIZE,
            frame_stack=FRAME_STACK,
            grid_size=GRID_SIZE,
            step_interval_ms=STEP_INTERVAL_MS,
            max_episode_steps=MAX_EPISODE_STEPS,
            headless=True,
        )
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pure Vision PPO on Territorial.io")
    parser.add_argument("--html", type=str, default=DEFAULT_HTML_PATH, help="Path to local territorial_deobfuscated_full.html")
    parser.add_argument("--n-envs", type=int, default=N_ENVS, help="Parallel headless Chromium tabs (4-8 recommended)")
    parser.add_argument("--timesteps", type=int, default=TOTAL_TIMESTEPS, help="Total PPO training timesteps")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory for periodic PPO checkpoints")
    parser.add_argument("--checkpoint-freq", type=int, default=CHECKPOINT_FREQ, help="Total steps between checkpoints")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    html_file = Path(args.html).resolve()
    if not html_file.exists():
        raise FileNotFoundError(f"Could not find local HTML game at {html_file}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Launching {args.n_envs} parallel offline Chromium tabs on {html_file.name} "
        f"(obs={FRAME_STACK}x{OBS_SIZE}x{OBS_SIZE} RGB, grid={GRID_SIZE}x{GRID_SIZE})..."
    )

    env_fns = [make_env(str(html_file), rank=i, seed=args.seed) for i in range(args.n_envs)]
    vec_env = SubprocVecEnv(env_fns, start_method="spawn")

    try:
        model = PPO(
            policy="CnnPolicy",
            env=vec_env,
            learning_rate=2.5e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=args.seed,
            policy_kwargs={"normalize_images": True},
        )

        save_freq_per_env = max(1, args.checkpoint_freq // max(1, args.n_envs))
        callbacks = CallbackList(
            [
                CheckpointCallback(
                    save_freq=save_freq_per_env,
                    save_path=str(checkpoint_dir),
                    name_prefix="ppo_territorial_vision",
                ),
                EpisodeMetricsCallback(log_every_steps=max(256, args.n_envs * 128)),
            ]
        )

        model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

        final_path = checkpoint_dir / "ppo_territorial_vision_final"
        model.save(str(final_path))
        print(f"Training complete. Final model saved to {final_path}.zip")
    finally:
        vec_env.close()


if __name__ == "__main__":
    # Prevent OpenMP thread oversubscription across SubprocVecEnv browser workers
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
