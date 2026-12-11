"""
test_browser_env.py
-------------------
Quick sanity test for BrowserTerritorialEnv.

Verifies:
  1. Local territorial_deobfuscated_full.html launches offline with zero game-state hooks.
  2. Random mouse clicks and troop slider actions execute cleanly on the rendered canvas.
  3. Saves 3 annotated debug screenshots showing exact click coordinates.
  4. Detects game-over (or reaches episode end) and resets cleanly for Episode 2.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from browser_tio_env import BrowserTerritorialEnv


def run_sanity_test(html_path: str, max_steps: int = 45, out_dir: str = "sanity_debug") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Initializing BrowserTerritorialEnv on {html_path} ...")
    env = BrowserTerritorialEnv(
        html_path=html_path,
        obs_size=84,
        frame_stack=4,
        grid_size=16,
        step_interval_ms=250,
        max_episode_steps=max_steps,
        headless=True,
    )

    try:
        obs, info = env.reset(seed=7)
        expected_shape = (12, 84, 84)
        assert obs.shape == expected_shape, f"Unexpected obs shape {obs.shape} != {expected_shape}"
        assert obs.dtype == np.uint8, f"Unexpected obs dtype {obs.dtype}"
        print(
            f"[2/4] Episode 1 started cleanly | obs={obs.shape} uint8 | "
            f"initial_territory={info['territory_fraction'] * 100:.2f}%"
        )

        capture_steps = {3, max(6, max_steps // 2), max(9, max_steps - 2)}
        saved_files = []
        total_reward = 0.0
        t0 = time.perf_counter()
        terminated = False
        truncated = False
        last_reason = "running"

        for step_idx in range(1, max_steps + 1):
            # Bias random sanity policy toward grid clicks (1..grid^2) so click overlays are visible
            if step_idx in capture_steps:
                action = int(env.np_random.integers(1, env.num_grid_actions + 1))
            else:
                action = int(env.action_space.sample())

            obs, reward, terminated, truncated, step_info = env.step(action)
            total_reward += reward
            last_reason = step_info.get("terminal_reason", "running")

            if step_idx in capture_steps and len(saved_files) < 3:
                shot_idx = len(saved_files) + 1
                shot_file = out_path / f"debug_click_{shot_idx}.png"
                env.save_annotated_screenshot(
                    str(shot_file),
                    caption=(
                        f"Shot {shot_idx} | Step {step_idx} | {step_info['action_label']} | "
                        f"Area {step_info['territory_fraction'] * 100:.2f}% | R={reward:+.3f}"
                    ),
                )
                saved_files.append(str(shot_file))
                print(f"      Saved {shot_file} ({step_info['action_label']})")

            if terminated or truncated:
                break

        # Guarantee 3 debug screenshots even if the match terminated early
        while len(saved_files) < 3:
            shot_idx = len(saved_files) + 1
            shot_file = out_path / f"debug_click_{shot_idx}.png"
            env.save_annotated_screenshot(
                str(shot_file),
                caption=f"Shot {shot_idx} | End ({last_reason})",
            )
            saved_files.append(str(shot_file))

        elapsed = max(1e-6, time.perf_counter() - t0)
        fps = step_idx / elapsed
        print(
            f"[3/4] Episode 1 finished | steps={step_idx} | fps={fps:.2f} | "
            f"total_reward={total_reward:+.3f} | terminated={terminated} | "
            f"truncated={truncated} | reason={last_reason}"
        )

        # Verify clean reset into Episode 2
        obs2, info2 = env.reset(seed=8)
        assert obs2.shape == expected_shape, f"Reset obs shape mismatch: {obs2.shape}"
        print(
            f"[4/4] Clean reset confirmed for Episode 2 | "
            f"territory={info2['territory_fraction'] * 100:.2f}% | "
            f"screenshots={saved_files}"
        )
        print("SANITY TEST PASSED")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sanity test BrowserTerritorialEnv")
    parser.add_argument("--html", type=str, default="territorial_deobfuscated_full.html")
    parser.add_argument("--max-steps", type=int, default=45)
    parser.add_argument("--out-dir", type=str, default="sanity_debug")
    args = parser.parse_args()
    run_sanity_test(args.html, max_steps=args.max_steps, out_dir=args.out_dir)
