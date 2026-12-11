"""
browser_tio_env.py
------------------
Pure vision-and-mouse Gymnasium environment for offline Territorial.io.

Design Guarantees:
  - ZERO game-state hooks: never reads or writes any internal JS variables or game memory.
  - 100% offline: blocks all non-file:// network requests via Playwright route interception.
  - Pure pixel observations: 84x84 RGB canvas screenshots with 4-frame stacking.
  - Pure mouse/keyboard actions: wait (0), 16x16 canvas click grid (1..256),
    and 5 troop-slider presets (257..261).
  - Pure pixel rewards & reset: territory growth, survival, and win/loss inferred strictly
    from rendered screen pixels.
"""

from __future__ import annotations

import io
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw
from playwright.sync_api import Browser, BrowserContext, Page, Playwright, sync_playwright


SLIDER_PRESETS = (0.10, 0.25, 0.50, 0.75, 1.00)


class BrowserTerritorialEnv(gym.Env):
    """Pure vision-and-mouse Gymnasium environment for local territorial_deobfuscated_full.html."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        html_path: str = "territorial_deobfuscated_full.html",
        obs_size: int = 84,
        frame_stack: int = 4,
        grid_size: int = 16,
        step_interval_ms: int = 250,
        max_episode_steps: int = 600,
        viewport_width: int = 800,
        viewport_height: int = 600,
        headless: bool = True,
        render_mode: Optional[str] = "rgb_array",
    ) -> None:
        super().__init__()
        self.html_path = Path(html_path).resolve()
        if not self.html_path.exists():
            raise FileNotFoundError(
                f"Local offline HTML game not found: {self.html_path}"
            )

        self.obs_size = int(obs_size)
        self.frame_stack = int(frame_stack)
        self.grid_size = int(grid_size)
        self.num_grid_actions = self.grid_size * self.grid_size
        self.step_interval_s = max(0.05, step_interval_ms / 1000.0)
        self.max_episode_steps = int(max_episode_steps)
        self.viewport_width = int(viewport_width)
        self.viewport_height = int(viewport_height)
        self.headless = headless
        self.render_mode = render_mode

        # Action Space:
        #   0                        -> Wait / No-op
        #   1 .. grid_size^2         -> Double-click cell (row, col) on the canvas (opens + confirms radial attack)
        #   grid_size^2 + 1 .. +5    -> Click troop ratio slider (10%, 25%, 50%, 75%, 100%)
        self.action_space = spaces.Discrete(1 + self.num_grid_actions + len(SLIDER_PRESETS))

        # Observation Space: channels-first (4 * 3, 84, 84) uint8 RGB stack for SB3 CnnPolicy
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.frame_stack * 3, self.obs_size, self.obs_size),
            dtype=np.uint8,
        )

        # Playwright browser handles (lazy-initialized on first reset for SubprocVecEnv safety)
        self._pw: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None

        # Pure pixel tracking state (zero JS game state)
        self._frames: Deque[np.ndarray] = deque(maxlen=self.frame_stack)
        self._last_raw_image: Optional[Image.Image] = None
        self._prev_obs_rgb: Optional[np.ndarray] = None
        self._player_rgb: Optional[np.ndarray] = None
        self._prev_territory_frac: float = 0.0
        self._zero_territory_streak: int = 0
        self._static_frame_streak: int = 0
        self._missing_slider_streak: int = 0
        self._slider_seen_at_start: bool = False
        self._step_count: int = 0
        self._episode_reward: float = 0.0
        self._last_click_xy: Optional[Tuple[int, int]] = None
        self._last_action_label: str = "init"

    # ------------------------------------------------------------------
    # Browser lifecycle (strictly offline, zero JS evaluation hooks)
    # ------------------------------------------------------------------

    def _ensure_browser(self) -> None:
        if self._page is not None:
            return

        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(
            headless=self.headless,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--mute-audio",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
            ],
        )
        self._context = self._browser.new_context(
            viewport={"width": self.viewport_width, "height": self.viewport_height},
            device_scale_factor=1,
            offline=True,
        )
        self._page = self._context.new_page()

        # Hard-block any external internet or multiplayer server requests
        def _block_network(route) -> None:
            url = route.request.url
            if url.startswith(("file://", "data:", "blob:")):
                route.continue_()
            else:
                route.abort("blockedbyclient")

        self._page.route("**/*", _block_network)

    def _get_canvas_box(self) -> Dict[str, float]:
        assert self._page is not None
        canvas = self._page.locator("canvas").first
        try:
            box = canvas.bounding_box(timeout=2000)
            if box and box["width"] > 32 and box["height"] > 32:
                return box
        except Exception:
            pass
        return {
            "x": 0.0,
            "y": 0.0,
            "width": float(self.viewport_width),
            "height": float(self.viewport_height),
        }

    def _capture_canvas_image(self) -> Image.Image:
        assert self._page is not None
        canvas = self._page.locator("canvas").first
        try:
            png_bytes = canvas.screenshot(type="png", timeout=4000)
        except Exception:
            png_bytes = self._page.screenshot(type="png", timeout=4000)
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        self._last_raw_image = img
        return img

    def _downsample_rgb(self, img: Image.Image) -> np.ndarray:
        resized = img.resize((self.obs_size, self.obs_size), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)  # (H, W, 3)

    def _stacked_observation(self) -> np.ndarray:
        # Stack as channels-first (frame_stack * 3, H, W) for SB3 CnnPolicy
        chw_frames = [np.transpose(f, (2, 0, 1)) for f in self._frames]
        return np.concatenate(chw_frames, axis=0).astype(np.uint8)

    # ------------------------------------------------------------------
    # Pure UI menu navigation & pixel land spawn (offline Custom Scenario vs Bots)
    # ------------------------------------------------------------------

    def _click_ui_button_if_visible(self, label_patterns: Tuple[str, ...]) -> bool:
        assert self._page is not None
        for pattern in label_patterns:
            regex = re.compile(re.escape(pattern), re.IGNORECASE)
            locator = self._page.get_by_role("button", name=regex)
            try:
                if locator.count() > 0 and locator.first.is_visible():
                    locator.first.click(timeout=2000)
                    return True
            except Exception:
                continue
        return False

    def _has_troop_slider(self, img: Image.Image) -> bool:
        """Detect the bottom-center white-bordered troop percentage slider strictly from pixels."""
        arr = np.asarray(img, dtype=np.uint8)
        h, w, _ = arr.shape
        y0 = max(0, int(h * 0.93))
        y1 = h
        x0 = max(0, int(w * 0.42))
        x1 = min(w, int(w * 0.58))
        strip = arr[y0:y1, x0:x1, :]
        white_mask = (strip[:, :, 0] > 235) & (strip[:, :, 1] > 235) & (strip[:, :, 2] > 235)
        row_white_frac = white_mask.mean(axis=1)
        # Slider has crisp 1px horizontal top & bottom white border lines (>60% white across center strip)
        return int(np.count_nonzero(row_white_frac > 0.60)) >= 2

    def _pick_land_spawn_xy(self, img: Image.Image) -> Tuple[float, float]:
        """Pick an unoccupied land coordinate purely from rendered spawn-screen RGB pixels."""
        arr = np.asarray(img, dtype=np.int16)
        h, w, _ = arr.shape
        x_min, x_max = int(w * 0.28), int(w * 0.80)
        y_min, y_max = int(h * 0.18), int(h * 0.80)

        sub = arr[y_min:y_max, x_min:x_max, :]
        r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]

        # Green unoccupied grass in Territorial.io procedural maps
        green_land = (g > r + 18) & (g > b + 32) & (g >= 95) & (b <= 115)
        ys, xs = np.nonzero(green_land)

        if len(xs) == 0:
            # Fallback for non-green maps (Desert/Arena): avoid blue water and dark HUD
            non_water = (b <= g + 8) & ((r + g + b) > 190) & ((r + g + b) < 710)
            ys, xs = np.nonzero(non_water)

        if len(xs) == 0:
            return w * 0.70, h * 0.48

        # Sample candidates and pick one with clean 13x13 surrounding land (away from bot dots/coasts)
        step = max(1, len(xs) // 64)
        best_score = -1.0
        best_xy = (float(x_min + xs[0]), float(y_min + ys[0]))
        candidates = list(zip(xs[::step], ys[::step]))
        self.np_random.shuffle(candidates)

        for cx, cy in candidates[:32]:
            gx, gy = x_min + int(cx), y_min + int(cy)
            patch = arr[max(0, gy - 6) : min(h, gy + 7), max(0, gx - 6) : min(w, gx + 7), :]
            pr, pg, pb = patch[:, :, 0], patch[:, :, 1], patch[:, :, 2]
            purity = float(np.mean((pg > pr + 12) & (pg > pb + 25)))
            if purity > best_score:
                best_score = purity
                best_xy = (float(gx), float(gy))
                if purity >= 0.95:
                    break

        return best_xy

    def _start_offline_bot_match(self) -> None:
        assert self._page is not None
        file_url = self.html_path.as_uri()
        self._page.goto(file_url, wait_until="domcontentloaded", timeout=15000)
        time.sleep(0.5)

        # Offline Singleplayer vs Bots in Territorial.io uses Custom Scenario -> Play
        clicked_sp = self._click_ui_button_if_visible(
            ("Custom Scenario", "Singleplayer", "Single Player", "Offline", "Play")
        )
        if not clicked_sp:
            box = self._get_canvas_box()
            self._page.mouse.click(
                box["x"] + box["width"] * 0.62,
                box["y"] + box["height"] * 0.72,
            )
        time.sleep(0.35)

        clicked_play = self._click_ui_button_if_visible(
            ("Play", "Start Game", "Start", "Ready")
        )
        if not clicked_play:
            box = self._get_canvas_box()
            self._page.mouse.click(
                box["x"] + box["width"] * 0.62,
                box["y"] + box["height"] * 0.88,
            )
        time.sleep(0.85)

        # Select an unoccupied land tile from rendered pixels and double-click to spawn
        box = self._get_canvas_box()
        spawn_img = self._capture_canvas_image()
        for _ in range(3):
            rel_x, rel_y = self._pick_land_spawn_xy(spawn_img)
            sx = box["x"] + rel_x
            sy = box["y"] + rel_y
            # Territorial.io uses two clicks: 1st opens spawn radial icon, 2nd confirms spawn
            self._page.mouse.click(sx, sy)
            time.sleep(0.06)
            self._page.mouse.click(sx, sy)
            self._last_click_xy = (int(rel_x), int(rel_y))
            time.sleep(0.95)

            post_spawn_img = self._capture_canvas_image()
            if self._has_troop_slider(post_spawn_img):
                spawn_img = post_spawn_img
                self._slider_seen_at_start = True
                break
            spawn_img = post_spawn_img
        else:
            self._slider_seen_at_start = self._has_troop_slider(spawn_img)

        # Calibrate player territory RGB color strictly from rendered pixels around center
        self._player_rgb = self._calibrate_player_color(spawn_img)

    # ------------------------------------------------------------------
    # Pure pixel territory estimation & game-over detection
    # ------------------------------------------------------------------

    def _calibrate_player_color(self, img: Image.Image) -> np.ndarray:
        """Sample the centered starter territory patch right after spawn to infer player RGB."""
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        cx = int(w * 0.50)
        cy = int(h * 0.50)
        # Sample the cross arms around center while avoiding black center player-name text
        patch = arr[max(0, cy - 42) : min(h, cy + 42), max(0, cx - 42) : min(w, cx + 42)]
        pixels = patch.reshape(-1, 3)

        max_c = pixels.max(axis=1)
        min_c = pixels.min(axis=1)
        sat = max_c - min_c
        vivid = pixels[(sat > 24.0) & (max_c > 55.0) & (max_c < 245.0)]
        if len(vivid) >= 16:
            return np.median(vivid, axis=0)
        return np.median(pixels, axis=0)

    def _estimate_territory_fraction(self, obs_rgb: np.ndarray) -> float:
        """Measure fraction of 84x84 canvas pixels matching the calibrated player RGB cluster."""
        if self._player_rgb is None:
            return 0.0
        # Exclude bottom 12% HUD/slider band from territory count
        usable_h = max(1, int(obs_rgb.shape[0] * 0.88))
        map_area = obs_rgb[:usable_h, :, :].astype(np.float32)
        dist = np.linalg.norm(map_area - self._player_rgb[None, None, :], axis=2)
        matching = np.count_nonzero(dist < 34.0)
        return float(matching) / float(usable_h * obs_rgb.shape[1])

    def _detect_game_over_from_pixels(
        self, raw_img: Image.Image, obs_rgb: np.ndarray, territory_frac: float
    ) -> Tuple[bool, str]:
        """Infer win/loss/end screen strictly from pixel statistics and visible UI."""
        # 1. Victory heuristic: player controls >= 80% of visible map pixels
        if territory_frac >= 0.80:
            return True, "victory_pixel_threshold"

        # 2. End-screen banner heuristic: Territorial.io hides the bottom troop slider on Win/Defeat
        if self._slider_seen_at_start and self._step_count >= 4:
            if not self._has_troop_slider(raw_img):
                self._missing_slider_streak += 1
            else:
                self._missing_slider_streak = 0

            if self._missing_slider_streak >= 3:
                return True, "end_banner_slider_hidden"

        # 3. Elimination heuristic: territory vanished for consecutive steps after grace period
        if self._step_count >= 12:
            if territory_frac < 0.0006:
                self._zero_territory_streak += 1
            else:
                self._zero_territory_streak = 0

            if self._zero_territory_streak >= 5:
                return True, "eliminated_zero_pixels"

        # 4. Frozen/menu screen heuristic: frame diff collapses for 14 consecutive steps
        if self._prev_obs_rgb is not None:
            mean_diff = float(
                np.mean(np.abs(obs_rgb.astype(np.float32) - self._prev_obs_rgb.astype(np.float32)))
            )
            if mean_diff < 0.35:
                self._static_frame_streak += 1
            else:
                self._static_frame_streak = 0

            if self._static_frame_streak >= 14:
                return True, "static_end_screen"

        # 5. Visible Game Over / Back to Menu button on screen
        assert self._page is not None
        for end_label in ("Play Again", "Game Over", "Back to Menu", "Restart"):
            try:
                loc = self._page.get_by_role("button", name=end_label)
                if loc.count() > 0 and loc.first.is_visible():
                    return True, f"visible_ui_{end_label.lower().replace(' ', '_')}"
            except Exception:
                continue

        return False, "running"

    # ------------------------------------------------------------------
    # Pure mouse/keyboard action execution
    # ------------------------------------------------------------------

    def _execute_action(self, action: int) -> Dict[str, Any]:
        assert self._page is not None
        box = self._get_canvas_box()

        if action == 0:
            self._last_click_xy = None
            self._last_action_label = "wait"
            return {"type": "wait"}

        if 1 <= action <= self.num_grid_actions:
            idx = action - 1
            row = idx // self.grid_size
            col = idx % self.grid_size
            norm_x = (col + 0.5) / self.grid_size
            norm_y = (row + 0.5) / self.grid_size
            # Keep clicks inside playable map region (above bottom troop slider & exit bar)
            click_x = box["x"] + (0.03 + norm_x * 0.92) * box["width"]
            click_y = box["y"] + (0.06 + norm_y * 0.82) * box["height"]
            # Two clicks at target cell: 1st opens radial icon, 2nd triggers land/mountain attack
            self._page.mouse.click(click_x, click_y)
            time.sleep(0.04)
            self._page.mouse.click(click_x, click_y)
            self._last_click_xy = (int(click_x - box["x"]), int(click_y - box["y"]))
            self._last_action_label = f"click({row},{col})"
            return {
                "type": "click",
                "grid_row": row,
                "grid_col": col,
                "canvas_x": self._last_click_xy[0],
                "canvas_y": self._last_click_xy[1],
            }

        slider_idx = action - (1 + self.num_grid_actions)
        ratio = SLIDER_PRESETS[min(max(slider_idx, 0), len(SLIDER_PRESETS) - 1)]
        track_half = min(box["width"], box["height"]) * 0.165
        slider_x = box["x"] + box["width"] * 0.50 + (ratio - 0.50) * 2.0 * track_half
        slider_y = box["y"] + box["height"] * 0.968
        self._page.mouse.click(slider_x, slider_y)
        self._last_click_xy = (int(slider_x - box["x"]), int(slider_y - box["y"]))
        self._last_action_label = f"slider({int(ratio * 100)}%)"
        return {"type": "slider", "troop_ratio": ratio}

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        self._ensure_browser()

        self._step_count = 0
        self._episode_reward = 0.0
        self._zero_territory_streak = 0
        self._static_frame_streak = 0
        self._missing_slider_streak = 0
        self._slider_seen_at_start = False
        self._prev_obs_rgb = None
        self._frames.clear()

        self._start_offline_bot_match()
        raw_img = self._capture_canvas_image()
        obs_rgb = self._downsample_rgb(raw_img)

        for _ in range(self.frame_stack):
            self._frames.append(obs_rgb.copy())

        self._prev_obs_rgb = obs_rgb
        self._prev_territory_frac = self._estimate_territory_fraction(obs_rgb)

        info = {
            "territory_fraction": self._prev_territory_frac,
            "status": "started",
            "click_xy": self._last_click_xy,
        }
        return self._stacked_observation(), info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action_info = self._execute_action(int(action))
        time.sleep(self.step_interval_s)
        self._step_count += 1

        raw_img = self._capture_canvas_image()
        obs_rgb = self._downsample_rgb(raw_img)
        self._frames.append(obs_rgb)

        territory_frac = self._estimate_territory_fraction(obs_rgb)
        delta_territory = territory_frac - self._prev_territory_frac

        # Pixel-only reward shaping: territory expansion + survival bonus
        reward = float(delta_territory * 100.0 + 0.01)

        terminated, reason = self._detect_game_over_from_pixels(raw_img, obs_rgb, territory_frac)
        if terminated:
            if reason == "victory_pixel_threshold":
                reward += 10.0
            elif reason.startswith("eliminated") or reason == "end_banner_slider_hidden":
                reward -= 2.0

        truncated = self._step_count >= self.max_episode_steps
        self._prev_territory_frac = territory_frac
        self._prev_obs_rgb = obs_rgb
        self._episode_reward += reward

        info = {
            "step": self._step_count,
            "action_detail": action_info,
            "action_label": self._last_action_label,
            "click_xy": self._last_click_xy,
            "territory_fraction": territory_frac,
            "delta_territory": delta_territory,
            "episode_reward": self._episode_reward,
            "terminal_reason": reason,
        }
        return self._stacked_observation(), reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        if self._last_raw_image is None:
            return None
        return np.asarray(self._last_raw_image, dtype=np.uint8)

    def save_annotated_screenshot(self, output_path: str, caption: str = "") -> str:
        """Save the latest full-resolution canvas frame with click crosshair overlay."""
        if self._last_raw_image is None:
            self._capture_canvas_image()
        assert self._last_raw_image is not None

        img = self._last_raw_image.copy()
        draw = ImageDraw.Draw(img)

        if self._last_click_xy is not None:
            cx, cy = self._last_click_xy
            r = 14
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(239, 68, 68), width=3)
            draw.line((cx - 22, cy, cx + 22, cy), fill=(239, 68, 68), width=2)
            draw.line((cx, cy - 22, cx, cy + 22), fill=(239, 68, 68), width=2)

        banner = caption or f"Step {self._step_count} | {self._last_action_label} | Territory {self._prev_territory_frac * 100:.2f}%"
        draw.rectangle((8, 8, min(img.width - 8, 8 + len(banner) * 7 + 16), 34), fill=(15, 23, 42))
        draw.text((16, 14), banner, fill=(248, 250, 252))

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
        return output_path

    def close(self) -> None:
        for handle in (self._page, self._context, self._browser):
            try:
                if handle is not None:
                    handle.close()
            except Exception:
                pass
        try:
            if self._pw is not None:
                self._pw.stop()
        except Exception:
            pass
        self._page = None
        self._context = None
        self._browser = None
        self._pw = None
