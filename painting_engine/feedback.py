from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .state import CanvasState

FeedbackMode = Literal["none", "directory"]


@dataclass(frozen=True)
class FeedbackConfig:
    mode: FeedbackMode = "none"
    directory: Path = Path("feedback_frames")
    every_turns: int = 8
    blend_strength: float = 0.22


@dataclass
class FeedbackEvent:
    turn: int
    mode: str
    applied: bool
    source: str | None
    frame_mean: float | None
    frame_contrast: float | None
    attention_mean: float | None
    note: str | None


class BaseFrameSource:
    def capture_gray(self) -> tuple[np.ndarray, str] | None:
        raise NotImplementedError


class NullFrameSource(BaseFrameSource):
    def capture_gray(self) -> tuple[np.ndarray, str] | None:
        return None


class DirectoryFrameSource(BaseFrameSource):
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _latest_image_path(self) -> Path | None:
        if not self.directory.exists():
            return None

        patterns = ["*.png", "*.jpg", "*.jpeg", "*.webp", "*.tif", "*.tiff", "*.bmp"]
        candidates: list[Path] = []
        for pattern in patterns:
            candidates.extend(self.directory.glob(pattern))

        if not candidates:
            return None
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    def capture_gray(self) -> tuple[np.ndarray, str] | None:
        image_path = self._latest_image_path()
        if image_path is None:
            return None

        try:
            from PIL import Image
        except Exception:
            return None

        try:
            with Image.open(image_path) as img:
                gray = img.convert("L")
                arr = np.asarray(gray, dtype=np.float32) / 255.0
                return arr, str(image_path)
        except Exception:
            return None


def _resize_nearest(src: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    if src.ndim != 2:
        raise ValueError("Expected 2D grayscale array")

    h, w = src.shape
    if h == target_h and w == target_w:
        return src

    y_idx = np.clip(np.round(np.linspace(0, h - 1, target_h)).astype(np.int32), 0, h - 1)
    x_idx = np.clip(np.round(np.linspace(0, w - 1, target_w)).astype(np.int32), 0, w - 1)
    return src[y_idx][:, x_idx]


def _normalize(field: np.ndarray) -> np.ndarray:
    lo = float(np.min(field))
    hi = float(np.max(field))
    span = hi - lo
    if span < 1e-8:
        return np.zeros_like(field, dtype=np.float32)
    return ((field - lo) / span).astype(np.float32)


class FeedbackController:
    """Optional image-feedback integration.

    Current implementation is deliberately hardware-agnostic:
    - `none`: disabled
    - `directory`: reads the latest image from a directory written by any camera process

    The analyzer computes an attention map and blends it into the engine tension map.
    """

    def __init__(self, config: FeedbackConfig) -> None:
        self.config = config
        self.events: list[FeedbackEvent] = []
        self._cursor = 0

        if config.mode == "directory":
            self.source: BaseFrameSource = DirectoryFrameSource(config.directory)
        else:
            self.source = NullFrameSource()

    @property
    def enabled(self) -> bool:
        return self.config.mode != "none"

    def before_turn(self, state: CanvasState, turn: int) -> None:
        if not self.enabled:
            return

        every = max(1, int(self.config.every_turns))
        if turn % every != 0:
            return

        captured = self.source.capture_gray()
        if captured is None:
            self.events.append(
                FeedbackEvent(
                    turn=turn,
                    mode=self.config.mode,
                    applied=False,
                    source=None,
                    frame_mean=None,
                    frame_contrast=None,
                    attention_mean=None,
                    note="no_frame",
                )
            )
            return

        gray, source = captured
        frame_mean = float(np.mean(gray))
        frame_contrast = float(np.std(gray))

        resized = _resize_nearest(gray, state.height_px, state.width_px)

        # Bright paint regions in camera frame imply higher occupation; invert to prioritize open areas.
        inv = 1.0 - _normalize(resized)

        gx = np.abs(np.roll(resized, -1, axis=1) - np.roll(resized, 1, axis=1))
        gy = np.abs(np.roll(resized, -1, axis=0) - np.roll(resized, 1, axis=0))
        edge = _normalize(gx + gy)

        attention = np.clip(0.62 * inv + 0.38 * edge, 0.0, 1.0).astype(np.float32)
        attention_mean = float(np.mean(attention))

        strength = max(0.0, min(1.0, float(self.config.blend_strength)))
        state.blend_external_tension(attention, strength=strength)

        self.events.append(
            FeedbackEvent(
                turn=turn,
                mode=self.config.mode,
                applied=True,
                source=source,
                frame_mean=frame_mean,
                frame_contrast=frame_contrast,
                attention_mean=attention_mean,
                note=None,
            )
        )

    def info(self) -> dict[str, object]:
        return {
            "mode": self.config.mode,
            "enabled": self.enabled,
            "directory": str(self.config.directory),
            "every_turns": self.config.every_turns,
            "blend_strength": self.config.blend_strength,
            "event_count": len(self.events),
        }

    def pop_new_events(self) -> list[dict[str, object]]:
        if self._cursor >= len(self.events):
            return []

        out = self.events[self._cursor :]
        self._cursor = len(self.events)

        return [
            {
                "turn": e.turn,
                "mode": e.mode,
                "applied": e.applied,
                "source": e.source,
                "frame_mean": e.frame_mean,
                "frame_contrast": e.frame_contrast,
                "attention_mean": e.attention_mean,
                "note": e.note,
            }
            for e in out
        ]
