from __future__ import annotations

from pathlib import Path

from .state import CanvasState


def render_preview(path: Path, state: CanvasState) -> bool:
    """Render a simple raster preview of the current strokes.

    Returns False when Pillow is unavailable.
    """
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return False

    image = Image.new("RGB", (state.width_px, state.height_px), (247, 245, 240))
    draw = ImageDraw.Draw(image, "RGBA")
    colors = {
        "order": (35, 79, 145, 180),
        "chaos": (160, 40, 20, 170),
        "neutral": (44, 44, 44, 135),
    }

    for stroke in state.strokes:
        if len(stroke.points) < 2:
            continue
        color = colors.get(stroke.faction, (0, 0, 0, 140))
        width = max(1, int(round(stroke.width_mm * state.px_per_mm)))
        draw.line(stroke.points, fill=color, width=width)

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return True
