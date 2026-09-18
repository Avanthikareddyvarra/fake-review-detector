"""
generate_icons.py — Create PNG icons for the Review Guard extension

Generates icon16.png, icon48.png, icon128.png using only the Pillow library.
Run this script once after installing the backend requirements.

Usage:
    cd fake-review-detector
    pip install Pillow
    python generate_icons.py
"""

import os
import math

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
    from PIL import Image, ImageDraw, ImageFont

ICONS_DIR = os.path.join(os.path.dirname(__file__), "extension", "icons")
os.makedirs(ICONS_DIR, exist_ok=True)


def draw_shield_icon(size: int) -> Image.Image:
    """
    Draw a shield icon with a red gradient effect and a white checkmark.
    Returns a PIL Image with RGBA mode.
    """
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    padding = size * 0.08
    cx = size / 2

    # --- Shield polygon points (classic shield shape) ---
    # Top-left, top-right, mid-right, bottom-center, mid-left
    p = padding
    w = size - padding
    mid_y = size * 0.6
    bottom_y = size * 0.92

    shield_points = [
        (p,     p),          # top-left
        (w,     p),          # top-right
        (w,     mid_y),      # mid-right
        (cx,    bottom_y),   # bottom-center (tip)
        (p,     mid_y),      # mid-left
    ]

    # Draw filled shield with dark red
    draw.polygon(shield_points, fill=(183, 28, 28, 255))  # #B71C1C

    # Overlay lighter red gradient effect (top portion)
    highlight_points = [
        (p,     p),
        (w,     p),
        (w,     mid_y * 0.5),
        (p,     mid_y * 0.5),
    ]
    draw.polygon(highlight_points, fill=(229, 57, 53, 200))  # #E53935 semi-transparent

    # --- Checkmark ---
    # Scale checkmark proportionally to icon size
    stroke_width = max(1, int(size * 0.08))
    check_color = (255, 255, 255, 255)

    # Checkmark path: short left leg, long right leg
    check_start = (cx - size * 0.22, size * 0.50)
    check_mid   = (cx - size * 0.04, size * 0.65)
    check_end   = (cx + size * 0.25, size * 0.36)

    draw.line([check_start, check_mid], fill=check_color, width=stroke_width)
    draw.line([check_mid, check_end],   fill=check_color, width=stroke_width)

    return img


def generate_all_icons():
    for icon_size in [16, 48, 128]:
        icon_img = draw_shield_icon(icon_size)
        output_path = os.path.join(ICONS_DIR, f"icon{icon_size}.png")
        icon_img.save(output_path, "PNG")
        print(f"Generated: {output_path}  ({icon_size}x{icon_size}px)")


if __name__ == "__main__":
    generate_all_icons()
    print("\nAll icons generated successfully!")
    print(f"Location: {ICONS_DIR}")
