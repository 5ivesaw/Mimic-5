#!/usr/bin/env python3
"""Generate every Mimic-5 brand asset from one piece of geometry.

    python scripts/make_icons.py            # needs Pillow + numpy

Writes (all committed to the repo, so this only needs re-running when the design changes):

    src/mimic5/assets/icon.png        512 px app icon (window / tray / pill orb)
    src/mimic5/assets/icon.ico        16-256 px Windows icon (also used as the favicon)
    src/mimic5/assets/logo.svg        vector logo
    docs/assets/banner.png            README banner            (1280x400)
    docs/assets/social-preview.png    GitHub social preview    (1280x640)
    docs/assets/favicon.png / .ico    favicon for docs sites

The mark is a speech waveform made of bars that are different colours: every colour is a clip
that came from a different person, and the dashed "stitch" between colours is the seam where
Mimic-5 joined them. It is deliberately chunky so it still reads at 16 px.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "mimic5" / "assets"
DOCS = ROOT / "docs" / "assets"

# brand palette ---------------------------------------------------------------------------
INK_TOP = (38, 24, 104)       # squircle gradient, top-left
INK_BOT = (12, 8, 38)         # squircle gradient, bottom-right
TEAL = (94, 234, 212)
VIOLET = (167, 139, 250)
AMBER = (251, 191, 36)
ROSE = (251, 113, 133)
WHITE = (255, 255, 255)
BG_DEEP = (10, 7, 30)
BG_MID = (24, 16, 70)

# bar layout in a 512 x 512 box: (height, colour index). Heights read like the word "mimic".
BARS_FULL = [(92, 0), (176, 0), (262, 1), (196, 1), (318, 2), (232, 2), (156, 3), (214, 3), (104, 3)]
BARS_SMALL = [(150, 0), (300, 1), (360, 2), (230, 3), (120, 3)]
COLOURS = [TEAL, VIOLET, AMBER, ROSE]

FONT_DIR = Path("/usr/share/fonts/opentype/inter")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    heavy = weight in ("Bold", "ExtraBold", "Black", "SemiBold")
    fallback = Path("/usr/share/fonts/truetype/dejavu/" + ("DejaVuSans-Bold.ttf" if heavy else "DejaVuSans.ttf"))
    for cand in (FONT_DIR / f"Inter-{weight}.otf", fallback):
        try:
            return ImageFont.truetype(str(cand), size)
        except OSError:
            continue
    return ImageFont.load_default()


# ------------------------------------------------------------------------------ primitives


def gradient(w: int, h: int, c0, c1, angle_deg: float = 135.0) -> Image.Image:
    a = math.radians(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d = (xs - w / 2) * math.cos(a) + (ys - h / 2) * math.sin(a)
    d = (d - d.min()) / max(1e-6, d.max() - d.min())
    out = np.zeros((h, w, 4), np.float32)
    for i in range(3):
        out[..., i] = c0[i] + (c1[i] - c0[i]) * d
    out[..., 3] = 255
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def glow(size, centre, radius, colour, strength=0.55) -> Image.Image:
    w, h = size
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xs - centre[0], ys - centre[1]) / radius
    a = np.clip(1.0 - d, 0, 1) ** 2 * strength
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = colour
    out[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def rounded_mask(size: int, radius: float, ss: int = 4) -> Image.Image:
    big = Image.new("L", (size * ss, size * ss), 0)
    ImageDraw.Draw(big).rounded_rectangle((0, 0, size * ss - 1, size * ss - 1), radius * ss, fill=255)
    return big.resize((size, size), Image.LANCZOS)


def draw_bars(layer: Image.Image, bars, box, *, bar_w: float, gap: float, ss: int = 1, stitches: bool = True,
              colours=COLOURS, alpha: float = 1.0, shadow: bool = True) -> None:
    """Draw the waveform into ``layer`` (RGBA) inside ``box`` = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    n = len(bars)
    total = n * bar_w + (n - 1) * gap
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = cx - total / 2
    d = ImageDraw.Draw(layer)
    if shadow:
        sh = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(sh)
        xx = x
        for h, _ci in bars:
            sd.rounded_rectangle((xx, cy - h / 2 + 6 * ss, xx + bar_w, cy + h / 2 + 6 * ss), bar_w / 2, fill=(0, 0, 0, 90))
            xx += bar_w + gap
        layer.alpha_composite(sh.filter(ImageFilter.GaussianBlur(10 * ss)))
    for i, (h, ci) in enumerate(bars):
        c = colours[ci]
        fill = (*c, int(255 * alpha))
        d.rounded_rectangle((x, cy - h / 2, x + bar_w, cy + h / 2), bar_w / 2, fill=fill)
        if stitches and i + 1 < n and bars[i + 1][1] != ci:
            # dashed vertical seam in the gap, as tall as the shorter neighbour
            sx = x + bar_w + gap / 2
            hh = min(h, bars[i + 1][0]) * 0.78
            dash, step = max(3.0 * ss, bar_w * 0.16), max(8.0 * ss, bar_w * 0.42)
            yy = cy - hh / 2
            while yy < cy + hh / 2 - dash:
                d.rounded_rectangle((sx - dash / 2, yy, sx + dash / 2, yy + dash), dash / 2, fill=(*WHITE, int(190 * alpha)))
                yy += step
        x += bar_w + gap


# ------------------------------------------------------------------------------ the app icon


def make_icon(size: int, *, small: bool | None = None) -> Image.Image:
    """Squircle app icon at ``size`` px (rendered 4x and reduced for clean edges)."""
    ss = 4 if size < 600 else 2
    s = size * ss
    small = size <= 64 if small is None else small
    bg = gradient(s, s, INK_TOP, INK_BOT, 135)
    bg.alpha_composite(glow((s, s), (s * 0.30, s * 0.18), s * 0.75, (124, 58, 237), 0.55))
    bg.alpha_composite(glow((s, s), (s * 0.85, s * 0.95), s * 0.55, (45, 212, 191), 0.16))
    # fine highlight along the top edge for depth
    hl = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(hl).rounded_rectangle((s * 0.012, s * 0.012, s * 0.988, s * 0.988), s * 0.225, outline=(255, 255, 255, 38), width=max(1, int(s * 0.006)))
    bg.alpha_composite(hl)

    wave = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    k = s / 512.0
    if small:
        bars = [(h * k, c) for h, c in BARS_SMALL]
        draw_bars(wave, bars, (0, 0, s, s), bar_w=64 * k, gap=26 * k, ss=ss, stitches=False, shadow=size > 24)
    else:
        bars = [(h * k, c) for h, c in BARS_FULL]
        draw_bars(wave, bars, (0, 0, s, s), bar_w=29 * k, gap=17 * k, ss=ss, stitches=True)
    bg.alpha_composite(wave)
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.paste(bg, (0, 0), rounded_mask(s, s * 0.225, 1))
    return out.resize((size, size), Image.LANCZOS)


def write_svg(path: Path) -> None:
    n, bar_w, gap = len(BARS_FULL), 29, 17
    total = n * bar_w + (n - 1) * gap
    x = (512 - total) / 2
    parts = []
    stitch = []
    for i, (h, ci) in enumerate(BARS_FULL):
        c = "#{:02x}{:02x}{:02x}".format(*COLOURS[ci])
        parts.append(f'<rect x="{x:.1f}" y="{256 - h / 2:.1f}" width="{bar_w}" height="{h}" rx="{bar_w / 2}" fill="{c}"/>')
        if i + 1 < n and BARS_FULL[i + 1][1] != ci:
            hh = min(h, BARS_FULL[i + 1][0]) * 0.78
            sx = x + bar_w + gap / 2
            stitch.append(f'<line x1="{sx:.1f}" y1="{256 - hh / 2:.1f}" x2="{sx:.1f}" y2="{256 + hh / 2:.1f}" />')
        x += bar_w + gap
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512" role="img" aria-label="Mimic-5">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#261868"/>
      <stop offset="1" stop-color="#0c0826"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.30" cy="0.18" r="0.75">
      <stop offset="0" stop-color="#7c3aed" stop-opacity="0.55"/>
      <stop offset="1" stop-color="#7c3aed" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <rect width="512" height="512" rx="115" fill="url(#bg)"/>
  <rect width="512" height="512" rx="115" fill="url(#glow)"/>
  <rect x="3" y="3" width="506" height="506" rx="112" fill="none" stroke="#fff" stroke-opacity="0.15" stroke-width="3"/>
  {chr(10).join("  " + p for p in parts).strip()}
  <g stroke="#fff" stroke-opacity="0.75" stroke-width="4" stroke-linecap="round" stroke-dasharray="1 12">
  {chr(10).join("  " + p for p in stitch).strip()}
  </g>
</svg>
"""
    path.write_text(svg, encoding="utf-8")


# ------------------------------------------------------------------------------ banners


def long_wave(width: int, height: int, seed: int = 5, bar_w: int = 10, gap: int = 7) -> Image.Image:
    """A wide, faded, stitched waveform used as texture in the banners."""
    rng = random.Random(seed)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    n = width // (bar_w + gap)
    bars = []
    ci = 0
    run = 0
    for i in range(n):
        if run <= 0:
            ci = (ci + rng.choice((1, 1, 2, 3))) % 4
            run = rng.randint(3, 7)
        run -= 1
        t = i / max(1, n - 1)
        env = 0.35 + 0.65 * abs(math.sin(t * math.pi * 7.3 + 0.6)) * (0.55 + 0.45 * math.sin(t * math.pi * 2.1 + 1.0) ** 2)
        h = max(bar_w, rng.uniform(0.55, 1.0) * env * height)
        bars.append((h, ci))
    draw_bars(layer, bars, (0, 0, width, height), bar_w=bar_w, gap=gap, stitches=True, shadow=False)
    # fade out towards both ends
    mask = np.ones(width, np.float32)
    edge = int(width * 0.16)
    ramp = np.linspace(0, 1, edge) ** 1.6
    mask[:edge] = ramp
    mask[-edge:] = ramp[::-1]
    arr = np.array(layer)
    arr[..., 3] = (arr[..., 3].astype(np.float32) * mask[None, :]).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def text_shadow(img: Image.Image, xy, text, fnt, fill, blur=8, offset=3, alpha=120) -> None:
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).text((xy[0], xy[1] + offset), text, font=fnt, fill=(0, 0, 0, alpha))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(blur)))
    ImageDraw.Draw(img).text(xy, text, font=fnt, fill=fill)


def fit_font(weight: str, text: str, size: int, max_w: int) -> ImageFont.FreeTypeFont:
    """Largest font <= ``size`` whose rendering of ``text`` is at most ``max_w`` px wide."""
    while size > 8:
        f = font(weight, size)
        if f.getlength(text) <= max_w:
            return f
        size -= 2
    return font(weight, size)


def make_banner(w: int, h: int, tall: bool = False) -> Image.Image:
    bg = gradient(w, h, BG_MID, BG_DEEP, 120)
    bg.alpha_composite(glow((w, h), (w * 0.16, h * 0.25), w * 0.55, (124, 58, 237), 0.50))
    bg.alpha_composite(glow((w, h), (w * 0.90, h * 1.0), w * 0.45, (45, 212, 191), 0.20))
    bg.alpha_composite(glow((w, h), (w * 0.62, h * 0.0), w * 0.35, (251, 113, 133), 0.12))

    wave_h = int(h * (0.21 if not tall else 0.27))
    wave = long_wave(w, wave_h, seed=11 if not tall else 12, bar_w=10 if not tall else 12, gap=7 if not tall else 8)
    bg.alpha_composite(wave, (0, h - wave_h - int(h * (0.05 if not tall else 0.07))))

    icon_size = int(h * (0.46 if not tall else 0.36))
    icon = make_icon(icon_size * 2).resize((icon_size, icon_size), Image.LANCZOS)
    ix = int(w * 0.065)
    iy = int(h * (0.12 if not tall else 0.17))
    sh = Image.new("RGBA", bg.size, (0, 0, 0, 0))
    sh.paste((0, 0, 0, 150), (ix, iy + 10, ix + icon_size, iy + 10 + icon_size), icon.split()[3])
    bg.alpha_composite(sh.filter(ImageFilter.GaussianBlur(18)))
    bg.alpha_composite(icon, (ix, iy))

    tx = ix + icon_size + int(w * 0.03)
    room = w - tx - int(w * 0.05)
    title = "Mimic-5"
    tag = "Your sentences, rebuilt from everyone else's words."
    sub = "Local voice-chat remixer  \u00b7  no AI model, no GPU  \u00b7  Linux & Windows"
    title_f = fit_font("ExtraBold", title, int(icon_size * 0.66), room)
    tag_f = fit_font("Medium", tag, int(icon_size * 0.17), room)
    sub_f = fit_font("Regular", sub, int(icon_size * 0.12), room)
    ty = iy - int(icon_size * 0.06)
    text_shadow(bg, (tx, ty), title, title_f, (255, 255, 255, 255))
    y2 = ty + int(title_f.size * 1.30)
    text_shadow(bg, (tx, y2), tag, tag_f, (221, 214, 254, 255), blur=5, offset=2)
    ImageDraw.Draw(bg).text((tx, y2 + int(tag_f.size * 1.55)), sub, font=sub_f, fill=(167, 160, 214, 255))
    return bg.convert("RGB")


# ------------------------------------------------------------------------------ main


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    DOCS.mkdir(parents=True, exist_ok=True)

    master = make_icon(512)
    master.save(ASSETS / "icon.png", optimize=True)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [make_icon(sz) for sz in sizes]
    frames[-1].save(ASSETS / "icon.ico", format="ICO", sizes=[(sz, sz) for sz in sizes], append_images=frames[:-1])
    write_svg(ASSETS / "logo.svg")

    master.resize((256, 256), Image.LANCZOS).save(DOCS / "favicon.png", optimize=True)
    frames[0].save(DOCS / "favicon.ico", format="ICO", sizes=[(16, 16), (32, 32), (48, 48)], append_images=[frames[2], frames[3]])
    make_banner(1280, 400).save(DOCS / "banner.png", optimize=True)
    make_banner(1280, 640, tall=True).save(DOCS / "social-preview.png", optimize=True)

    # a quick contact sheet so a human can eyeball every size
    sheet = Image.new("RGBA", (16 + 24 + 32 + 48 + 64 + 128 + 6 * 24 + 24, 200), (30, 30, 36, 255))
    x = 24
    for fr in frames[:-1]:
        sheet.alpha_composite(fr, (x, 100 - fr.height // 2))
        x += fr.width + 24
    preview = os.environ.get("MIMIC5_ICON_PREVIEW")  # optional: where to drop the contact sheet
    if preview:
        sheet.convert("RGB").save(preview)
    print("wrote icons, logo, banner, social preview")


if __name__ == "__main__":
    main()
