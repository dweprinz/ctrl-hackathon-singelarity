#!/usr/bin/env python3
"""Printable ArUco tags (A4 PDF, exact physical size). Print at 100% / "actual size", NOT "fit to page".

    uv run scripts/make_tags.py --ids 0-5 --size-mm 50 --quiet-mm 5   # timber-top tags (60 mm wide timber)
    uv run scripts/make_tags.py --ids 10-13 --size-mm 160            # floor approach tags, one per page

size-mm = side of the BLACK square (what goes into the layout json as size_m). Every page has a
100 mm scale bar: measure it after printing; if it is not 100 mm, the printer scaled it.
The arrow + "+x" marks the marker's +x axis (layout yaw = direction of this arrow in the world frame).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
A4 = (2480, 3508)  # px at 300 dpi
MM = DPI / 25.4


def parse_ids(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def font(px):
    for p in ["/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if Path(p).exists():
            return ImageFont.truetype(p, px)
    return ImageFont.load_default(px)  # Pillow >= 10.1 scalable default font


def tag_tile(dic, dict_name, i, size_mm, quiet_mm=None):
    side = round(size_mm * MM)
    quiet = round(quiet_mm * MM) if quiet_mm else round(min(max(side / 6, 5 * MM), 10 * MM))  # white rim: one cell, 5..10 mm
    w = side + 2 * quiet
    big = font(round(min(6, size_mm / 8) * MM))
    small = font(round(min(3.5, size_mm / 14) * MM))
    label_h = round((min(6, size_mm / 8) + min(3.5, size_mm / 14) + 5) * MM)
    tile = Image.new("L", (w, w + label_h), 255)
    m = cv2.aruco.generateImageMarker(dic, i, side)
    tile.paste(Image.fromarray(m), (quiet, quiet))
    d = ImageDraw.Draw(tile)
    d.rectangle([0, 0, w - 1, w + label_h - 1], outline=170, width=2)   # cut line
    d.line([0, w, w - 1, w], fill=170, width=2)                           # fold/cut line: label is not part of the tag
    # Nothing printed in the white quiet zone (it must stay clean for detection). Below the tag:
    # "ID n" and a +x arrow parallel to the top edge (marker +x = top-left -> top-right corner).
    y0 = w + round(1.5 * MM)
    d.text((quiet, y0), f"ID {i}", font=big, fill=0)
    ah = big.getbbox("ID")[3]
    ax0, ax1, ay = quiet + side // 2, quiet + side, y0 + ah // 2 + 4
    d.line([ax0, ay, ax1 - 20, ay], fill=0, width=5)
    d.polygon([(ax1, ay), (ax1 - 28, ay - 14), (ax1 - 28, ay + 14)], fill=0)
    d.text((quiet, y0 + ah + round(1.5 * MM)), f"+x right  {dict_name[5:]}  {size_mm:g} mm", font=small, fill=0)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="0-3")
    ap.add_argument("--size-mm", type=float, default=80)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--quiet-mm", type=float, help="white rim around the black square (default one cell, 5..10 mm)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ids = parse_ids(a.ids)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    out = Path(a.out or f"tags/{a.dict}_{a.size_mm:g}mm_ids{a.ids}.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)

    tiles = [tag_tile(dic, a.dict, i, a.size_mm, a.quiet_mm) for i in ids]
    margin = round(8 * MM)
    pages, page, x, y, row_h = [], None, margin, margin, 0
    f = font(round(4 * MM))

    def new_page():
        p = Image.new("L", A4, 255)
        d = ImageDraw.Draw(p)
        bar_y = A4[1] - margin - round(10 * MM)
        d.rectangle([margin, bar_y, margin + round(100 * MM), bar_y + 20], fill=0)
        d.text((margin, bar_y + 30), "100 mm scale bar - check after printing (print at 100%)", font=f, fill=0)
        return p

    usable_bottom = A4[1] - margin - round(22 * MM)
    for t in tiles:
        if t.width > A4[0] - 2 * margin or t.height > usable_bottom - margin:
            raise SystemExit(f"{a.size_mm} mm tag does not fit on A4 with margins; max ~170 mm")
        if page is None:
            page = new_page()
        if x + t.width > A4[0] - margin:
            x, y, row_h = margin, y + row_h + round(4 * MM), 0
        if y + t.height > usable_bottom:
            pages.append(page)
            page, x, y, row_h = new_page(), margin, margin, 0
        page.paste(t, (x, y))
        x += t.width + round(4 * MM)
        row_h = max(row_h, t.height)
    pages.append(page)
    pages[0].save(out, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])
    print(f"wrote {out}  ({len(ids)} tags, {len(pages)} page(s))")


if __name__ == "__main__":
    main()
