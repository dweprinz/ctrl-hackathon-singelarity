#!/usr/bin/env python3
"""Build the compiled overview video (pitch/media/overview.mp4) from the pitch clips.

Renders crisp vector SVG title cards, chapter overlays, and tool-call chips via
`rsvg-convert`, then composites and crossfades the clips in `pitch/media/` and
`pitch/real_cuts/` via `ffmpeg`.

Dependencies:
    brew install ffmpeg librsvg   # provides `ffmpeg` and `rsvg-convert`

Usage:
    python3 pitch/video_tools/make_overview.py              # builds pitch/media/overview.mp4 + .jpg
    python3 pitch/video_tools/make_overview.py --montage    # also builds 12.5 s highlight montage
    python3 pitch/video_tools/make_overview.py --preview    # only renders intro/outro PNGs to /tmp
"""

import argparse
import base64
import os
import shutil
import subprocess
import tempfile
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
PITCH = os.path.dirname(HERE)
MEDIA = os.path.join(PITCH, "media")
REAL_CUTS = os.path.join(PITCH, "real_cuts")

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
RSVG = shutil.which("rsvg-convert") or "/opt/homebrew/bin/rsvg-convert"

FONT_SANS = "Inter Tight, -apple-system, BlinkMacSystemFont, Helvetica Neue, sans-serif"
FONT_MONO = "Menlo, SF Mono, ui-monospace, monospace"

# Phosphor Icons (MIT) — trophy (1st place) and medal (special prizes)
TROPHY_PATH = (
    "M232,64H208V56a16,16,0,0,0-16-16H64A16,16,0,0,0,48,56v8H24A16,16,0,0,0,8,80V96"
    "a40,40,0,0,0,40,40h3.65A80.13,80.13,0,0,0,120,191.61V216H96a8,8,0,0,0,0,16h64"
    "a8,8,0,0,0,0-16H136V191.58c31.94-3.23,58.44-25.64,68.08-55.58H208a40,40,0,0,0,40-40"
    "V80A16,16,0,0,0,232,64ZM48,120A24,24,0,0,1,24,96V80H48v32q0,4,.39,8Zm184-24"
    "a24,24,0,0,1-24,24h-.39q.39-4,.39-8V80h24Z"
)
MEDAL_PATH = (
    "M216,96A88,88,0,1,0,72,163.83V240a8,8,0,0,0,11.58,7.16L128,225l44.43,22.21"
    "A8,8,0,0,0,184,240V163.83A87.85,87.85,0,0,0,216,96ZM128,152a56,56,0,1,1,56-56"
    "A56.06,56.06,0,0,1,128,152Zm0-96a40,40,0,1,0,40,40A40,40,0,0,0,128,56Z"
)


def run(cmd):
    subprocess.run(cmd, check=True)


def icon_svg(path_d, x, y, size, color):
    scale = size / 256.0
    return f'<g transform="translate({x:.1f},{y:.1f}) scale({scale:.5f})"><path d="{path_d}" fill="{color}"/></g>'


def render_svg(work, name, svg_doc, width, height):
    svg_path = os.path.join(work, f"{name}.svg")
    png_path = os.path.join(work, f"{name}.png")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write(svg_doc)
    run([RSVG, "-w", str(width), "-h", str(height), "-o", png_path, svg_path])
    return png_path


def wrap_svg(body, width, height):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n{body}\n</svg>\n'
    )


def estimate_text_px(text, font_size, mono=False):
    if mono:
        return len(text) * font_size * 0.61
    narrow = set("ilI1.,·:()!|tfjr ")
    wide = set("mwMWGDOQ€@")
    total = 0.0
    for ch in text:
        if ch in narrow:
            total += 0.34
        elif ch in wide:
            total += 0.68
        elif ch.isupper():
            total += 0.60
        else:
            total += 0.52
    return total * font_size


def pill_svg(
    x, y, text, font_size=19, mono=False, dot_color="#E0B25A", icon_path=None,
    bg="rgba(22,36,30,0.88)", fg="#F4EFE4", border="rgba(244,239,228,0.18)",
    pad_x=15, height=38, align_right=False,
):
    lead_w = 24 if icon_path else (18 if dot_color else 0)
    w = int(estimate_text_px(text, font_size, mono=mono) + pad_x * 2 + lead_w + 6)
    rx = height // 2
    x0 = x - w if align_right else x
    font = FONT_MONO if mono else FONT_SANS
    weight = "500" if mono else "600"
    parts = [
        f'<rect x="{x0}" y="{y}" width="{w}" height="{height}" rx="{rx}" '
        f'fill="{bg}" stroke="{border}" stroke-width="1.3"/>'
    ]
    if icon_path:
        ic_size = font_size + 2
        tx = x0 + pad_x
        parts.append(icon_svg(icon_path, tx, y + (height - ic_size) / 2, ic_size, fg))
        parts.append(
            f'<text x="{tx + lead_w}" y="{y + height/2 + font_size*0.34:.1f}" '
            f'font-family="{font}" font-size="{font_size}" font-weight="{weight}" '
            f'fill="{fg}">{escape(text)}</text>'
        )
    elif dot_color:
        tx = x0 + pad_x
        parts.append(f'<circle cx="{tx + 5}" cy="{y + height/2:.1f}" r="4.5" fill="{dot_color}"/>')
        parts.append(
            f'<text x="{tx + lead_w}" y="{y + height/2 + font_size*0.34:.1f}" '
            f'font-family="{font}" font-size="{font_size}" font-weight="{weight}" '
            f'fill="{fg}">{escape(text)}</text>'
        )
    else:
        parts.append(
            f'<text x="{x0 + w/2:.1f}" y="{y + height/2 + font_size*0.34:.1f}" text-anchor="middle" '
            f'font-family="{font}" font-size="{font_size}" font-weight="{weight}" '
            f'fill="{fg}">{escape(text)}</text>'
        )
    return "\n".join(parts), w


def make_seg(out_path, src, ss, dur_in, dur_out, vf_core, overlay_png=None, fps=30):
    speed = dur_in / dur_out
    vf = f"setpts=PTS/{speed:.6f},fps={fps},{vf_core},format=yuv420p"
    if overlay_png:
        fc = f"[0:v]{vf}[bg];[bg][1:v]overlay=0:0:shortest=1,format=yuv420p[v]"
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-ss", f"{ss:.3f}", "-t", f"{dur_in:.3f}", "-i", src,
            "-loop", "1", "-i", overlay_png,
            "-filter_complex", fc, "-map", "[v]",
            "-t", f"{dur_out:.3f}", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", out_path,
        ]
    else:
        cmd = [
            FFMPEG, "-y", "-loglevel", "error",
            "-ss", f"{ss:.3f}", "-t", f"{dur_in:.3f}", "-i", src,
            "-vf", vf,
            "-t", f"{dur_out:.3f}", "-an",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16",
            "-pix_fmt", "yuv420p", out_path,
        ]
    run(cmd)


def make_still_seg(out_path, png_path, dur, fps=30):
    run([
        FFMPEG, "-y", "-loglevel", "error",
        "-loop", "1", "-i", png_path,
        "-t", f"{dur:.3f}", "-r", str(fps), "-an",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16",
        "-pix_fmt", "yuv420p", out_path,
    ])


def concat_xfade(seg_list, durs, out_mp4, xf=0.40, crf=24, maxrate=None):
    cmd = [FFMPEG, "-y", "-loglevel", "error"]
    for s in seg_list:
        cmd += ["-i", s]
    parts = []
    offset = durs[0] - xf
    prev = "[0:v]"
    for i in range(1, len(seg_list)):
        nxt = f"[{i}:v]"
        out_label = f"[v{i}]" if i < len(seg_list) - 1 else "[vout]"
        parts.append(f"{prev}{nxt}xfade=transition=fade:duration={xf:.3f}:offset={offset:.3f}{out_label}")
        offset += durs[i] - xf
        prev = out_label
    cmd += [
        "-filter_complex", ";".join(parts), "-map", "[vout]",
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    ]
    if maxrate:
        cmd += ["-maxrate", maxrate, "-bufsize", maxrate]
    cmd.append(out_mp4)
    run(cmd)


def header_bar_svg(w, chapter_num, title, right_badge, subtitle=None):
    badge_svg, _ = pill_svg(
        w - 36, 19, right_badge, font_size=15, dot_color=None,
        bg="#21352C", fg="#D7E3DA", border="#3C5246", height=34, align_right=True,
    )
    parts = [
        f'<rect x="0" y="0" width="{w}" height="74" fill="#16241E"/>',
        f'<line x1="0" y1="74" x2="{w}" y2="74" stroke="#2D4338" stroke-width="1.5"/>',
        f'<text x="36" y="34" font-family="{FONT_MONO}" font-size="14" font-weight="600" '
        f'letter-spacing="1.8" fill="#E0B25A">{escape(chapter_num)}</text>',
        f'<text x="36" y="60" font-family="{FONT_SANS}" font-size="24" font-weight="600" '
        f'fill="#F4EFE4">{escape(title)}</text>',
        badge_svg,
    ]
    if subtitle:
        parts.append(
            f'<text x="{w/2}" y="700" text-anchor="middle" font-family="{FONT_SANS}" '
            f'font-size="18" font-weight="450" fill="#B9CDBF">{escape(subtitle)}</text>'
        )
    return "\n".join(parts)


def real_step_overlay(w, h, call_text, result_text=None):
    p_top, _ = pill_svg(28, 24, "04 · Real Unitree G1", font_size=17, dot_color="#E0B25A", height=36)
    p_spd, _ = pill_svg(
        w - 28, 24, "Real hardware · sped up 1.5–3×", font_size=15, dot_color=None,
        bg="rgba(22,36,30,0.86)", fg="#D7E3DA", border="rgba(244,239,228,0.18)",
        height=34, align_right=True,
    )
    y_call = h - (132 if result_text else 78)
    p_call, _ = pill_svg(
        28, y_call, call_text, font_size=22, mono=True, dot_color=None,
        bg="rgba(22,36,30,0.92)", fg="#F4EFE4", border="rgba(224,178,90,0.5)",
        pad_x=20, height=48,
    )
    parts = [p_top, p_spd, p_call]
    if result_text:
        p_res, _ = pill_svg(
            28, y_call + 56, "→ " + result_text, font_size=19, mono=False, dot_color=None,
            bg="rgba(224,178,90,0.95)", fg="#16241E", border="none", pad_x=18, height=42,
        )
        parts.append(p_res)
    return "\n".join(parts)


def build_intro_and_outro(work, w=1280, h=720):
    team_photo = os.path.join(MEDIA, "team_photo.jpg")
    with open(team_photo, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")

    p1_svg, _ = pill_svg(
        76, 466, "1st Place · Insulate the Wall", font_size=16,
        dot_color=None, icon_path=TROPHY_PATH,
        bg="#E0B25A", fg="#16241E", border="#C7963B", height=38, pad_x=15,
    )
    p2_svg, w2 = pill_svg(
        76, 516, "Best Use of AI", font_size=15,
        dot_color=None, icon_path=MEDAL_PATH,
        bg="#1F4C34", fg="#F4EFE4", border="#36684C", height=36, pad_x=14,
    )
    p3_svg, _ = pill_svg(
        76 + w2 + 10, 516, "Most Market-Ready Solution", font_size=15,
        dot_color=None, icon_path=MEDAL_PATH,
        bg="#1F4C34", fg="#F4EFE4", border="#36684C", height=36, pad_x=14,
    )

    px, py, ps = 736, 108, 472
    intro_doc = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <defs>
    <clipPath id="photoClip">
      <rect x="{px}" y="{py}" width="{ps}" height="{ps}" rx="20"/>
    </clipPath>
    <filter id="cardShadow" x="-10%" y="-10%" width="125%" height="125%">
      <feDropShadow dx="0" dy="14" stdDeviation="18" flood-color="#070D0A" flood-opacity="0.55"/>
    </filter>
  </defs>

  <rect width="{w}" height="{h}" fill="#16241E"/>
  <rect x="76" y="122" width="56" height="5" rx="2.5" fill="#E0B25A"/>
  <text x="76" y="162" font-family="{FONT_MONO}" font-size="15" font-weight="600"
        letter-spacing="2.2" fill="#E0B25A">CTRL LAB · RWTH AACHEN · NOV 2026</text>

  <text x="76" y="242" font-family="{FONT_SANS}" font-size="56" font-weight="650"
        letter-spacing="-1.6" fill="#F4EFE4">Construction Robotics</text>
  <text x="76" y="308" font-family="{FONT_SANS}" font-size="56" font-weight="650"
        letter-spacing="-1.6" fill="#F4EFE4">Hackathon 2026</text>

  <text x="76" y="376" font-family="{FONT_SANS}" font-size="24" font-weight="400"
        fill="#B9CDBF">Agentic robotics &amp; RL for deformable</text>
  <text x="76" y="410" font-family="{FONT_SANS}" font-size="24" font-weight="400"
        fill="#B9CDBF">insulation on a Unitree G1 humanoid</text>

  {p1_svg}
  {p2_svg}
  {p3_svg}

  <g filter="url(#cardShadow)">
    <rect x="{px}" y="{py}" width="{ps}" height="{ps}" rx="20" fill="#0F1A15"/>
    <image x="{px}" y="{py}" width="{ps}" height="{ps}"
           href="data:image/jpeg;base64,{b64}"
           preserveAspectRatio="xMidYMid slice" clip-path="url(#photoClip)"/>
    <rect x="{px}" y="{py}" width="{ps}" height="{ps}" rx="20"
          fill="none" stroke="rgba(224,178,90,0.45)" stroke-width="2"/>
  </g>

  <line x1="76" y1="628" x2="{w - 72}" y2="628" stroke="#2D4338" stroke-width="1.5"/>
  <text x="76" y="666" font-family="{FONT_SANS}" font-size="18" fill="#8FA697">Jakob Kaiser · Thijmen Nijdam · Derck Prinzhorn · Juell Sprott</text>
  <text x="{w - 72}" y="666" text-anchor="end" font-family="{FONT_SANS}" font-size="18" fill="#8FA697">27–29 November 2026</text>
</svg>
"""
    intro_png = render_svg(work, "ov_intro", intro_doc, w, h)

    # Outro slide with matching gold trophy & dark-green medal award cards
    outro_doc = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#16241E"/>
  <text x="92" y="170" font-family="{FONT_MONO}" font-size="16" font-weight="600"
        letter-spacing="2.2" fill="#E0B25A">CONSTRUCTION ROBOTICS HACKATHON 2026 · CTRL LAB, RWTH AACHEN</text>
  <text x="92" y="242" font-family="{FONT_SANS}" font-size="54" font-weight="650"
        letter-spacing="-1.2" fill="#F4EFE4">Results &amp; Awards</text>

  <!-- Card 1: Gold 1st Place -->
  <rect x="92" y="290" width="346" height="194" rx="18" fill="#0F1A15" stroke="#E0B25A" stroke-width="2.2"/>
  <rect x="118" y="316" width="44" height="44" rx="12" fill="#E0B25A"/>
  {icon_svg(TROPHY_PATH, 127, 325, 26, "#16241E")}
  <text x="174" y="336" font-family="{FONT_MONO}" font-size="13" font-weight="600" letter-spacing="1.5" fill="#E0B25A">CHALLENGE WINNER</text>
  <text x="174" y="356" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="#B9CDBF">€1,000 cash prize</text>
  <text x="118" y="416" font-family="{FONT_SANS}" font-size="32" font-weight="650" fill="#F4EFE4">1st Place</text>
  <text x="118" y="454" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">Insulate the Wall</text>

  <!-- Card 2: Dark-green Best Use of AI -->
  <rect x="466" y="290" width="346" height="194" rx="18" fill="#0F1A15" stroke="#36684C" stroke-width="2"/>
  <rect x="492" y="316" width="44" height="44" rx="12" fill="#1F4C34" stroke="#36684C" stroke-width="1.2"/>
  {icon_svg(MEDAL_PATH, 501, 325, 26, "#F4EFE4")}
  <text x="548" y="336" font-family="{FONT_MONO}" font-size="13" font-weight="600" letter-spacing="1.5" fill="#93D8A8">SPECIAL PRIZE</text>
  <text x="548" y="356" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="#B9CDBF">$1,000 API credits</text>
  <text x="492" y="416" font-family="{FONT_SANS}" font-size="32" font-weight="650" fill="#F4EFE4">Best Use of AI</text>
  <text x="492" y="454" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">Real-to-sim alignment for RL</text>

  <!-- Card 3: Dark-green Most Market-Ready Solution -->
  <rect x="840" y="290" width="348" height="194" rx="18" fill="#0F1A15" stroke="#36684C" stroke-width="2"/>
  <rect x="866" y="316" width="44" height="44" rx="12" fill="#1F4C34" stroke="#36684C" stroke-width="1.2"/>
  {icon_svg(MEDAL_PATH, 875, 325, 26, "#F4EFE4")}
  <text x="922" y="336" font-family="{FONT_MONO}" font-size="13" font-weight="600" letter-spacing="1.5" fill="#93D8A8">SPECIAL AWARD</text>
  <text x="922" y="356" font-family="{FONT_SANS}" font-size="15" font-weight="600" fill="#B9CDBF">Commercial readiness</text>
  <text x="866" y="416" font-family="{FONT_SANS}" font-size="28" font-weight="650" fill="#F4EFE4">Most Market-Ready</text>
  <text x="866" y="454" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">Solution for construction</text>

  <line x1="92" y1="544" x2="{w - 92}" y2="544" stroke="#2D4338" stroke-width="1.5"/>
  <text x="92" y="582" font-family="{FONT_SANS}" font-size="20" fill="#B9CDBF">Jakob Kaiser · Thijmen Nijdam · Derck Prinzhorn · Juell Sprott</text>
  <text x="{w - 92}" y="582" text-anchor="end" font-family="{FONT_MONO}" font-size="17" fill="#8FA697">github.com/dweprinz/ctrl-hackathon-singelarity</text>
</svg>
"""
    outro_png = render_svg(work, "ov_outro", outro_doc, w, h)
    return intro_png, outro_png


def build_challenge_overlay(work, w=1280, h=720):
    body = (
        header_bar_svg(w, "THE CHALLENGE · INSULATE THE WALL", "Prefab timber walls are still insulated by hand", "Unitree G1 + Inspire hands")
        + f"""
        <rect x="0" y="{h - 68}" width="{w}" height="68" fill="rgba(22,36,30,0.92)"/>
        <line x1="0" y1="{h - 68}" x2="{w}" y2="{h - 68}" stroke="#2D4338" stroke-width="1.5"/>
        <text x="{w/2}" y="{h - 38}" text-anchor="middle" font-family="{FONT_SANS}" font-size="18" font-weight="500" fill="#F4EFE4">The challenge is to fit soft, deformable mineral wool cleanly into a timber wall cavity.</text>
        <text x="{w/2}" y="{h - 14}" text-anchor="middle" font-family="{FONT_SANS}" font-size="15.5" font-weight="400" fill="#B9CDBF">Rigid automation struggles with compliant wool — a humanoid fits the existing assembly table.</text>
        """
    )
    return render_svg(work, "ov_challenge", wrap_svg(body, w, h), w, h)


def build_rl_bridge(work, w=1280, h=720):
    badge_svg, _ = pill_svg(
        w - 92, 136, "Best Use of AI", font_size=15, dot_color=None, icon_path=MEDAL_PATH,
        bg="#1F4C34", fg="#F4EFE4", border="#36684C", height=36, pad_x=14, align_right=True,
    )
    doc = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
  <rect width="{w}" height="{h}" fill="#16241E"/>
  <rect x="92" y="138" width="56" height="5" rx="2.5" fill="#E0B25A"/>
  <text x="92" y="178" font-family="{FONT_MONO}" font-size="16" font-weight="600"
        letter-spacing="2.2" fill="#E0B25A">03 · REAL-TO-SIM ALIGNMENT FOR REINFORCEMENT LEARNING</text>
  {badge_svg}

  <text x="92" y="256" font-family="{FONT_SANS}" font-size="52" font-weight="650"
        letter-spacing="-1.3" fill="#F4EFE4">From scripted sim to learned RL skills</text>
  <text x="92" y="304" font-family="{FONT_SANS}" font-size="23" font-weight="400"
        fill="#B9CDBF">Hand-coding manipulation for soft mineral wool is brittle — so we align the sim and learn the skill.</text>

  <!-- Pillar 1: Real-to-Sim Alignment -->
  <rect x="92" y="356" width="528" height="206" rx="18" fill="#0F1A15" stroke="#36684C" stroke-width="2"/>
  <text x="124" y="402" font-family="{FONT_MONO}" font-size="14" font-weight="600" letter-spacing="1.8" fill="#93D8A8">STEP 1 · REAL-TO-SIM ALIGNMENT</text>
  <text x="124" y="446" font-family="{FONT_SANS}" font-size="28" font-weight="650" fill="#F4EFE4">Calibrated deformable rockwool</text>
  <text x="124" y="488" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">Fitted MuJoCo 4 soft-body stiffness, friction,</text>
  <text x="124" y="518" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">and +10 mm oversize to real bending tests.</text>

  <!-- Pillar 2: Reinforcement Learning -->
  <rect x="660" y="356" width="528" height="206" rx="18" fill="#0F1A15" stroke="#E0B25A" stroke-width="2"/>
  <text x="692" y="402" font-family="{FONT_MONO}" font-size="14" font-weight="600" letter-spacing="1.8" fill="#E0B25A">STEP 2 · REINFORCEMENT LEARNING</text>
  <text x="692" y="446" font-family="{FONT_SANS}" font-size="28" font-weight="650" fill="#F4EFE4">Closed-loop 50 Hz PPO policy</text>
  <text x="692" y="488" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">Trained bimanual press primitives across</text>
  <text x="692" y="518" font-family="{FONT_SANS}" font-size="19" fill="#B9CDBF">18,336 domain-randomized worlds.</text>
</svg>
"""
    return render_svg(work, "ov_rl_bridge", doc, w, h)


def build_overview(work, out_mp4, out_jpg):
    w, h, xf = 1280, 720, 0.40
    intro_png, outro_png = build_intro_and_outro(work, w, h)
    ov_chal = build_challenge_overlay(work, w, h)
    rl_bridge_png = build_rl_bridge(work, w, h)

    ov_1a = render_svg(work, "ov_1a", wrap_svg(
        header_bar_svg(w, "01 · PERCEPTION", "Multi-sensor fusion dashboard", "Real G1 · 2× speed"), w, h
    ), w, h)
    ov_1b = render_svg(work, "ov_1b", wrap_svg(
        header_bar_svg(
            w, "01 · LOCALIZATION", "ArUco tags + LiDAR + odometry EKF", "Real G1 · sped up",
            subtitle="Fused robot pose (blue), ArUco fixes (green), LiDAR box fit (orange), and slab model (yellow)",
        ), w, h
    ), w, h)
    ov_1c = render_svg(work, "ov_1c", wrap_svg(
        header_bar_svg(
            w, "01 · SLAB PERCEPTION", "Tool: perceive_slab()", "Real G1 · 1×",
            subtitle="Dual-camera depth fused in the tray frame: top height, offset, and yaw with uncertainties",
        ), w, h
    ), w, h)
    ov_2_pill, _ = pill_svg(
        w - 28, 22, "02 · Agentic harness (in sim)", font_size=16,
        dot_color="#E0B25A", bg="rgba(15,26,21,0.9)", fg="#F4EFE4",
        border="#3C5246", height=34, align_right=True,
    )
    ov_2 = render_svg(work, "ov_2", wrap_svg(ov_2_pill, w, h), w, h)

    ov_3a_body = (
        header_bar_svg(w, "03 · REAL-TO-SIM ALIGNMENT FOR RL", "Learning the press skill with Reinforcement Learning (PPO)", "Best Use of AI · MuJoCo 4")
        + f"""
        <rect x="0" y="630" width="{w}" height="90" fill="#16241E"/>
        <line x1="0" y1="630" x2="{w}" y2="630" stroke="#2D4338" stroke-width="1.5"/>
        <text x="213" y="664" text-anchor="middle" font-family="{FONT_SANS}" font-size="20" font-weight="650" fill="#F4EFE4">Untrained · 0 steps</text>
        <text x="213" y="692" text-anchor="middle" font-family="{FONT_MONO}" font-size="16" fill="#B9CDBF">slab top +2.2 cm</text>
        <text x="640" y="664" text-anchor="middle" font-family="{FONT_SANS}" font-size="20" font-weight="650" fill="#F4EFE4">Early · 0.75M steps</text>
        <text x="640" y="692" text-anchor="middle" font-family="{FONT_MONO}" font-size="16" fill="#B9CDBF">slab top +1.2 cm</text>
        <text x="1067" y="664" text-anchor="middle" font-family="{FONT_SANS}" font-size="20" font-weight="650" fill="#E0B25A">Trained · 4M steps</text>
        <text x="1067" y="692" text-anchor="middle" font-family="{FONT_MONO}" font-size="16" fill="#E0B25A">slab top −0.3 cm · seated</text>
        """
    )
    ov_3a = render_svg(work, "ov_3a", wrap_svg(ov_3a_body, w, h), w, h)

    ov_3b_body = (
        header_bar_svg(w, "03 · REAL-TO-SIM ALIGNMENT FOR RL", "Reinforcement learning across 18,336 randomized worlds", "PPO · 50 Hz closed-loop")
        + f"""
        <rect x="0" y="{h - 56}" width="{w}" height="56" fill="#16241E"/>
        <line x1="0" y1="{h - 56}" x2="{w}" y2="{h - 56}" stroke="#2D4338" stroke-width="1.5"/>
        <text x="{w/2}" y="{h - 22}" text-anchor="middle" font-family="{FONT_SANS}" font-size="17.5" font-weight="450" fill="#B9CDBF">Real-to-sim calibrated wool physics + domain randomization make RL skills robust to real-world variation.</text>
        """
    )
    ov_3b = render_svg(work, "ov_3b", wrap_svg(ov_3b_body, w, h), w, h)

    ov_4a = render_svg(work, "ov_4a", wrap_svg(real_step_overlay(w, h, 'approach(target="near_edge")'), w, h), w, h)
    ov_4b = render_svg(work, "ov_4b", wrap_svg(real_step_overlay(w, h, 'grasp_slab(edge="near")'), w, h), w, h)
    ov_4c = render_svg(work, "ov_4c", wrap_svg(real_step_overlay(w, h, "pull_slab(dist_cm=8)", "offset 10.7 → 0.7 cm · yaw 13° → 0°"), w, h), w, h)
    ov_4d = render_svg(work, "ov_4d", wrap_svg(real_step_overlay(w, h, 'run_primitive("press")', "near edge +4.5 → +0.6 cm (flush)"), w, h), w, h)

    segs, durs = [], []

    def add_still(name, png, dur):
        p = os.path.join(work, f"ov_{name}.mp4")
        make_still_seg(p, png, dur)
        segs.append(p)
        durs.append(dur)

    def add_clip(name, src, ss, dur_in, dur_out, vf_core, ov_png):
        p = os.path.join(work, f"ov_{name}.mp4")
        make_seg(p, src, ss, dur_in, dur_out, vf_core, overlay_png=ov_png)
        segs.append(p)
        durs.append(dur_out)

    crop_real = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    crop_chal = f"scale={w}:578:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:578:0:30,pad={w}:{h}:0:74:color=#16241E"
    crop_fleet = f"scale={w}:590:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:590,pad={w}:{h}:0:74:color=#16241E"

    add_still("00_intro", intro_png, 3.2)
    add_clip("00b_chal", os.path.join(REAL_CUTS, "3_pull.mp4"), 0.0, 6.0, 4.0, crop_chal, ov_chal)
    add_clip("01a_perc", os.path.join(MEDIA, "02_perception.mp4"), 0.0, 8.4, 3.8,
             f"scale=-2:626:flags=lanczos,pad={w}:{h}:(ow-iw)/2:84:color=#16241E", ov_1a)
    add_clip("01b_loc", os.path.join(MEDIA, "03_localization.mp4"), 0.0, 8.5, 3.8,
             f"scale={w - 48}:-2:flags=lanczos,pad={w}:{h}:(ow-iw)/2:130:color=#16241E", ov_1b)
    add_clip("01c_slab", os.path.join(MEDIA, "04_slab_perception.mp4"), 0.0, 3.0, 2.5,
             f"scale=-2:570:flags=lanczos,pad={w}:{h}:(ow-iw)/2:92:color=#16241E", ov_1c)
    # Harness trace in sim (0..27.7s) + clean unhurried hold of "Right tools -> fast decisions." (27.7..29.53s -> 2.6s)
    add_clip("02a_harness", os.path.join(MEDIA, "05_harness_sim.mp4"), 0.0, 27.7, 14.0,
             f"scale={w}:{h}:flags=lanczos", ov_2)
    add_clip("02b_fastdec", os.path.join(MEDIA, "05_harness_sim.mp4"), 27.7, 1.83, 2.6,
             f"scale={w}:{h}:flags=lanczos", None)
    # Chapter 3: Real-to-Sim Alignment for Reinforcement Learning
    add_still("03_bridge", rl_bridge_png, 3.0)
    add_clip("03a_rlprog", os.path.join(MEDIA, "06_rl_progression.mp4"), 0.0, 8.3, 5.4,
             f"scale={w}:-2:flags=lanczos,pad={w}:{h}:0:80:color=#16241E", ov_3a)
    add_clip("03b_rlfleet", os.path.join(MEDIA, "08_rl_fleet.mp4"), 0.0, 7.5, 5.0,
             crop_fleet, ov_3b)
    add_clip("04a_app", os.path.join(REAL_CUTS, "1_approach.mp4"), 0.0, 5.0, 2.2, crop_real, ov_4a)
    add_clip("04b_grp", os.path.join(REAL_CUTS, "2_grasp.mp4"), 0.0, 4.7, 2.4, crop_real, ov_4b)
    add_clip("04c_pul", os.path.join(REAL_CUTS, "3_pull.mp4"), 0.0, 6.0, 3.6, crop_real, ov_4c)
    add_clip("04d_prs", os.path.join(REAL_CUTS, "4_press.mp4"), 0.0, 3.2, 3.0, crop_real, ov_4d)
    add_still("05_outro", outro_png, 3.0)

    concat_xfade(segs, durs, out_mp4, xf=xf, crf=24, maxrate="1600k")
    run([FFMPEG, "-y", "-loglevel", "error", "-i", intro_png, "-q:v", "2", out_jpg])
    total_d = sum(durs) - xf * (len(durs) - 1)
    print(f"Wrote {out_mp4} ({total_d:.1f}s, {os.path.getsize(out_mp4)/1024/1024:.2f} MB) and {out_jpg}")


def build_montage(work, out_mp4, out_jpg):
    w, h, xf = 960, 540, 0.35
    p1, _ = pill_svg(22, 20, "Real Unitree G1 · grasp & pull", font_size=18, height=36)
    p2, _ = pill_svg(22, 20, "Real Unitree G1 · press", font_size=18, height=36)
    p3, _ = pill_svg(22, 20, "Real G1 · ArUco + LiDAR EKF", font_size=18, height=36)
    p3 += (
        f'\n<text x="{w/2}" y="{h - 28}" text-anchor="middle" font-family="{FONT_SANS}" '
        f'font-size="16" font-weight="500" fill="#B9CDBF">'
        f'Head camera tag detection &amp; fused top-down EKF pose around the timber tray</text>'
    )
    p4, _ = pill_svg(22, 20, "Sim · PPO across 18,336 worlds", font_size=18, height=36)

    ov1 = render_svg(work, "hp_ov1", wrap_svg(p1, w, h), w, h)
    ov2 = render_svg(work, "hp_ov2", wrap_svg(p2, w, h), w, h)
    ov3 = render_svg(work, "hp_ov3", wrap_svg(p3, w, h), w, h)
    ov4 = render_svg(work, "hp_ov4", wrap_svg(p4, w, h), w, h)

    crop = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}"
    s1, s2, s3, s4 = [os.path.join(work, f"hp_s{i}.mp4") for i in range(1, 5)]
    make_seg(s1, os.path.join(REAL_CUTS, "3_pull.mp4"), 0.0, 6.0, 3.6, crop, ov1)
    make_seg(s2, os.path.join(REAL_CUTS, "4_press.mp4"), 0.0, 3.2, 2.7, crop, ov2)
    make_seg(s3, os.path.join(MEDIA, "03_localization.mp4"), 0.0, 5.6, 3.2,
             f"scale={w}:-2:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2+6:color=#0F1A15", ov3)
    make_seg(s4, os.path.join(MEDIA, "08_rl_fleet.mp4"), 0.0, 7.5, 3.9, crop, ov4)

    concat_xfade([s1, s2, s3, s4], [3.6, 2.7, 3.2, 3.9], out_mp4, xf=xf, crf=27, maxrate="650k")
    run([FFMPEG, "-y", "-loglevel", "error", "-ss", "1.6", "-i", out_mp4, "-vframes", "1", "-q:v", "3", out_jpg])
    print(f"Wrote {out_mp4} ({os.path.getsize(out_mp4)/1024:.0f} KB) and {out_jpg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preview", action="store_true", help="Only render intro & outro slide PNGs to /tmp")
    ap.add_argument("--montage", action="store_true", help="Also build the 12.5 s highlight montage")
    args = ap.parse_args()

    if args.preview:
        out_dir = "/tmp/ctrl_overview_preview"
        os.makedirs(out_dir, exist_ok=True)
        intro, outro = build_intro_and_outro(out_dir)
        bridge = build_rl_bridge(out_dir)
        print("Preview slides:", intro, bridge, outro)
        return

    with tempfile.TemporaryDirectory(prefix="ctrl_overview_") as work:
        build_overview(
            work,
            os.path.join(MEDIA, "overview.mp4"),
            os.path.join(MEDIA, "overview.jpg"),
        )
        if args.montage:
            build_montage(
                work,
                os.path.join(MEDIA, "highlight_montage.mp4"),
                os.path.join(MEDIA, "highlight_montage.jpg"),
            )


if __name__ == "__main__":
    main()
