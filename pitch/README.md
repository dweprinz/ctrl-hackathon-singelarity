# Pitch deck: Agentic robotics for insulating walls

Final pitch for the Ctrl hackathon (29 Nov 2026), saved so another person or agent can read it and rebuild the slides
without the original chat. The live version is a claude.ai Slides artifact
(https://claude.ai/artifact/Q3TxWnjQd3wrVepUhjunCU); this folder is the clean, self-contained copy.

## Files

| File | What it is |
|---|---|
| `deck/` | The deck source, exported from the live claude.ai deck: `deck.json` (slide order), `deck.css` (shared styles), `slides/<id>.html` (one per slide, speaker notes in `<aside>`). Start here. |
| `deck.html` | Standalone copy built from `deck/` by `build_deck.py`. Open it in a browser; arrow keys or click to move, `f` for fullscreen, `n` toggles notes. |
| `build_deck.py` | `python3 pitch/build_deck.py` rebuilds `deck.html`; maps the live deck's `/_blob/<id>` media to files in `media/`. |
| `media/NN_*.mp4` | One looping video per video slide; the `.jpg` next to each is its poster frame. |
| `media/overview.mp4` | Compiled 56 s end-to-end overview video (`1280x720`, H.264) built by `video_tools/make_overview.py` (poster: `media/overview.jpg`). |
| `media/team_photo.jpg` | Team Singelarity with the Unitree G1 and timber wall mock-up, used on the intro slide of `overview.mp4`. |
| `video_tools/make_overview.py` | Reproducible script that generates `media/overview.mp4` (and optional `--montage` 12.5 s cut) from `media/` and `real_cuts/`. |
| `loop/` | Jakob's animated loop slide as he delivered it (now `deck/slides/loop.html`). |
| `slides.json` | Older outline of the first version of the deck (dark theme, 8 slides); kept for its notes, superseded by `deck/`. |

## The story (9 slides)

Title: **Agentic robotics for insulating walls**, subtitle "Frontier agents acting through learned skills and live perception".
Generic "agent" wording throughout (not "Claude").

1. **Cover**: agentic robotics for insulating walls. Say what is real and what is sim.
2. **Environment perception** (`backbone`): every sensor fused (real robot).
3. **Localization** (`localize`): tags + lidar + odometry in an EKF (real robot).
4. **Slab perception** (`slab-perception`): `perceive_slab()` returns a few numbers to the agent (real robot).
5. **Our agentic loop** (`loop`): sensors -> fused world model -> agent asks through perception tools, acts through primitive tools; each motion primitive is one tool call.
6. **The agent decides** (`harness-idea`): the harness trace next to the matching clip (sim, real slab fit).
7. **Learning skills with RL in an enhanced sim** (`rl-progress`): untrained -> early -> trained press policy.
8. **We train across many random environments** (`rl-fleet`): 16 parallel rollouts; the press policy trained across 18,336 randomized worlds.
9. **Running the harness on the real robot** (`learn-demo`): perceive, approach, grasp, pull on the real G1.

## Design rules (keep these)

- One idea per slide: short title (or just an eyebrow) and one big video. No bullet lists on slides; text goes in notes.
- Not overconfident: say what is real and what is sim; label speed-ups on the video.
- Palette: ground `#16241E` (dark timber green), text `#F4EFE4`, muted `#B9CDBF`, accent `#E0B25A` (wool), rust `#B4571E`.
- Type: Space Grotesk (titles), Inter (text), JetBrains Mono (tool calls).

## Honesty notes (read before presenting)

- Decision times in both harness videos are real measurements from three Claude runs in sim (median about 3 s); the
  thoughts and result texts are our wording, not log output.
- Slide 6's grasp/pull/press run in MuJoCo with test settings (full batt, low tray/wool friction, high hand friction,
  slab 1.5 cm narrower). The scripted press does not look realistic; slide 7 is the answer to that.
- Slide 8 is a real run but the robot clips are sped up 1.5-3x (badged), and there is no press in it.
- The booth demo recordings are partner data; they are not in this folder.

## Where things come from (to regenerate)

| Media | Source |
|---|---|
| 02 | `assets/previews/rerun_recordings/jakob_dashboard.mp4` on `derck/visualizations`, re-encoded |
| 03 | release `walk03-video` (`walk03_video.mp4`), 300-511 s at 4x |
| 04 | first 3 s of 02's world view, cropped |
| 05 | `make_live_v2.py storyboard_v4.json` (harness video script, see `sim/slab_lab/README.md` for the sim clips) |
| 06 | `assets/previews/rl_visualizations/13_RL_learning_progression_1x3.mp4` on `derck/visualizations` |
| 07 | WhatsApp video of the real run (29 Nov 12:44), cuts above, `make_real.py storyboard_real.json` |

Sim clips: `sim/slab_lab/tray_pull.py` (command in `sim/slab_lab/README.md`).

## Compiled overview video

`media/overview.mp4` stitches the pitch clips and real-robot cuts into a single ~56 s showcase:

1. **Intro slide** (`team_photo.jpg` + award badges: 1st Place in *Insulate the Wall*, Best Use of AI, Most Market-Ready Solution).
2. **The challenge (Real G1 hook)**: shows the Unitree G1 manipulating mineral wool in the timber frame, framing why deformable insulation is still done by hand.
3. **Perception & localization (Real G1)**: multi-sensor Rerun dashboard (`02_perception.mp4`), ArUco + LiDAR EKF (`03_localization.mp4`), and `perceive_slab()` 3D box fit (`04_slab_perception.mp4`).
4. **Agentic harness (in sim)**: reasoning trace + tool calls (`05_harness_sim.mp4`), followed by an unhurried 2.6 s hold on `"Right tools → fast decisions."`.
5. **Real-to-Sim Alignment for Reinforcement Learning (Best Use of AI)**: bridge slide framing calibrated deformable rockwool physics + closed-loop 50 Hz PPO, followed by the 1x3 RL learning progression (`06_rl_progression.mp4`) and 16-robot parallel fleet across 18,336 randomized worlds (`08_rl_fleet.mp4`).
6. **Real Unitree G1 execution**: `real_cuts/1_approach.mp4` through `4_press.mp4` with tool-call chips and real side-camera before/after measurements.
7. **Outro slide**: awards summary and team credits.

To regenerate (uses `ffmpeg` and `rsvg-convert`, e.g. `brew install ffmpeg librsvg`):

```bash
python3 pitch/video_tools/make_overview.py           # writes pitch/media/overview.mp4 + overview.jpg
python3 pitch/video_tools/make_overview.py --montage # also writes pitch/media/highlight_montage.mp4
```
