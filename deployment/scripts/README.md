# Tray + slab tracking: handoff

State as of 28 Nov 2026, evening. Two offline scripts that find the tray (the 1.31 × 0.6175 m timber box)
and the insulation slab in recordings, and write a rerun file to look at. Neither runs on the robot yet.

| Script | Input | What it does |
|---|---|---|
| `replay_fused.py` | G1 recording (`run_policy.py --record`, e.g. `logs/tags_walk_03.rrd`) | Robot pose in the box frame from odometry + ArUco tags + lidar; slab from the head depth camera |
| `scene_slab.py` | External GM461 stereo camera clips (`gmcam`, `~/recordings/gm461/<clip>/`) | Fixed camera pose from the tags; slab from stereo depth, per frame |

Both use the same frame and slab model:
- **Box frame** (`config/tags_box.json`): origin at the near-left outer top corner, x along the near long
  side (0 to 1.31), y away from the robot (0 to 0.6175), z = 0 at the rim top.
- **Slab** = cavity size, **1.21 × 0.5175 × 0.116 m** (`g1/slab.py`: `CAV_L`, `CAV_W`, `CAV_D`).

## Run

From `deployment/`, with the project venv (rerun 0.39; the viewer must be the same version):

```bash
# robot recording -> logs/tags_walk_03_fused.rrd (~2.5 min for an 11 min recording)
uv run python scripts/replay_fused.py logs/tags_walk_03.rrd
uv run python scripts/replay_fused.py logs/tags_walk_03.rrd --t0 360 --t1 420 --out /tmp/test.rrd   # a time window

# external camera clips -> logs/scene_slab.rrd (~1.5 min for 12 clips)
uv run python scripts/scene_slab.py ~/recordings/gm461/2026-11-28_17-*_booth_*
GMCAM_DIR=/path/to/gm461/gmcam uv run python scripts/scene_slab.py ...   # if gmcam is somewhere else

uv run rerun logs/tags_walk_03_fused.rrd     # open one file per viewer; 2+ GB in one viewer can turn it black
```

`scene_slab.py` imports `export.iter_rows`, `rectify_check.device_maps` and `calib` from the gmcam code.
By default it looks in `~/Documents/hackathon/gm461/gmcam`; set `GMCAM_DIR` otherwise.

Recordings are not in git (`logs/**/*.rrd` is ignored). They are on the laptop:
- `logs/tags_walk_03.rrd`: 1.8 GB, 17:33–17:44, teleop walk around the box. Tags are visible from 3:00 to 8:45.
- `~/recordings/gm461/2026-11-28_17-05-01_booth_20` … `17-15-03_booth_31`: 12 clips of 36–82 frames,
  a person pressing the batt into the tray by hand.

## What's in the rerun files

- **`replay_fused`:**
  - **3D, in the box frame:** tray model and tags, robot (torso axes + trail + 2σ ellipse), live lidar
    points, depth cloud, fixes (green = tags, orange = lidar, grey = rejected), accumulated height map,
    yellow slab block.
  - **Right column:** camera image, slab height map (white = rim outline), pose σ, fixes per source.
  - **`stats/slab/`:** `top_cm` (slab top vs rim, 0 = flush), `offset_cm` (along, across the box vs
    centred), `yaw_tilt_deg`, `rim_cm` (measured rim height; should stay near 0, otherwise the height or
    tilt is off).
- **`scene_slab`:** same slab entities. The camera frustum carries the RGB image; `world/stereo` is the
  stereo cloud coloured by height; the timeline is `wall`.

## Live: external camera + slab world model (realtime)

Everything runs on the laptop. The robot's 50 Hz loop only hands data over and reads results; the heavy
work happens in other threads or processes.

```
GM461 --tysdk--> scripts/extcam_server.py (own process, :5700) --TCP--> run_policy.py
                 on-camera depth + RGB, camera pose from tags,           g1/extcam.py client thread (newest msg)
                 box-frame height grid + own slab fit, ~5 Hz             g1/worldmodel.py thread (~3 Hz): merges ext grid +
                                                                          head depth (robot pose + torso tilt), one fit_slab
                                                                          -> obs.slab for policies, logged to the same rerun
```

```bash
# 1. external camera (the gmcam daemon must NOT be running: only one process can open the GM461)
uv run python scripts/extcam_server.py --port 5700                 # live; add --spawn to watch it on its own
uv run python scripts/extcam_server.py --from-rrd ~/recordings/gm461/2026-11-28_17-1*_booth_*   # no camera: replay clips

# 2. robot loop with the world model (add --camera remote --lidar --box etc. as usual)
uv run python run_policy.py --policy hold --iface eth0 --tags config/tags_box.json --camera remote --slab --extcam 127.0.0.1:5700 --connect 127.0.0.1:9877
uv run python run_policy.py --policy hold --sim --tags config/tags_box.json --slab --extcam 127.0.0.1:5700 --duration 30   # no robot
```

- **`obs.slab`** (for policies): `top` (m vs rim, 0 = flush), `dx` / `dy` (offset from the cavity centre),
  `yaw`, `tilt_u` / `tilt_v`, `in_tray`, `sources` (`head`, `ext`), `t`. It is `None` until the first fit.
- **In rerun:**
  - `world/box/slab_fused` (yellow block; the label lists the sources), `world/box/ext_cam` (pose + RGB),
    `world/box/ext_cloud`, `slab/fused_heightmap`.
  - `stats/slab/*` (fused); `stats/ext/*` (external camera's own fit, lag and processing time).
- **Head camera in the world model:** each frame is placed with the robot pose and the torso tilt (IMU +
  waist + `TORSO_TILT_OFFSET`), then levelled on the rim. The torso height above the rim is learned from the
  rim; it took about 20 s of walking on walk03 to settle within ~1 cm of the tags. Frames are only mapped once
  the correction is under 4 cm.
- **External camera:**
  - The camera pose is re-solved every 3 s from pooled tag sightings. If new sightings stop fitting
    (15 frames at more than 12 px), the pool resets, so moving the tripod is fine as long as tags stay in view.
  - Messages arrive about 0.3 s after exposure. Device clocks are not synced: the server stamps frames with
    host time minus `--latency`.
  - Live mode uses the camera's own depth (640×400 mm), which is not yet verified against SGBM; `--stereo`
    switches to the IR pair + SGBM on the laptop. Replay always uses SGBM, about 130 ms per frame.
- **Also changed in `g1/robot.py`:**
  - The box frame is the world when `--tags` is given (`box_world` = origin).
  - The lidar scan is now taken before the box fit, transformed into the levelled torso frame (it was the
    raw livox frame), and weighted 5 cm + 4 cm/m.
  - EKF odometry noise is 30 % of distance, and it grows with time while standing.
- **Tested so far without hardware:**
  - sim + replayed clips: 50 Hz loop kept, about 3 fused fits per second, fused top +6.6 cm vs +6.5 cm from
    the server's own fit;
  - walk03 head frames through `submit_head`: +4.4 to +5.0 cm, matching the offline replay.
- **Not yet tested:** the live GM461 (on-camera depth, frame rate on the 100 Mbit link) and the full robot run.

## How it works

### `replay_fused.py`
- **Pose:** EKF (`g1/localizer.py`), x / y / yaw of the torso in the box frame.
  - **Predict:** odometry (`rt/odommodestate`), noise 30 % of distance walked (`--odom-sigma`), 2–3 % of
    angle turned, plus a small random walk over time.
  - **Tag update:** one PnP over all corners of all tags in view. σ = 1.5 cm + 2 cm/m (2+ tags), or
    2 cm + 5 cm/m (1 tag).
  - **Lidar update:** `g1/boxfit.fit_box` on the MID-360 scan after levelling it with the torso
    roll/pitch. The yaw branch (a rectangle looks the same turned 180°) comes from the EKF; before the
    first fix the robot is assumed to face the near side (+y). σ about 5 cm + 4 cm/m over quality, 5° yaw.
- **Torso tilt** = IMU roll/pitch + waist roll/pitch + `TILT_OFFSET` (−0.7°, +4.0°). The offset was
  measured on walk03 against the tags, probably a small camera-mount error in the URDF.
- **Slab:**
  - Each depth frame is placed with the fused pose, then shifted and tilted so the visible rim lies at
    z = 0 (`rim_level`). Frames with no rim in view are skipped.
  - The frames add up in a 1 cm height map (`HeightMap`), memory 20 s.
  - Once a second, `fit_slab` slides a 1.21 × 0.5175 rectangle (over ±12° yaw) to cover the cells that
    are higher than the cavity floor and avoid visible rim, floor and table. A plane through those cells
    gives the top height and tilt. The search stays within ±25 / ±15 cm of the cavity centre, with a soft
    pull toward the previous fit.
  - **Tray walls:** the batt is as thick as the cavity is deep (11.6 cm). If a batt corner's bottom
    (top − 11.6 cm) is more than 2 cm below the rim top (`WALL_TOL`), that part is inside the cavity, so
    the footprint must be the cavity's. The search is then redone within ±1.5 cm (`WALL_CLEAR`) and
    about ±1.4° yaw. The label then says "IN TRAY"; see also `stats/slab/in_tray`. Only a batt resting on
    the rim can shift or turn freely.

### `scene_slab.py`
- **Camera pose:** the camera does not move, so every tag sighting in the RGB image over all given clips
  is pooled (median corner positions per tag; sightings more than 3 px off are dropped as partly
  covered) and solved in one PnP with the 12-coefficient RGB distortion from `calib.json`.
  - **Tags 6, 7, 3, 2, 4:** 1.3–2.4 px reprojection error.
  - **Camera position:** (1.92, −0.07, 0.78) m in the box frame, beyond the right end.
  - **IR is unusable for tags:** the projector dots hide them.
- **Depth:** SGBM on the IR pair, rectified with the device calibration (Rotation + Intrinsic2,
  B = 66 mm). Points go rectified-left → raw-left → RGB (`T_left_to_rgb`) → box frame.
- **Slab:** the same rim levelling + `fit_slab` as above, on each frame separately. Points more than
  25 cm above the rim (arms, torso) are ignored.

## Findings (walk03 and the booth clips)

- **Tags are accurate:**
  - In the 218 frames with 2+ tags, the pose from each tag on its own agrees with the others within
    0.5–2 cm and under 1°, flat rim tags and upright side tags alike. The map
    (`config/tags_box.json`) and the camera mount are consistent.
  - The camera only sees tags from about 0.4–0.8 m, because it looks 47.6° down. Motion blur during
    turns kills detection.
- **G1 odometry distance is poor:**
  - After 10–30 s without tags, the predicted position is off by about 30 % of the path walked
    (median), up to 117 %. For example, odometry said 15 cm while the robot moved 63 cm.
  - Yaw is fine, about 2 % of the angle turned.
  - Don't trust odometry for more than a second or two of walking.
- **The torso leans 6–9° forward** while standing or walking (pelvis about 1° + waist pitch about 5° +
  the 4° offset). `fit_box` assumes a level torso, so without levelling only 45 of 3085 scans gave a
  good fit, and those were 70° off. After levelling: about 300 good fits, 5–12 cm / 2–5° against the
  tags. Lidar works from 1–1.5 m, where the tags don't, so the two cover each other: the longest gap
  with no fix during the walk dropped from 36 s to 12 s.
- **`g1/boxdepth.fit_box_depth` (cavity-floor rectangle) does not work with the batt in:** the cavity
  floor is covered. Its "high-quality" fits were the worst (87–119 cm off). Not used here.
- **Slab on walk03:**
  - top +3.3 cm vs rim (p10–p90 −0.2 to +5.7);
  - offset along / across the box within ±1 / ±1.4 cm, yaw −1.3 to +0.9°.
  - Without the wall constraint, the position along the box was −15 to +9 cm, because the short ends are
    rarely in view.
- **Booth clips 20–31:** most clips end within about −1 to +2.6 cm of flush; with the wall constraint the
  offset is −1 / +0.6 cm and yaw within ±0.9°. Clip 23 ends proud again (+11 cm) and clip 31 ends at
  +5.9 cm (batt taken out / put back?).
- Use clips 20–31 only: the pose is pooled over all clips given, and the earlier clips (01–19, from
  16:53) may have had the camera elsewhere.

## Open issues / next steps

1. **Along-box slab position while the batt rests on the rim:** the wall constraint only applies once
   it is (partly) in. Before that, fit the slab's short edges from depth when they are in view.
2. **Tray tracking from depth:** use the rim edges (not just the rim height) to correct x / y / yaw of
   the robot. Today depth only corrects height and tilt per frame.
3. **Move into the live loop:** lidar levelling + the odometry noise belong in `g1/robot.py` /
   `g1/localizer.py`, not just in the replay. `TILT_OFFSET` and `FACING_BOX_YAW` are hard-coded from
   walk03.
4. **Coverage beyond about 1.5 m:** nothing sees the box from there. Add floor tags (15–20 cm) on the
   approach path, or start within about 1.2 m of the box.
5. **Absolute check:** nothing has been compared against tape-measured robot positions yet. All
   accuracy numbers are tag-vs-other-sensor.
6. **External camera live:** the pooled pose assumes the camera never moved during or between clips.
   Re-solve it if the tripod is moved.
