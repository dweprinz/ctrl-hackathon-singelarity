# Real-robot Rerun recordings

Screen recordings of the Rerun viewer (0.39) playing real recorded data from the G1 sessions of 28/29 Nov 2026.
No simulation. Each clip is a cut of a published recording, chosen to keep people out of the camera views.

- **`jakob_dashboard.mp4`** (24.5 s): Jakob's `video_01.rrd` (release `video-01`), wall clock 09:53:10–09:53:37,
  in the default dashboard layout (`deployment/g1/blueprint.py`): head RGB + depth, GM461 RGB + depth, the world view
  in the box frame (robot pose with 2σ, tag and lidar fixes, fused slab block, GM461 cloud), the torso-frame 3D view,
  the fused slab height map, and the world-model time series. The G1 is driven by remote with localization on.
  The operator's arm and torso are at the edge of the GM461 view in some frames.
- **`juell_gm461_panels.mp4`** (30 s): Juell's `20261129T013116-gm461-live.rrd` (release `robot-session-2026-11-29`),
  00:32:30–00:41:30 UTC played at higher speed, cropped to the box-frame 3D view (depth points, tray, measured slab
  edge) and the GM461 colour (with tags) and depth panels.
- **`juell_gm461_full.mp4`** (30 s): the same recording, full viewer window.

Cuts made with `rerun rrd split --timeline wall`; screen-recorded with macOS, trimmed and encoded with ffmpeg
(H.264, 1920 px wide, 30 fps).
