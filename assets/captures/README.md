# Tray mesh inputs

The original seven scene JPEGs are in `photos/`. Run the measured mesh builder
from the repository root with `--photos-dir assets/captures/photos`.

| Capture | Scene configuration | Use |
| --- | --- | --- |
| IMG_3455–3458 | Both trays filled | Slab top and seated edges |
| IMG_3460 | Slab resting diagonally across the tray | Edge and backing reference |
| IMG_3461–3462 | Open cavity beside the raised slab | Backing, inner rails and exposed slab edge |
| frames/open/ | 26 views from the 21.31.07 video | Orbit around the open cavity, frame joints and support |
| frames/filled/ | 5 views from the 21.31.14 video | Seated slab before a hand presses it |

Video frames are native-resolution 640 × 368 JPEGs. Each filename ends in a
three-digit sample index. Divide it by three for the requested time in seconds
from the start of the named clip. For example, `21.31.07-021.jpg` is at 7 s.
The later hand interaction changes the surface and is excluded from the filled
set. For multiview reconstruction, use one stationary configuration per run.

## Video reconstruction preview

Open `open-tray-preview/scene.obj` beside its MTL and PNG texture. RealityKit
Object Capture produced this 5,411-triangle preview from the 26 open-tray frames
after 2× Lanczos resizing to 1280 × 736. Native-size inputs failed in this run.
The open cavity and part of the adjacent slab are visible. The rear and underside
have holes, and the scan includes fragments of the floor. Its scale and orientation
are uncalibrated. The MuJoCo scene uses the measured tray assets.
