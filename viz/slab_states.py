"""The slab model in the situations that matter, side by side in the browser player.

Each scene is its own slab_env world (mix slab, tray give, timber friction 1.3 by default, two block hands):
the slab is dropped at a start pose, settles, and in some scenes the hands then act. Scene names
say what to look for.

    python -m viz.slab_states runs/web/slab-states [--friction 1.3]
    python -m viz.web serve runs/web/slab-states
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

from viz import web

recorder = web.Recorder(fps=30, scenes=12).install()
import slab_env as se          # noqa: E402  (after install, so every step is recorded)
import slab_policy as sp       # noqa: E402

PRESS, PUSH = 35.0, 25.0
FRICTION = float(sys.argv[sys.argv.index("--friction") + 1]) if "--friction" in sys.argv else 1.3   # timber
STILLS = []                    # (label, image) of each reported state, for a contact sheet next to the recording


def world(name, along=0.0, across=0.0, yaw_deg=0.0, filled=False):
    env = se.SlabEnv("front", noise=False, slab="mix", hands=2, filled_tray=filled)
    env.reset(seed=0, case="toward")
    m, d = env.model, env.data
    m.geom_friction[env.tray_geoms, 0] = FRICTION
    if filled:
        m.geom_friction[env.installed_geoms, 0] = 0.9
    for u in env.hands_u:
        m.actuator_forcerange[u[2]] = (-PRESS, PRESS)
        m.actuator_forcerange[u[:2]] = (-PUSH, PUSH)
    stream = recorder.stream(m, d, name=name)
    mujoco.mj_resetData(m, d)
    yaw = np.radians(yaw_deg)
    d.qpos[env.slab_q:env.slab_q + 7] = (sp.TARGET[0] + along, sp.TARGET[1] + across, env.on_rails + 0.01,
                                         np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
    env._park()
    mujoco.mj_step(m, d, nstep=1500)                       # 3 s to settle
    stream.event("text", f"settled: {env.outcome()}")
    return env, stream


def near_edge(env):
    return env.data.qpos[env.slab_q + 1] - sp.SLAB[1]


def report(env, stream, label):
    pose, yaw = env.pose()
    text = f"{label}: {env.outcome()}  (along {100 * pose[0]:+.1f} cm, across {100 * pose[1]:+.1f} cm, yaw {np.degrees(yaw):+.1f} deg)"
    stream.event("text", text)
    print(f"{stream.scene.name:44} {text}")
    from PIL import Image, ImageDraw
    renderer = mujoco.Renderer(env.model, 300, 520)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = (0.0, sp.TARGET[1] + 0.15, env.on_rails - 0.05)
    camera.distance, camera.azimuth, camera.elevation = 1.9, 90, -28      # from the robot's side, above
    env._park()
    renderer.update_scene(env.data, camera)
    image = Image.fromarray(renderer.render())
    draw = ImageDraw.Draw(image)
    draw.text((6, 6), stream.scene.name, fill=(255, 255, 0))
    draw.text((6, 20), f"{label}: {env.outcome()}", fill=(255, 255, 255))
    STILLS.append(image)
    renderer.close()


def square_push(env, stream):
    """Both hands beside the near face, push it 10 cm away (the two-hand square push)."""
    y = near_edge(env) - 0.04
    env.sweep_both([(x, y, sp.SIDE_HEIGHT, np.pi / 2, 0.10) for x in (-0.25, 0.25)], ["move", "move"])
    report(env, stream, "after the square push")


def press(env, stream, xs=(-0.25, 0.25)):
    """Both hands come down on the near part of the slab and press with 20 N (a finishing press)."""
    y = min(near_edge(env) + 0.06, sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005)
    env.sweep_both([(x, y, -0.08, 0.0, 0.001) for x in xs], ["move", "move"])
    report(env, stream, f"after a {PRESS:.0f} N press")


def drag_along(env, stream, distance):
    """Both hands on top, drag along -x by `distance` (trying to fix an along error)."""
    y = sp.front_span(0.25)[1] - sp.HALF_BLOCK - 0.005
    env.sweep_both([(x, y, -0.08, np.pi, distance) for x in (-0.30, 0.20)], ["move", "move"])
    report(env, stream, "after a drag along")


env, s = world("1 square, on the rails"); report(env, s, "settled")
env, s = world("2 square, 1 cm along, then pressed", along=0.01); report(env, s, "settled"); press(env, s)
env, s = world("3 too close 3 cm (near edge up), square push", across=-0.03); report(env, s, "settled"); square_push(env, s); press(env, s)
env, s = world("4 too close 3 cm and 3 deg, square push", across=-0.03, yaw_deg=3); report(env, s, "settled"); square_push(env, s); press(env, s)
env, s = world("5 too far 6 cm: far edge wedged", across=0.06); report(env, s, "settled"); press(env, s)
env, s = world("6 along 4 cm: end bent onto the end rail", along=0.04); report(env, s, "settled"); drag_along(env, s, 0.05); press(env, s)
env, s = world("7 turned 8 deg", yaw_deg=8); report(env, s, "settled")
env, s = world("8 on the filled second tray (scenario 2)", across=0.30, filled=True); report(env, s, "settled")
env, s = world("9 halfway between the trays", across=0.26, filled=True); report(env, s, "settled")

out = Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "runs/web/slab-states")
from PIL import Image                                       # noqa: E402
columns = 3
sheet = Image.new("RGB", (520 * columns, 300 * ((len(STILLS) + columns - 1) // columns)))
for i, image in enumerate(STILLS):
    sheet.paste(image, ((i % columns) * 520, (i // columns) * 300))
out.mkdir(parents=True, exist_ok=True)
sheet.save(out / "stills.png")
recorder.finish(out, title=f"Slab model: key situations (calibrated mix slab, timber {FRICTION}, {PRESS:.0f} N press)", layout="grid", spacing=2.4)
