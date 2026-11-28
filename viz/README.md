# viz: simulations and robot runs in rerun

Record what our MuJoCo code does, or what the robot did, into [rerun](https://rerun.io). You
get a 3D scene on a sim-time timeline with plots and an event log, and can scrub back and forth.
A recording is one `.rrd` file you can send to a teammate.

```bash
uv pip install -r viz/requirements.txt          # rerun-sdk, into the same venv as the sims
.venv/bin/rerun runs/rerun/<file>.rrd           # the viewer that ships with the SDK
```

Use the `rerun` from the venv. A `rerun` installed separately (cargo, brew) must be the same
version as `rerun-sdk` (0.39.0, the same as `deployment/uv.lock`) to open these files. The tools
also work with newer SDKs (tested with 0.44.0).

## Record any script, unchanged

```bash
python -m viz.record -m sim.g1_pickup --headless          # Derck's scenes, from the repo root
python -m viz.record -m sim.g1_transfer --headless
python -m viz.record -m sim.press evaluate                 # one scene per test model, side by side
python -m viz.record press.py preview                      # the near-edge press pass
python -m viz.record --spawn press.py preview              # watch live in a new viewer window
```

Recorder options go before the script, and the script's own arguments after it. The recording
goes to `runs/rerun/<script>-<time>.rrd` unless you pass `--out`, `--spawn` or `--connect`.
`--contacts` draws contact forces as arrows (1 cm per newton). `--collision` draws collision
shapes too. `--exact-skin` sends the deformed slab surface every frame instead of rigid pieces.
That is more exact and much larger.

How it works: `viz.record` wraps `mujoco.mj_step` (and the reset and save/restore calls) before
the script runs. Every MjData that gets stepped is recorded at 30 frames per second of sim time.
Planners that save the state, try something and restore it leave no trace of their trials.

## Scripts built on g1_arms.Player (press.py)

These also get plots: press-force estimate, blend weight, and the largest tracking error per arm
and for the waist. Each phase change appears in the event log, and the commanded pose is drawn
as a see-through ghost (`/target`).

On the robot, the scene follows the measured joint angles from `rt/lowstate`. Start a viewer
with `.venv/bin/rerun`, then run:

```bash
python -m viz.record --connect --batch 10 press.py probe --robot <interface>
```

Rerun writes from a background thread and the robot model is logged before the arms are taken
over. In a simulated check this added 0.5 ms per command (6 ms at worst) to the 20 ms loop.
Try it against `tools/fake_g1.py` before using it on the robot.

## Replay a run log afterwards

```bash
python -m viz.replay_press runs/<stamp>-pass-robot.npz
```

This shows the measured posture inside the trays, placed by that run's settings, with the
commanded ghost. It plots measured against commanded angle for all 17 waist and arm joints,
force, blend weight and tracking error. It also marks where each press met the slab and where
it stopped. Sim and robot logs replay the same way.

## Slab alignment episodes

```bash
python -m viz.slab_episode --episodes 5 --case diagonal
python -m viz.slab_episode --policy runs/slab_ppo.zip
```

This shows `slab_env.py` episodes with the planner or a trained policy. Each sweep is an arrow
(orange: push the side, blue: press on top and drag), and the overlay shows the target cavity and
the hand's reach. The plots track the slab's offset and angle, with the outcome of each sweep in
the event log. It needs a `slab_env.py` that can import Derck's scene.

## In your own code

```python
from viz import mjrr
mjrr.start(out="runs/rerun/mine.rrd")
recorder = mjrr.Recorder().install()
...                                   # any simulation
stream = recorder.stream(model, data)
stream.event("plots/my_value", 1.23)  # scalars, "text", or any rerun archetype, at sim time
recorder.finish()
```

What is left out: textures, height fields, the slab plate in replays (a robot run does not
record it). Meshes are simplified by merging vertices within 2 mm (6 mm for the ghost). Derck's
slab surface is drawn as rigid pieces riding on its 13 sections, within 3 mm of MuJoCo's own
deformed skin.
