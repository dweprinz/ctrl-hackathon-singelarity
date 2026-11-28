"""Map where the G1's palms can press on the measured wall trays.

For every 2 cm cell of the horizontal plane at rim height, a batched
inverse-kinematics solve checks whether a palm can be placed there, palm down
within a tilt tolerance and inside the joint limits. The result answers three
questions for the real setup (two trays side by side, rim top 79.8 cm):

  1. how far into a tray one stance reaches,
  2. how much of a tray is reachable when the robot may stand anywhere along
     the accessible sides,
  3. how much a waist twist and a forward lean add.

    uv run --with mujoco --with numpy --with matplotlib tools/reach_map.py

The robot model is the organizers' G1 with Inspire RH56DFQ hands; the lookup is
the same as in reach_demo.py (pass --model-dir for another location).

Limits of this check: kinematics only. It ignores self-collision, joint torque,
balance and the fingers, and the palm is a single point 7.5 cm beyond the hand
base (the palm site of reach_demo.py). Treat the numbers as upper bounds and
confirm them on the robot by touching the four cavity corners.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
CHAIN = (
    "waist_yaw_link", "waist_roll_link", "torso_link",
    "left_shoulder_pitch_link", "left_shoulder_roll_link", "left_shoulder_yaw_link",
    "left_elbow_link", "left_wrist_roll_link", "left_wrist_pitch_link", "left_wrist_yaw_link",
)
WAIST_YAW, WAIST_ROLL, WAIST_PITCH = 0, 1, 2
ELBOW, WRIST = 6, 7                      # chain indices of the elbow and wrist-roll links
PALM_IN_HAND = (0.0, -0.075, 0.0)        # same point as the palm site in reach_demo.py
PALM_NORMAL_IN_HAND = (-1.0, 0.0, 0.0)   # the fingers close towards -x of L_hand_base_link
TRAY = {"outer_length": 1.31, "outer_width": 0.6175, "inner_length": 1.21,
        "inner_width": 0.5175, "rim_width": 0.05, "measured_rim_height": 0.798}
CELL = 0.02
VARIANTS = ("arms", "yaw", "lean")
LABELS = {"arms": "arms only", "yaw": "arms + waist yaw", "lean": "arms + waist yaw + forward lean"}


def model_directory(value):
    if value:
        candidates = [Path(value).expanduser().resolve()]
    else:
        candidates = [parent / "ctrl-hackathon-2026/insulate-the-wall/inspire-hand-dfq"
                      for parent in (REPO.parent, REPO.parent.parent)]
    for candidate in candidates:
        if (candidate / "g1_inspire_dfq.xml").is_file():
            return candidate
    raise FileNotFoundError("Robot model not found. Pass --model-dir with the organizers' "
                            "insulate-the-wall/inspire-hand-dfq directory.")


def tray_dimensions():
    path = REPO / "assets/panels/dimensions.json"
    return {**TRAY, **json.loads(path.read_text())} if path.is_file() else dict(TRAY)


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Arm:
    """Left arm and waist of the G1 as a batched kinematic chain, in the pelvis frame."""

    def __init__(self, model):
        self.pos, self.rot0, self.axis, limits = [], [], [], []
        for name in CHAIN:
            body = model.body(name).id
            joint = model.body_jntadr[body]
            assert model.body_jntnum[body] == 1 and np.allclose(model.jnt_pos[joint], 0), name
            self.pos.append(model.body_pos[body].copy())
            self.rot0.append(quat_to_mat(model.body_quat[body]))
            self.axis.append(model.jnt_axis[joint].copy())
            limits.append(model.jnt_range[joint].copy())
        self.limits = np.array(limits)
        hand = model.body("L_hand_base_link").id
        assert model.body(model.body_parentid[hand]).name == CHAIN[-1]
        hand_rot = quat_to_mat(model.body_quat[hand])
        self.palm = model.body_pos[hand] + hand_rot @ np.array(PALM_IN_HAND)
        self.normal = hand_rot @ np.array(PALM_NORMAL_IN_HAND)
        self.shoulder = sum(self.pos[:4])
        self.pelvis_height = float(model.body_pos[model.body("pelvis").id][2])

    def forward(self, q):
        """Palm point, palm normal, elbow and wrist positions, joint axes and joint origins."""
        batch = len(q)
        rot = np.broadcast_to(np.eye(3), (batch, 3, 3))
        point = np.zeros((batch, 3))
        axes, origins, marks = [], [], {}
        for i in range(len(CHAIN)):
            point = point + rot @ self.pos[i]
            rot = rot @ self.rot0[i]
            axes.append(rot @ self.axis[i])
            origins.append(point)
            marks[i] = point
            k = self.axis[i]
            skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            s, c = np.sin(q[:, i])[:, None, None], np.cos(q[:, i])[:, None, None]
            rot = rot @ (np.eye(3) + s * skew + (1 - c) * (skew @ skew))
        palm = point + rot @ self.palm
        return palm, rot @ self.normal, marks[ELBOW], marks[WRIST], np.stack(axes, 1), np.stack(origins, 1)


def check_kinematics(model, arm, rng):
    """The batched chain must agree with MuJoCo, and its Jacobian with finite differences."""
    data = mujoco.MjData(model)
    q = rng.uniform(arm.limits[:, 0], arm.limits[:, 1], size=(100, len(CHAIN)))
    palm, normal, _, _, axes, origins = arm.forward(q)
    hand, pelvis = model.body("L_hand_base_link").id, model.body("pelvis").id
    for k in range(len(q)):
        mujoco.mj_resetData(model, data)
        for i, name in enumerate(CHAIN):
            data.qpos[model.jnt_qposadr[model.body_jntadr[model.body(name).id]]] = q[k, i]
        mujoco.mj_kinematics(model, data)
        reference = data.xpos[hand] + data.xmat[hand].reshape(3, 3) @ np.array(PALM_IN_HAND) - data.xpos[pelvis]
        assert np.abs(reference - palm[k]).max() < 1e-6, "batched FK disagrees with MuJoCo"
    jacobian = np.cross(axes, palm[:, None, :] - origins)
    for i in range(len(CHAIN)):
        step = np.zeros(len(CHAIN))
        step[i] = 1e-6
        numeric = (arm.forward(q + step)[0] - palm) / 1e-6
        assert np.abs(numeric - jacobian[:, i]).max() < 1e-4, "analytic Jacobian is wrong"


def reachable(arm, targets, lower, upper, surface, edge, cos_tilt, rng, restarts=16, iterations=160):
    """Which targets a damped least-squares solve can reach, from several starting poses each."""
    joints = len(CHAIN)
    goal = np.repeat(targets, restarts, axis=0)
    q = rng.uniform(lower, upper, size=(len(goal), joints))
    posture = np.array([0, 0, 0, -0.6, 0.3, 0.0, 0.4, 1.4, 0.0, 0.0])      # palm down, elbow out
    q[::restarts] = np.clip(posture, lower, upper)
    weight_tilt, weight_elbow, damping = 0.2, 1.0, 1e-3

    def evaluate(q):
        palm, normal, elbow, wrist, axes, origins = arm.forward(q)
        residual = np.zeros((len(q), 5))
        jacobian = np.zeros((len(q), 5, joints))
        residual[:, :3] = palm - goal
        jacobian[:, :3] = np.swapaxes(np.cross(axes, palm[:, None, :] - origins), 1, 2)
        tilted = cos_tilt + normal[:, 2] > 0                       # palm normal should point down
        residual[:, 3] = weight_tilt * np.where(tilted, cos_tilt + normal[:, 2], 0)
        jacobian[:, 3] = weight_tilt * np.cross(axes, normal[:, None, :])[:, :, 2] * tilted[:, None]
        low = (elbow[:, 0] > edge) & (elbow[:, 2] < surface + 0.02)  # elbow stays above the tray
        residual[:, 4] = weight_elbow * np.where(low, surface + 0.02 - elbow[:, 2], 0)
        lift = np.cross(axes[:, :ELBOW], elbow[:, None, :] - origins[:, :ELBOW])[:, :, 2]
        jacobian[:, 4, :ELBOW] = -weight_elbow * lift * low[:, None]
        return residual, jacobian, palm, normal, elbow, wrist

    for _ in range(iterations):
        residual, jacobian, *_ = evaluate(q)
        gradient = np.einsum("bkn,bk->bn", jacobian, residual)
        free = ~(((q <= lower + 1e-9) & (gradient > 0)) | ((q >= upper - 1e-9) & (gradient < 0)))
        jacobian = jacobian * free[:, None, :]
        normal_matrix = np.einsum("bki,bkj->bij", jacobian, jacobian) + damping * np.eye(joints)
        step = -np.linalg.solve(normal_matrix, np.einsum("bki,bk->bi", jacobian, residual)[..., None])[..., 0]
        q = np.clip(q + np.clip(step, -0.3, 0.3) * free, lower, upper)

    _, _, palm, normal, elbow, wrist = evaluate(q)
    ok = np.linalg.norm(palm - goal, axis=1) < 0.004
    ok &= -normal[:, 2] > cos_tilt - 0.01
    ok &= ~((elbow[:, 0] > edge) & (elbow[:, 2] < surface + 0.015))
    ok &= ~((wrist[:, 0] > edge) & (wrist[:, 2] < surface - 0.005))
    return ok.reshape(len(targets), restarts).any(axis=1)


def footprints(arm, args, rng):
    """Boolean grids (x forward, y left, pelvis frame) of cells either palm can press, per variant."""
    xs = np.arange(0.10, 0.92, CELL) + CELL / 2
    ys = np.arange(-0.90, 0.90, CELL) + CELL / 2
    surface = args.rim_height - args.pelvis_height
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
    targets = np.stack([grid_x, grid_y, np.full_like(grid_x, surface + args.palm_above)], -1).reshape(-1, 3)
    near = (np.linalg.norm(targets - arm.shoulder, axis=1) < 0.85) & (targets[:, 1] > -0.45)
    result = {}
    for variant in VARIANTS:
        lower, upper = arm.limits[:, 0].copy(), arm.limits[:, 1].copy()
        yaw = 0.0 if variant == "arms" else np.radians(args.yaw_deg)
        lean = np.radians(args.lean_deg) if variant == "lean" else 0.0
        lower[WAIST_YAW], upper[WAIST_YAW] = -yaw, yaw
        lower[WAIST_ROLL], upper[WAIST_ROLL] = 0.0, 0.0
        lower[WAIST_PITCH], upper[WAIST_PITCH] = 0.0, lean
        left = np.zeros(len(targets), bool)
        left[near] = reachable(arm, targets[near], lower, upper, surface, args.standoff,
                               np.cos(np.radians(args.tilt_deg)), rng)
        left = left.reshape(grid_x.shape)
        result[variant] = left | left[:, ::-1]                      # the right arm is the mirror image
    return xs, ys, result


def lookup(grid, xs, ys, x, y):
    i = np.floor((x - (xs[0] - CELL / 2)) / CELL).astype(int)
    j = np.floor((y - (ys[0] - CELL / 2)) / CELL).astype(int)
    inside = (i >= 0) & (i < len(xs)) & (j >= 0) & (j < len(ys))
    return np.where(inside, grid[np.clip(i, 0, len(xs) - 1), np.clip(j, 0, len(ys) - 1)], False)


def tray_maps(grid, xs, ys, tray, standoff):
    """Reach over one tray in tray coordinates: u along its length, v from its outer long face.

    Returns the map for one centred long-side stance and the union over every stance along the
    outer long side and both short ends. The inner long side is taken by the second tray.
    """
    us = np.arange(-tray["outer_length"] / 2, tray["outer_length"] / 2, CELL) + CELL / 2
    vs = np.arange(0, tray["outer_width"], CELL) + CELL / 2
    u, v = np.meshgrid(us, vs, indexing="ij")
    single = lookup(grid, xs, ys, standoff + v, u)
    union = np.zeros_like(single)
    for shift in np.arange(-0.60, 0.61, 0.05):                      # along the outer long side
        union |= lookup(grid, xs, ys, standoff + v, u - shift)
    for across in np.arange(0.05, tray["outer_width"] + 0.03, 0.05):  # along each short end
        union |= lookup(grid, xs, ys, standoff + u + tray["outer_length"] / 2, v - across)
        union |= lookup(grid, xs, ys, standoff + tray["outer_length"] / 2 - u, v - across)
    cavity = (np.abs(u) < tray["inner_length"] / 2) & (v > tray["rim_width"]) & (v < tray["rim_width"] + tray["inner_width"])
    return us, vs, single, union, cavity


def depth_reached(mask, cavity, vs, tray):
    rows = np.where((mask & cavity).any(axis=0))[0]
    return 0.0 if len(rows) == 0 else min(vs[rows].max() + CELL / 2 - tray["rim_width"], tray["inner_width"])


def summarise(xs, ys, grids, tray, args, shoulder_height):
    print(f"\nRim top {args.rim_height:.3f} m, pelvis {args.pelvis_height:.3f} m, shoulder joints "
          f"{shoulder_height:.3f} m, pelvis {args.standoff * 100:.0f} cm from the tray face, "
          f"palm flat within {args.tilt_deg:.0f} deg.")
    print(f"Cavity: {tray['inner_length'] * 100:.0f} cm long, {tray['inner_width'] * 100:.2f} cm across.\n")
    print(f"{'':34s}{'one stance at the long side':>30s}{'any stance, 3 open sides':>28s}")
    print(f"{'':34s}{'depth':>10s}{'near edge':>11s}{'cavity':>9s}{'cavity':>14s}{'blind strip':>14s}")
    rows = {}
    for variant in VARIANTS:
        us, vs, single, union, cavity = tray_maps(grids[variant], xs, ys, tray, args.standoff)
        depth = depth_reached(single, cavity, vs, tray)
        band = cavity & (vs[None, :] < tray["rim_width"] + 0.08)
        edge = (single & band).any(axis=1).sum() * CELL
        blind = cavity & ~union
        columns = np.where(blind.any(axis=1))[0]
        blind_length = len(columns) * CELL
        blind_width = blind.sum(axis=1).max() * CELL if len(columns) else 0.0
        rows[variant] = (us, vs, single, union, cavity)
        print(f"{LABELS[variant]:34s}{depth * 100:7.0f} cm{edge * 100:8.0f} cm{single[cavity].mean() * 100:8.0f}%"
              f"{union[cavity].mean() * 100:13.0f}%{blind_length * 100:8.0f} x {blind_width * 100:.0f} cm")
    return rows


def draw(rows, tray, args, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse, Rectangle

    surface, ink, ink2, edge_grey, rim_fill = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8982", "#e7e5df"
    blue, orange = "#2a78d6", "#eb6834"
    length, width, rim = tray["outer_length"], tray["outer_width"], tray["rim_width"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink})
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 6.9), dpi=150, facecolor=surface)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.77, bottom=0.02, wspace=0.06)
    us, vs, single_yaw, union_yaw, cavity = rows["yaw"]
    _, _, single_lean, union_lean, _ = rows["lean"]
    def smooth(mask):                      # 3 x 3 mean, so the outlines are not staircases
        padded = np.pad(mask.astype(float), 1, mode="edge")
        return sum(padded[1 + a: 1 + a + mask.shape[0], 1 + b: 1 + b + mask.shape[1]]
                   for a in (-1, 0, 1) for b in (-1, 0, 1)) / 9

    titles = ("One stance, centred on the outer long side", "Best case: any stance along the three open sides of each tray")
    for ax, title, fill, outline in zip(axes, titles, (single_yaw, union_yaw), (single_lean, union_lean)):
        ax.set_facecolor(surface)
        for origin, flip in ((0.0, False), (width + args.tray_gap, True)):   # tray 1 below, tray 2 above
            ax.add_patch(Rectangle((-length / 2, origin), length, width, facecolor=rim_fill, edgecolor=edge_grey, lw=1, zorder=1))
            ax.add_patch(Rectangle((-tray["inner_length"] / 2, origin + rim), tray["inner_length"], tray["inner_width"],
                                   facecolor=surface, edgecolor=edge_grey, lw=1, zorder=2))
            if flip and ax is axes[0]:
                continue                                                      # one stance only reaches tray 1
            v_plot = (origin + width - vs) if flip else (origin + vs)
            order = np.argsort(v_plot)
            clip = Rectangle((-length / 2, origin), length, width, transform=ax.transData)
            for artist in (ax.contourf(us, v_plot[order], smooth(fill).T[order], levels=[0.5, 2], colors=[blue], alpha=0.38, zorder=4),
                           ax.contour(us, v_plot[order], smooth(fill).T[order], levels=[0.5], colors=[blue], linewidths=1.6, zorder=5),
                           ax.contour(us, v_plot[order], smooth(outline).T[order], levels=[0.5], colors=[orange], linewidths=2,
                                      linestyles="--", zorder=6)):
                artist.set_clip_path(clip)
        if ax is axes[0]:
            ax.add_patch(Ellipse((0, -args.standoff), 0.40, 0.20, facecolor=ink2, edgecolor="none", zorder=7))
            ax.text(0, -args.standoff, "G1", color="white", fontsize=9, fontweight="bold", ha="center", va="center", zorder=8)
            for depth in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
                ax.plot([-tray["inner_length"] / 2, -tray["inner_length"] / 2 + 0.025], [rim + depth] * 2, color=ink2, lw=0.8, zorder=7)
                ax.text(-tray["inner_length"] / 2 + 0.035, rim + depth, f"{depth * 100:.0f}", color=ink2, fontsize=7.5, va="center", zorder=7)
            ax.text(-tray["inner_length"] / 2 + 0.09, rim + 0.5, "cm into cavity", color=ink2, fontsize=7.5, va="center", zorder=7)
            ax.text(0, width + args.tray_gap + width / 2, "tray 2", color=ink2, fontsize=10, ha="center", va="center", zorder=7)
        else:
            ax.text(0, width + args.tray_gap / 2, "out of reach from every side", color=ink, fontsize=10, ha="center", va="center",
                    zorder=9, bbox=dict(facecolor=surface, edgecolor="none", pad=2.5, alpha=0.9))
        ax.set_title(title, fontsize=11, color=ink, loc="left", pad=8)
        ax.set_xlim(-length / 2 - 0.06, length / 2 + 0.06)
        ax.set_ylim(-args.standoff - 0.13, 2 * width + args.tray_gap + 0.04)
        ax.set_aspect("equal")
        ax.axis("off")

    depth_yaw = depth_reached(single_yaw, cavity, vs, tray) * 100
    blind = 100 - union_yaw[cavity].mean() * 100
    fig.text(0.02, 0.955, f"At the {args.rim_height * 100:.1f} cm rim a G1 palm reaches {depth_yaw:.0f} cm into the "
             f"{tray['inner_width'] * 100:.0f} cm cavity; {blind:.0f}% of each cavity stays out of reach",
             fontsize=14, fontweight="bold", color=ink, ha="left", va="center")
    fig.text(0.02, 0.908, f"Plan view of the two trays. Cells where either palm can press flat (within {args.tilt_deg:.0f}° of level), "
             f"pelvis {args.standoff * 100:.0f} cm from the tray face. Kinematic upper bound.", fontsize=9.5, color=ink2, ha="left", va="center")
    handles = [Rectangle((0, 0), 1, 1, facecolor=blue, alpha=0.38, edgecolor=blue, lw=1.6), Line2D([0], [0], color=orange, lw=2, ls="--")]
    fig.legend(handles, [f"Arms + waist yaw (up to {args.yaw_deg:.0f}°)", f"Adding a {args.lean_deg:.0f}° forward lean (needs unlocked waist pitch)"],
               loc="upper left", bbox_to_anchor=(0.012, 0.885), ncol=2, frameon=False, fontsize=9.5, handlelength=1.8, columnspacing=2.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=surface)
    print(f"\nFigure: {path}")


def main():
    tray = tray_dimensions()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--rim-height", type=float, default=tray["measured_rim_height"], help="Rim top above the floor, metres")
    parser.add_argument("--pelvis-height", type=float, help="Pelvis above the floor, metres (default: the model's standing height)")
    parser.add_argument("--standoff", type=float, default=0.20, help="Pelvis centre to the tray's outer face, metres")
    parser.add_argument("--tilt-deg", type=float, default=35.0, help="Allowed palm tilt from level")
    parser.add_argument("--yaw-deg", type=float, default=57.0, help="Waist twist allowed in the yaw and lean variants")
    parser.add_argument("--lean-deg", type=float, default=30.0, help="Forward waist pitch allowed in the lean variant")
    parser.add_argument("--palm-above", type=float, default=0.03, help="Palm point above the pressed surface, metres")
    parser.add_argument("--tray-gap", type=float, default=0.05, help="Gap between the two trays, metres (as in panel_scene.py)")
    parser.add_argument("--out", type=Path, default=REPO / "notes/g1_reach_map.png", help="Figure path")
    parser.add_argument("--no-figure", action="store_true", help="Print the table only")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(model_directory(args.model_dir) / "g1_inspire_dfq.xml"))
    arm = Arm(model)
    rng = np.random.default_rng(0)
    check_kinematics(model, arm, rng)
    if args.pelvis_height is None:
        args.pelvis_height = arm.pelvis_height
    xs, ys, grids = footprints(arm, args, rng)
    rows = summarise(xs, ys, grids, tray, args, args.pelvis_height + float(arm.shoulder[2]))
    if not args.no_figure:
        try:
            draw(rows, tray, args, args.out)
        except ImportError:
            print("\nmatplotlib is not installed, so no figure was written (add --with matplotlib).")


if __name__ == "__main__":
    main()
