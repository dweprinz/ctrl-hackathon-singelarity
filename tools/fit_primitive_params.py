"""Fit continuous 8-dim two-hand G1 actions for kneeling human demos via derivative-free search.

Takes the kneeling G1-height human demonstrations (`posture == "kneeling_g1_height"`) from
`assets/reference_motions/g1_retargeted_demos.jsonl` and optimizes each step's `action_8d`
inside `SlabEnv(stance="front", slab="mix", hands=2, noise=False)` by minimizing the
sim-vs-human batt displacement error:

    loss = ||(da_sim - da_human, dc_sim - dc_human)||_cm + 0.5 * |dyaw_sim - dyaw_human|_deg

Uses pure-NumPy derivative-free search (physics-seeded multi-start + adaptive pattern /
coordinate search) parallelized with `multiprocessing.Pool`.

Usage:
    .venv/bin/python tools/fit_primitive_params.py
    .venv/bin/python tools/fit_primitive_params.py --budget 36 --workers 12
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import slab_policy as sp  # noqa: E402
from slab_env import RANGES, TARGET, SlabEnv  # noqa: E402

FITTED_SOURCE = "g1_fitted_kneeling_gm461_v1"

# Per-worker cached SlabEnv so each worker builds the MuJoCo model only once.
_WORKER_ENV: SlabEnv | None = None


def _get_worker_env() -> SlabEnv:
    global _WORKER_ENV
    if _WORKER_ENV is None:
        env = SlabEnv(stance="front", slab="mix", hands=2, noise=False)
        _set_nominal_physics(env)
        _WORKER_ENV = env
    return _WORKER_ENV


def _set_nominal_physics(env: SlabEnv) -> None:
    """Apply deterministic midpoint physics from `slab_env.RANGES`."""
    env.drawn = {k: 0.5 * (lo + hi) for k, (lo, hi) in RANGES.items()}
    model = env.model
    model.geom_friction[env.tray_geoms, 0] = env.drawn["timber_friction"]
    if len(env.installed_geoms):
        model.geom_friction[env.installed_geoms, 0] = env.drawn["batt_friction"]
    model.geom_friction[env.hand_geoms, 0] = env.drawn["hand_friction"]
    model.body_mass[env.slab_bodies] = env.nominal["mass"] * env.drawn["mass"]
    model.body_inertia[env.slab_bodies] = env.nominal["inertia"] * env.drawn["mass"]
    model.jnt_stiffness[env.pad_joints] = env.nominal["pad"] * env.drawn["pad_stiffness"]
    model.jnt_stiffness[env.hinge_joints] = env.nominal["hinge"] * env.drawn["bending"]
    for controls in env.hands_u:
        model.actuator_forcerange[controls[:2]] = (-env.drawn["push_force"], env.drawn["push_force"])
        model.actuator_forcerange[controls[2]] = (-env.drawn["press_force"], env.drawn["press_force"])


def _place_and_settle(env: SlabEnv, along_cm: float, across_cm: float, yaw_deg: float) -> tuple[np.ndarray, float]:
    """Place the slab at the demo's step pose, settle briefly, and return the settled pose."""
    offset = np.array([along_cm, across_cm], dtype=float) / 100.0
    yaw = float(sp.wrap(math.radians(yaw_deg)))
    mujoco.mj_resetData(env.model, env.data)
    env.data.qpos[env.slab_q:env.slab_q + 7] = (
        *(TARGET + offset),
        env.on_rails + 0.01,
        math.cos(yaw / 2.0),
        0.0,
        0.0,
        math.sin(yaw / 2.0),
    )
    env._park()
    mujoco.mj_step(env.model, env.data, nstep=300)
    env.steps = 0
    env.was = env.outcome()
    return env.pose()


def displacement_loss(
    da_sim: float,
    dc_sim: float,
    dyaw_sim: float,
    da_human: float,
    dc_human: float,
    dyaw_human: float,
) -> float:
    """Sim-vs-human batt displacement error (cm + 0.5 * deg)."""
    pos_err_cm = math.hypot(da_sim - da_human, dc_sim - dc_human)
    yaw_err_deg = abs(dyaw_sim - dyaw_human)
    return float(pos_err_cm + 0.5 * yaw_err_deg)


def _action_has_motion(env: SlabEnv, action: np.ndarray, offset: np.ndarray, yaw: float) -> bool:
    """Fast pre-check: returns True if at least one hand executes a reachable move."""
    sweeps = sp.sweeps_from_action(action, offset, yaw, arms=True)
    roles = env.roles(sweeps)
    for (x, y, _, heading, length, _), role in zip(sweeps, roles):
        if role == "move":
            ex = x + length * math.cos(heading)
            ey = y + length * math.sin(heading)
            if env.reachable(x, y) and env.reachable(ex, ey):
                return True
    return False


def _y_to_a1(x_abs: float, y_target: float) -> float:
    """Convert desired world y (m) to normalized depth a1 in [-1, 1] for |x| = x_abs."""
    nearest, farthest = sp.front_span(x_abs)
    if farthest <= nearest:
        return 0.0
    depth = y_target + sp.HALF_BLOCK
    a1 = 2.0 * (depth - nearest) / (farthest - nearest) - 1.0
    return float(np.clip(a1, -1.0, 1.0))


def _xabs_to_a0(x_abs: float) -> float:
    """Convert desired |x| in [0.08, 0.42] m to normalized action_8d a0 in [-1, 1]."""
    out = (x_abs - sp.FRONT_NEAR) / (sp.FRONT_FAR - sp.FRONT_NEAR)
    return float(np.clip(2.0 * out - 1.0, -1.0, 1.0))


def _slab_near_y(x: float, offset: np.ndarray, yaw: float) -> float:
    """World y of the slab's near long edge at sideways coordinate x."""
    cx = float(TARGET[0] + offset[0])
    cy = float(TARGET[1] + offset[1])
    cos_y = math.cos(yaw)
    if abs(cos_y) < 0.25:
        return cy - float(sp.SLAB[1])
    return cy + ((x - cx) * math.sin(yaw) - float(sp.SLAB[1])) / cos_y


def _physics_seed_candidates(
    init_act: np.ndarray,
    offset: np.ndarray,
    yaw: float,
    da_h: float,
    dc_h: float,
    dyaw_h: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Generate physics-informed 8D candidate actions tailored to the slab pose and target delta."""
    cands: list[np.ndarray] = []

    # Target translation & yaw couple in normalized SWEEP units (SWEEP = 25 cm)
    ux_base = da_h / 25.0
    uy_base = dc_h / 25.0
    yaw_rad = math.radians(dyaw_h)

    # 1. Side-push & on-top drag seeds with per-hand yaw-aware near-edge targeting
    #    Side pushes (y_off < 0 -> on_top=False, height=0.03m) transfer strong force when pushing
    #    away or turning; when pulling toward the robot (dc_h < -2 cm), prioritize on-top drags.
    pulling = dc_h < -2.0
    if pulling:
        configs = [
            # (x_abs, y_off_from_near_edge, trans_gain, yaw_gain, push_bias_y)
            (0.20, +0.05, 1.5, 2.0,  0.00),
            (0.20, +0.08, 2.4, 2.6,  0.00),
            (0.16, +0.08, 2.8, 1.8,  0.00),
            (0.26, +0.05, 1.8, 2.6,  0.00),
            (0.20, -0.05, 1.6, 2.4, +0.10),
            (0.26, -0.05, 1.8, 2.8, +0.10),
        ]
    else:
        configs = [
            (0.20, -0.05, 1.5, 2.2, +0.25),
            (0.26, -0.05, 1.5, 2.8, +0.30),
            (0.16, -0.06, 2.0, 2.0, +0.35),
            (0.30, -0.05, 1.8, 3.0, +0.25),
            (0.20, +0.05, 1.6, 2.0,  0.00),
            (0.22, +0.08, 2.4, 2.6,  0.00),
        ]
    for x_abs, y_off, g_t, g_y, push_y in configs:
        a0 = _xabs_to_a0(x_abs)
        a1_l = _y_to_a1(x_abs, _slab_near_y(-x_abs, offset, yaw) + y_off)
        a1_r = _y_to_a1(x_abs, _slab_near_y(+x_abs, offset, yaw) + y_off)
        couple = g_y * (yaw_rad * x_abs / sp.SWEEP)
        dx_l = float(np.clip(g_t * ux_base, -1.0, 1.0))
        dy_l = float(np.clip(g_t * uy_base - couple + push_y, -1.0, 1.0))
        dx_r = float(np.clip(g_t * ux_base, -1.0, 1.0))
        dy_r = float(np.clip(g_t * uy_base + couple + push_y, -1.0, 1.0))
        cands.append(np.array([a0, a1_l, dx_l, dy_l, a0, a1_r, dx_r, dy_r], dtype=float))

    # 2. Single-hand side-push & pivot seeds (one hand pushes side, other holds or stays up)
    a0 = _xabs_to_a0(0.22)
    a1_l_side = _y_to_a1(0.22, _slab_near_y(-0.22, offset, yaw) - 0.05)
    a1_r_side = _y_to_a1(0.22, _slab_near_y(+0.22, offset, yaw) - 0.05)
    a1_l_top = _y_to_a1(0.22, _slab_near_y(-0.22, offset, yaw) + 0.05)
    a1_r_top = _y_to_a1(0.22, _slab_near_y(+0.22, offset, yaw) + 0.05)
    dx_s = float(np.clip(2.0 * ux_base, -1.0, 1.0))
    dy_s = float(np.clip(2.0 * uy_base + (0.0 if pulling else 0.30), -1.0, 1.0))
    cands.append(np.array([a0, a1_l_side, dx_s, float(np.clip(dy_s - 0.6 * yaw_rad, -1.0, 1.0)), a0, a1_r_top, 0.0, 0.0]))
    cands.append(np.array([a0, a1_l_top, 0.0, 0.0, a0, a1_r_side, dx_s, float(np.clip(dy_s + 0.6 * yaw_rad, -1.0, 1.0))]))
    cands.append(np.array([a0, a1_l_top, dx_s, float(np.clip(dy_s - 0.5 * yaw_rad, -1.0, 1.0)), 0.0, 0.0, 0.0, 0.0]))
    cands.append(np.array([0.0, 0.0, 0.0, 0.0, a0, a1_r_top, dx_s, float(np.clip(dy_s + 0.5 * yaw_rad, -1.0, 1.0))]))

    # 3. Local perturbations around the initial retargeted action_8d + global random exploration
    for sigma in (0.20, 0.45):
        cands.append(np.clip(init_act + rng.normal(0.0, sigma, size=8), -1.0, 1.0))
    for _ in range(2):
        cands.append(rng.uniform(-1.0, 1.0, size=8))

    # 4. Pure zero-motion (in case human delta is very small, e.g. top_taps / flatten_press)
    if math.hypot(da_h, dc_h) + 0.5 * abs(dyaw_h) < 4.0:
        a0_mid = _xabs_to_a0(0.20)
        a1_mid = _y_to_a1(0.20, _slab_near_y(0.20, offset, yaw) + 0.05)
        cands.append(np.array([a0_mid, a1_mid, 0.0, 0.0, a0_mid, a1_mid, 0.0, 0.0]))

    return [np.clip(c, -1.0, 1.0) for c in cands]


def _fit_single_step(task: tuple[int, int, dict, int, int]) -> tuple[int, int, dict]:
    """Optimize `action_8d` for one demo step inside a worker process."""
    ep_idx, step_idx, step, budget, seed = task
    env = _get_worker_env()
    rng = np.random.default_rng(seed)

    da_h = float(step["delta_along_cm"])
    dc_h = float(step["delta_across_cm"])
    dyaw_h = float(step["delta_yaw_deg"])
    init_act = np.clip(np.asarray(step["action_8d"], dtype=float), -1.0, 1.0)

    offset0, yaw0 = _place_and_settle(env, float(step["along_cm"]), float(step["across_cm"]), float(step["yaw_deg"]))
    saved = env.snapshot()

    evals = 0

    def evaluate(act: np.ndarray) -> tuple[float, tuple[float, float, float]]:
        nonlocal evals
        act = np.clip(np.asarray(act, dtype=float), -1.0, 1.0)
        env.restore(saved)
        if not _action_has_motion(env, act, offset0, yaw0):
            # No hand moves => zero batt displacement; no MuJoCo step needed.
            loss = displacement_loss(0.0, 0.0, 0.0, da_h, dc_h, dyaw_h)
            return loss, (0.0, 0.0, 0.0)
        evals += 1
        env.step(act)
        offset1, yaw1 = env.pose()
        da_s = float((offset1[0] - offset0[0]) * 100.0)
        dc_s = float((offset1[1] - offset0[1]) * 100.0)
        dyaw_s = float(math.degrees(sp.wrap(yaw1 - yaw0)))
        loss = displacement_loss(da_s, dc_s, dyaw_s, da_h, dc_h, dyaw_h)
        return loss, (da_s, dc_s, dyaw_s)

    # 1. Baseline evaluation of the initial retargeted action_8d
    before_loss, before_delta = evaluate(init_act)
    best_act = init_act.copy()
    best_loss = before_loss
    best_delta = before_delta

    # 2. Stage 1: physics-informed seeds + perturbations
    seeds = _physics_seed_candidates(init_act, offset0, yaw0, da_h, dc_h, dyaw_h, rng)
    stage1_cap = max(8, budget // 2)
    for cand in seeds:
        if evals >= stage1_cap:
            break
        loss, delta = evaluate(cand)
        if loss < best_loss:
            best_loss = loss
            best_act = cand.copy()
            best_delta = delta

    # 3. Stage 2: adaptive coupled-direction & coordinate pattern search around best_act
    # Basis directions in 8D:
    #   - coupled translation dx (both hands a2), dy (both hands a3)
    #   - yaw couple (left a3 - right a3)
    #   - symmetric contact depth (both a1), symmetric width (both a0)
    #   - individual hand deltas
    basis = [
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),   # both dx
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]),   # both dy
        np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 1.0]),  # yaw couple
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),   # both depth a1
        np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),   # both width a0
        np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),   # left dx
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),   # right dx
        np.array([0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0]),  # asymmetric depth
    ]
    step_scale = 0.25
    b_idx = 0
    stagnant = 0
    iters = 0
    max_iters = budget * 3

    while evals < budget and iters < max_iters and best_loss > 0.25:
        iters += 1
        if b_idx < len(basis):
            direction = basis[b_idx]
            b_idx += 1
        else:
            # Random 8D direction
            direction = rng.normal(0.0, 1.0, size=8)
            norm = float(np.linalg.norm(direction))
            if norm > 1e-8:
                direction = direction / norm

        improved = False
        for sign in (+1.0, -1.0):
            if evals >= budget:
                break
            cand = np.clip(best_act + sign * step_scale * direction, -1.0, 1.0)
            if np.allclose(cand, best_act, atol=1e-4):
                continue
            loss, delta = evaluate(cand)
            if loss < best_loss:
                best_loss = loss
                best_act = cand.copy()
                best_delta = delta
                improved = True
                break  # greedy move along improving sign

        if improved:
            stagnant = 0
        else:
            stagnant += 1
            if stagnant >= 4:
                step_scale *= 0.55
                stagnant = 0
                if step_scale < 0.03:
                    step_scale = 0.20  # restart radius

    fitted_step = {
        **step,
        "action_8d": [round(float(v), 4) for v in best_act],
        "fit_before_err_cm": round(float(before_loss), 3),
        "fit_after_err_cm": round(float(best_loss), 3),
        "sim_delta_along_cm": round(float(best_delta[0]), 3),
        "sim_delta_across_cm": round(float(best_delta[1]), 3),
        "sim_delta_yaw_deg": round(float(best_delta[2]), 3),
    }
    return ep_idx, step_idx, fitted_step


def fit_kneeling_demos(
    in_path: Path,
    out_path: Path,
    budget: int = 36,
    workers: int | None = None,
    seed: int = 42,
) -> list[dict]:
    t0 = time.perf_counter()
    all_eps = [json.loads(line) for line in in_path.read_text().splitlines() if line.strip()]
    kneeling = [ep for ep in all_eps if ep.get("posture") == "kneeling_g1_height"]
    if not kneeling:
        raise ValueError(f"No posture=='kneeling_g1_height' episodes found in {in_path}")

    tasks: list[tuple[int, int, dict, int, int]] = []
    for ep_idx, ep in enumerate(kneeling):
        for step_idx, step in enumerate(ep["steps"]):
            tasks.append((ep_idx, step_idx, step, budget, seed + ep_idx * 100 + step_idx))

    n_workers = workers or min(os.cpu_count() or 4, len(tasks), 15)
    print(
        f"Fitting {len(kneeling)} kneeling demos ({len(tasks)} steps) with budget={budget} evals/step on {n_workers} workers...",
        flush=True,
    )

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if n_workers <= 1:
        results = [_fit_single_step(t) for t in tasks]
    else:
        with Pool(processes=n_workers) as pool:
            results = pool.map(_fit_single_step, tasks, chunksize=1)

    # Reassemble episodes in original order
    fitted_steps_by_ep: list[list[dict | None]] = [[None] * len(ep["steps"]) for ep in kneeling]
    for ep_idx, step_idx, fitted_step in results:
        fitted_steps_by_ep[ep_idx][step_idx] = fitted_step

    fitted_eps: list[dict] = []
    all_before: list[float] = []
    all_after: list[float] = []

    for ep_idx, ep in enumerate(kneeling):
        steps = [s for s in fitted_steps_by_ep[ep_idx] if s is not None]
        ep_before = float(np.mean([s["fit_before_err_cm"] for s in steps]))
        ep_after = float(np.mean([s["fit_after_err_cm"] for s in steps]))
        all_before.extend(s["fit_before_err_cm"] for s in steps)
        all_after.extend(s["fit_after_err_cm"] for s in steps)
        fitted_eps.append({
            **ep,
            "source": FITTED_SOURCE,
            "fit_mean_before_err_cm": round(ep_before, 3),
            "fit_mean_after_err_cm": round(ep_after, 3),
            "steps": steps,
        })
        print(
            f"  {ep['episode_id']}: before={ep_before:5.2f} -> after={ep_after:5.2f} "
            f"(reduction {100.0 * (ep_before - ep_after) / max(ep_before, 1e-6):+5.1f}%)",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(ep) for ep in fitted_eps) + "\n")

    mean_before = float(np.mean(all_before))
    mean_after = float(np.mean(all_after))
    elapsed = time.perf_counter() - t0
    print(
        f"\nDone in {elapsed:.1f}s -> {out_path}\n"
        f"Overall ({len(all_before)} steps across {len(fitted_eps)} kneeling demos): "
        f"mean before={mean_before:.3f} -> after={mean_after:.3f} "
        f"(reduction {100.0 * (mean_before - mean_after) / max(mean_before, 1e-6):.1f}%)",
        flush=True,
    )
    return fitted_eps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--in",
        dest="in_path",
        type=Path,
        default=REPO / "assets/reference_motions/g1_retargeted_demos.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "assets/reference_motions/g1_fitted_kneeling_demos.jsonl",
    )
    parser.add_argument("--budget", type=int, default=36, help="Max MuJoCo evaluations per step (default: 36)")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    args = parser.parse_args()

    fit_kneeling_demos(args.in_path, args.out, budget=args.budget, workers=args.workers, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
