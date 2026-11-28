"""How many of a slab policy's sweeps can the arms make?

slab_env.py lets a policy sweep anywhere inside a reach region that was measured point by point.
This checks whole sweeps instead: it plays the policy in slab_env.py and hands every sweep it
chooses to press.plan_sweep, the arm planner that the robot uses. A policy that scores well in
slab_env.py but asks for sweeps the arms can only partly make will do worse on the robot, so use
this next to `slab_env.py evaluate` when choosing between policies.

    python tools/sweep_check.py runs/slab_ppo/best.zip
    python tools/sweep_check.py POLICY --episodes 48 --workers 12 --sample

Starts cycle through the four kinds (toward, along, diagonal, away). By default the policy's most
likely sweep is taken, as deployment/policies/slab.py does; --sample draws from its distribution.
A two-hand policy (8 outputs) is planned with press.plan_sweeps, both arms together, and every
moving hand counts as one sweep; --no-drags leaves out what a push-only run would not do.
Needs what slab_env.py needs (the slab scene, the policy's libraries) and the organizers' robot
model next to the repo.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

CASES = ("toward", "along", "diagonal", "away")
PLANNER = {}


def prepare(policy, model_dir, sample, drags):
    """Once per worker: the arm planner (about 20 s), the policy and the environment."""
    import g1_arms as g
    import press
    import slab_env
    import slab_policy

    cfg = press.parse(["sweep"])
    directory = g.model_directory(model_dir)
    wrist = g.Body(directory, cfg.face)
    checker = press.Checker(press.TrayScene(directory, cfg), cfg)
    loaded = slab_policy.load_policy(policy)
    hands = 1 if slab_policy.policy_outputs(loaded) == 4 else 2
    camera = "confidence" if slab_policy.policy_inputs(loaded) == 6 else "fixed"
    PLANNER.update(g=g, press=press, slab_policy=slab_policy, cfg=cfg, checker=checker, sample=sample, hands=hands,
                   shown=slab_env.Seen(loaded),
                   hand=g.Body(directory, cfg.face, along=cfg.sweep_contact), layout=press.plan(wrist, checker, cfg),
                   policy=loaded, env=slab_env.SlabEnv("front", drags=drags, camera=camera, hands=hands))
    if PLANNER["layout"] is None:
        raise SystemExit("no clear way to bring the arms over the tray with press.py's default settings")


def episode(seed):
    """One episode. Returns a row per sweep: (drag on top?, length asked for, length the arms can cover or -1)."""
    p = PLANNER
    env, rng, rows = p["env"], np.random.default_rng(seed), []
    obs = env.reset(seed=seed, case=CASES[seed % len(CASES)])
    shown = type(p["shown"])(p["policy"])                       # a fresh history for this episode
    for _ in range(env.horizon):
        action = p["policy"].predict(shown(obs), deterministic=not p["sample"])[0]
        shown.acted(action)
        if p["hands"] == 2:
            pair = p["slab_policy"].sweeps_from_switch if len(action) == 5 else p["slab_policy"].sweeps_from_action
            sweeps = pair(action, *env.pose())
            roles = env.roles(sweeps)
            if "move" in roles:
                try:
                    plans = p["press"].plan_sweeps(p["hand"], p["checker"], p["cfg"], p["layout"],
                                                   [sweep[:5] for sweep in sweeps], roles, rng)
                    covered = [plan["covered"] if plan else None for plan in plans]
                except p["g"].Abort:
                    covered = [-1.0, -1.0]
                rows += [(sweep[5], sweep[4], reach) for sweep, role, reach in zip(sweeps, roles, covered) if role == "move"]
            obs, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
            continue
        x, y, height, heading, length, on_top = p["slab_policy"].sweep_from_action(action, *env.pose(), "front")
        if length >= 0.02 and (env.drags or not on_top):           # others are not carried out at all
            try:
                covered = p["press"].plan_sweep(p["hand"], p["checker"], p["cfg"], p["layout"],
                                                (x, y, height, heading, length), rng)["covered"]
            except p["g"].Abort:
                covered = -1.0
            rows.append((on_top, length, covered))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", help="Policy file (.zip or .npz)")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample", action="store_true", help="Draw each sweep from the policy's distribution")
    parser.add_argument("--model-dir", help="Organizers' inspire-hand-dfq directory")
    parser.add_argument("--no-drags", action="store_true", help="Push-only: a hand that starts on top of the slab does not move")
    args = parser.parse_args()

    with Pool(args.workers, initializer=prepare, initargs=(args.policy, args.model_dir, args.sample, not args.no_drags)) as pool:
        rows = np.array([row for rows in pool.map(episode, range(args.seed, args.seed + args.episodes), chunksize=1)
                         for row in rows], float).reshape(-1, 3)
    print(f"{args.policy}: {args.episodes} episodes, {'sampled' if args.sample else 'most likely'} sweeps")
    for label, chosen in (("all sweeps", np.ones(len(rows), bool)), ("side pushes", rows[:, 0] == 0), ("drags on top", rows[:, 0] == 1)):
        part = rows[chosen]
        if not len(part):
            continue
        full = part[:, 2] >= part[:, 1] - 0.011                    # planned in 1 cm steps
        none = part[:, 2] < 0
        print(f"  {label:13s}{len(part):4d} | arms cover the full length {100 * full.mean():3.0f}%, part of it "
              f"{100 * (~full & ~none).mean():3.0f}%, cannot start {100 * none.mean():3.0f}%"
              f" | length covered {100 * np.clip(part[:, 2], 0, None).sum() / part[:, 1].sum():3.0f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
