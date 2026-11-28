"""Record a grid of parallel slab_env episodes side-by-side in Rerun (like Juell's multi-table view).

    .venv/bin/python -m viz.compare_grid --policy runs/5090_live/s1_iter75.npz --tables 6 --out runs/rerun/grid-iter75.rrd
    .venv/bin/rerun runs/rerun/grid-iter75.rrd
"""

import argparse
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--policy", type=Path, help="Single trained .npz or .zip policy (grid of starts)")
    parser.add_argument("--policies", type=Path, nargs="+", help="Multiple policies to compare side-by-side on the SAME start")
    parser.add_argument("--case", choices=("toward", "diagonal", "along"), default="diagonal",
                        help="Start case when comparing --policies")
    parser.add_argument("--tables", type=int, default=6, help="Number of side-by-side tables for --policy")
    parser.add_argument("--horizon", type=int, default=14, help="Max sweeps per episode")
    parser.add_argument("--seed", type=int, default=202)
    parser.add_argument("--out", type=Path, default=REPO / "runs/rerun/grid-demo.rrd")
    parser.add_argument("--spawn", action="store_true")
    args = parser.parse_args()
    if not args.policy and not args.policies:
        parser.error("pass either --policy or --policies")

    from viz import mjrr
    import rerun as rr
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mjrr.start(application="singelarity_compare", out=None if args.spawn else args.out, spawn=args.spawn)
    recorder = mjrr.Recorder(fps=20).install()

    import slab_env
    import slab_policy

    if args.policies:
        policies = [slab_policy.load_policy(str(p)) for p in args.policies]
        labels = [p.stem for p in args.policies]
        envs, obs_list = [], []
        for idx, pol in enumerate(policies):
            use_hist = slab_policy.policy_obs_dim(pol) > 5
            bimanual = hasattr(pol, "layers") and pol.layers[-1][0].shape[0] >= 5
            env = slab_env.SlabEnv("front", horizon=args.horizon, with_history=use_hist, bimanual=bimanual)
            obs_list.append(env.reset(seed=args.seed, case=args.case))
            envs.append(env)
            rr.log(f"labels/{labels[idx]}", rr.Points3D([[0.0, 2.0 * idx, 1.35]], labels=[f"{idx + 1}: {labels[idx]}"], radii=[0.01]), static=True)
        n = len(envs)
    else:
        pol = slab_policy.load_policy(str(args.policy))
        use_hist = slab_policy.policy_obs_dim(pol) > 5
        bimanual = hasattr(pol, "layers") and pol.layers[-1][0].shape[0] >= 5
        cases = ("toward", "diagonal", "along")
        policies = [pol] * args.tables
        labels = [f"{i + 1}_{cases[i % len(cases)]}" for i in range(args.tables)]
        envs = [slab_env.SlabEnv("front", horizon=args.horizon, with_history=use_hist, bimanual=bimanual) for _ in range(args.tables)]
        obs_list = [env.reset(seed=args.seed + i, case=cases[i % len(cases)]) for i, env in enumerate(envs)]
        n = args.tables

    done = [False] * n
    outcomes = ["on top"] * n

    for sweep in range(1, args.horizon + 1):
        if all(done):
            break
        for i, env in enumerate(envs):
            if done[i]:
                continue
            act = policies[i].predict(obs_list[i], deterministic=True)[0]
            obs_list[i], _, term, trunc, info = env.step(act)
            outcomes[i] = info["outcome"]
            if term or trunc:
                done[i] = True
                print(f"table {i + 1} ({labels[i]}): {info['outcome']} after {sweep} sweeps | pose={info['offset_cm']}cm yaw={info['yaw_deg']}deg", flush=True)
            elif info["outcome"] == "on top" and slab_policy.ready_to_press(*env.pose()):
                done[i] = True
                outcomes[i] = "ready to press"
                print(f"table {i + 1} ({labels[i]}): READY TO PRESS after {sweep} sweeps | pose={info['offset_cm']}cm yaw={info['yaw_deg']}deg", flush=True)

    for i in range(n):
        if not done[i]:
            off, yaw = envs[i].pose()
            print(f"table {i + 1} ({labels[i]}): {outcomes[i]} after {args.horizon} sweeps | pose={(100*off).round(1).tolist()}cm yaw={np.degrees(yaw):.1f}deg", flush=True)
    wins = sum(o in slab_env.SUCCESS or o == "ready to press" for o in outcomes)
    recorder.finish()
    print(f"Compare summary: {wins}/{n} succeeded/ready -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
