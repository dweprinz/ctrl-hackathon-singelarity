"""Run one harness episode in simulation.

    .venv/bin/python -m harness.run --agent heuristic --across-cm -8 --yaw-deg 4
    .venv/bin/python -m harness.run --agent claude --across-cm -8 --yaw-deg 4      # needs ANTHROPIC_API_KEY
    .venv/bin/python -m harness.run --agent claude --noise off --max-primitives 6
    .venv/bin/python -m harness.run --agent claude-code --across-cm -8 --yaw-deg 4   # subscription login, no API key

Writes runs/harness/<timestamp>_<agent>/episode.json (+ images/ for every look()).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.agents import ClaudeAgent, ClaudeCodeAgent, HeuristicAgent  # noqa: E402
from harness.perception import NoiseModel, PrivilegedPerception  # noqa: E402
from harness.primitives import SimPrimitives  # noqa: E402
from harness.tools import Harness  # noqa: E402
from harness.tray import TrayPlacement  # noqa: E402
from sim.tnijdam_primitives import TnijdamPrimitives  # noqa: E402


def run_episode(agent, along_cm=0.0, across_cm=-8.0, yaw_deg=0.0, noise=None, max_primitives=8, seed=0,
                out_root=REPO / "runs/harness", viewer=False, box_state=None) -> dict:
    placement = TrayPlacement.load(box_state)
    sim = TnijdamPrimitives(along_cm, across_cm, yaw_deg, viewer=viewer, seed=seed,
                            extra_args=placement.press_args())
    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_{type(agent).__name__.replace('Agent', '').lower()}"
    h = Harness(PrivilegedPerception(sim, noise, seed=seed), SimPrimitives(sim), out, max_primitives=max_primitives)
    start = sim.pose()
    task = (f"New episode. Primitive budget: {max_primitives}. The slab has been placed on the tray; "
            "get it seated and call finish.")
    info = agent.run(h, task)
    if not h.done:
        h.call("finish", {"success": False, "summary": "agent stopped without finishing"})
    truth = sim.pose()
    result = {"start_true_pose": start, "end_true_pose": truth, "seated": h.done["final_fill"]["seated"],
              "claimed_success": h.done["claimed_success"], "primitives_used": h.used, "agent_info": info,
              "perception": h.perception.source, "tray_source": placement.source,
              "noise": vars(noise) if noise else vars(NoiseModel())}
    path = h.save(result)
    sim.snapshot(out / "final_overview.png")
    sim.close()
    print(json.dumps({k: result[k] for k in ("start_true_pose", "end_true_pose", "seated", "claimed_success",
                                             "primitives_used")}, indent=1))
    print(f"episode log: {path}")
    return result


def run_cli_episode(agent, along_cm=0.0, across_cm=-8.0, yaw_deg=0.0, noise="default", max_primitives=8, seed=0,
                    out_root=REPO / "runs/harness", box_state=None) -> dict:
    """Episode driven by a CLI agent: the sim lives in the MCP server process, which writes episode.json."""
    out = out_root / f"{datetime.now():%Y%m%d-%H%M%S}_claude_code"
    cfg = {"along_cm": along_cm, "across_cm": across_cm, "yaw_deg": yaw_deg, "noise": noise,
           "max_primitives": max_primitives, "seed": seed, "out_dir": str(out),
           "box_state": str(Path(box_state).resolve()) if box_state else None}
    task = (f"New episode. Primitive budget: {max_primitives}. The slab has been placed on the tray; "
            "get it seated and call finish.")
    info = agent.run_episode(cfg, task)
    ep_path = out / "episode.json"
    ep = json.loads(ep_path.read_text()) if ep_path.exists() else {}
    ep["agent_info"] = info
    ep_path.write_text(json.dumps(ep, indent=1, default=str))
    print(json.dumps({k: ep.get(k) for k in ("start_true_pose", "end_true_pose", "seated", "primitives_used")}, indent=1))
    print(f"cost/usage: {info.get('result')}")
    print(f"episode log: {ep_path}")
    return ep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["heuristic", "claude", "claude-code"], default="heuristic")
    ap.add_argument("--model", default=None, help="claude: claude-opus-5-5; claude-code: opus")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--along-cm", type=float, default=0.0)
    ap.add_argument("--across-cm", type=float, default=-8.0)
    ap.add_argument("--yaw-deg", type=float, default=0.0)
    ap.add_argument("--noise", choices=["default", "off"], default="default")
    ap.add_argument("--max-primitives", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viewer", action="store_true", help="MuJoCo window (macOS: run with mjpython)")
    ap.add_argument("--box-state", type=Path, default=None, help="JSON snapshot of Jakob's box and robot world poses")
    a = ap.parse_args()
    if a.agent == "claude-code":
        run_cli_episode(ClaudeCodeAgent(a.model or "opus", a.effort), a.along_cm, a.across_cm, a.yaw_deg, a.noise,
                        a.max_primitives, a.seed, box_state=a.box_state)
        return
    agent = ClaudeAgent(a.model or "claude-opus-5-5", a.effort) if a.agent == "claude" else HeuristicAgent()
    run_episode(agent, a.along_cm, a.across_cm, a.yaw_deg, NoiseModel.off() if a.noise == "off" else NoiseModel(),
                a.max_primitives, a.seed, viewer=a.viewer, box_state=a.box_state)


if __name__ == "__main__":
    main()
