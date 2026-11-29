"""MCP server exposing the harness tools, so a CLI agent (Claude Code or Codex, on a subscription
login instead of an API key) can be the planner. One server process = one episode: it builds the
sim at startup and keeps it alive across tool calls.

Started by harness.agents.ClaudeCodeAgent; by hand:
    HARNESS_EPISODE='{"across_cm": -8, "yaw_deg": 4}' .venv/bin/python -m harness.mcp_server
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from harness.perception import NoiseModel, PrivilegedPerception  # noqa: E402
from harness.primitives import SimPrimitives  # noqa: E402
from harness.tools import TOOLS, Harness  # noqa: E402

cfg = json.loads(os.environ.get("HARNESS_EPISODE", "{}"))
OUT = Path(cfg.get("out_dir", REPO / "runs/harness/mcp"))

_state: dict = {}


def harness() -> Harness:
    """Build the sim lazily (first tool call), so the MCP handshake is instant."""
    if "h" not in _state:
        # stdout belongs to the MCP protocol: send the sim's prints to stderr
        real_stdout, sys.stdout = sys.stdout, sys.stderr
        try:
            from harness.tray import TrayPlacement
            from sim.tnijdam_primitives import TnijdamPrimitives
            placement = TrayPlacement.load(cfg.get("box_state"))
            sim = TnijdamPrimitives(cfg.get("along_cm", 0.0), cfg.get("across_cm", -8.0), cfg.get("yaw_deg", 0.0),
                                    seed=cfg.get("seed", 0), extra_args=placement.press_args())
        finally:
            sys.stdout = real_stdout
        noise = NoiseModel.off() if cfg.get("noise") == "off" else NoiseModel()
        h = Harness(PrivilegedPerception(sim, noise, seed=cfg.get("seed", 0)), SimPrimitives(sim), OUT,
                    max_primitives=cfg.get("max_primitives", 8))
        _state.update(h=h, sim=sim, start=sim.pose())
    return _state["h"]


def call(name: str, args: dict):
    h = harness()
    real_stdout, sys.stdout = sys.stdout, sys.stderr
    try:
        res, img, err = h.call(name, args)
    finally:
        sys.stdout = real_stdout
    if name == "finish" or h.done:
        sim = _state["sim"]
        h.save({"start_true_pose": _state["start"], "end_true_pose": sim.pose(), "episode_cfg": cfg,
                "seated": h.done["final_fill"]["seated"] if h.done else None,
                "perception": h.perception.source})
    text = json.dumps({**res, **({"is_error": True} if err else {})})
    return [text, Image(data=img, format="png")] if img else text


mcp = FastMCP("g1")
_desc = {t["name"]: t["description"] for t in TOOLS}


@mcp.tool(description=_desc["perceive_slab"])
def perceive_slab() -> str:
    return call("perceive_slab", {})


@mcp.tool(description=_desc["measure_fill"])
def measure_fill() -> str:
    return call("measure_fill", {})


@mcp.tool(description=_desc["look"])
def look(view: str = "head"):
    return call("look", {"view": view})


@mcp.tool(description=_desc["list_primitives"])
def list_primitives() -> str:
    return call("list_primitives", {})


@mcp.tool(description=_desc["run_primitive"])
def run_primitive(name: str, args: dict, intent: str) -> str:
    return call("run_primitive", {"name": name, "args": args, "intent": intent})


@mcp.tool(description=_desc["finish"])
def finish(success: bool, summary: str) -> str:
    return call("finish", {"success": success, "summary": summary})


if __name__ == "__main__":
    mcp.run()  # stdio
