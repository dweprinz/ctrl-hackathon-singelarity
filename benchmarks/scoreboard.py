"""Aggregate benchmark scorecard JSONs into a Mega Leaderboard (Markdown + HTML).

Usage:
    python -m benchmarks.scoreboard \
        --inputs runs/bench_5prim/*.json \
        --out-md benchmarks/SCOREBOARD.md \
        --out-html benchmarks/dashboard.html
"""

from __future__ import annotations

import argparse
import glob
import html
import json
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PRIMITIVE_IDS = ("P1", "P2", "P3", "P4", "P5")
PRIMITIVE_LABELS = {
    "P1": "P1 Push Down",
    "P2": "P2 Pull",
    "P3": "P3 Turn",
    "P4": "P4 Turn+Push",
    "P5": "P5 Compound",
}


def _pct(passed: int, total: int) -> float:
    return (100.0 * passed / total) if total > 0 else 0.0


def _fmt_cell(gsum: dict, gid: str) -> tuple[str, float | None]:
    g = gsum.get(gid)
    if not g or not g.get("total"):
        return "—", None
    p, t = int(g.get("passed", 0)), int(g.get("total", 0))
    pct = _pct(p, t)
    return f"{p}/{t} ({pct:.0f}%)", pct


def _extract_entries(path: Path) -> list[dict]:
    data = json.loads(path.read_text())
    meta = data.get("meta", {})
    mtime = path.stat().st_mtime
    router = meta.get("router", "none")
    with_prim = bool(meta.get("with_primitives", False))
    mode_tag = "raw" if router == "none" else (f"{router}+prim" if with_prim else router)
    slab_model = meta.get("slab_model", "mix")
    per_cat = meta.get("per_category")
    suite_mode = meta.get("mode", "primitive_suite")
    face = meta.get("face", "back")
    force = meta.get("press_force", 20.0)

    runs = data.get("per_policy")
    if runs is None:
        pol = meta.get("policy", path.stem)
        runs = [
            {
                "label": Path(pol).stem,
                "policy": pol,
                "group_summary": data.get("group_summary", {}),
                "overall": data.get("overall", {}),
            }
        ]

    entries = []
    for run in runs:
        ov = run.get("overall", {})
        total = int(ov.get("total", 0))
        if total == 0:
            continue
        passed = int(ov.get("passed", 0))
        aligned = int(ov.get("aligned", 0))
        seated = int(ov.get("seated", 0))
        entries.append(
            {
                "key": (run.get("label", Path(run.get("policy", "")).stem), mode_tag, slab_model, suite_mode, per_cat),
                "label": run.get("label", Path(run.get("policy", "")).stem),
                "policy": run.get("policy", ""),
                "mode": mode_tag,
                "suite": f"5-prim (N={per_cat})" if suite_mode == "primitive_suite" and per_cat else suite_mode,
                "slab_model": slab_model,
                "contact": f"{face}/{force:.0f}N",
                "group_summary": run.get("group_summary", {}),
                "passed": passed,
                "aligned": aligned,
                "seated": seated,
                "total": total,
                "pass_pct": _pct(passed, total),
                "aligned_pct": _pct(aligned, total),
                "seated_pct": _pct(seated, total),
                "mean_max_edge_cm": float(ov.get("mean_max_edge_cm", 0.0)),
                "mean_sweeps": float(ov.get("mean_sweeps", 0.0)),
                "total_aborts": int(ov.get("total_aborts", 0)),
                "source": str(path.name),
                "mtime": mtime,
            }
        )
    return entries


def load_entries(paths: list[Path]) -> list[dict]:
    by_key: dict[tuple, dict] = {}
    for p in paths:
        if not p.is_file():
            continue
        try:
            for e in _extract_entries(p):
                prev = by_key.get(e["key"])
                if prev is None or e["mtime"] >= prev["mtime"]:
                    by_key[e["key"]] = e
        except Exception as exc:
            print(f"[scoreboard] Skipping {p}: {exc}")
    rows = list(by_key.values())
    rows.sort(
        key=lambda r: (
            -r["pass_pct"],
            -r["aligned_pct"],
            r["mean_max_edge_cm"],
            r["total_aborts"],
            r["mean_sweeps"],
        )
    )
    return rows


def render_markdown(rows: list[dict]) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# Singelarity · 5-Primitive Policy Benchmark Scoreboard",
        "",
        f"_Last updated: {ts} · Sorted by Overall Pass % → Aligned % → Mean `max_edge` → Aborts_",
        "",
    ]
    if not rows:
        lines.append("_No benchmark JSON scorecards found yet. Run `benchmarks.runner --out-json runs/bench_5prim/<name>.json` and re-run `python -m benchmarks.scoreboard`._")
        return "\n".join(lines) + "\n"

    header = (
        "| Rank | Policy | Stack | Suite | Physics | "
        + " | ".join(PRIMITIVE_LABELS[g] for g in PRIMITIVE_IDS)
        + " | **Overall Pass** | Aligned | Seated | Mean `max_edge` | Sweeps | Aborts |"
    )
    sep = "| ---: | --- | --- | --- | --- | " + " | ".join([":---:"] * len(PRIMITIVE_IDS)) + " | :---: | ---: | ---: | ---: | ---: | ---: |"
    lines.extend([header, sep])

    for rank, r in enumerate(rows, start=1):
        badge = "🥇" if rank == 1 else ("🥈" if rank == 2 else ("🥉" if rank == 3 else str(rank)))
        pcells = [_fmt_cell(r["group_summary"], g)[0] for g in PRIMITIVE_IDS]
        overall = f"**{r['passed']}/{r['total']} ({r['pass_pct']:.0f}%)**"
        lines.append(
            f"| {badge} | `{r['label']}` | `{r['mode']}` | {r['suite']} | `{r['slab_model']}` ({r['contact']}) | "
            + " | ".join(pcells)
            + f" | {overall} | {r['aligned_pct']:.0f}% | {r['seated_pct']:.0f}% | {r['mean_max_edge_cm']:+.2f} cm | {r['mean_sweeps']:.1f} | {r['total_aborts']} |"
        )

    lines.extend(
        [
            "",
            "### Refresh Command",
            "```bash",
            ".venv/bin/python -m benchmarks.scoreboard --inputs runs/bench_5prim/*.json --out-md benchmarks/SCOREBOARD.md --out-html benchmarks/dashboard.html",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _heat_color(pct: float | None) -> str:
    if pct is None:
        return "transparent"
    if pct >= 80:
        return "rgba(34, 197, 94, 0.28)"
    if pct >= 50:
        return "rgba(234, 179, 8, 0.25)"
    if pct > 0:
        return "rgba(249, 115, 22, 0.25)"
    return "rgba(239, 68, 68, 0.20)"


def render_html(rows: list[dict]) -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    tr_html = []
    for rank, r in enumerate(rows, start=1):
        p_tds = []
        for g in PRIMITIVE_IDS:
            txt, pct = _fmt_cell(r["group_summary"], g)
            p_tds.append(f'<td style="background:{_heat_color(pct)};text-align:center">{html.escape(txt)}</td>')
        ov_txt = f"{r['passed']}/{r['total']} ({r['pass_pct']:.0f}%)"
        tr_html.append(
            f'<tr data-mode="{html.escape(r["mode"])}">'
            f'<td style="text-align:right;font-weight:700">{rank}</td>'
            f'<td><code>{html.escape(r["label"])}</code></td>'
            f'<td><span class="pill">{html.escape(r["mode"])}</span></td>'
            f'<td>{html.escape(r["suite"])}</td>'
            f'<td><code>{html.escape(r["slab_model"])}</code> <span class="muted">{html.escape(r["contact"])}</span></td>'
            + "".join(p_tds)
            + f'<td style="background:{_heat_color(r["pass_pct"])};text-align:center;font-weight:700">{ov_txt}</td>'
            f'<td style="text-align:right">{r["aligned_pct"]:.0f}%</td>'
            f'<td style="text-align:right">{r["seated_pct"]:.0f}%</td>'
            f'<td style="text-align:right">{r["mean_max_edge_cm"]:+.2f} cm</td>'
            f'<td style="text-align:right">{r["mean_sweeps"]:.1f}</td>'
            f'<td style="text-align:right">{r["total_aborts"]}</td>'
            f"</tr>"
        )
    body_rows = "\n".join(tr_html) if tr_html else '<tr><td colspan="16" style="text-align:center;padding:24px;color:#94a3b8">No scorecards loaded yet.</td></tr>'
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Singelarity · 5-Primitive Policy Benchmark Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 16px; }}
  .controls {{ display: flex; gap: 8px; margin-bottom: 14px; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 12px; }}
  button.active {{ background: #2563eb; border-color: #3b82f6; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; background: #111827; border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid #1e293b; white-space: nowrap; }}
  th {{ background: #1e293b; text-align: left; font-weight: 600; color: #cbd5e1; }}
  tr:hover {{ background: rgba(148, 163, 184, 0.08); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #93c5fd; }}
  .pill {{ background: #1e293b; border: 1px solid #334155; border-radius: 999px; padding: 2px 8px; font-size: 11px; }}
  .muted {{ color: #94a3b8; font-size: 11px; }}
</style>
</head>
<body>
  <h1>Singelarity · 5-Primitive Policy Benchmark Dashboard</h1>
  <div class="sub">Updated {ts} · {len(rows)} policy runs tracked · Green &ge;80%, Yellow &ge;50%, Orange &gt;0%, Red 0%</div>
  <div class="controls">
    <button class="active" onclick="filterMode('all', this)">All ({len(rows)})</button>
    <button onclick="filterMode('raw', this)">Raw RL Only</button>
    <button onclick="filterMode('stack', this)">Router + Primitives</button>
  </div>
  <table>
    <thead>
      <tr>
        <th>#</th><th>Policy</th><th>Stack</th><th>Suite</th><th>Physics</th>
        <th style="text-align:center">P1 Push</th><th style="text-align:center">P2 Pull</th>
        <th style="text-align:center">P3 Turn</th><th style="text-align:center">P4 Turn+Push</th>
        <th style="text-align:center">P5 Compound</th><th style="text-align:center">Overall Pass</th>
        <th style="text-align:right">Aligned</th><th style="text-align:right">Seated</th>
        <th style="text-align:right">Mean Edge</th><th style="text-align:right">Sweeps</th>
        <th style="text-align:right">Aborts</th>
      </tr>
    </thead>
    <tbody id="rows">{body_rows}</tbody>
  </table>
<script>
function filterMode(mode, btn) {{
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#rows tr').forEach(tr => {{
    const m = tr.dataset.mode || '';
    const show = mode === 'all' || (mode === 'raw' ? m === 'raw' : m !== 'raw');
    tr.style.display = show ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Singelarity Mega Policy Benchmark Scoreboard.")
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=None,
        help="Scorecard JSON files or globs (default: runs/bench_5prim/*.json + runs/benchmark_scorecard.json)",
    )
    parser.add_argument("--out-md", type=Path, default=Path("benchmarks/SCOREBOARD.md"), help="Output Markdown scoreboard")
    parser.add_argument("--out-html", type=Path, default=Path("benchmarks/dashboard.html"), help="Output HTML dashboard")
    args = parser.parse_args(argv)

    raw_inputs = args.inputs or [
        str(REPO / "runs/bench_5prim/*.json"),
        str(REPO / "runs/benchmark_scorecard.json"),
    ]
    paths: list[Path] = []
    for pat in raw_inputs:
        expanded = sorted(glob.glob(pat))
        if expanded:
            paths.extend(Path(x) for x in expanded)
        else:
            p = Path(pat)
            if p.exists():
                paths.append(p)

    rows = load_entries(paths)
    md = render_markdown(rows)
    out_md = args.out_md if args.out_md.is_absolute() else REPO / args.out_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md)

    out_html = args.out_html if args.out_html.is_absolute() else REPO / args.out_html
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(render_html(rows))

    print(md)
    print(f"Wrote Markdown scoreboard -> {out_md}")
    print(f"Wrote HTML dashboard     -> {out_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
