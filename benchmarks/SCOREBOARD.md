# Singelarity · 5-Primitive Policy Benchmark Scoreboard

_Last updated: 2026-11-28 21:17 · Sorted by Overall Pass % → Aligned % → Mean `max_edge` → Aborts_

| Rank | Policy | Stack | Suite | Physics | P1 Push Down | P2 Pull | P3 Turn | P4 Turn+Push | P5 Compound | **Overall Pass** | Aligned | Seated | Mean `max_edge` | Sweeps | Aborts |
| ---: | --- | --- | --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 🥇 | `v3_single_tight_pull_iter224` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 1/3 (33%) | 1/3 (33%) | 0/3 (0%) | **5/15 (33%)** | 40% | 33% | +10.76 cm | 8.5 | 66 |
| 🥈 | `v2_s2_seam_iter75` | `heuristic+prim` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 53% | 27% | +10.54 cm | 7.7 | 26 |
| 🥉 | `v3_single_tight_pull_iter125` | `heuristic+prim` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 53% | 27% | +10.54 cm | 7.7 | 26 |
| 4 | `v6_turbo_along_specialist_iter100` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 53% | 27% | +10.79 cm | 8.4 | 3 |
| 5 | `v4_g1_safe_tight_iter150` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 53% | 27% | +11.00 cm | 7.1 | 13 |
| 6 | `v5_mix_1hand_seated_iter25` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 47% | 27% | +10.49 cm | 7.3 | 4 |
| 7 | `v5_mix_1hand_seated_iter25` | `heuristic+prim` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 47% | 27% | +10.65 cm | 8.1 | 12 |
| 8 | `v5_mix_2hand_amp_human_iter100` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 47% | 27% | +10.67 cm | 7.7 | 14 |
| 9 | `v3_single_tight_pull_iter224` | `heuristic+prim` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 47% | 27% | +10.80 cm | 7.8 | 12 |
| 10 | `v4_g1_safe_tight_iter150` | `heuristic+prim` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 47% | 27% | +11.25 cm | 7.9 | 12 |
| 11 | `v3_single_tight_pull_iter125` | `raw` | 5-prim (N=3) | `mix` (back/20N) | 3/3 (100%) | 0/3 (0%) | 0/3 (0%) | 1/3 (33%) | 0/3 (0%) | **4/15 (27%)** | 40% | 27% | +11.34 cm | 8.1 | 59 |

### Refresh Command
```bash
.venv/bin/python -m benchmarks.scoreboard --inputs runs/bench_5prim/*.json --out-md benchmarks/SCOREBOARD.md --out-html benchmarks/dashboard.html
```
