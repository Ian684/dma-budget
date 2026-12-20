"""CLI and renderers for dma-budget."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .model import ALIASES, compare_dma, evaluate_transfer, load_transfer, sweep_transfer

VALID_FORMATS = ("text", "json", "md")


def render_output(payload: dict[str, Any], fmt: str = "text") -> str:
    if fmt == "json":
        return json.dumps(payload, indent=2)
    cmd = payload["command"]
    m = payload["metrics"]

    if cmd == "compare":
        if fmt == "md":
            return f"# dma-budget compare — `{payload['status'].upper()}`\n\n- {m['baseline_ms']} ms → {m['candidate_ms']} ms (**{m['delta_pct']:+.2f}%**)\n"
        return f"dma-budget compare [{payload['status'].upper()}]: {m['baseline_ms']} ms -> {m['candidate_ms']} ms ({m['delta_pct']:+.2f}%)"

    if cmd == "sweep":
        best = m.get("best") or {}
        if fmt == "md":
            lines = [
                f"# dma-budget sweep ({payload['target']})",
                "",
                f"- Best feasible: tile **{best.get('tile_kb')} KB**, burst **{best.get('burst_len')}**, latency **{best.get('total_latency_ms')} ms**, BRAM36 **{best.get('est_bram36')}**",
                "",
                "| Tile (KB) | Burst | Latency (ms) | DMA GB/s | Eff % | BRAM36 | Fits |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
            for p in m.get("pareto", []):
                lines.append(
                    f"| {p['tile_kb']} | {p['burst_len']} | {p['total_latency_ms']} | {p['dma_only_gbps']} | {p['bw_efficiency_pct']}% | {p['est_bram36']} | {'yes' if p['fits_bram'] else 'NO'} |"
                )
            return "\n".join(lines)
        lines = [
            f"DMA Sweep [{payload['target']}] - {m['feasible_count']}/{m['point_count']} feasible | Pareto optimal: {len(m['pareto'])}",
            f"  Best: tile={best.get('tile_kb')}KB burst={best.get('burst_len')} latency={best.get('total_latency_ms')}ms BRAM36={best.get('est_bram36')}",
            "-" * 72,
            f"  {'TILE_KB':>7} {'BURST':>6} {'LAT_MS':>10} {'GB/S':>7} {'EFF%':>6} {'BRAM36':>7} {'FITS':>5}",
        ]
        for p in m.get("pareto", []):
            lines.append(
                f"  {p['tile_kb']:>7} {p['burst_len']:>6} {p['total_latency_ms']:>10.4f} {p['dma_only_gbps']:>7.3f} {p['bw_efficiency_pct']:>5.1f}% {p['est_bram36']:>7} {'yes' if p['fits_bram'] else 'NO':>5}"
            )
        return "\n".join(lines)

    if fmt == "md":
        lines = [
            f"# dma-budget ({payload['target']}) — `{payload['status'].upper()}`",
            "",
            f"- **Total latency:** {m['total_latency_ms']} ms (DMA/tile {m['dma_ms_per_tile']} ms, compute/tile {m['compute_ms_per_tile']} ms, overlap saved {m['overlap_saved_ms']} ms)",
            f"- **Bandwidth:** effective **{m['effective_gbps']} GB/s**, DMA-only **{m['dma_only_gbps']} / {m['ceiling_gbps']} GB/s** ({m['bw_efficiency_pct']}%)",
            f"- **Bottleneck:** `{m['bottleneck']}` · **Est. BRAM36:** {m['est_bram36']} / {m['bram36_limit']}",
        ]
        if m.get("gantt"):
            lines.extend(["", "```text", m["gantt"], "```"])
        return "\n".join(lines)

    lines = [
        f"DMA Budget [{payload['target']}] - Status: {payload['status'].upper()} | Bottleneck: {m['bottleneck']}",
        "-" * 74,
        f"  Tiles: {m['num_tiles']} | Bursts/tile: {m['bursts_per_tile']} (4KB splits: {m['boundary_splits_per_tile']})",
        f"  Per-tile: DMA={m['dma_ms_per_tile']:.4f} ms  COMP={m['compute_ms_per_tile']:.4f} ms  overlap_saved={m['overlap_saved_ms']:.4f} ms",
        f"  Overhead: cache={m['cache_ms']:.4f} ms  driver={m['driver_ms']:.4f} ms  TOTAL={m['total_latency_ms']:.4f} ms",
        f"  Bandwidth: DMA={m['dma_only_gbps']:.3f} GB/s ({m['bw_efficiency_pct']}% of {m['ceiling_gbps']} GB/s)  End2End={m['effective_gbps']:.3f} GB/s",
        f"  Buffer est: {m['est_bram36']} / {m['bram36_limit']} BRAM36",
    ]
    if m.get("gantt"):
        lines.append(m["gantt"])
    for f in payload.get("findings", []):
        lines.append(f"  [{f['severity']}] {f['code']}: {f['message']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dma-budget", description="Host-FPGA AXI/DMA burst and overlap scheduler.")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("analyze", help="Analyze a DMA transfer spec")
    pa.add_argument("spec", type=Path)
    pa.add_argument("--target", choices=sorted(ALIASES), default="xc7z020")
    pa.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")
    pa.add_argument("--strict", action="store_true")

    ps = sub.add_parser("sweep", help="Sweep tile sizes (KB) and AXI burst lengths")
    ps.add_argument("spec", type=Path)
    ps.add_argument("--tiles", default="32,64,128,256,512")
    ps.add_argument("--bursts", default="16,32,64,128,256")
    ps.add_argument("--target", choices=sorted(ALIASES), default="xc7z020")
    ps.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")

    pc = sub.add_parser("compare", help="Compare baseline vs candidate dma-budget JSON")
    pc.add_argument("baseline", type=Path)
    pc.add_argument("candidate", type=Path)
    pc.add_argument("--max-latency-increase-pct", type=float, default=10.0)
    pc.add_argument("--format", dest="fmt", choices=VALID_FORMATS, default="text")
    pc.add_argument("--strict", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "analyze":
            spec = load_transfer(args.spec)
            res = evaluate_transfer(spec, target=args.target)
            print(render_output(res, fmt=args.fmt))
            return 1 if (args.strict and res["status"] == "fail") else 0
        if args.command == "sweep":
            spec = load_transfer(args.spec)
            tiles = [int(x.strip()) for x in args.tiles.split(",") if x.strip()]
            bursts = [int(x.strip()) for x in args.bursts.split(",") if x.strip()]
            res = sweep_transfer(spec, tiles, bursts, target=args.target)
            print(render_output(res, fmt=args.fmt))
            return 0
        if args.command == "compare":
            res = compare_dma(args.baseline, args.candidate, max_increase_pct=args.max_latency_increase_pct)
            print(render_output(res, fmt=args.fmt))
            return 2 if (args.strict and res["metrics"]["regressed"]) else 0
    except (ValueError, KeyError, json.JSONDecodeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0
