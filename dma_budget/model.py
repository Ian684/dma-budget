"""AXI4 DMA burst, 4KB boundary splitting, ping-pong overlap, and Pareto sweep engine."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import SCHEMA_VERSION

TARGET_PRESETS: dict[str, dict[str, object]] = {
    "xc7z020": {"aliases": ["pynq-z2"], "BRAM": 140, "fmax_mhz": 100.0, "hp_ports": 4, "hp_width_bits": 64, "ddr_peak_gbps": 4.2, "peak_bw_gbps": 3.2},
    "xc7a35t": {"aliases": ["arty-a7-35t"], "BRAM": 50, "fmax_mhz": 100.0, "hp_ports": 2, "hp_width_bits": 64, "ddr_peak_gbps": 1.6, "peak_bw_gbps": 1.6},
    "xc7a100t": {"aliases": ["arty-a7-100t"], "BRAM": 135, "fmax_mhz": 100.0, "hp_ports": 2, "hp_width_bits": 64, "ddr_peak_gbps": 1.6, "peak_bw_gbps": 1.6},
    "ice40up5k": {"aliases": [], "BRAM": 30, "fmax_mhz": 48.0, "hp_ports": 1, "hp_width_bits": 16, "ddr_peak_gbps": 0.1, "peak_bw_gbps": 0.1},
    "ecp5-85f": {"aliases": [], "BRAM": 208, "fmax_mhz": 100.0, "hp_ports": 2, "hp_width_bits": 64, "ddr_peak_gbps": 1.6, "peak_bw_gbps": 1.6},
}

ALIASES: dict[str, str] = {
    a: name for name, info in TARGET_PRESETS.items() for a in [name, *info["aliases"]]  # type: ignore[union-attr]
}


def resolve_target(name: str) -> tuple[str, dict[str, object]]:
    key = name.strip().lower()
    if key not in ALIASES:
        raise ValueError(f"Unknown target {name!r}. Valid: {', '.join(sorted(ALIASES))}")
    canon = ALIASES[key]
    return canon, TARGET_PRESETS[canon]


@dataclass
class TransferSpec:
    name: str
    total_bytes: int
    tile_bytes: int
    output_bytes: int = 0
    burst_len: int = 64
    data_width_bits: int = 64
    hp_ports_used: int = 1
    fmax_mhz: float | None = None
    compute_ms_per_tile: float = 0.0
    double_buffer: bool = True
    scatter_gather: bool = False
    sg_desc_bytes: int = 64
    sg_overhead_cycles: int = 18
    burst_cmd_cycles: int = 12
    base_addr: int = 0x10000000
    cache_flush: bool = True
    cache_bw_gbps: float = 2.0
    driver_overhead_us: float = 15.0
    bus_efficiency: float = 0.85


def load_transfer(path: Path) -> TransferSpec:
    if not path.exists():
        raise ValueError(f"Transfer spec not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Transfer spec must be a JSON object")
    total = int(raw["total_bytes"])
    tile = int(raw.get("tile_bytes", total))
    if total <= 0 or tile <= 0:
        raise ValueError("total_bytes and tile_bytes must be > 0")
    burst_len = int(raw.get("burst_len", 64))
    if not (1 <= burst_len <= 256):
        raise ValueError(f"AXI4 burst_len must be 1..256, got {burst_len}")
    width = int(raw.get("data_width_bits", 64))
    if width <= 0 or width % 8 != 0:
        raise ValueError(f"data_width_bits must be a positive multiple of 8, got {width}")
    return TransferSpec(
        name=str(raw.get("name", path.stem)),
        total_bytes=total,
        tile_bytes=min(tile, total),
        output_bytes=max(0, int(raw.get("output_bytes", 0))),
        burst_len=burst_len,
        data_width_bits=width,
        hp_ports_used=max(1, int(raw.get("hp_ports_used", 1))),
        fmax_mhz=float(raw["fmax_mhz"]) if raw.get("fmax_mhz") is not None else None,
        compute_ms_per_tile=max(0.0, float(raw.get("compute_ms_per_tile", 0.0))),
        double_buffer=bool(raw.get("double_buffer", True)),
        scatter_gather=bool(raw.get("scatter_gather", False)),
        sg_desc_bytes=max(32, int(raw.get("sg_desc_bytes", 64))),
        sg_overhead_cycles=max(0, int(raw.get("sg_overhead_cycles", 18))),
        burst_cmd_cycles=max(0, int(raw.get("burst_cmd_cycles", 12))),
        base_addr=int(str(raw.get("base_addr", "0x10000000")), 0),
        cache_flush=bool(raw.get("cache_flush", True)),
        cache_bw_gbps=max(0.1, float(raw.get("cache_bw_gbps", 2.0))),
        driver_overhead_us=max(0.0, float(raw.get("driver_overhead_us", 15.0))),
        bus_efficiency=min(1.0, max(0.05, float(raw.get("bus_efficiency", 0.85)))),
    )


def _count_4kb_splits(start_addr: int, length_bytes: int, max_burst_bytes: int) -> int:
    """Count AXI4 bursts needed when respecting both max_burst_bytes and 4KB boundaries."""
    pos = start_addr
    rem = length_bytes
    bursts = 0
    while rem > 0:
        page_rem = 4096 - (pos % 4096)
        chunk = min(rem, max_burst_bytes, page_rem)
        pos += chunk
        rem -= chunk
        bursts += 1
    return bursts


def _make_gantt(num_tiles: int, dma_ms: float, comp_ms: float, double_buffer: bool, width: int = 44) -> str:
    shown = min(num_tiles, 4)
    if shown <= 0 or (dma_ms + comp_ms) <= 0:
        return ""
    if double_buffer:
        # Ping-pong: T0 load, then overlapped load/comp, then final comp
        step = max(dma_ms, comp_ms)
        total = dma_ms + (shown - 1) * step + comp_ms
        def bar(start: float, dur: float, ch: str) -> str:
            s = int(round((start / total) * width))
            e = max(s + 1, int(round(((start + dur) / total) * width)))
            chars = ["."] * width
            for i in range(s, min(e, width)):
                chars[i] = ch
            return "".join(chars)
        dma_line = ["."] * width
        cmp_line = ["."] * width
        for i in range(shown):
            ds = i * step if i > 0 else 0.0
            cs = dma_ms + i * step
            for idx, c in enumerate(bar(ds, dma_ms, "D")):
                if c == "D":
                    dma_line[idx] = str(i)
            for idx, c in enumerate(bar(cs, comp_ms, "C")):
                if c == "C":
                    cmp_line[idx] = str(i)
        return f"  DMA  |{''.join(dma_line)}|\n  COMP |{''.join(cmp_line)}|"
    else:
        total = shown * (dma_ms + comp_ms)
        dma_line = ["."] * width
        cmp_line = ["."] * width
        t = 0.0
        for i in range(shown):
            s = int(round((t / total) * width))
            e = max(s + 1, int(round(((t + dma_ms) / total) * width)))
            for idx in range(s, min(e, width)):
                dma_line[idx] = str(i)
            t += dma_ms
            s = int(round((t / total) * width))
            e = max(s + 1, int(round(((t + comp_ms) / total) * width)))
            for idx in range(s, min(e, width)):
                cmp_line[idx] = str(i)
            t += comp_ms
        return f"  DMA  |{''.join(dma_line)}|\n  COMP |{''.join(cmp_line)}|"


def evaluate_transfer(spec: TransferSpec, target: str = "xc7z020") -> dict[str, Any]:
    canon, tspec = resolve_target(target)
    fmax = spec.fmax_mhz if spec.fmax_mhz is not None else float(tspec["fmax_mhz"])  # type: ignore[arg-type]
    max_hp_ports = int(tspec["hp_ports"])  # type: ignore[arg-type]
    ddr_peak = float(tspec["ddr_peak_gbps"])  # type: ignore[arg-type]
    bram_limit = int(tspec["BRAM"])  # type: ignore[arg-type]

    eff_ports = min(spec.hp_ports_used, max_hp_ports)
    beat_bytes = spec.data_width_bits / 8.0
    max_burst_bytes = spec.burst_len * int(beat_bytes)

    num_tiles = math.ceil(spec.total_bytes / spec.tile_bytes)
    out_tile = math.ceil(spec.output_bytes / num_tiles) if spec.output_bytes > 0 else 0

    in_bursts = _count_4kb_splits(spec.base_addr, spec.tile_bytes, max_burst_bytes)
    out_bursts = _count_4kb_splits(spec.base_addr + spec.total_bytes, out_tile, max_burst_bytes) if out_tile > 0 else 0
    total_bursts_per_tile = in_bursts + out_bursts
    naive_bursts_per_tile = math.ceil(spec.tile_bytes / max_burst_bytes) + (math.ceil(out_tile / max_burst_bytes) if out_tile > 0 else 0)
    boundary_splits = max(0, total_bursts_per_tile - naive_bursts_per_tile)

    raw_port_gbps = eff_ports * beat_bytes * fmax / 1000.0
    ceiling_gbps = min(raw_port_gbps, ddr_peak)
    eff_peak_gbps = ceiling_gbps * spec.bus_efficiency

    tile_bytes_total = spec.tile_bytes + out_tile
    beat_cycles = math.ceil(tile_bytes_total / (beat_bytes * eff_ports))
    cmd_cycles = total_bursts_per_tile * spec.burst_cmd_cycles
    sg_cycles = (spec.sg_overhead_cycles + math.ceil(spec.sg_desc_bytes / beat_bytes)) if spec.scatter_gather else 0
    dma_cycles_per_tile = (beat_cycles / spec.bus_efficiency) + cmd_cycles + sg_cycles
    dma_ms_per_tile = (dma_cycles_per_tile / (fmax * 1e6)) * 1000.0

    # Clamp against DDR ceiling
    min_ddr_ms = (tile_bytes_total / (ddr_peak * 1e9)) * 1000.0
    dma_ms_per_tile = max(dma_ms_per_tile, min_ddr_ms)

    comp_ms = spec.compute_ms_per_tile
    if spec.double_buffer and comp_ms > 0 and num_tiles > 1:
        # Pipeline fill + steady state + drain
        steady_ms = max(dma_ms_per_tile, comp_ms)
        exec_ms = dma_ms_per_tile + (num_tiles - 1) * steady_ms + comp_ms
        overlap_saved_ms = max(0.0, num_tiles * (dma_ms_per_tile + comp_ms) - exec_ms)
        bubble_ratio = abs(dma_ms_per_tile - comp_ms) / steady_ms if steady_ms > 0 else 0.0
    else:
        exec_ms = num_tiles * (dma_ms_per_tile + comp_ms)
        overlap_saved_ms = 0.0
        bubble_ratio = 1.0 if comp_ms > 0 else 0.0

    cache_ms = ((spec.total_bytes + spec.output_bytes) / (spec.cache_bw_gbps * 1e9)) * 1000.0 if spec.cache_flush else 0.0
    driver_ms = spec.driver_overhead_us / 1000.0
    total_ms = exec_ms + cache_ms + driver_ms

    total_xfer_bytes = spec.total_bytes + spec.output_bytes
    effective_gbps = (total_xfer_bytes / 1e9) / (total_ms / 1000.0) if total_ms > 0 else 0.0
    dma_only_gbps = (total_xfer_bytes / 1e9) / ((num_tiles * dma_ms_per_tile) / 1000.0) if dma_ms_per_tile > 0 else 0.0
    bw_eff_pct = round(min(100.0, (dma_only_gbps / ceiling_gbps) * 100.0), 2) if ceiling_gbps > 0 else 0.0

    # Estimate BRAM36 buffer footprint (36Kb = 4608 bytes nominal, 4096 bytes data usable)
    buf_mult = 2 if spec.double_buffer else 1
    buf_bytes = tile_bytes_total * buf_mult
    est_bram36 = math.ceil(buf_bytes / 4096.0)

    findings: list[dict[str, str]] = []
    if spec.hp_ports_used > max_hp_ports:
        findings.append(
            {
                "severity": "WARNING",
                "code": "DMA_PORT_CLAMPED",
                "message": f"Requested {spec.hp_ports_used} HP ports > {canon} max ({max_hp_ports}); clamped to {max_hp_ports}.",
                "location": spec.name,
            }
        )
    if boundary_splits > 0:
        findings.append(
            {
                "severity": "INFO",
                "code": "DMA_4KB_SPLIT",
                "message": f"4KB AXI boundary splits add {boundary_splits} extra burst(s) per tile.",
                "location": spec.name,
            }
        )
    if spec.burst_len < 16:
        findings.append(
            {
                "severity": "WARNING",
                "code": "DMA_SHORT_BURST",
                "message": f"Short burst_len={spec.burst_len} limits AXI efficiency ({bw_eff_pct}%).",
                "location": spec.name,
            }
        )
    if spec.base_addr % 64 != 0:
        findings.append(
            {
                "severity": "WARNING",
                "code": "DMA_UNALIGNED_BASE",
                "message": f"Base address {hex(spec.base_addr)} is not 64-byte cacheline aligned.",
                "location": spec.name,
            }
        )
    if est_bram36 > bram_limit:
        findings.append(
            {
                "severity": "ERROR",
                "code": "DMA_BRAM_OVERFLOW",
                "message": f"Tile buffer requires ~{est_bram36} BRAM36 > {canon} limit ({bram_limit}).",
                "location": spec.name,
            }
        )

    bottleneck = "dma-bound" if (comp_ms <= 0 or dma_ms_per_tile > comp_ms * 1.1) else (
        "compute-bound" if comp_ms > dma_ms_per_tile * 1.1 else "balanced"
    )
    has_err = any(f["severity"] == "ERROR" for f in findings)
    has_warn = any(f["severity"] == "WARNING" for f in findings)
    status = "fail" if has_err else ("warn" if has_warn else "pass")

    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "dma-budget",
        "command": "analyze",
        "status": status,
        "target": canon,
        "inputs": {
            "name": spec.name,
            "total_bytes": spec.total_bytes,
            "output_bytes": spec.output_bytes,
            "tile_bytes": spec.tile_bytes,
            "burst_len": spec.burst_len,
            "data_width_bits": spec.data_width_bits,
            "hp_ports_used": eff_ports,
            "fmax_mhz": fmax,
            "double_buffer": spec.double_buffer,
        },
        "metrics": {
            "num_tiles": num_tiles,
            "bursts_per_tile": total_bursts_per_tile,
            "boundary_splits_per_tile": boundary_splits,
            "dma_ms_per_tile": round(dma_ms_per_tile, 4),
            "compute_ms_per_tile": round(comp_ms, 4),
            "cache_ms": round(cache_ms, 4),
            "driver_ms": round(driver_ms, 4),
            "overlap_saved_ms": round(overlap_saved_ms, 4),
            "total_latency_ms": round(total_ms, 4),
            "dma_only_gbps": round(dma_only_gbps, 4),
            "effective_gbps": round(effective_gbps, 4),
            "ceiling_gbps": round(ceiling_gbps, 4),
            "bw_efficiency_pct": bw_eff_pct,
            "bubble_ratio": round(bubble_ratio, 3),
            "bottleneck": bottleneck,
            "est_bram36": est_bram36,
            "bram36_limit": bram_limit,
            "gantt": _make_gantt(num_tiles, dma_ms_per_tile, comp_ms, spec.double_buffer),
        },
        "findings": findings,
        "artifacts": [],
    }


def sweep_transfer(
    spec: TransferSpec,
    tiles_kb: list[int],
    bursts: list[int],
    target: str = "xc7z020",
) -> dict[str, Any]:
    points: list[dict[str, Any]] = []
    for t_kb in tiles_kb:
        t_bytes = min(spec.total_bytes, t_kb * 1024)
        for bl in bursts:
            if not (1 <= bl <= 256):
                continue
            cand_spec = TransferSpec(
                **{
                    **spec.__dict__,
                    "tile_bytes": t_bytes,
                    "burst_len": bl,
                    "compute_ms_per_tile": spec.compute_ms_per_tile * (t_bytes / spec.tile_bytes),
                }
            )
            res = evaluate_transfer(cand_spec, target=target)
            m = res["metrics"]
            fits = m["est_bram36"] <= m["bram36_limit"]
            points.append(
                {
                    "tile_kb": t_kb,
                    "burst_len": bl,
                    "total_latency_ms": m["total_latency_ms"],
                    "dma_only_gbps": m["dma_only_gbps"],
                    "bw_efficiency_pct": m["bw_efficiency_pct"],
                    "est_bram36": m["est_bram36"],
                    "fits_bram": fits,
                }
            )

    # Pareto frontier: minimize latency and BRAM among points that fit
    feasible = [p for p in points if p["fits_bram"]]
    pareto: list[dict[str, Any]] = []
    for p in feasible:
        dominated = any(
            q is not p
            and q["total_latency_ms"] <= p["total_latency_ms"]
            and q["est_bram36"] <= p["est_bram36"]
            and (q["total_latency_ms"] < p["total_latency_ms"] or q["est_bram36"] < p["est_bram36"])
            for q in feasible
        )
        if not dominated:
            pareto.append(p)
    pareto.sort(key=lambda p: (p["total_latency_ms"], p["est_bram36"]))
    best = pareto[0] if pareto else (min(points, key=lambda p: p["total_latency_ms"]) if points else None)

    canon, _ = resolve_target(target)
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "dma-budget",
        "command": "sweep",
        "status": "pass" if feasible else "warn",
        "target": canon,
        "inputs": {"name": spec.name, "tiles_kb": tiles_kb, "bursts": bursts},
        "metrics": {
            "point_count": len(points),
            "feasible_count": len(feasible),
            "best": best,
            "pareto": pareto,
            "points": points,
        },
        "findings": [],
        "artifacts": [],
    }


def compare_dma(base_path: Path, cand_path: Path, *, max_increase_pct: float = 10.0) -> dict[str, Any]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))
    bl = float(base["metrics"]["total_latency_ms"])
    cl = float(cand["metrics"]["total_latency_ms"])
    pct = round(((cl - bl) / bl) * 100.0, 2) if bl > 0 else 0.0
    regressed = pct > max_increase_pct
    findings = []
    if regressed:
        findings.append(
            {
                "severity": "ERROR",
                "code": "DMA_LATENCY_REGRESSION",
                "message": f"Latency increased {bl} ms -> {cl} ms (+{pct}% > {max_increase_pct}%).",
                "location": cand_path.name,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": "dma-budget",
        "command": "compare",
        "status": "fail" if regressed else "pass",
        "target": str(cand.get("target", "xc7z020")),
        "inputs": {"baseline": base_path.as_posix(), "candidate": cand_path.as_posix(), "max_latency_increase_pct": max_increase_pct},
        "metrics": {"baseline_ms": bl, "candidate_ms": cl, "delta_pct": pct, "regressed": regressed},
        "findings": findings,
        "artifacts": [],
    }
