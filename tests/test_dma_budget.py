"""Unit tests for dma-budget."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from dma_budget.cli import main
from dma_budget.model import evaluate_transfer, load_transfer, sweep_transfer

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class TestDmaBudget(unittest.TestCase):
    def test_pynq_z2_double_buffer_overlap(self) -> None:
        spec = load_transfer(EXAMPLES / "cnn_dma_pynq_z2.json")
        res = evaluate_transfer(spec, target="pynq-z2")
        self.assertEqual(res["target"], "xc7z020")
        self.assertGreater(res["metrics"]["overlap_saved_ms"], 0.0)
        self.assertIn("DMA", res["metrics"]["gantt"])

    def test_short_burst_and_4kb_split_warnings(self) -> None:
        spec = load_transfer(EXAMPLES / "stream_burst.json")
        res = evaluate_transfer(spec, target="xc7z020")
        codes = {f["code"] for f in res["findings"]}
        self.assertIn("DMA_SHORT_BURST", codes)
        self.assertIn("DMA_4KB_SPLIT", codes)
        self.assertIn("DMA_UNALIGNED_BASE", codes)

    def test_sweep_pareto(self) -> None:
        spec = load_transfer(EXAMPLES / "cnn_dma_pynq_z2.json")
        res = sweep_transfer(spec, [32, 64, 128], [16, 64, 256], target="xc7z020")
        self.assertGreater(res["metrics"]["feasible_count"], 0)
        self.assertIsNotNone(res["metrics"]["best"])

    def test_compare_exit_code_2(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            b = Path(tmp) / "b.json"
            c = Path(tmp) / "c.json"
            b.write_text(json.dumps({"target": "xc7z020", "metrics": {"total_latency_ms": 1.0}}), encoding="utf-8")
            c.write_text(json.dumps({"target": "xc7z020", "metrics": {"total_latency_ms": 1.5}}), encoding="utf-8")
            self.assertEqual(main(["compare", str(b), str(c), "--max-latency-increase-pct", "10", "--strict"]), 2)


if __name__ == "__main__":
    unittest.main()
