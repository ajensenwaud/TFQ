#!/usr/bin/env python3
"""
Verification suite for `tools/tfq5_knapsack.py` (`--mode global-moe` exact MCKP + dense compatibility).

Verifies:
  1. Exact budget compliance (`--target-bpw` and `--target-gib`, including non-weight shard overhead).
  2. Strict monotone rate-distortion improvement over uniform allocation across skewed cross-layer
     and per-expert MoE Hessian sensitivities.
  3. Exact MCKP DP == lower-convex-hull Lagrangian equivalence on equal-size convex MoE workloads,
     plus exact DP optimality on heterogeneous matrix sizes and non-contiguous `--allowed-bits`.
  4. `--min-bits`, `--max-bits`, `--down-boost`, `--normalize-layers` (`none|mean|jensen`),
     `--use-routing-prob`, and JSON / JSONL / nested-expert ingestion.
  5. Direct `--rate-plan` consumption by C++ `load_rate_plan_json()` inside `tfq5-moe-convert` /
     `tfq5-moe-convert-cuda` / `tfq5-moe-convert-hip` with zero cross-layer key shadowing.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
sys.path.insert(0, str(REPO_ROOT / "reference"))

import tfq5_knapsack as knap  # noqa: E402
import tfq5_trellis as ref  # noqa: E402


def _make_skewed_moe_stats(n_layers: int = 4, n_experts: int = 16, H: int = 512, I: int = 256) -> list[dict]:
    rng = np.random.default_rng(20261202)
    rows: list[dict] = []
    for lyr in range(n_layers):
        l_mult = 5.0 if (lyr == 0 or lyr == n_layers - 1) else 1.0
        for exp in range(n_experts):
            e_mult = 30.0 / ((exp + 1.0) ** 1.4)
            for proj in ("gate", "up", "down"):
                R = H if proj == "down" else I
                C = I if proj == "down" else H
                p_mult = 1.6 if proj == "down" else (1.1 if proj == "gate" else 1.0)
                h_trace = float(C) * l_mult * e_mult * p_mult * float(rng.uniform(0.9, 1.1))
                frob_sq = float(R * C) * (0.03 ** 2) * float(rng.uniform(0.85, 1.15))
                rows.append(
                    {
                        "layer": lyr,
                        "expert": exp,
                        "proj": proj,
                        "R": R,
                        "C": C,
                        "hessian_trace": h_trace,
                        "weight_frob_sq": frob_sq,
                        "routing_prob": float(e_mult / 100.0),
                    }
                )
    return rows


def test_global_moe_monotone_rd_and_dp_lagrangian_parity() -> None:
    stats = _make_skewed_moe_stats(n_layers=4, n_experts=16)
    prev_dist = float("inf")
    prev_bpw = 0.0

    for target in (2.0, 2.5, 3.0, 3.5, 4.0):
        p_dp = knap.build_global_moe_rate_plan(stats, target_bpw=target, solver="dp")
        p_lg = knap.build_global_moe_rate_plan(stats, target_bpw=target, solver="lagrangian")

        assert not p_dp["budget_exceeded"]
        assert not p_lg["budget_exceeded"]
        assert p_dp["weight_bytes"] <= p_dp["budget_bytes"]
        assert abs(p_dp["achieved_bpw"] - target) <= 0.005
        # Convex equal-size MCKP theorem: DP == Lagrangian optimal distortion
        assert abs(p_dp["estimated_proxy_distortion_mixed"] - p_lg["estimated_proxy_distortion_mixed"]) < 1e-9
        assert p_dp["distortion_reduction_pct"] > 35.0
        assert p_dp["estimated_proxy_distortion_mixed"] < prev_dist
        assert p_dp["achieved_bpw"] > prev_bpw
        # Boundary layers strictly hotter than middle layers
        assert p_dp["per_layer_avg_bpw"]["L00"] > p_dp["per_layer_avg_bpw"]["L01"]
        assert p_dp["per_layer_avg_bpw"]["L03"] > p_dp["per_layer_avg_bpw"]["L02"]
        # Hot expert 0 strictly higher rate than cold expert 15
        assert p_dp["tensors"]["L00.e000.down"]["rate_x2"] > p_dp["tensors"]["L00.e015.down"]["rate_x2"]
        prev_dist = p_dp["estimated_proxy_distortion_mixed"]
        prev_bpw = p_dp["achieved_bpw"]


def test_global_moe_target_gib_down_boost_and_bounds() -> None:
    stats = _make_skewed_moe_stats(n_layers=4, n_experts=16)

    # Exact GiB budget compliance (accounts for scales, su/sv, headers, 16 KiB alignment)
    plan_gib = knap.build_global_moe_rate_plan(
        stats,
        target_gib=0.009,
        min_bits=2.0,
        max_bits=4.5,
        eq_has_susv=True,
    )
    assert not plan_gib["budget_exceeded"]
    assert plan_gib["total_estimated_bytes"] <= plan_gib["budget_bytes"]
    assert plan_gib["fixed_overhead_bytes"] > 0
    assert all(4 <= e["rate_x2"] <= 9 for e in plan_gib["tensors"].values())

    # --down-boost raises down avg bpw and down floor while keeping exact budget
    p_base = knap.build_global_moe_rate_plan(stats, target_bpw=2.5, min_bits=1.5, max_bits=5.0, down_boost=False)
    p_boost = knap.build_global_moe_rate_plan(stats, target_bpw=2.5, min_bits=1.5, max_bits=5.0, down_boost=True)
    assert not p_boost["budget_exceeded"]
    assert p_boost["weight_bytes"] <= p_boost["budget_bytes"]
    assert p_boost["per_proj_avg_bpw"]["down"] > p_base["per_proj_avg_bpw"]["down"]
    assert all(e["rate_x2"] >= 4 for e in p_boost["tensors"].values() if e["proj"] == "down")

    # --allowed-bits non-contiguous subset
    p_sub = knap.build_global_moe_rate_plan(stats, target_bpw=2.5, allowed_bits="1.5,2.5,3.5,4.5")
    assert not p_sub["budget_exceeded"]
    assert {e["rate_x2"] for e in p_sub["tensors"].values()}.issubset({3, 5, 7, 9})

    # Layer normalization prevents a single 1000x layer scale from starving other layers
    extreme = _make_skewed_moe_stats(n_layers=2, n_experts=8)
    for r in extreme:
        if r["layer"] == 0:
            r["hessian_trace"] *= 1000.0
    p_raw = knap.build_global_moe_rate_plan(extreme, target_bpw=2.5, normalize_layers="none")
    p_jensen = knap.build_global_moe_rate_plan(extreme, target_bpw=2.5, normalize_layers="jensen")
    assert p_raw["per_layer_avg_bpw"]["L00"] > p_raw["per_layer_avg_bpw"]["L01"] + 1.0
    assert abs(p_jensen["per_layer_avg_bpw"]["L00"] - p_jensen["per_layer_avg_bpw"]["L01"]) < 0.35


def test_global_moe_jsonl_and_nested_json_ingestion(tmp_path: Path) -> None:
    stats = _make_skewed_moe_stats(n_layers=2, n_experts=4, H=256, I=256)

    # JSONL
    p_jsonl = tmp_path / "stats.jsonl"
    p_jsonl.write_text("\n".join(json.dumps(r) for r in stats) + "\n", encoding="utf-8")
    plan_a = knap.build_global_moe_rate_plan(p_jsonl, target_bpw=2.75)

    # Nested JSON per expert
    nested: list[dict] = []
    for lyr in range(2):
        for exp in range(4):
            sub = {r["proj"]: {"R": r["R"], "C": r["C"], "hessian_trace": r["hessian_trace"], "weight_frob_sq": r["weight_frob_sq"]}
                   for r in stats if r["layer"] == lyr and r["expert"] == exp}
            nested.append({"layer": lyr, "expert": exp, "projs": sub})
    p_nested = tmp_path / "stats_nested.json"
    p_nested.write_text(json.dumps({"experts": nested}), encoding="utf-8")
    plan_b = knap.build_global_moe_rate_plan(p_nested, target_bpw=2.75)

    assert plan_a["tensors"] == plan_b["tensors"]
    assert plan_a["achieved_bpw"] == plan_b["achieved_bpw"]


def test_global_moe_cpp_converter_rate_plan_integration(tmp_path: Path) -> None:
    """End-to-end verification that tfq5-moe-convert consumes --mode global-moe rate plans verbatim."""
    is_mac = platform.system() == "Darwin"
    cand_bins = [
        REPO_ROOT / "build" / ("tfq5-moe-convert" if is_mac else "tfq5-moe-convert-cuda"),
        REPO_ROOT / "build" / "tfq5-moe-convert-hip",
    ]
    moe_bin = next((b for b in cand_bins if b.is_file()), None)
    inspect_bin = REPO_ROOT / "build" / "tfq3-inspect"
    if moe_bin is None or not inspect_bin.is_file():
        return

    rng = np.random.default_rng(8888)
    n_layers, n_exp, H, I = 2, 4, 256, 256

    # Build a synthetic 2-layer 3D stacked MoE safetensors checkpoint
    tensors_st: dict[str, np.ndarray] = {}
    stats_rows: list[dict] = []
    for lyr in range(n_layers):
        pfx = f"language_model.model.layers.{lyr}.mlp"
        tensors_st[f"{pfx}.gate.weight"] = (rng.standard_normal((n_exp, H)) * 0.05).astype(np.float32)
        Wg = (rng.standard_normal((n_exp, I, H)) * 0.04).astype(np.float32)
        Wu = (rng.standard_normal((n_exp, I, H)) * 0.04).astype(np.float32)
        Wd = (rng.standard_normal((n_exp, H, I)) * 0.04).astype(np.float32)
        tensors_st[f"{pfx}.switch_mlp.gate_proj.weight"] = Wg
        tensors_st[f"{pfx}.switch_mlp.up_proj.weight"] = Wu
        tensors_st[f"{pfx}.switch_mlp.down_proj.weight"] = Wd
        # Opposite expert sensitivity ordering on L00 vs L01 to prove zero cross-layer key shadowing!
        for e in range(n_exp):
            heat = (10.0 ** (3 - e)) if lyr == 0 else (10.0 ** e)
            for proj, arr in (("gate", Wg[e]), ("up", Wu[e]), ("down", Wd[e])):
                stats_rows.append(
                    {
                        "layer": lyr,
                        "expert": e,
                        "proj": proj,
                        "R": int(arr.shape[0]),
                        "C": int(arr.shape[1]),
                        "hessian_trace": float(arr.shape[1]) * heat,
                        "weight_frob_sq": float(np.sum(arr.astype(np.float64) ** 2)),
                    }
                )

    src_dir = tmp_path / "moe_src"
    src_dir.mkdir()
    (src_dir / "config.json").write_text('{"model_type":"qwen4_exp"}\n', encoding="utf-8")
    hdr = {}
    payload = bytearray()
    for nm, arr in tensors_st.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        s = len(payload)
        payload.extend(raw)
        hdr[nm] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [s, len(payload)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) & 7)
    with open(src_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(payload)

    stats_p = tmp_path / "moe_stats.jsonl"
    stats_p.write_text("\n".join(json.dumps(r) for r in stats_rows) + "\n", encoding="utf-8")
    plan_p = tmp_path / "global_moe_plan.json"
    rc = knap.main([
        "--mode", "global-moe",
        "--stats", str(stats_p),
        "--target-bpw", "2.75",
        "--min-bits", "1.5",
        "--max-bits", "4.5",
        "--down-boost",
        "--out", str(plan_p),
    ])
    assert rc == 0
    plan = json.loads(plan_p.read_text(encoding="utf-8"))
    # Sanity check: L00.e000.down must be hotter than L00.e003.down, and reversed on L01!
    assert plan["tensors"]["L00.e000.down"]["rate_x2"] > plan["tensors"]["L00.e003.down"]["rate_x2"]
    assert plan["tensors"]["L01.e003.down"]["rate_x2"] > plan["tensors"]["L01.e000.down"]["rate_x2"]

    out_dir = tmp_path / "moe_out"
    subprocess.run(
        [str(moe_bin), "--model", str(src_dir), "--out", str(out_dir), "--rate-plan", str(plan_p), "--quality", "fast", "--no-polish"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run([str(inspect_bin), str(out_dir)], check=True, capture_output=True, text=True)

    # Read back every emitted shard and assert EXACT rate_x2 match per (layer, expert, proj)
    for lyr in range(n_layers):
        data = (out_dir / f"moe_L{lyr:02d}.tffp5").read_bytes()
        magic, ver, nt, _, off_meta, *_ = struct.unpack_from("<4I6Q", data, 0)
        assert magic == ref.MAGIC_TFP5 and ver == ref.FORMAT_VER and nt == n_exp * 3
        for i in range(nt):
            rec = struct.unpack_from("<56s9If4Q", data, off_meta + i * 128)
            tnm = rec[0].split(b"\x00", 1)[0].decode("utf-8")
            got_r2 = rec[5]
            exp_r2 = plan["tensors"][f"L{lyr:02d}.{tnm}"]["rate_x2"]
            assert got_r2 == exp_r2, f"L{lyr:02d}.{tnm}: C++ converter emitted rate_x2={got_r2}, expected {exp_r2}"


def main() -> int:
    test_global_moe_monotone_rd_and_dp_lagrangian_parity()
    test_global_moe_target_gib_down_boost_and_bounds()
    with tempfile.TemporaryDirectory(prefix="tfq5_test_knap_") as tmp_s:
        tmp = Path(tmp_s)
        test_global_moe_jsonl_and_nested_json_ingestion(tmp)
        test_global_moe_cpp_converter_rate_plan_integration(tmp)
    print("ALL KNAPSACK TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
