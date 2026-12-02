#!/usr/bin/env python3
"""
TFQ5 Hessian-KL Sensitivity 0.5 bpw Marginal-Utility Knapsack Allocator (`tfq5_knapsack.py`).

Unlike coarse integer-bit quantizers restricted to `{2, 3, 4}` bpw, TFQ5 spans an 8-point
`0.5 bpw` ladder (`rate_x2 in {3, 4, 5, 6, 7, 8, 9, 10}` -> `1.5..5.0 bpw`) and supports
per-128-output-row-block mixed widths (`FLAG_PER_ROWBLK_RATE`) with zero warp divergence.

Given a safetensors model directory/file and optional `tfq_hessian_v1` calibration Hessians:
  1. Computes exact sensitivity per 128-row-block (or per tensor):
       - With Hessian:    S[br] = sum_{r in br} sum_c H[c, c] * W[r, c]^2
                          (or `(trace(H)/C) * ||W[br]||_F^2` with `--hessian-mode trace`)
       - Data-free:       S[br] = role_weight * boundary_mult * ||W[br]||_F^2
  2. Solves the exact convex greedy marginal-distortion-per-bit knapsack over
     `D(r) = 0.140 * 2^(-(r - 3))` (`r in [min_rate_x2..max_rate_x2]`) to hit either
     `--target-bpw <f>` or `--target-gib <f>`.
  3. Emits `tfq5_rate_plan.json` (`schema: "tfq5-rate-plan-v1"`) consumed directly by
     `tfq5-convert`, `tfq5-convert-cuda`, `tfq5-moe-convert`, and `tfq5-moe-convert-cuda`.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, Optional

import numpy as np

SCHEMA_VERSION = "tfq5-rate-plan-v1"
VALID_RATES_X2 = (3, 4, 5, 6, 7, 8, 9, 10)
ALIGN_16K = 16384

_LAYER_IDX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")

_ROLE_SENSITIVITY = {
    "head": 1.65,
    "embed": 1.60,
    "attn": 1.45,
    "down": 1.30,
    "gate": 1.05,
    "up": 1.00,
    "mlp": 1.10,
    "moe": 1.05,
    "other": 1.10,
}


def distortion_curve(rate_x2: int) -> float:
    """Calibrated TFQ5 unit-variance MSE distortion curve `D(r) = 0.140 * 2^(-(r - 3))`."""
    return 0.140 * (2.0 ** (-(int(rate_x2) - 3)))


def parse_bits_to_rate_x2(val: float | str) -> int:
    f = float(val)
    r2 = int(round(f * 2.0))
    if r2 not in VALID_RATES_X2 or abs(f * 2.0 - r2) > 1e-4:
        raise ValueError(f"Unsupported TFQ5 rate {val!r}; valid values are 1.5..5.0 in 0.5 steps")
    return r2


def make_tfp5_name(weight_name: str) -> str:
    s = weight_name
    if s.endswith(".weight"):
        s = s[:-7]
    if len(s) >= 56:
        s = s[-55:]
    return s


def _classify_role_and_layer(name: str) -> tuple[Optional[int], str]:
    m = _LAYER_IDX_RE.search(name)
    layer_idx = int(m.group(1)) if m else None
    low = name.lower()
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "weight" and "." in name:
        leaf = name.rsplit(".", 2)[-2]

    if "lm_head" in low:
        role = "head"
    elif "embed_tokens" in low or "wte" in low or "tok_embeddings" in low:
        role = "embed"
    elif any(k in low for k in ("self_attn", "attention", ".attn.", "q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj")):
        role = "attn"
    elif "down_proj" in low or leaf in ("w2", "down"):
        role = "down"
    elif "gate_proj" in low or leaf in ("w1", "gate"):
        role = "gate"
    elif "up_proj" in low or leaf in ("w3", "up"):
        role = "up"
    elif "experts" in low or "moe" in low:
        role = "moe"
    elif "mlp" in low:
        role = "mlp"
    else:
        role = "other"
    return layer_idx, role


def _is_quantizable_weight(
    name: str,
    shape: list[int],
    dtype: str,
    *,
    quantize_embed: bool = False,
    quantize_head: bool = False,
    quantize_vision: bool = False,
) -> bool:
    """Matches `src/converters/generic/planner.hpp` selection rules."""
    if len(shape) != 2:
        return False
    if dtype not in ("F32", "F16", "BF16", "F64"):
        return False
    r, c = int(shape[0]), int(shape[1])
    if r < 64 or c < 64:
        return False
    low = name.lower()
    if any(k in low for k in ("norm", "bias", "scale", "inv_freq", "rotary")):
        return False
    if not quantize_embed and any(k in low for k in ("embed_tokens", "tok_embeddings", "word_embeddings", "wte", "wpe")):
        return False
    if not quantize_head and ("lm_head" in low or low == "output.weight"):
        return False
    if not quantize_vision and any(k in low for k in ("vision", "visual", "image_", "patch_embed", "mm_projector")):
        return False
    # Skip tiny MoE router gates (typically [n_experts, hidden] where n_experts <= 512 and name ends with .gate.weight)
    if (low.endswith(".mlp.gate.weight") or low.endswith(".block_sparse_moe.gate.weight")) and r <= 512:
        return False
    return True


def _open_safetensors_index(path: str | os.PathLike[str]) -> dict[str, tuple[Path, dict[str, Any], int]]:
    """
    Index all tensors across a single `.safetensors` file or a directory of shards.
    Returns `{tensor_name: (shard_path, meta_dict, data_start_offset)}`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Safetensors path not found: {path}")

    shard_files: list[Path] = []
    if p.is_file():
        shard_files = [p]
    else:
        for idx_nm in ("model.safetensors.index.json", "hessians.safetensors.index.json"):
            idx_p = p / idx_nm
            if idx_p.is_file():
                idx = json.loads(idx_p.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map") or {}
                seen: set[str] = set()
                for fn in wmap.values():
                    if fn not in seen:
                        seen.add(fn)
                        shard_files.append(p / fn)
                if shard_files:
                    break
        if not shard_files:
            shard_files = sorted(p.glob("*.safetensors"))

    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found under {path}")

    index: dict[str, tuple[Path, dict[str, Any], int]] = {}
    for sf in shard_files:
        with open(sf, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_start = 8 + hdr_len
            for k, v in hdr.items():
                if k == "__metadata__":
                    continue
                index[k] = (sf, v, data_start)
    return index


def _read_safetensor_f32(
    entry: tuple[Path, dict[str, Any], int],
    *,
    row_slice: Optional[tuple[int, int]] = None,
) -> np.ndarray:
    """Read a safetensor (or contiguous row slice of a 2D tensor) into float32 numpy array."""
    sf, meta, data_start = entry
    dtype = str(meta["dtype"])
    shape = [int(x) for x in meta["shape"]]
    off0, off1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])

    itemsize = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}.get(dtype)
    if itemsize is None:
        raise ValueError(f"Unsupported safetensor dtype {dtype!r}")

    if row_slice is not None:
        assert len(shape) == 2
        r0, r1 = row_slice
        c = shape[1]
        byte_off = data_start + off0 + r0 * c * itemsize
        byte_len = (r1 - r0) * c * itemsize
        out_shape = (r1 - r0, c)
    else:
        byte_off = data_start + off0
        byte_len = off1 - off0
        out_shape = tuple(shape)

    with open(sf, "rb") as f:
        f.seek(byte_off)
        raw = f.read(byte_len)

    if dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(out_shape).copy()
    elif dtype == "F64":
        arr = np.frombuffer(raw, dtype="<f8").reshape(out_shape).astype(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").reshape(out_shape).astype(np.float32)
    elif dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(out_shape)
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32)
    else:
        raise ValueError(f"Unsupported dtype {dtype}")
    return arr


def _resolve_hessian_key(
    h_index: dict[str, tuple[Path, dict[str, Any], int]],
    weight_name: str,
) -> Optional[str]:
    """Exact match to `HessianStore::resolve_key` in `tfq5-convert`."""
    if weight_name in h_index:
        return weight_name
    base = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
    if base in h_index:
        return base
    if (base + ".weight") in h_index:
        return base + ".weight"
    for suf in (".gate_proj", ".up_proj", ".gate", ".up"):
        if base.endswith(suf):
            pfx = base[: -len(suf)]
            if (pfx + ".gate_up") in h_index:
                return pfx + ".gate_up"
            if "." in pfx:
                epfx = pfx.rsplit(".", 1)[0]
                if (epfx + ".gate_up") in h_index:
                    return epfx + ".gate_up"
                if (epfx + ".w13") in h_index:
                    return epfx + ".w13"
    return None


def _load_hessian_diag(
    h_index: dict[str, tuple[Path, dict[str, Any], int]],
    key: str,
    orig_C: int,
) -> Optional[np.ndarray]:
    """Extract positive diagonal `[orig_C]` of Hessian `H` (supports 2D `[C,C]` or 1D `[C]`)."""
    entry = h_index.get(key)
    if entry is None:
        return None
    meta = entry[1]
    shape = [int(x) for x in meta["shape"]]
    if len(shape) == 1 and shape[0] == orig_C:
        d = _read_safetensor_f32(entry).astype(np.float64)
        return np.maximum(d, 0.0)
    if len(shape) == 2 and shape[0] == orig_C and shape[1] == orig_C:
        # Read diagonal efficiently without materializing huge NxN matrices if possible
        sf, m, data_start = entry
        dtype = str(m["dtype"])
        off0 = int(m["data_offsets"][0])
        itemsize = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}[dtype]
        if orig_C <= 4096:
            mat = _read_safetensor_f32(entry)
            d = np.diag(mat).astype(np.float64)
            return np.maximum(d, 0.0)
        diag_vals = np.empty(orig_C, dtype=np.float64)
        with open(sf, "rb") as f:
            for c in range(orig_C):
                f.seek(data_start + off0 + (c * orig_C + c) * itemsize)
                raw = f.read(itemsize)
                if dtype == "F32":
                    v = struct.unpack("<f", raw)[0]
                elif dtype == "F64":
                    v = struct.unpack("<d", raw)[0]
                elif dtype == "F16":
                    v = float(np.frombuffer(raw, dtype="<f2")[0])
                else:
                    u16 = struct.unpack("<H", raw)[0]
                    v = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
                diag_vals[c] = max(0.0, float(v))
        return diag_vals
    return None


def solve_knapsack_units(
    units: list[dict[str, Any]],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    min_rate_x2: int = 3,
    max_rate_x2: int = 10,
    fixed_overhead_bytes: int = 0,
) -> tuple[list[int], dict[str, Any]]:
    """
    Exact greedy marginal-distortion-per-bit knapsack over `rate_x2 in [min_rate_x2..max_rate_x2]`.

    Each item in `units` must contain:
      - `id`: deterministic tie-break string
      - `sensitivity`: float >= 0 (Hessian-KL or role-weighted squared Frobenius energy)
      - `pad_elems`: int (`R_unit * C_unit`, multiple of 128*128)
      - `orig_elems`: int (`orig_R_unit * orig_C_unit`)
      - optional `min_rate_x2`, `max_rate_x2` per-unit clamps

    Because `D(r) = 0.140 * 2^(-(r - 3))` is strictly convex (`D(r) - D(r+1)` halves each step)
    and each `+1` increment in `rate_x2` adds `0.5 * pad_elems` bits = `pad_elems / 16` bytes,
    greedy selection by `sensitivity * (D(r) - D(r+1)) / step_bytes` is globally optimal.
    """
    if not units:
        raise ValueError("No units provided to knapsack solver")
    if target_bpw is None and target_gib is None:
        raise ValueError("Either target_bpw or target_gib must be specified")
    if min_rate_x2 not in VALID_RATES_X2 or max_rate_x2 not in VALID_RATES_X2 or min_rate_x2 > max_rate_x2:
        raise ValueError(f"Invalid rate bounds: [{min_rate_x2}, {max_rate_x2}]")

    n = len(units)
    rates = []
    u_max = []
    step_bytes = []
    tot_pad_elems = 0
    tot_orig_elems = 0
    cur_bytes = int(fixed_overhead_bytes)

    for u in units:
        lo = max(min_rate_x2, int(u.get("min_rate_x2", min_rate_x2)))
        hi = min(max_rate_x2, int(u.get("max_rate_x2", max_rate_x2)))
        lo = min(lo, hi)
        pe = int(u["pad_elems"])
        oe = int(u.get("orig_elems", pe))
        assert (pe % 16384) == 0, f"pad_elems={pe} must be a multiple of 128*128"
        # +1 rate_x2 = +0.5 bpw = (pe / 16384) * 256 * 4 = pe // 16 bytes
        sb = pe // 16
        rates.append(lo)
        u_max.append(hi)
        step_bytes.append(sb)
        cur_bytes += sb * lo
        tot_pad_elems += pe
        tot_orig_elems += oe

    if target_gib is not None:
        budget_bytes = int(round(float(target_gib) * float(1 << 30)))
    else:
        assert target_bpw is not None
        # Exact weight-word byte budget corresponding to `target_bpw` over `tot_pad_elems`
        # Note: at uniform `r`, weight bytes = sum(pe * r / 16) = tot_pad_elems * (r/2) / 8
        budget_bytes = int(fixed_overhead_bytes) + int(math.floor(float(target_bpw) * float(tot_pad_elems) / 8.0 + 1e-6))

    # Max-heap of `(-marginal_gain_per_byte, step_bytes, unit_id, idx)`
    heap: list[tuple[float, int, str, int]] = []
    for i, u in enumerate(units):
        r = rates[i]
        if r < u_max[i]:
            sens = max(float(u["sensitivity"]), 1e-30)
            dd = distortion_curve(r) - distortion_curve(r + 1)
            gain_per_byte = (sens * dd) / float(step_bytes[i])
            heapq.heappush(heap, (-gain_per_byte, step_bytes[i], str(u["id"]), i))

    while heap:
        neg_gpb, sb, uid, i = heapq.heappop(heap)
        if cur_bytes + sb <= budget_bytes:
            rates[i] += 1
            cur_bytes += sb
            r_new = rates[i]
            if r_new < u_max[i]:
                sens = max(float(units[i]["sensitivity"]), 1e-30)
                dd = distortion_curve(r_new) - distortion_curve(r_new + 1)
                gain_per_byte = (sens * dd) / float(sb)
                heapq.heappush(heap, (-gain_per_byte, sb, uid, i))

    achieved_bpw_pad = (
        sum((rates[i] / 2.0) * int(units[i]["pad_elems"]) for i in range(n))
        / float(max(tot_pad_elems, 1))
    )
    achieved_bpw_orig = (
        sum((rates[i] / 2.0) * int(units[i].get("orig_elems", units[i]["pad_elems"])) for i in range(n))
        / float(max(tot_orig_elems, 1))
    )

    # Compare proxy distortion vs continuous uniform baseline at the exact achieved_bpw_pad
    dist_mixed = sum(float(units[i]["sensitivity"]) * distortion_curve(rates[i]) for i in range(n))
    dist_uniform_cont = sum(
        float(units[i]["sensitivity"]) * (0.140 * (2.0 ** (-(2.0 * achieved_bpw_pad - 3.0))))
        for i in range(n)
    )
    red_pct = (
        100.0 * (1.0 - dist_mixed / dist_uniform_cont)
        if dist_uniform_cont > 0.0
        else 0.0
    )

    hist: dict[str, int] = {}
    for r in rates:
        hist[str(r)] = hist.get(str(r), 0) + 1

    stats = {
        "achieved_bpw": round(achieved_bpw_pad, 6),
        "achieved_bpw_orig": round(achieved_bpw_orig, 6),
        "weight_bytes": int(cur_bytes - int(fixed_overhead_bytes)),
        "total_estimated_bytes": int(cur_bytes),
        "budget_bytes": int(budget_bytes),
        "budget_exceeded": bool(cur_bytes > budget_bytes),
        "estimated_proxy_distortion_uniform": float(dist_uniform_cont),
        "estimated_proxy_distortion_mixed": float(dist_mixed),
        "distortion_reduction_pct": round(red_pct, 4),
        "rate_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
    }
    return rates, stats


def build_rate_plan(
    model_path: str | os.PathLike[str],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    hessian_dir: Optional[str | os.PathLike[str]] = None,
    hessian_mode: str = "diag",
    mixed_rowblk: bool = True,
    min_bits: float = 1.5,
    max_bits: float = 5.0,
    quantize_embed: bool = False,
    quantize_head: bool = False,
    quantize_vision: bool = False,
    head_min_bits: Optional[float] = None,
    always_emit_rowblk_flag: bool = False,
    eq_has_susv: bool = True,
) -> dict[str, Any]:
    """
    Analyze a safetensors model (+ optional Hessian directory) and produce a `tfq5-rate-plan-v1`
    JSON allocation dictionary.
    """
    min_r2 = parse_bits_to_rate_x2(min_bits)
    max_r2 = parse_bits_to_rate_x2(max_bits)
    head_min_r2 = parse_bits_to_rate_x2(head_min_bits) if head_min_bits is not None else min_r2

    model_index = _open_safetensors_index(model_path)
    h_index = _open_safetensors_index(hessian_dir) if hessian_dir else {}

    selected: list[tuple[str, list[int], str]] = []
    layer_indices: set[int] = set()
    for name in sorted(model_index.keys()):
        _, meta, _ = model_index[name]
        shape = [int(x) for x in meta["shape"]]
        dtype = str(meta["dtype"])
        if _is_quantizable_weight(
            name,
            shape,
            dtype,
            quantize_embed=quantize_embed,
            quantize_head=quantize_head,
            quantize_vision=quantize_vision,
        ):
            selected.append((name, shape, dtype))
            lidx, _ = _classify_role_and_layer(name)
            if lidx is not None:
                layer_indices.add(lidx)

    if not selected:
        raise ValueError(f"No quantizable 2D weight tensors found in {model_path}")

    num_layers = (max(layer_indices) + 1) if layer_indices else 0

    # First pass: collect per-tensor Hessian diagonal (if available) to establish fallback scale
    h_diags: dict[str, Optional[np.ndarray]] = {}
    mean_h_vals: list[float] = []
    for name, shape, _ in selected:
        orig_C = shape[1]
        hkey = _resolve_hessian_key(h_index, name) if h_index else None
        hd = _load_hessian_diag(h_index, hkey, orig_C) if hkey else None
        h_diags[name] = hd
        if hd is not None and hd.size > 0:
            mval = float(np.mean(hd))
            if mval > 0.0:
                mean_h_vals.append(mval)

    hessian_used = len(mean_h_vals) > 0
    fallback_h_mean = float(np.median(mean_h_vals)) if mean_h_vals else 1.0

    # Second pass: compute exact sensitivity per 128-row-block (or per tensor)
    units: list[dict[str, Any]] = []
    tensor_unit_spans: list[tuple[str, str, int, int, int, int, int, int]] = []
    fixed_overhead = 0

    for name, shape, _ in selected:
        orig_R, orig_C = shape[0], shape[1]
        pad_R = ((orig_R + 127) // 128) * 128
        pad_C = ((orig_C + 127) // 128) * 128
        nbr, nbc = pad_R // 128, pad_C // 128
        tfp5_name = make_tfp5_name(name)

        lidx, role = _classify_role_and_layer(name)
        role_w = _ROLE_SENSITIVITY.get(role, 1.0)
        boundary_w = 1.0
        if lidx is not None and num_layers > 2:
            if lidx == 0 or lidx == num_layers - 1:
                boundary_w = 1.35

        hd = h_diags[name]
        # Fixed per-tensor non-weight bytes (scales + su_sv + block_meta)
        fixed_overhead += (nbr * nbc) * 2
        if eq_has_susv:
            fixed_overhead += (pad_R + pad_C) * 2
        if mixed_rowblk:
            fixed_overhead += ((nbr + 7) & ~7) + (nbr + 1) * 8

        # Compute exact per-row-block sensitivity by streaming 128-row slices
        rb_sens: list[float] = []
        entry = model_index[name]
        for br in range(nbr):
            r0 = br * 128
            r1 = min(orig_R, r0 + 128)
            if r0 >= r1:
                rb_sens.append(1e-30)
                continue
            W_blk = _read_safetensor_f32(entry, row_slice=(r0, r1)).astype(np.float64)
            col_e = np.sum(W_blk * W_blk, axis=0)  # [orig_C]
            if hd is not None:
                if hessian_mode == "trace":
                    s_val = float(np.mean(hd)) * float(np.sum(col_e))
                else:
                    s_val = float(np.dot(col_e, hd))
            else:
                s_val = float(np.sum(col_e)) * fallback_h_mean
                if not hessian_used:
                    s_val *= role_w * boundary_w
            rb_sens.append(max(s_val, 1e-30))

        u_min = head_min_r2 if role == "head" else min_r2
        u_start = len(units)
        if mixed_rowblk:
            for br in range(nbr):
                r_valid = max(0, min(orig_R, (br + 1) * 128) - br * 128)
                units.append(
                    {
                        "id": f"{tfp5_name}#br{br:05d}",
                        "tensor": tfp5_name,
                        "br": br,
                        "sensitivity": rb_sens[br],
                        "pad_elems": 128 * pad_C,
                        "orig_elems": r_valid * orig_C,
                        "min_rate_x2": u_min,
                        "max_rate_x2": max_r2,
                    }
                )
        else:
            units.append(
                {
                    "id": tfp5_name,
                    "tensor": tfp5_name,
                    "br": -1,
                    "sensitivity": float(sum(rb_sens)),
                    "pad_elems": pad_R * pad_C,
                    "orig_elems": orig_R * orig_C,
                    "min_rate_x2": u_min,
                    "max_rate_x2": max_r2,
                }
            )
        u_end = len(units)
        tensor_unit_spans.append((name, tfp5_name, orig_R, orig_C, pad_R, pad_C, u_start, u_end))

    # Add conservative header + alignment overhead if budgeting in GiB
    if target_gib is not None:
        fixed_overhead += 64 + len(selected) * 128 + 4 * ALIGN_16K

    rates, stats = solve_knapsack_units(
        units,
        target_bpw=target_bpw,
        target_gib=target_gib,
        min_rate_x2=min_r2,
        max_rate_x2=max_r2,
        fixed_overhead_bytes=fixed_overhead if target_gib is not None else 0,
    )

    tensors_plan: dict[str, dict[str, Any]] = {}
    for orig_name, tfp5_name, orig_R, orig_C, pad_R, pad_C, u0, u1 in tensor_unit_spans:
        nbr = pad_R // 128
        if mixed_rowblk:
            rb_rates = [int(rates[i]) for i in range(u0, u1)]
            assert len(rb_rates) == nbr
            is_distinct = len(set(rb_rates)) > 1
            emit_mixed = bool(is_distinct or always_emit_rowblk_flag)
            avg_bpw = sum(rb_rates) / float(2 * nbr)
            tensors_plan[tfp5_name] = {
                "weight_name": orig_name,
                "orig_shape": [orig_R, orig_C],
                "pad_shape": [pad_R, pad_C],
                "mixed_rowblk": emit_mixed,
                "rate_x2": 0 if emit_mixed else rb_rates[0],
                "avg_bpw": round(avg_bpw, 4),
                "rowblk_rates": rb_rates,
            }
        else:
            r2 = int(rates[u0])
            tensors_plan[tfp5_name] = {
                "weight_name": orig_name,
                "orig_shape": [orig_R, orig_C],
                "pad_shape": [pad_R, pad_C],
                "mixed_rowblk": False,
                "rate_x2": r2,
                "avg_bpw": round(r2 / 2.0, 4),
                "rowblk_rates": [r2] * nbr,
            }

    plan: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "granularity": "rowblk128" if mixed_rowblk else "tensor",
        "target_bpw": float(target_bpw) if target_bpw is not None else None,
        "target_gib": float(target_gib) if target_gib is not None else None,
        "min_rate_x2": min_r2,
        "max_rate_x2": max_r2,
        "hessian_used": hessian_used,
        "hessian_mode": hessian_mode if hessian_used else "none",
        **stats,
        "tensors": tensors_plan,
    }
    return plan


# ============================================================================
# Global Cross-Layer + Per-Expert MoE Hessian-Weighted Exact MCKP Allocator
# (`--mode global-moe`)
# ============================================================================

_MOE_PROJ_ALIASES = {
    "gate": "gate",
    "gate_proj": "gate",
    "w1": "gate",
    "up": "up",
    "up_proj": "up",
    "w3": "up",
    "down": "down",
    "down_proj": "down",
    "w2": "down",
}

_MOE_CANONICAL_NAME_RE = re.compile(r"^L(\d+)\.(?:e(\d+)|(shared))\.([A-Za-z0-9_]+)$")


def parse_allowed_bits(
    allowed_bits: Optional[str | list[float] | tuple[float, ...]],
    min_bits: float = 1.5,
    max_bits: float = 5.0,
) -> list[int]:
    """Parse allowed discrete TFQ5 rates (`rate_x2 in 3..10`), clamped to `[min_bits, max_bits]`."""
    min_r2 = parse_bits_to_rate_x2(min_bits)
    max_r2 = parse_bits_to_rate_x2(max_bits)
    if min_r2 > max_r2:
        raise ValueError(f"min_bits ({min_bits}) must be <= max_bits ({max_bits})")
    if allowed_bits is None:
        return list(range(min_r2, max_r2 + 1))
    if isinstance(allowed_bits, str):
        tokens = [t.strip() for t in allowed_bits.split(",") if t.strip()]
        raw_r2 = [parse_bits_to_rate_x2(t) for t in tokens]
    else:
        raw_r2 = [parse_bits_to_rate_x2(v) for v in allowed_bits]
    filtered = sorted({r for r in raw_r2 if min_r2 <= r <= max_r2})
    if not filtered:
        raise ValueError(
            f"No allowed rates remain within [{min_bits}, {max_bits}] from allowed_bits={allowed_bits!r}"
        )
    return filtered


def _normalize_moe_record(rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a single JSON/JSONL stats object into one or more canonical per-projection records."""
    # Support nested expert objects: {"layer": 0, "expert": 3, "projs": {"gate": {...}, ...}}
    # or {"layer": 0, "expert": 3, "gate": {...}, "up": {...}, "down": {...}}
    nested_map: Optional[dict[str, Any]] = None
    if isinstance(rec.get("projs"), dict):
        nested_map = rec["projs"]
    elif any(isinstance(rec.get(k), dict) for k in ("gate", "up", "down", "gate_proj", "up_proj", "down_proj")):
        nested_map = {k: rec[k] for k in ("gate", "up", "down", "gate_proj", "up_proj", "down_proj") if isinstance(rec.get(k), dict)}

    if nested_map is not None:
        expanded: list[dict[str, Any]] = []
        base = {k: v for k, v in rec.items() if k not in ("projs", "gate", "up", "down", "gate_proj", "up_proj", "down_proj")}
        for pk, pv in nested_map.items():
            merged = dict(base)
            merged.update(pv)
            merged.setdefault("proj", pk)
            expanded.extend(_normalize_moe_record(merged))
        return expanded

    r = dict(rec)
    name = r.get("name")
    layer = r.get("layer", r.get("layer_idx"))
    expert = r.get("expert", r.get("expert_idx"))
    proj_raw = r.get("proj", r.get("projection"))

    if name is not None and (layer is None or proj_raw is None):
        m = _MOE_CANONICAL_NAME_RE.match(str(name))
        if m:
            layer = int(m.group(1))
            expert = "shared" if m.group(3) else int(m.group(2))
            proj_raw = m.group(4)

    proj = _MOE_PROJ_ALIASES.get(str(proj_raw).lower(), str(proj_raw).lower()) if proj_raw is not None else "other"

    if name is None:
        if layer is None or expert is None:
            raise ValueError(f"MoE stats record missing 'name' or ('layer', 'expert'): {rec!r}")
        if str(expert).lower() == "shared" or (isinstance(expert, int) and expert < 0):
            name = f"L{int(layer):02d}.shared.{proj}"
            expert = -1
        else:
            name = f"L{int(layer):02d}.e{int(expert):03d}.{proj}"
            expert = int(expert)
    else:
        name = str(name)
        if expert == "shared":
            expert = -1
        elif expert is not None:
            expert = int(expert)

    if layer is not None:
        layer = int(layer)

    if "shape" in r and isinstance(r["shape"], (list, tuple)) and len(r["shape"]) == 2:
        orig_R, orig_C = int(r["shape"][0]), int(r["shape"][1])
    else:
        orig_R = int(r.get("orig_R", r.get("R", 0)))
        orig_C = int(r.get("orig_C", r.get("C", 0)))
    if orig_R <= 0 or orig_C <= 0:
        raise ValueError(f"MoE stats record '{name}' missing positive shape (R, C): {rec!r}")

    pad_R = ((orig_R + 127) // 128) * 128
    pad_C = ((orig_C + 127) // 128) * 128

    # Extract raw Hessian-weighted sensitivity
    sens: Optional[float] = None
    for k in ("sensitivity", "h_weighted_energy", "h_energy"):
        if k in r and r[k] is not None:
            sens = float(r[k])
            break
    if sens is None:
        frob_sq: Optional[float] = None
        for k in ("weight_frob_sq", "frob_sq", "w_norm_sq"):
            if k in r and r[k] is not None:
                frob_sq = float(r[k])
                break
        if frob_sq is None:
            for k in ("weight_frob", "frob", "w_norm"):
                if k in r and r[k] is not None:
                    v = float(r[k])
                    frob_sq = v * v
                    break

        h_trace = r.get("hessian_trace", r.get("h_trace"))
        h_mean = r.get("hessian_mean_diag", r.get("h_diag_mean", r.get("h_mean")))
        if h_trace is not None and frob_sq is not None:
            sens = (float(h_trace) / float(orig_C)) * frob_sq
        elif h_mean is not None and frob_sq is not None:
            sens = float(h_mean) * frob_sq
        elif h_trace is not None:
            sens = float(h_trace)
        elif frob_sq is not None:
            sens = frob_sq
        else:
            raise ValueError(
                f"MoE stats record '{name}' must provide 'sensitivity', "
                f"('hessian_trace' + 'weight_frob_sq'), or 'weight_frob_sq'"
            )

    out_rec: dict[str, Any] = {
        "name": name,
        "layer": layer,
        "expert": expert,
        "proj": proj,
        "orig_R": orig_R,
        "orig_C": orig_C,
        "pad_R": pad_R,
        "pad_C": pad_C,
        "sensitivity": max(float(sens), 1e-30),
        "routing_prob": float(r["routing_prob"]) if r.get("routing_prob") is not None else (
            float(r["token_count"]) if r.get("token_count") is not None else None
        ),
        "routing_weight": float(r["routing_weight"]) if r.get("routing_weight") is not None else None,
        "layer_weight": float(r.get("layer_weight", r.get("fisher_weight", 1.0))),
    }
    if r.get("min_bits") is not None:
        out_rec["min_rate_x2"] = parse_bits_to_rate_x2(r["min_bits"])
    if r.get("max_bits") is not None:
        out_rec["max_rate_x2"] = parse_bits_to_rate_x2(r["max_bits"])
    if isinstance(r.get("distortion_by_rate"), dict):
        dbr: dict[int, float] = {}
        for rk, rv in r["distortion_by_rate"].items():
            r2 = int(rk) if str(rk).isdigit() and int(rk) in VALID_RATES_X2 else parse_bits_to_rate_x2(rk)
            dbr[r2] = float(rv)
        out_rec["distortion_by_rate"] = dbr
    return [out_rec]


def load_moe_sensitivity_stats(
    stats_source: str | os.PathLike[str] | list[dict[str, Any]] | dict[str, Any],
) -> list[dict[str, Any]]:
    """Load per-layer / per-expert Hessian trace & Frobenius sensitivity stats from JSONL, JSON, or Python objects."""
    raw_items: list[dict[str, Any]] = []
    if isinstance(stats_source, (str, os.PathLike)):
        p = Path(stats_source)
        if not p.is_file():
            raise FileNotFoundError(f"MoE sensitivity stats file not found: {stats_source}")
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"Empty MoE sensitivity stats file: {stats_source}")
        if p.suffix.lower() == ".jsonl" or (not text.startswith("{") and not text.startswith("[")) or "\n{" in text:
            # Try JSON first if it parses cleanly as a single document; otherwise parse line-by-line JSONL
            try:
                parsed = json.loads(text)
                raw_items = _unwrap_stats_container(parsed)
            except json.JSONDecodeError:
                for lineno, line in enumerate(text.splitlines(), 1):
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    obj = json.loads(s)
                    if not isinstance(obj, dict):
                        raise ValueError(f"{stats_source}:{lineno}: expected JSON object")
                    raw_items.append(obj)
        else:
            parsed = json.loads(text)
            raw_items = _unwrap_stats_container(parsed)
    else:
        raw_items = _unwrap_stats_container(stats_source)

    records: list[dict[str, Any]] = []
    for item in raw_items:
        records.extend(_normalize_moe_record(item))
    if not records:
        raise ValueError("No MoE projection sensitivity records loaded")

    seen: set[str] = set()
    for rec in records:
        nm = rec["name"]
        if nm in seen:
            raise ValueError(f"Duplicate MoE tensor stats entry: {nm!r}")
        seen.add(nm)
    return records


def _unwrap_stats_container(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in ("records", "experts", "items", "entries"):
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if isinstance(x, dict)]
        if isinstance(obj.get("tensors"), dict):
            out: list[dict[str, Any]] = []
            for nm, val in obj["tensors"].items():
                if isinstance(val, dict):
                    d = dict(val)
                    d.setdefault("name", nm)
                    out.append(d)
            return out
        if isinstance(obj.get("layers"), list):
            out = []
            for l_obj in obj["layers"]:
                if not isinstance(l_obj, dict):
                    continue
                l_idx = l_obj.get("layer", l_obj.get("layer_idx"))
                for ex in l_obj.get("experts", []):
                    if isinstance(ex, dict):
                        d = dict(ex)
                        if l_idx is not None:
                            d.setdefault("layer", l_idx)
                        out.append(d)
            return out
        return [obj]
    raise ValueError(f"Unsupported stats container type: {type(obj).__name__}")


def _lower_convex_hull(options: list[tuple[int, float, int]]) -> list[tuple[int, float, int]]:
    """
    Compute the lower convex hull of `(cost_bytes, distortion, rate_x2)` sorted by ascending `cost_bytes`.
    Removes LP-dominated and non-convex points so consecutive slopes `-dD / dB` strictly decrease.
    """
    pts = sorted(options, key=lambda x: (x[0], x[1]))
    # Keep only strictly decreasing distortion as cost increases
    mono: list[tuple[int, float, int]] = []
    for c, d, r in pts:
        if mono and c == mono[-1][0]:
            continue
        if mono and d >= mono[-1][1]:
            continue
        mono.append((c, d, r))

    hull: list[tuple[int, float, int]] = []
    for pt in mono:
        while len(hull) >= 2:
            c0, d0, _ = hull[-2]
            c1, d1, _ = hull[-1]
            c2, d2, _ = pt
            # Slope (0->1) vs slope (1->2): keep strictly convex (decreasing magnitude of negative slope)
            # i.e. (d0 - d1) / (c1 - c0) > (d1 - d2) / (c2 - c1)
            lhs = (d0 - d1) * float(c2 - c1)
            rhs = (d1 - d2) * float(c1 - c0)
            if lhs <= rhs + 1e-18:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def solve_mckp_units(
    units: list[dict[str, Any]],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    allowed_rates_x2: tuple[int, ...] | list[int] = VALID_RATES_X2,
    fixed_overhead_bytes: int = 0,
    solver: str = "auto",
    dp_max_states: int = 1_500_000,
) -> tuple[list[int], dict[str, Any]]:
    """
    Exact Multiple-Choice Knapsack (MCKP) solver over discrete TFQ5 rates `rate_x2 in allowed_rates_x2`.

    Minimizes total Hessian-weighted distortion `sum_i D_i(r_i)` subject to exact byte budget:
      - `solver="dp"`: exact discrete 0-1 MCKP dynamic programming (GCD-compressed byte steps).
      - `solver="lagrangian"`: exact lower-convex-hull Lagrangian marginal-utility optimization
        (`Delta(H-weighted distortion) / Delta(bytes)`) with deterministic tie-breaking and
        boundary residual fill.
      - `solver="auto"`: uses exact DP when `N * (W_cap + 1) <= dp_max_states`, else exact
        lower-convex-hull Lagrangian optimization (identical to DP on equal-size convex curves).
    """
    if not units:
        raise ValueError("No units provided to MCKP solver")
    if target_bpw is None and target_gib is None:
        raise ValueError("Either target_bpw or target_gib must be specified")
    if solver not in ("auto", "dp", "lagrangian"):
        raise ValueError(f"Unsupported MCKP solver {solver!r} (expected auto|dp|lagrangian)")

    global_allowed = sorted({int(r) for r in allowed_rates_x2})
    for r in global_allowed:
        if r not in VALID_RATES_X2:
            raise ValueError(f"Invalid rate_x2={r} in allowed_rates_x2")
    if not global_allowed:
        raise ValueError("allowed_rates_x2 must be non-empty")

    n = len(units)
    tot_pad_elems = 0
    tot_orig_elems = 0
    item_options: list[list[tuple[int, float, int]]] = []  # per item: [(bytes, dist, rate_x2), ...]
    min_bytes_sum = int(fixed_overhead_bytes)

    for u in units:
        pe = int(u["pad_elems"])
        oe = int(u.get("orig_elems", pe))
        assert (pe % 16384) == 0, f"pad_elems={pe} must be a multiple of 128*128"
        sb = pe // 16  # bytes per +1 rate_x2 (+0.5 bpw)
        lo = int(u.get("min_rate_x2", global_allowed[0]))
        hi = int(u.get("max_rate_x2", global_allowed[-1]))
        u_allowed = [r for r in global_allowed if lo <= r <= hi]
        if not u_allowed:
            # Fallback to nearest valid allowed rate
            u_allowed = [min(global_allowed, key=lambda r: abs(r - lo))]

        sens = max(float(u["sensitivity"]), 1e-30)
        dbr = u.get("distortion_by_rate")
        opts: list[tuple[int, float, int]] = []
        for r in u_allowed:
            cost_b = sb * r
            dist_v = float(dbr[r]) if (isinstance(dbr, dict) and r in dbr) else (sens * distortion_curve(r))
            opts.append((cost_b, dist_v, r))
        opts.sort(key=lambda x: x[0])
        item_options.append(opts)
        min_bytes_sum += opts[0][0]
        tot_pad_elems += pe
        tot_orig_elems += oe

    if target_gib is not None:
        budget_bytes = int(round(float(target_gib) * float(1 << 30)))
    else:
        assert target_bpw is not None
        budget_bytes = int(fixed_overhead_bytes) + int(math.floor(float(target_bpw) * float(tot_pad_elems) / 8.0 + 1e-6))

    extra_budget = max(0, budget_bytes - min_bytes_sum)

    # Compute exact GCD of all positive relative byte costs for compact DP
    step_gcd = 0
    for opts in item_options:
        c0 = opts[0][0]
        for c, _, _ in opts[1:]:
            dc = c - c0
            if dc > 0:
                step_gcd = math.gcd(step_gcd, dc)

    w_cap = (extra_budget // step_gcd) if step_gcd > 0 else 0
    use_dp = (
        extra_budget > 0
        and step_gcd > 0
        and (
            solver == "dp"
            or (solver == "auto" and n * (w_cap + 1) <= dp_max_states)
        )
    )

    chosen_rates: list[int]
    solver_used: str

    if extra_budget <= 0 or step_gcd == 0:
        chosen_rates = [opts[0][2] for opts in item_options]
        solver_used = "dp" if solver == "dp" else "lagrangian"
    elif use_dp:
        solver_used = "dp"
        # Exact 0-1 Multiple-Choice Knapsack DP (vectorized in float64)
        INF = float("inf")
        dp = np.full(w_cap + 1, INF, dtype=np.float64)
        dp[0] = 0.0
        back_choice = np.zeros((n, w_cap + 1), dtype=np.uint8)
        rel_opts_all: list[list[tuple[int, float, int]]] = []

        for i, opts in enumerate(item_options):
            c0 = opts[0][0]
            rel = [((c - c0) // step_gcd, d, r) for c, d, r in opts]
            rel_opts_all.append(rel)

            best_dp = np.full(w_cap + 1, INF, dtype=np.float64)
            best_ch = np.zeros(w_cap + 1, dtype=np.uint8)
            for k, (wc, dv, _) in enumerate(rel):
                if wc > w_cap:
                    continue
                cand = dp[: w_cap + 1 - wc] + dv
                sl = best_dp[wc:]
                better = cand < sl
                if np.any(better):
                    sl[better] = cand[better]
                    best_ch[wc:][better] = k
            dp = best_dp
            back_choice[i] = best_ch

        best_w = int(np.argmin(dp))
        chosen_rates = [0] * n
        cur_w = best_w
        for i in range(n - 1, -1, -1):
            k = int(back_choice[i, cur_w])
            wc, _, r = rel_opts_all[i][k]
            chosen_rates[i] = r
            cur_w -= wc
    else:
        solver_used = "lagrangian"
        # Exact lower-convex-hull Lagrangian marginal-utility optimization:
        # greedily select max (-Delta distortion / Delta bytes) segments across all items.
        hulls = [_lower_convex_hull(opts) for opts in item_options]
        hull_idx = [0] * n
        cur_bytes = min_bytes_sum

        heap: list[tuple[float, int, str, int, int]] = []
        for i, h in enumerate(hulls):
            if len(h) > 1:
                c0, d0, _ = h[0]
                c1, d1, _ = h[1]
                dc = c1 - c0
                gpb = (d0 - d1) / float(dc)
                heapq.heappush(heap, (-gpb, dc, str(units[i]["id"]), i, 0))

        while heap:
            neg_gpb, dc, uid, i, k = heapq.heappop(heap)
            if hull_idx[i] != k:
                continue
            if cur_bytes + dc <= budget_bytes:
                hull_idx[i] = k + 1
                cur_bytes += dc
                if k + 2 < len(hulls[i]):
                    c1, d1, _ = hulls[i][k + 1]
                    c2, d2, _ = hulls[i][k + 2]
                    dc_next = c2 - c1
                    gpb_next = (d1 - d2) / float(dc_next)
                    heapq.heappush(heap, (-gpb_next, dc_next, uid, i, k + 1))

        # Boundary residual pass: if remaining budget is smaller than any hull step,
        # try smaller individual discrete rate upgrades sorted by marginal utility.
        chosen_rates = [hulls[i][hull_idx[i]][2] for i in range(n)]
        rem_bytes = budget_bytes - cur_bytes
        if rem_bytes > 0:
            rem_heap: list[tuple[float, int, str, int, int]] = []
            for i, opts in enumerate(item_options):
                cur_r = chosen_rates[i]
                cur_opt = next(o for o in opts if o[2] == cur_r)
                for c_next, d_next, r_next in opts:
                    dc = c_next - cur_opt[0]
                    if 0 < dc <= rem_bytes and d_next < cur_opt[1]:
                        gpb = (cur_opt[1] - d_next) / float(dc)
                        heapq.heappush(rem_heap, (-gpb, dc, str(units[i]["id"]), i, r_next))
            while rem_heap and rem_bytes > 0:
                _, dc, _, i, r_next = heapq.heappop(rem_heap)
                cur_opt = next(o for o in item_options[i] if o[2] == chosen_rates[i])
                nxt_opt = next(o for o in item_options[i] if o[2] == r_next)
                actual_dc = nxt_opt[0] - cur_opt[0]
                if 0 < actual_dc <= rem_bytes and nxt_opt[1] < cur_opt[1]:
                    chosen_rates[i] = r_next
                    rem_bytes -= actual_dc
                    cur_bytes += actual_dc

    # Tally exact achieved bytes, bpw, and rate-distortion improvement vs uniform
    weight_bytes = 0
    dist_mixed = 0.0
    weighted_bits_pad = 0.0
    weighted_bits_orig = 0.0
    hist: dict[str, int] = {}

    for i, r in enumerate(chosen_rates):
        opt = next(o for o in item_options[i] if o[2] == r)
        weight_bytes += opt[0]
        dist_mixed += opt[1]
        pe = int(units[i]["pad_elems"])
        oe = int(units[i].get("orig_elems", pe))
        weighted_bits_pad += (r / 2.0) * pe
        weighted_bits_orig += (r / 2.0) * oe
        hist[str(r)] = hist.get(str(r), 0) + 1

    total_est_bytes = int(fixed_overhead_bytes) + weight_bytes
    achieved_bpw_pad = weighted_bits_pad / float(max(tot_pad_elems, 1))
    achieved_bpw_orig = weighted_bits_orig / float(max(tot_orig_elems, 1))

    # Continuous uniform baseline at exact achieved_bpw_pad
    unif_curve = 0.140 * (2.0 ** (-(2.0 * achieved_bpw_pad - 3.0)))
    dist_uniform_cont = sum(max(float(units[i]["sensitivity"]), 1e-30) * unif_curve for i in range(n))
    red_pct = 100.0 * (1.0 - dist_mixed / dist_uniform_cont) if dist_uniform_cont > 0.0 else 0.0

    stats = {
        "solver": solver_used,
        "achieved_bpw": round(achieved_bpw_pad, 6),
        "achieved_bpw_orig": round(achieved_bpw_orig, 6),
        "weight_bytes": int(weight_bytes),
        "fixed_overhead_bytes": int(fixed_overhead_bytes),
        "total_estimated_bytes": int(total_est_bytes),
        "budget_bytes": int(budget_bytes),
        "budget_exceeded": bool(total_est_bytes > budget_bytes),
        "estimated_proxy_distortion_uniform": float(dist_uniform_cont),
        "estimated_proxy_distortion_mixed": float(dist_mixed),
        "distortion_reduction_pct": round(red_pct, 4),
        "rate_histogram": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
    }
    return chosen_rates, stats


def build_global_moe_rate_plan(
    stats_source: str | os.PathLike[str] | list[dict[str, Any]] | dict[str, Any],
    *,
    target_bpw: Optional[float] = None,
    target_gib: Optional[float] = None,
    allowed_bits: Optional[str | list[float] | tuple[float, ...]] = None,
    min_bits: float = 1.5,
    max_bits: float = 5.0,
    down_boost: bool = False,
    eq_has_susv: bool = True,
    solver: str = "auto",
    normalize_layers: str = "none",
    use_routing_prob: bool = False,
) -> dict[str, Any]:
    """
    Global cross-layer + per-expert Hessian-weighted bit-budget allocation (`--mode global-moe`).

    Emits a `tfq5-rate-plan-v1` JSON directly consumable by `tfq5-moe-convert`,
    `tfq5-moe-convert-cuda`, and `tfq5-moe-convert-hip` (`load_rate_plan_json`).
    """
    if target_bpw is None and target_gib is None:
        target_bpw = 2.5
    if normalize_layers not in ("none", "mean", "jensen"):
        raise ValueError(f"Unsupported normalize_layers={normalize_layers!r} (expected none|mean|jensen)")

    allowed_r2 = parse_allowed_bits(allowed_bits, min_bits=min_bits, max_bits=max_bits)
    records = load_moe_sensitivity_stats(stats_source)

    # Compute per-record effective sensitivity (optional routing prob + layer normalization)
    raw_sens: list[float] = []
    for rec in records:
        s = float(rec["sensitivity"]) * float(rec.get("layer_weight", 1.0))
        if rec.get("routing_weight") is not None:
            s *= max(float(rec["routing_weight"]), 1e-12)
        elif use_routing_prob and rec.get("routing_prob") is not None:
            s *= max(float(rec["routing_prob"]), 1e-12)
        raw_sens.append(max(s, 1e-30))

    if normalize_layers != "none":
        by_layer: dict[Optional[int], list[int]] = {}
        for idx, rec in enumerate(records):
            by_layer.setdefault(rec["layer"], []).append(idx)
        for idxs in by_layer.values():
            vals = [raw_sens[i] for i in idxs]
            if normalize_layers == "mean":
                scale = sum(vals) / float(len(vals))
            else:
                # Jensen / geometric-mean scale across layer so high-norm outliers don't starve other layers
                scale = math.exp(sum(math.log(max(v, 1e-30)) for v in vals) / float(len(vals)))
            if scale > 0.0 and math.isfinite(scale):
                for i in idxs:
                    raw_sens[i] = max(raw_sens[i] / scale, 1e-30)

    # Compute fixed non-weight shard overhead across layers (used when budgeting in GiB)
    fixed_overhead = 0
    layer_tensor_counts: dict[Optional[int], int] = {}
    for rec in records:
        nbr = rec["pad_R"] // 128
        nbc = rec["pad_C"] // 128
        fixed_overhead += nbr * nbc * 2
        if eq_has_susv:
            fixed_overhead += (rec["pad_R"] + rec["pad_C"]) * 2
        layer_tensor_counts[rec["layer"]] = layer_tensor_counts.get(rec["layer"], 0) + 1
    if target_gib is not None:
        # Per-layer TFP5 header + meta table + 16 KiB section alignment slack + pw_v5_tables.bin
        fixed_overhead += ALIGN_16K
        for nt in layer_tensor_counts.values():
            fixed_overhead += 64 + nt * 128 + 4 * ALIGN_16K

    # Determine whether `--down-boost` floor raise fits within budget
    down_floor_r2 = allowed_r2[1] if (down_boost and len(allowed_r2) > 1) else allowed_r2[0]
    if down_boost and len(allowed_r2) > 1:
        tot_pad_elems = sum(rec["pad_R"] * rec["pad_C"] for rec in records)
        min_bytes_with_boost = (fixed_overhead if target_gib is not None else 0)
        for rec in records:
            pe = rec["pad_R"] * rec["pad_C"]
            sb = pe // 16
            r_lo = max(rec.get("min_rate_x2", allowed_r2[0]), down_floor_r2 if rec["proj"] == "down" else allowed_r2[0])
            r_lo = min(r_lo, rec.get("max_rate_x2", allowed_r2[-1]))
            cand_lo = next((r for r in allowed_r2 if r >= r_lo), allowed_r2[-1])
            min_bytes_with_boost += sb * cand_lo
        if target_gib is not None:
            b_lim = int(round(float(target_gib) * float(1 << 30)))
        else:
            b_lim = int(math.floor(float(target_bpw) * float(tot_pad_elems) / 8.0 + 1e-6))
        if min_bytes_with_boost > b_lim:
            # Keep exact budget compliance: fall back floor to allowed_r2[0] while keeping 2x down sensitivity boost
            down_floor_r2 = allowed_r2[0]

    units: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        sens = raw_sens[idx]
        u_min = rec.get("min_rate_x2", allowed_r2[0])
        u_max = rec.get("max_rate_x2", allowed_r2[-1])
        if down_boost and rec["proj"] == "down":
            # Exact +0.5 bpw Lagrangian shift under D(r) ~ 2^(-r) plus floor lift when affordable
            sens *= 2.0
            u_min = max(u_min, down_floor_r2)
            u_min = min(u_min, u_max)

        u: dict[str, Any] = {
            "id": rec["name"],
            "sensitivity": sens,
            "pad_elems": rec["pad_R"] * rec["pad_C"],
            "orig_elems": rec["orig_R"] * rec["orig_C"],
            "min_rate_x2": u_min,
            "max_rate_x2": u_max,
        }
        if "distortion_by_rate" in rec:
            if down_boost and rec["proj"] == "down":
                u["distortion_by_rate"] = {k: v * 2.0 for k, v in rec["distortion_by_rate"].items()}
            else:
                u["distortion_by_rate"] = rec["distortion_by_rate"]
        units.append(u)

    chosen_rates, stats = solve_mckp_units(
        units,
        target_bpw=target_bpw,
        target_gib=target_gib,
        allowed_rates_x2=allowed_r2,
        fixed_overhead_bytes=fixed_overhead if target_gib is not None else 0,
        solver=solver,
    )

    # Assemble rate-plan JSON consumable directly by tfq5-moe-convert / tfq5-moe-convert-hip.
    # IMPORTANT: Keys are layer-scoped ("L00.e000.down") with NO unscoped "weight_name"
    # so load_rate_plan_json() never aliases e000.down across distinct layers!
    tensors_plan: dict[str, dict[str, Any]] = {}
    layer_bits_num: dict[str, float] = {}
    layer_bits_den: dict[str, int] = {}
    proj_bits_num: dict[str, float] = {}
    proj_bits_den: dict[str, int] = {}

    for idx, (rec, r2) in enumerate(zip(records, chosen_rates)):
        nbr = rec["pad_R"] // 128
        pe = rec["pad_R"] * rec["pad_C"]
        bpw = r2 / 2.0
        entry: dict[str, Any] = {
            "orig_shape": [rec["orig_R"], rec["orig_C"]],
            "pad_shape": [rec["pad_R"], rec["pad_C"]],
            "mixed_rowblk": False,
            "rate_x2": int(r2),
            "avg_bpw": round(bpw, 4),
            "rowblk_rates": [int(r2)] * nbr,
            "proj": rec["proj"],
            "sensitivity": round(float(raw_sens[idx]), 6),
        }
        if rec["layer"] is not None:
            entry["layer"] = rec["layer"]
            lk = f"L{rec['layer']:02d}"
            layer_bits_num[lk] = layer_bits_num.get(lk, 0.0) + bpw * pe
            layer_bits_den[lk] = layer_bits_den.get(lk, 0) + pe
        if rec["expert"] is not None:
            entry["expert"] = rec["expert"]
        proj_bits_num[rec["proj"]] = proj_bits_num.get(rec["proj"], 0.0) + bpw * pe
        proj_bits_den[rec["proj"]] = proj_bits_den.get(rec["proj"], 0) + pe

        tensors_plan[rec["name"]] = entry

    per_layer_avg = {
        lk: round(layer_bits_num[lk] / float(layer_bits_den[lk]), 4)
        for lk in sorted(layer_bits_num.keys())
    }
    per_proj_avg = {
        pk: round(proj_bits_num[pk] / float(proj_bits_den[pk]), 4)
        for pk in sorted(proj_bits_num.keys())
    }

    plan: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "mode": "global-moe",
        "granularity": "tensor",
        "target_bpw": float(target_bpw) if target_bpw is not None else None,
        "target_gib": float(target_gib) if target_gib is not None else None,
        "allowed_rates_x2": allowed_r2,
        "min_rate_x2": allowed_r2[0],
        "max_rate_x2": allowed_r2[-1],
        "down_boost": bool(down_boost),
        "normalize_layers": normalize_layers,
        "hessian_used": True,
        **stats,
        "per_layer_avg_bpw": per_layer_avg,
        "per_proj_avg_bpw": per_proj_avg,
        "tensors": tensors_plan,
    }
    validate_rate_plan_schema(plan)
    return plan


def validate_rate_plan_schema(plan: dict[str, Any]) -> None:
    """
    Validate a `tfq5-rate-plan-v1` dictionary against the exact contract enforced by
    `load_rate_plan_json()` in `src/converters/tfq/tfq5_common.hpp` and `convert_moe.{cu,mm}`.
    """
    if plan.get("schema") != SCHEMA_VERSION:
        raise ValueError(f"Invalid rate plan schema: {plan.get('schema')!r}")
    tensors = plan.get("tensors")
    if not isinstance(tensors, dict) or not tensors:
        raise ValueError("Rate plan must contain a non-empty 'tensors' object")

    for tname, entry in tensors.items():
        if not isinstance(tname, str) or not tname:
            raise ValueError(f"Invalid tensor key: {tname!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Tensor entry '{tname}' must be an object")
        mixed = entry.get("mixed_rowblk")
        r2 = entry.get("rate_x2")
        rb = entry.get("rowblk_rates")
        if not isinstance(mixed, bool):
            raise ValueError(f"Tensor '{tname}': mixed_rowblk must be bool")
        if not isinstance(r2, int):
            raise ValueError(f"Tensor '{tname}': rate_x2 must be int")
        if mixed:
            if r2 != 0:
                raise ValueError(f"Tensor '{tname}': mixed_rowblk=True requires rate_x2==0, got {r2}")
            if not isinstance(rb, list) or not rb or any(x not in VALID_RATES_X2 for x in rb):
                raise ValueError(f"Tensor '{tname}': invalid rowblk_rates={rb!r}")
        else:
            if r2 not in VALID_RATES_X2:
                raise ValueError(f"Tensor '{tname}': uniform rate_x2={r2} not in {VALID_RATES_X2}")
            if rb is not None:
                if not isinstance(rb, list) or any(x != r2 for x in rb):
                    raise ValueError(f"Tensor '{tname}': uniform rowblk_rates mismatch")
        if "pad_shape" in entry and rb is not None:
            pad_R = int(entry["pad_shape"][0])
            if len(rb) != pad_R // 128:
                raise ValueError(f"Tensor '{tname}': len(rowblk_rates)={len(rb)} != pad_R/128 ({pad_R // 128})")
        # Guard against multi-layer MoE key shadowing in C++ load_rate_plan_json()
        if plan.get("mode") == "global-moe" and "weight_name" in entry:
            wn = entry["weight_name"]
            if wn != tname and re.match(r"^e\d+\.", str(wn)):
                raise ValueError(
                    f"Tensor '{tname}': unscoped weight_name={wn!r} would shadow across layers in load_rate_plan_json()"
                )


def run_self_test() -> int:
    """Comprehensive self-test for global cross-layer + per-expert MoE MCKP allocation."""
    import tempfile

    rng = np.random.default_rng(20261202)

    # 1. Synthetic skewed 4-layer x 16-expert x 3-proj MoE (192 matrices)
    #    Layer 0 & 3 are boundary-sensitive; hot experts (0..2) have 10x-30x higher Hessian trace;
    #    down projections have higher Hessian trace than up/gate.
    H_dim, I_dim = 512, 256
    records: list[dict[str, Any]] = []
    for lyr in range(4):
        l_mult = 4.0 if lyr in (0, 3) else 1.0
        for exp in range(16):
            # Power-law expert heat skew
            e_mult = 25.0 / ((exp + 1.0) ** 1.35)
            for proj in ("gate", "up", "down"):
                R = H_dim if proj == "down" else I_dim
                C = I_dim if proj == "down" else H_dim
                p_mult = 1.8 if proj == "down" else (1.1 if proj == "gate" else 1.0)
                h_trace = float(C) * l_mult * e_mult * p_mult * float(rng.uniform(0.85, 1.15))
                w_frob_sq = float(R * C) * (0.03 ** 2) * float(rng.uniform(0.8, 1.25))
                records.append(
                    {
                        "layer": lyr,
                        "expert": exp,
                        "proj": proj,
                        "R": R,
                        "C": C,
                        "hessian_trace": h_trace,
                        "weight_frob_sq": w_frob_sq,
                    }
                )

    # Test (a): Monotone rate-distortion improvement vs uniform across budgets 2.0, 2.5, 3.0, 3.5 bpw
    prev_dist = float("inf")
    prev_bpw = 0.0
    for target in (2.0, 2.5, 3.0, 3.5):
        plan_dp = build_global_moe_rate_plan(records, target_bpw=target, solver="dp")
        plan_lag = build_global_moe_rate_plan(records, target_bpw=target, solver="lagrangian")
        assert not plan_dp["budget_exceeded"], f"DP exceeded budget at {target} bpw"
        assert not plan_lag["budget_exceeded"], f"Lagrangian exceeded budget at {target} bpw"
        assert plan_dp["weight_bytes"] <= plan_dp["budget_bytes"]
        assert abs(plan_dp["achieved_bpw"] - target) <= 0.01, f"achieved={plan_dp['achieved_bpw']} vs target={target}"
        # Equal-size convex MCKP theorem: DP == Lagrangian globally optimal!
        assert abs(plan_dp["estimated_proxy_distortion_mixed"] - plan_lag["estimated_proxy_distortion_mixed"]) < 1e-9, (
            f"DP vs Lagrangian mismatch at {target} bpw: "
            f"{plan_dp['estimated_proxy_distortion_mixed']} vs {plan_lag['estimated_proxy_distortion_mixed']}"
        )
        assert plan_dp["distortion_reduction_pct"] > 35.0, (
            f"Expected >35% distortion reduction on skewed MoE, got {plan_dp['distortion_reduction_pct']}%"
        )
        assert plan_dp["estimated_proxy_distortion_mixed"] < prev_dist, "Distortion not strictly decreasing with budget"
        assert plan_dp["achieved_bpw"] > prev_bpw, "Achieved bpw not strictly increasing"
        # Boundary layers L00/L03 must receive strictly higher bpw than interior layers L01/L02
        assert plan_dp["per_layer_avg_bpw"]["L00"] > plan_dp["per_layer_avg_bpw"]["L01"]
        assert plan_dp["per_layer_avg_bpw"]["L03"] > plan_dp["per_layer_avg_bpw"]["L02"]
        # Hot expert 0 must get strictly higher rate than cold expert 15 in layer 0
        assert plan_dp["tensors"]["L00.e000.down"]["rate_x2"] > plan_dp["tensors"]["L00.e015.down"]["rate_x2"]
        prev_dist = plan_dp["estimated_proxy_distortion_mixed"]
        prev_bpw = plan_dp["achieved_bpw"]

    # Test (b): Exact --target-gib budget compliance (including non-weight shard overhead)
    target_gib = 0.010  # ~10.7 MiB
    plan_gib = build_global_moe_rate_plan(records, target_gib=target_gib, min_bits=2.0, max_bits=4.5)
    assert not plan_gib["budget_exceeded"]
    assert plan_gib["total_estimated_bytes"] <= plan_gib["budget_bytes"]
    assert all(4 <= e["rate_x2"] <= 9 for e in plan_gib["tensors"].values())

    # Test (c): --down-boost raises down avg bpw while preserving exact budget compliance
    plan_nob = build_global_moe_rate_plan(records, target_bpw=2.5, min_bits=1.5, max_bits=5.0, down_boost=False)
    plan_db = build_global_moe_rate_plan(records, target_bpw=2.5, min_bits=1.5, max_bits=5.0, down_boost=True)
    assert not plan_db["budget_exceeded"]
    assert plan_db["weight_bytes"] <= plan_db["budget_bytes"]
    assert plan_db["per_proj_avg_bpw"]["down"] > plan_nob["per_proj_avg_bpw"]["down"]
    assert all(e["rate_x2"] >= 4 for e in plan_db["tensors"].values() if e["proj"] == "down")

    # Test (d): Non-contiguous --allowed-bits + heterogeneous item sizes (DP >= Lagrangian)
    het_units = [
        {"id": "big_hot", "sensitivity": 100.0, "pad_elems": 512 * 512},
        {"id": "med_hot", "sensitivity": 60.0, "pad_elems": 256 * 256},
        {"id": "small_hot", "sensitivity": 45.0, "pad_elems": 128 * 256},
        {"id": "small_warm", "sensitivity": 30.0, "pad_elems": 128 * 128},
        {"id": "med_cold", "sensitivity": 12.0, "pad_elems": 256 * 256},
    ]
    r_dp, st_dp = solve_mckp_units(het_units, target_bpw=2.5, allowed_rates_x2=(3, 5, 8), solver="dp")
    r_lg, st_lg = solve_mckp_units(het_units, target_bpw=2.5, allowed_rates_x2=(3, 5, 8), solver="lagrangian")
    assert all(r in (3, 5, 8) for r in r_dp) and all(r in (3, 5, 8) for r in r_lg)
    assert not st_dp["budget_exceeded"] and not st_lg["budget_exceeded"]
    assert st_dp["estimated_proxy_distortion_mixed"] <= st_lg["estimated_proxy_distortion_mixed"] + 1e-12

    # Test (e): JSONL CLI round-trip + schema check matching load_rate_plan_json()
    with tempfile.TemporaryDirectory(prefix="tfq5_knap_self_") as tmp_s:
        tmp = Path(tmp_s)
        stats_p = tmp / "moe_stats.jsonl"
        stats_p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        out_p = tmp / "rate_plan.json"
        rc = main([
            "--mode", "global-moe",
            "--stats", str(stats_p),
            "--target-bpw", "2.5",
            "--min-bits", "1.5",
            "--max-bits", "4.5",
            "--down-boost",
            "--out", str(out_p),
        ])
        assert rc == 0
        loaded = json.loads(out_p.read_text(encoding="utf-8"))
        validate_rate_plan_schema(loaded)
        assert len(loaded["tensors"]) == len(records)
        assert "L00.e000.down" in loaded["tensors"] and "L03.e015.gate" in loaded["tensors"]

    print(
        "SELF-TEST PASS: global-moe exact MCKP (DP == Lagrangian, monotone RD, "
        "target-bpw & target-gib compliance, down-boost, allowed-bits, JSONL CLI, C++ rate-plan schema)"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="tfq5_knapsack",
        description="TFQ5 Hessian-KL Sensitivity 0.5 bpw Marginal-Utility & Global MoE MCKP Knapsack Allocator.",
    )
    ap.add_argument(
        "--mode",
        choices=("dense", "global-moe"),
        default="dense",
        help="Allocation mode: 'dense' (safetensors scan, default) or 'global-moe' (cross-layer per-expert MCKP)",
    )
    ap.add_argument("--model", "--input", dest="model", default=None, help="Input safetensors file or model directory")
    ap.add_argument("--stats", default=None, help="Input JSON/JSONL per-layer/per-expert sensitivity stats (--mode global-moe)")
    ap.add_argument("-o", "--out", "--output", dest="out", default="tfq5_rate_plan.json", help="Output rate plan JSON path")
    ap.add_argument("--hessian-dir", default=None, help="Optional tfq_hessian_v1 directory or safetensors file")
    ap.add_argument("--hessian-mode", choices=("diag", "trace"), default="diag", help="Hessian sensitivity formula (default: diag)")
    ap.add_argument("--target-bpw", type=float, default=None, help="Target average bits per weight (e.g. 2.5)")
    ap.add_argument("--target-gib", type=float, default=None, help="Target total GiB budget (e.g. 24.0)")
    ap.add_argument(
        "--mixed-rowblk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allocate per-128-row-block mixed rates in dense mode (default: true; --no-mixed-rowblk for per-tensor)",
    )
    ap.add_argument("--allowed-bits", default=None, help="Comma-separated discrete rates from 1.5..5.0 in 0.5 steps")
    ap.add_argument("--min-bits", type=float, default=1.5, help="Minimum rate in bpw (default: 1.5)")
    ap.add_argument("--max-bits", type=float, default=5.0, help="Maximum rate in bpw (default: 5.0)")
    ap.add_argument("--down-boost", action="store_true", help="Boost MoE down projections (+0.5 bpw Lagrangian shift + floor)")
    ap.add_argument("--solver", choices=("auto", "dp", "lagrangian"), default="auto", help="MCKP solver for global-moe (default: auto)")
    ap.add_argument(
        "--normalize-layers",
        choices=("none", "mean", "jensen"),
        default="none",
        help="Optional per-layer sensitivity normalization in global-moe mode (default: none)",
    )
    ap.add_argument("--use-routing-prob", action="store_true", help="Multiply sensitivity by routing_prob/token_count if present")
    ap.add_argument(
        "--eq-has-susv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Account for fp16 su/sv equilibration vectors in --target-gib overhead (default: true)",
    )
    ap.add_argument("--head-min-bits", type=float, default=None, help="Optional minimum bpw for lm_head")
    ap.add_argument("--quantize-embed", action="store_true", help="Include embedding matrices")
    ap.add_argument("--quantize-head", action="store_true", help="Include lm_head matrix")
    ap.add_argument("--quantize-vision", action="store_true", help="Include vision encoder matrices")
    ap.add_argument("--always-emit-rowblk-flag", action="store_true", help="Always set mixed_rowblk=true even when a tensor is uniform")
    ap.add_argument("--self-test", action="store_true", help="Run built-in MCKP & rate-plan conformance self-test")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.target_bpw is None and args.target_gib is None:
        args.target_bpw = 2.5

    if args.mode == "global-moe":
        stats_path = args.stats or args.model
        if not stats_path:
            ap.error("--mode global-moe requires --stats <JSON/JSONL>")
        plan = build_global_moe_rate_plan(
            stats_path,
            target_bpw=args.target_bpw,
            target_gib=args.target_gib,
            allowed_bits=args.allowed_bits,
            min_bits=args.min_bits,
            max_bits=args.max_bits,
            down_boost=args.down_boost,
            eq_has_susv=args.eq_has_susv,
            solver=args.solver,
            normalize_layers=args.normalize_layers,
            use_routing_prob=args.use_routing_prob,
        )
    else:
        if not args.model:
            ap.error("--model / --input is required in dense mode")
        plan = build_rate_plan(
            args.model,
            target_bpw=args.target_bpw,
            target_gib=args.target_gib,
            hessian_dir=args.hessian_dir,
            hessian_mode=args.hessian_mode,
            mixed_rowblk=args.mixed_rowblk,
            min_bits=args.min_bits,
            max_bits=args.max_bits,
            quantize_embed=args.quantize_embed,
            quantize_head=args.quantize_head,
            quantize_vision=args.quantize_vision,
            head_min_bits=args.head_min_bits,
            always_emit_rowblk_flag=args.always_emit_rowblk_flag,
            eq_has_susv=args.eq_has_susv,
        )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    hist_str = ", ".join(f"{int(k)/2.0:.1f}b:{v}" for k, v in plan["rate_histogram"].items())
    mode_tag = plan.get("mode", plan["granularity"])
    print(
        f"Wrote TFQ5 rate plan ({plan['schema']}, {mode_tag}) -> {out_p}\n"
        f"  tensors={len(plan['tensors'])}, achieved={plan['achieved_bpw']:.4f} bpw "
        f"(hessian={plan['hessian_used']}), proxy distortion -{plan['distortion_reduction_pct']:.2f}% vs uniform\n"
        f"  histogram: {hist_str}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
