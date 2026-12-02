#!/usr/bin/env python3
"""
TFQ v5 Open Specification Conformance Suite (`check_spec.py`).

Extracts the normative ISO C99 reference decoder and embedded test vectors
directly from `FORMAT.md`, compiles the C99 decoder with strict flags
(`-std=c99 -O2 -Wall -Wextra -Werror`, zero warnings), and verifies:
  1. Canonical `PWV5` table analytical derivation, antisymmetry, SHA-256 & XXH64.
  2. All 8 bitrates (`rate_x2 = 3..10` -> `1.5..5.0 bpw`) tile decoding (both
     sequential shift register and 32-lane uint64 window) against embedded
     vectors and `reference/tfq5_trellis.py`.
  3. Full binary `.tffp5` shard conformance fixtures in `spec/vectors/`
     (uniform 8-rate shard + mixed-row-block + `su`/`sv` + padded `orig_R`/`orig_C`)
     against `spec/vectors/EXPECTED.json` and `reference/tfq5_trellis.py`.
  4. `--plant-fault`: injects 1-bit / structural faults into temporary copies of
     vectors and `.tffp5` / `PWV5` payloads and asserts every fault fails loudly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "reference"))
import tfq5_trellis as ref  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _extract_delimited_block(md_text: str, begin_marker: str, end_marker: str) -> str:
    b_idx = md_text.find(begin_marker)
    if b_idx < 0:
        raise ValueError(f"Missing begin delimiter {begin_marker!r} in specification")
    e_idx = md_text.find(end_marker, b_idx + len(begin_marker))
    if e_idx < 0:
        raise ValueError(f"Missing end delimiter {end_marker!r} in specification")
    inner = md_text[b_idx + len(begin_marker) : e_idx].strip()
    # Strip optional single fenced code block wrapper
    m = re.match(r"^```[a-zA-Z0-9_-]*\r?\n(.*?)\r?\n```$", inner, flags=re.DOTALL)
    if m:
        return m.group(1)
    return inner


def compile_spec_c_decoder(spec_path: Path, build_dir: Path, cc: str) -> Path:
    md_text = spec_path.read_text(encoding="utf-8")
    c_src = _extract_delimited_block(md_text, "<!-- spec-c:begin -->", "<!-- spec-c:end -->")
    src_file = build_dir / "tfq5_spec_ref_decoder.c"
    bin_file = build_dir / "tfq5_spec_ref_decoder"
    src_file.write_text(c_src + "\n", encoding="utf-8")

    cmd = [cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", str(src_file), "-lm", "-o", str(bin_file)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"C99 normative decoder failed to compile (rc={proc.returncode}):\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    if proc.stderr.strip():
        raise RuntimeError(f"C99 normative decoder emitted compiler diagnostics:\n{proc.stderr}")
    return bin_file


def _run_c(bin_path: Path, args: List[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([str(bin_path), *args], capture_output=True, text=True)
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"C99 decoder failed (rc={proc.returncode}): {' '.join(args)}\n"
            f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
        )
    if not expect_ok and proc.returncode == 0:
        raise RuntimeError(
            f"C99 decoder unexpectedly succeeded on faulted input: {' '.join(args)}\n"
            f"STDOUT:\n{proc.stdout}"
        )
    return proc


def _align_up_8(x: int) -> int:
    return (x + 7) & ~7


def _align_up_16k(x: int) -> int:
    return (x + ref.ALIGN_16K - 1) & ~(ref.ALIGN_16K - 1)


def _write_tfp5_shard_py(
    path: Path,
    tensor_specs: List[Dict[str, Any]],
) -> bytes:
    """Serialize a normative TFP5 v5 shard from tensor descriptors."""
    metas_raw: List[Dict[str, Any]] = []
    all_scales: List[np.ndarray] = []
    all_su_sv: List[np.ndarray] = []
    all_words: List[np.ndarray] = []
    block_meta_chunks: List[bytes] = []
    rel_bmeta_offs: List[Optional[int]] = []

    sc_cursor = 0
    susv_cursor = 0
    w_cursor = 0
    bmeta_cursor = 0

    for t in tensor_specs:
        name: str = t["name"]
        R, C = int(t["R"]), int(t["C"])
        orig_R, orig_C = int(t["orig_R"]), int(t["orig_C"])
        scales = np.asarray(t["scales_f16"], dtype="<f2").reshape(-1)
        words = np.asarray(t["words_u32"], dtype="<u4").reshape(-1)
        su = t.get("su_f16")
        sv = t.get("sv_f16")
        rowblk_rates = t.get("rowblk_rates")
        snr_db = float(t.get("snr_db", 18.0))

        flags = 0
        su_off = ref.TFQ5_NO_VEC
        sv_off = ref.TFQ5_NO_VEC
        if su is not None:
            su_arr = np.asarray(su, dtype="<f2").reshape(-1)
            assert su_arr.size == C
            flags |= ref.TFQ5_FLAG_HAS_SU
            su_off = susv_cursor
            all_su_sv.append(su_arr)
            susv_cursor += C
        if sv is not None:
            sv_arr = np.asarray(sv, dtype="<f2").reshape(-1)
            assert sv_arr.size == R
            flags |= ref.TFQ5_FLAG_HAS_SV
            sv_off = susv_cursor
            all_su_sv.append(sv_arr)
            susv_cursor += R

        if rowblk_rates is not None:
            flags |= ref.TFQ5_FLAG_PER_ROWBLK_RATE
            rate_x2 = 0
            bm_blob, tot_w = ref.pack_rowblk_meta(rowblk_rates, C // 128)
            assert words.size == tot_w
            rel_bmeta_offs.append(bmeta_cursor)
            block_meta_chunks.append(bm_blob)
            bmeta_cursor += len(bm_blob)
        else:
            rate_x2 = int(t["rate_x2"])
            assert rate_x2 in ref.TFQ5_VALID_RATES_X2
            assert words.size == (R // 128) * (C // 128) * 256 * rate_x2
            rel_bmeta_offs.append(None)

        w_bytes_raw = words.tobytes()
        w_xxh = ref.xxh64(w_bytes_raw)

        metas_raw.append(
            {
                "name": name,
                "R": R,
                "C": C,
                "orig_R": orig_R,
                "orig_C": orig_C,
                "rate_x2": rate_x2,
                "flags": flags,
                "sc_off": sc_cursor,
                "su_off": su_off,
                "sv_off": sv_off,
                "snr_db": snr_db,
                "word_off": w_cursor,
                "word_count": words.size,
                "weight_xxh64": w_xxh,
            }
        )
        all_scales.append(scales)
        all_words.append(words)
        sc_cursor += scales.size
        w_cursor += words.size

    scales_bytes = b"".join(a.tobytes() for a in all_scales)
    susv_bytes = b"".join(a.tobytes() for a in all_su_sv)
    bmeta_bytes = b"".join(block_meta_chunks)
    words_bytes = b"".join(a.tobytes() for a in all_words)

    off_meta = 64
    meta_bytes = len(metas_raw) * 128
    off_scales = _align_up_16k(off_meta + meta_bytes)
    off_su_sv = _align_up_16k(off_scales + len(scales_bytes))
    bmeta_off = _align_up_8(off_su_sv + len(susv_bytes))
    off_weights = _align_up_16k(bmeta_off + len(bmeta_bytes))
    total_size = _align_up_16k(off_weights + len(words_bytes))

    hdr = struct.pack(
        "<4I6Q",
        ref.MAGIC_TFP5,
        ref.FORMAT_VER,
        len(metas_raw),
        0,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        sc_cursor,
        w_cursor,
    )
    meta_blobs = []
    for i, m in enumerate(metas_raw):
        name_b = m["name"].encode("utf-8")
        assert 1 <= len(name_b) <= 55
        name_field = name_b + bytes(56 - len(name_b))
        bm_abs = (bmeta_off + rel_bmeta_offs[i]) if rel_bmeta_offs[i] is not None else 0
        meta_blobs.append(
            struct.pack(
                "<56s9If4Q",
                name_field,
                m["R"],
                m["C"],
                m["orig_R"],
                m["orig_C"],
                m["rate_x2"],
                m["flags"],
                m["sc_off"],
                m["su_off"],
                m["sv_off"],
                m["snr_db"],
                m["word_off"],
                m["word_count"],
                m["weight_xxh64"],
                bm_abs,
            )
        )

    out = bytearray()
    out.extend(hdr)
    for mb in meta_blobs:
        out.extend(mb)
    out.extend(bytes(off_scales - len(out)))
    out.extend(scales_bytes)
    out.extend(bytes(off_su_sv - len(out)))
    out.extend(susv_bytes)
    if bmeta_bytes:
        out.extend(bytes(bmeta_off - len(out)))
        out.extend(bmeta_bytes)
    out.extend(bytes(off_weights - len(out)))
    out.extend(words_bytes)
    out.extend(bytes(total_size - len(out)))
    assert len(out) == total_size

    path.parent.mkdir(parents=True, exist_ok=True)
    raw = bytes(out)
    path.write_bytes(raw)
    return raw


def _decode_shard_python(shard_path: Path, lut_u16: np.ndarray) -> List[Dict[str, Any]]:
    """Parse, validate XXH64, and dequantize every tensor via reference/tfq5_trellis.py."""
    data = shard_path.read_bytes()
    assert len(data) >= 64 and (len(data) % ref.ALIGN_16K) == 0
    (
        magic,
        ver,
        num_tensors,
        hdr_flags,
        off_meta,
        off_scales,
        off_su_sv,
        off_weights,
        tot_scales,
        tot_words,
    ) = struct.unpack_from("<4I6Q", data, 0)
    assert magic == ref.MAGIC_TFP5 and ver == ref.FORMAT_VER and hdr_flags == 0
    assert (off_scales % ref.ALIGN_16K) == 0
    assert (off_su_sv % ref.ALIGN_16K) == 0
    assert (off_weights % ref.ALIGN_16K) == 0

    scales_all = np.frombuffer(data, dtype="<f2", count=tot_scales, offset=off_scales)
    words_all = np.frombuffer(data, dtype="<u4", count=tot_words, offset=off_weights)
    susv_all = np.frombuffer(data, dtype="<f2", count=(off_weights - off_su_sv) // 2, offset=off_su_sv)

    results: List[Dict[str, Any]] = []
    for i in range(num_tensors):
        o = off_meta + i * 128
        (
            raw_name,
            R,
            C,
            orig_R,
            orig_C,
            rate_x2,
            tflags,
            sc_off,
            su_off,
            sv_off,
            _snr_db,
            word_off,
            word_count,
            weight_xxh64,
            block_meta_off,
        ) = struct.unpack_from("<56s9If4Q", data, o)
        name = raw_name.split(b"\x00", 1)[0].decode("utf-8")
        nbr, nbc = R // 128, C // 128

        w_slice = words_all[word_off : word_off + word_count]
        got_xxh = ref.xxh64(w_slice.tobytes())
        if got_xxh != weight_xxh64:
            raise ValueError(
                f"Python reference XXH64 mismatch on '{name}': "
                f"got 0x{got_xxh:016x}, expected 0x{weight_xxh64:016x}"
            )

        sc = scales_all[sc_off : sc_off + nbr * nbc]
        su = susv_all[su_off : su_off + C] if (tflags & ref.TFQ5_FLAG_HAS_SU) else None
        sv = susv_all[sv_off : sv_off + R] if (tflags & ref.TFQ5_FLAG_HAS_SV) else None

        if tflags & ref.TFQ5_FLAG_PER_ROWBLK_RATE:
            bm_len = ref.rowblk_meta_bytes(nbr)
            rb_rates, rb_offs = ref.parse_rowblk_meta(
                data[block_meta_off : block_meta_off + bm_len],
                nbr,
                nbc,
                expected_word_count=word_count,
            )
            W_full = ref.dequantize_tfq5_matrix_mixed(
                w_slice, sc, R, C, rb_rates, lut_u16, su_fp16=su, sv_fp16=sv, rowblk_word_offs=rb_offs
            )
        else:
            W_full = ref.dequantize_tfq5_matrix(
                w_slice, sc, R, C, rate_x2, lut_u16, su_fp16=su, sv_fp16=sv
            )

        eff_R = orig_R if orig_R else R
        eff_C = orig_C if orig_C else C
        W = W_full[:eff_R, :eff_C].astype(np.float32)

        sr = [0, 0, eff_R // 2, eff_R - 1, (eff_R * 3) // 4]
        sc_idx = [0, eff_C - 1, eff_C // 2, eff_C - 1, eff_C // 3]
        samples = [[int(sr[k]), int(sc_idx[k]), float(W[sr[k], sc_idx[k]])] for k in range(5)]

        results.append(
            {
                "name": name,
                "R": int(R),
                "C": int(C),
                "orig_R": int(eff_R),
                "orig_C": int(eff_C),
                "rate_x2": int(rate_x2),
                "flags": int(tflags),
                "weight_xxh64": f"0x{got_xxh:016x}",
                "l2_norm_f64": float(math.sqrt(float(np.sum(W.astype(np.float64) ** 2)))),
                "sum_f64": float(np.sum(W.astype(np.float64))),
                "samples": samples,
                "_W": W,
            }
        )
    return results


def _pack_random_block_words(rng: np.random.Generator, rate_x2: int, n_blocks: int) -> np.ndarray:
    ke, ko, tw = ref.rate_params(rate_x2)
    out = np.empty(n_blocks * 64 * tw, dtype="<u4")
    pos = 0
    for _ in range(n_blocks * 64):
        syms = np.empty(256, dtype=np.uint32)
        syms[0::2] = rng.integers(0, 1 << ke, size=128, dtype=np.uint32)
        syms[1::2] = rng.integers(0, 1 << ko, size=128, dtype=np.uint32)
        out[pos : pos + tw] = ref.pack_tile_symbols(syms, rate_x2)
        pos += tw
    return out


def generate_conformance_fixtures(vectors_dir: Path) -> None:
    """Deterministically generate `spec/vectors/` binary fixtures and `EXPECTED.json`."""
    vectors_dir.mkdir(parents=True, exist_ok=True)

    # 1. Canonical PWV5 table
    pwv5_bytes = ref.build_pwv5_bytes()
    pwv5_path = vectors_dir / "pw_v5_tables.bin"
    pwv5_path.write_bytes(pwv5_bytes)
    lut_u16, lut_e4m3 = ref.parse_pwv5_bytes(pwv5_bytes)

    rng = np.random.default_rng(0x5446513505)

    # 2. uniform_rates.tffp5: 8 tensors (128x128 each), covering ALL 8 rates 1.5..5.0 bpw
    uniform_specs: List[Dict[str, Any]] = []
    for r2 in ref.TFQ5_VALID_RATES_X2:
        bpw_tag = f"{r2 // 2}p{5 if (r2 & 1) else 0}"
        words = _pack_random_block_words(rng, r2, n_blocks=1)
        sc = np.array([0.025 + 0.005 * (r2 - 3)], dtype="<f2")
        uniform_specs.append(
            {
                "name": f"uniform.rate_{bpw_tag}",
                "R": 128,
                "C": 128,
                "orig_R": 128,
                "orig_C": 128,
                "rate_x2": r2,
                "scales_f16": sc,
                "words_u32": words,
                "snr_db": 8.5 + 3.0 * (r2 - 3),
            }
        )
    uniform_path = vectors_dir / "uniform_rates.tffp5"
    _write_tfp5_shard_py(uniform_path, uniform_specs)

    # 3. mixed_susv.tffp5:
    #   (a) mixed_all8_susv_pad: R=1024, C=128, orig_R=997, orig_C=113, rates=[3..10] (all 8 rates, pad=0), su + sv
    #   (b) mixed_odd_nbr_pad:   R=384, C=256, orig_R=300, orig_C=200, rates=[3, 6, 10] (nbr=3 -> 5-byte pad), su + sv
    #   (c) uniform_su_only:     R=128, C=128, orig_R=128, orig_C=128, rate_x2=5 (2.5 bpw), su only (sv=NO_VEC)
    rb_rates_a = list(ref.TFQ5_VALID_RATES_X2)
    words_a = np.concatenate([_pack_random_block_words(rng, r2, n_blocks=1) for r2 in rb_rates_a])
    sc_a = rng.uniform(0.02, 0.08, size=(8, 1)).astype("<f2")
    su_a = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.6, 1.5, size=128)).astype("<f2")
    sv_a = (rng.choice([-1.0, 1.0], size=1024) * rng.uniform(0.5, 1.8, size=1024)).astype("<f2")

    rb_rates_b = [3, 6, 10]
    words_b = np.concatenate([_pack_random_block_words(rng, r2, n_blocks=2) for r2 in rb_rates_b])
    sc_b = rng.uniform(0.015, 0.09, size=(3, 2)).astype("<f2")
    su_b = (rng.choice([-1.0, 1.0], size=256) * rng.uniform(0.7, 1.4, size=256)).astype("<f2")
    sv_b = (rng.choice([-1.0, 1.0], size=384) * rng.uniform(0.7, 1.4, size=384)).astype("<f2")

    words_c = _pack_random_block_words(rng, 5, n_blocks=1)
    sc_c = np.array([0.055], dtype="<f2")
    su_c = (rng.choice([-1.0, 1.0], size=128) * rng.uniform(0.8, 1.25, size=128)).astype("<f2")

    mixed_specs = [
        {
            "name": "mixed_all8_susv_pad",
            "R": 1024,
            "C": 128,
            "orig_R": 997,
            "orig_C": 113,
            "rowblk_rates": rb_rates_a,
            "scales_f16": sc_a,
            "su_f16": su_a,
            "sv_f16": sv_a,
            "words_u32": words_a,
            "snr_db": 17.5,
        },
        {
            "name": "mixed_odd_nbr_pad",
            "R": 384,
            "C": 256,
            "orig_R": 300,
            "orig_C": 200,
            "rowblk_rates": rb_rates_b,
            "scales_f16": sc_b,
            "su_f16": su_b,
            "sv_f16": sv_b,
            "words_u32": words_b,
            "snr_db": 18.2,
        },
        {
            "name": "uniform_su_only",
            "R": 128,
            "C": 128,
            "orig_R": 128,
            "orig_C": 128,
            "rate_x2": 5,
            "scales_f16": sc_c,
            "su_f16": su_c,
            "words_u32": words_c,
            "snr_db": 14.5,
        },
    ]
    mixed_path = vectors_dir / "mixed_susv.tffp5"
    _write_tfp5_shard_py(mixed_path, mixed_specs)

    # 4. Build EXPECTED.json
    shards_expected: Dict[str, Any] = {}
    for sh_name in ("uniform_rates.tffp5", "mixed_susv.tffp5"):
        sh_path = vectors_dir / sh_name
        decoded = _decode_shard_python(sh_path, lut_u16)
        tensors_clean = [{k: v for k, v in t.items() if k != "_W"} for t in decoded]
        shards_expected[sh_name] = {
            "bytes": sh_path.stat().st_size,
            "sha256": _sha256_file(sh_path),
            "num_tensors": len(tensors_clean),
            "tensors": tensors_clean,
        }

    expected = {
        "schema": "tfq5-spec-conformance-v1",
        "format": "TFQ5",
        "version": ref.FORMAT_VER,
        "pw_v5_tables.bin": {
            "bytes": len(pwv5_bytes),
            "sha256": _sha256_bytes(pwv5_bytes),
            "pwv5_xxh64": f"0x{ref.xxh64(pwv5_bytes):016x}",
            "payload_xxh64": f"0x{ref.xxh64(pwv5_bytes[64 : 64 + 4096 + 2048]):016x}",
            "lut_fp16_xxh64": f"0x{ref.xxh64(lut_u16.astype('<u2').tobytes()):016x}",
            "lut_e4m3_xxh64": f"0x{ref.xxh64(lut_e4m3.tobytes()):016x}",
        },
        "shards": shards_expected,
    }
    exp_path = vectors_dir / "EXPECTED.json"
    exp_path.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
    print(f"Generated deterministic fixtures in {vectors_dir}:")
    print(f"  pw_v5_tables.bin    ({len(pwv5_bytes)} B, sha256={expected['pw_v5_tables.bin']['sha256']})")
    for k, v in shards_expected.items():
        print(f"  {k:20s} ({v['bytes']} B, {v['num_tensors']} tensors, sha256={v['sha256']})")


def verify_conformance(spec_path: Path, vectors_dir: Path, cc: str) -> None:
    md_text = spec_path.read_text(encoding="utf-8")
    spec_vec = json.loads(
        _extract_delimited_block(md_text, "<!-- spec-vectors:begin -->", "<!-- spec-vectors:end -->")
    )
    exp_path = vectors_dir / "EXPECTED.json"
    if not exp_path.is_file():
        raise FileNotFoundError(f"Missing conformance manifest: {exp_path}")
    expected = json.loads(exp_path.read_text(encoding="utf-8"))

    pwv5_path = vectors_dir / "pw_v5_tables.bin"
    if not pwv5_path.is_file():
        raise FileNotFoundError(f"Missing PWV5 table fixture: {pwv5_path}")

    with tempfile.TemporaryDirectory(prefix="tfq5_spec_") as tmp_s:
        tmp = Path(tmp_s)
        c_bin = compile_spec_c_decoder(spec_path, tmp, cc)
        print(f"[PASS] Compiled normative C99 decoder from {spec_path.name} with {cc} -std=c99 -O2 -Wall -Wextra -Werror (0 warnings)")

        # 1. Verify PWV5 canonical table (C99 + analytical derivation + Python reference + EXPECTED.json)
        pw_c = json.loads(_run_c(c_bin, ["--check-pwv5", str(pwv5_path)]).stdout)
        pw_raw = pwv5_path.read_bytes()
        assert pw_raw == ref.build_pwv5_bytes(), "pw_v5_tables.bin != reference/tfq5_trellis.py build_pwv5_bytes()"
        lut_u16, _ = ref.parse_pwv5_bytes(pw_raw)

        for src_label, exp_pw in (("FORMAT.md", spec_vec["pwv5"]), ("EXPECTED.json", expected["pw_v5_tables.bin"])):
            assert _sha256_bytes(pw_raw) == exp_pw["sha256"], f"PWV5 sha256 mismatch vs {src_label}"
            assert pw_c["pwv5_xxh64"] == exp_pw["pwv5_xxh64"], f"PWV5 xxh64 mismatch vs {src_label}"
            assert pw_c["payload_xxh64"] == exp_pw["payload_xxh64"], f"PWV5 payload_xxh64 mismatch vs {src_label}"
            assert pw_c["lut_fp16_xxh64"] == exp_pw["lut_fp16_xxh64"], f"PWV5 lut_fp16_xxh64 mismatch vs {src_label}"
            assert pw_c["lut_e4m3_xxh64"] == exp_pw["lut_e4m3_xxh64"], f"PWV5 lut_e4m3_xxh64 mismatch vs {src_label}"
        assert pw_c["matches_derived"] is True
        print(
            f"[PASS] PWV5 canonical LUT verified (C99 derived == binary == Python ref, "
            f"xxh64={pw_c['pwv5_xxh64']}, payload={pw_c['payload_xxh64']})"
        )

        # 2. Verify all 8 rate tile vectors in FORMAT.md (C99 seq+lane vs Python ref vs FORMAT.md)
        rate_vecs = spec_vec["rate_vectors"]
        seen_rates = []
        for rv in rate_vecs:
            r2 = int(rv["rate_x2"])
            seen_rates.append(r2)
            out_c = json.loads(_run_c(c_bin, ["--decode-tile", str(pwv5_path), str(r2), *rv["words_hex"]]).stdout)
            assert out_c["first8_states"] == rv["first8_states"], f"rate_x2={r2} first8_states mismatch"
            assert out_c["last8_states"] == rv["last8_states"], f"rate_x2={r2} last8_states mismatch"
            assert out_c["tile_f16_xxh64"] == rv["tile_f16_xxh64"], f"rate_x2={r2} tile_f16_xxh64 mismatch"
            assert abs(out_c["tile_sum_f64"] - rv["tile_sum_f64"]) < 1e-11, f"rate_x2={r2} tile_sum_f64 mismatch"
            assert abs(out_c["tile_l2_f64"] - rv["tile_l2_f64"]) < 1e-10, f"rate_x2={r2} tile_l2_f64 mismatch"

            # Cross-check against reference/tfq5_trellis.py
            words_np = np.array([int(h, 16) for h in rv["words_hex"]], dtype=np.uint32)
            st_py = ref.decode_tile_states_lane_exact(words_np, r2)
            tile_py = ref.decode_tile_fp16(words_np, r2, lut_u16)
            tile_py_u16 = tile_py.astype(np.float16).view(np.uint16)
            assert [int(x) for x in st_py[:8]] == out_c["first8_states"]
            assert [int(x) for x in st_py[-8:]] == out_c["last8_states"]
            assert f"0x{ref.xxh64(tile_py_u16.astype('<u2').tobytes()):016x}" == out_c["tile_f16_xxh64"]

        assert sorted(seen_rates) == list(ref.TFQ5_VALID_RATES_X2), f"Missing rates: {seen_rates}"
        print(f"[PASS] All 8 embedded tile vectors (1.5..5.0 bpw) bit-exact across C99 (seq == lane) & Python ref")

        # 3. Verify all binary .tffp5 shard fixtures in spec/vectors/
        for sh_name, sh_exp in expected["shards"].items():
            sh_path = vectors_dir / sh_name
            if not sh_path.is_file():
                raise FileNotFoundError(f"Missing binary fixture shard: {sh_path}")
            assert sh_path.stat().st_size == sh_exp["bytes"], f"{sh_name} byte size mismatch"
            got_sha = _sha256_file(sh_path)
            assert got_sha == sh_exp["sha256"], f"{sh_name} SHA-256 mismatch: {got_sha} != {sh_exp['sha256']}"

            c_res = json.loads(_run_c(c_bin, ["--decode-shard", str(pwv5_path), str(sh_path)]).stdout)
            py_res = _decode_shard_python(sh_path, lut_u16)

            assert c_res["num_tensors"] == sh_exp["num_tensors"] == len(py_res)
            for idx, (tc, tp, te) in enumerate(zip(c_res["tensors"], py_res, sh_exp["tensors"])):
                tname = te["name"]
                for fld in ("name", "R", "C", "orig_R", "orig_C", "rate_x2", "flags", "weight_xxh64"):
                    assert tc[fld] == te[fld], f"{sh_name}[{idx}] ({tname}) C99 mismatch on {fld}: {tc[fld]} != {te[fld]}"
                    assert tp[fld] == te[fld], f"{sh_name}[{idx}] ({tname}) Python mismatch on {fld}: {tp[fld]} != {te[fld]}"
                assert abs(tc["l2_norm_f64"] - te["l2_norm_f64"]) < 1e-6, (
                    f"{sh_name} ({tname}) C99 l2_norm mismatch: {tc['l2_norm_f64']} vs {te['l2_norm_f64']}"
                )
                assert abs(tp["l2_norm_f64"] - te["l2_norm_f64"]) < 1e-10
                assert abs(tc["sum_f64"] - te["sum_f64"]) < 1e-5, (
                    f"{sh_name} ({tname}) C99 sum mismatch: {tc['sum_f64']} vs {te['sum_f64']}"
                )
                for s_c, s_p, s_e in zip(tc["samples"], tp["samples"], te["samples"]):
                    assert s_c[0] == s_e[0] and s_c[1] == s_e[1]
                    assert abs(s_c[2] - s_e[2]) < 1e-6, f"{sh_name} ({tname}) C99 sample {s_c} vs {s_e}"
                    assert abs(s_p[2] - s_e[2]) < 1e-7, f"{sh_name} ({tname}) Python sample {s_p} vs {s_e}"

            print(
                f"[PASS] Fixture {sh_name} ({sh_exp['num_tensors']} tensors, sha256={got_sha[:16]}...) "
                f"verified bit-exact XXH64 + C99 == Python == EXPECTED.json"
            )

        print("CONFORMANCE PASS: FORMAT.md C99 decoder, embedded vectors, and spec/vectors/ fixtures all verified!")


def verify_plant_faults(spec_path: Path, vectors_dir: Path, cc: str) -> None:
    """Plant 1-bit & structural faults in temporary copies and assert every fault fails loudly."""
    md_text = spec_path.read_text(encoding="utf-8")
    spec_vec = json.loads(
        _extract_delimited_block(md_text, "<!-- spec-vectors:begin -->", "<!-- spec-vectors:end -->")
    )
    expected = json.loads((vectors_dir / "EXPECTED.json").read_text(encoding="utf-8"))
    pwv5_orig = (vectors_dir / "pw_v5_tables.bin").read_bytes()
    lut_u16, _ = ref.parse_pwv5_bytes(pwv5_orig)

    with tempfile.TemporaryDirectory(prefix="tfq5_fault_") as tmp_s:
        tmp = Path(tmp_s)
        c_bin = compile_spec_c_decoder(spec_path, tmp, cc)
        pwv5_good = tmp / "pw_v5_tables.bin"
        pwv5_good.write_bytes(pwv5_orig)

        faults_checked = 0

        # Fault 1: 1-bit flip in PWV5 LUT payload -> C99 MUST fail loudly with XXH64 mismatch
        bad_pw = bytearray(pwv5_orig)
        bad_pw[64 + 333] ^= 0x01
        bad_pw_p = tmp / "bad_pwv5.bin"
        bad_pw_p.write_bytes(bad_pw)
        r = _run_c(c_bin, ["--check-pwv5", str(bad_pw_p)], expect_ok=False)
        assert "XXH64" in r.stderr, f"Expected clear XXH64 error message, got: {r.stderr!r}"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in PWV5 payload -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 2: 1-bit flip in uniform_rates.tffp5 weight payload -> C99 AND Python MUST fail loudly
        uni_raw = bytearray((vectors_dir / "uniform_rates.tffp5").read_bytes())
        off_w_uni = struct.unpack_from("<Q", uni_raw, 40)[0]
        uni_raw[off_w_uni + 19] ^= 0x01
        bad_uni_p = tmp / "bad_uniform_payload.tffp5"
        bad_uni_p.write_bytes(uni_raw)
        r = _run_c(c_bin, ["--decode-shard", str(pwv5_good), str(bad_uni_p)], expect_ok=False)
        assert "XXH64" in r.stderr, f"Expected XXH64 error, got: {r.stderr!r}"
        py_caught = False
        try:
            _decode_shard_python(bad_uni_p, lut_u16)
        except ValueError as exc:
            py_caught = "XXH64" in str(exc)
        assert py_caught, "Python reference failed to catch 1-bit weight payload flip!"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in uniform_rates.tffp5 weights -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 3: 1-bit flip in mixed_susv.tffp5 weight payload
        mix_orig = (vectors_dir / "mixed_susv.tffp5").read_bytes()
        off_meta_m = struct.unpack_from("<Q", mix_orig, 16)[0]
        off_sc_m = struct.unpack_from("<Q", mix_orig, 24)[0]
        off_w_m = struct.unpack_from("<Q", mix_orig, 40)[0]

        m_flip = bytearray(mix_orig)
        m_flip[off_w_m + 4096 + 7] ^= 0x04
        bad_mix_w = tmp / "bad_mixed_weights.tffp5"
        bad_mix_w.write_bytes(m_flip)
        r = _run_c(c_bin, ["--decode-shard", str(pwv5_good), str(bad_mix_w)], expect_ok=False)
        assert "XXH64" in r.stderr, f"Expected XXH64 error, got: {r.stderr!r}"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in mixed_susv.tffp5 weights -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 4: 1-bit flip in embedded tile vector word (rate_x2=5, 2.5 bpw)
        rv5 = next(v for v in spec_vec["rate_vectors"] if v["rate_x2"] == 5)
        bad_words = list(rv5["words_hex"])
        bad_words[0] = f"0x{(int(bad_words[0], 16) ^ 0x00000001):08x}"
        out_bad_tile = json.loads(_run_c(c_bin, ["--decode-tile", str(pwv5_good), "5", *bad_words]).stdout)
        assert out_bad_tile["tile_f16_xxh64"] != rv5["tile_f16_xxh64"], "1-bit tile flip did not alter tile_f16_xxh64!"
        faults_checked += 1
        print(
            f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in embedded 2.5 bpw tile vector -> "
            f"tile_f16_xxh64 changed ({rv5['tile_f16_xxh64']} != {out_bad_tile['tile_f16_xxh64']})"
        )

        # Fault 5: 1-bit flip in mixed_odd_nbr_pad block_meta zero padding byte (tensor #1, nbr=3 -> 5 pad bytes)
        rec1 = list(struct.unpack_from("<56s9If4Q", mix_orig, off_meta_m + 128))
        bm_off1 = rec1[14]
        assert bm_off1 > 0
        m_pad = bytearray(mix_orig)
        m_pad[bm_off1 + 3] ^= 0x01  # first zero-pad byte after 3 rate bytes
        bad_pad_p = tmp / "bad_mixed_pad.tffp5"
        bad_pad_p.write_bytes(m_pad)
        r = _run_c(c_bin, ["--decode-shard", str(pwv5_good), str(bad_pad_p)], expect_ok=False)
        assert "padding" in r.stderr.lower(), f"Expected padding error, got: {r.stderr!r}"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in block_meta zero-pad -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 6: Corrupt rowblk_word_offs[1] in mixed_odd_nbr_pad
        m_offs = bytearray(mix_orig)
        offs1_pos = bm_off1 + 8 + 8
        cur_o1 = struct.unpack_from("<Q", m_offs, offs1_pos)[0]
        struct.pack_into("<Q", m_offs, offs1_pos, cur_o1 ^ 0x10)
        bad_offs_p = tmp / "bad_mixed_offs.tffp5"
        bad_offs_p.write_bytes(m_offs)
        r = _run_c(c_bin, ["--decode-shard", str(pwv5_good), str(bad_offs_p)], expect_ok=False)
        assert "rowblk_word_offs" in r.stderr, f"Expected rowblk_word_offs error, got: {r.stderr!r}"
        faults_checked += 1
        print(f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in rowblk_word_offs -> rc={r.returncode}: {r.stderr.strip()}")

        # Fault 7: 1-bit flip in scales fp16 payload -> decoded L2/samples MUST diverge from EXPECTED.json
        m_sc = bytearray(mix_orig)
        m_sc[off_sc_m + 0] ^= 0x01
        bad_sc_p = tmp / "bad_mixed_scale.tffp5"
        bad_sc_p.write_bytes(m_sc)
        c_sc_res = json.loads(_run_c(c_bin, ["--decode-shard", str(pwv5_good), str(bad_sc_p)]).stdout)
        exp_t0 = expected["shards"]["mixed_susv.tffp5"]["tensors"][0]
        got_t0 = c_sc_res["tensors"][0]
        assert abs(got_t0["l2_norm_f64"] - exp_t0["l2_norm_f64"]) > 1e-6, "1-bit scale flip was not detected in L2 norm!"
        faults_checked += 1
        print(
            f"[FAULT CAUGHT #{faults_checked}] 1-bit flip in fp16 block scale -> "
            f"L2 norm mismatch ({got_t0['l2_norm_f64']:.6f} != {exp_t0['l2_norm_f64']:.6f})"
        )

        print(f"PLANT-FAULT PASS: all {faults_checked}/{faults_checked} injected faults failed loudly!")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="check_spec.py",
        description="Verify TFQ v5 open specification (FORMAT.md), normative C99 decoder, and binary fixtures.",
    )
    ap.add_argument("spec", nargs="?", default=str(REPO_ROOT / "FORMAT.md"), help="Path to FORMAT.md")
    ap.add_argument(
        "--vectors-dir",
        default=None,
        help="Path to binary conformance fixtures directory (default: <spec_dir>/spec/vectors)",
    )
    ap.add_argument("--cc", default=os.environ.get("CC", "cc"), help="C99 compiler executable (default: cc)")
    ap.add_argument(
        "--plant-fault",
        action="store_true",
        help="Inject 1-bit / structural faults in temporary copies and assert every fault is caught loudly",
    )
    ap.add_argument(
        "--generate-fixtures",
        action="store_true",
        help="Generate deterministic binary fixtures & EXPECTED.json under --vectors-dir",
    )
    args = ap.parse_args(argv)

    spec_path = Path(args.spec).resolve()
    vectors_dir = Path(args.vectors_dir).resolve() if args.vectors_dir else (spec_path.parent / "spec" / "vectors")

    if args.generate_fixtures:
        generate_conformance_fixtures(vectors_dir)
        return 0

    if args.plant_fault:
        verify_plant_faults(spec_path, vectors_dir, args.cc)
        return 0

    verify_conformance(spec_path, vectors_dir, args.cc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
