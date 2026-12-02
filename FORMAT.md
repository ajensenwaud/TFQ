# TFQ v5 Open Binary Format Specification (`PWV5` / `TFP5`)

**Status:** Normative Specification (Format Version `5`)  
**Scope:** Engine-agnostic wire specification for **TFQ** quantized checkpoints (`pw_v5_tables.bin` and `*.tffp5` shards), covering dense models, Mixture-of-Experts (MoE) layer shards, uniform rates (`1.5–5.0 bpw`), and per-128-row-block mixed precision (`FLAG_PER_ROWBLK_RATE`).  
**Verification:** Run `python3 check_spec.py FORMAT.md` (and `python3 check_spec.py --plant-fault FORMAT.md`) to extract, compile, and verify the embedded normative C99 reference decoder and test vectors.

---

## 1. Design Principles & Binary Conventions

TFQ v5 is a single, engine-agnostic binary format shared unmodified across Apple Silicon (Metal), NVIDIA GPUs (CUDA), AMD GPUs (ROCm/HIP), and CPU runtimes:

1. **Byte order:** All multi-byte integers (`uint16_t`, `uint32_t`, `uint64_t`) and IEEE-754 floating-point values (`binary16`, `binary32`) are **little-endian**.
2. **16 KiB zero-copy alignment:** Every GPU-mapped payload section (`scales`, `su_sv`, `weights`) and the total `.tffp5` file size MUST be aligned to `ALIGN_16K = 16,384` bytes (`16 KiB`) so runtimes can `mmap` files read-only without copying. All inter-section padding bytes MUST be `0x00`.
3. **Unified 0.5 bpw rate ladder:** A single encoding parameter `rate_x2 ∈ {3, 4, 5, 6, 7, 8, 9, 10}` represents `rate_x2 / 2` bits per weight (`1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0 bpw`) via alternating even/odd symbol widths `(k_even, k_odd)`.
4. **Stateless 128×128 super-blocks:** Every tensor is padded to `[R, C]` where `R` and `C` are positive multiples of `128`. Each `128×128` super-block consists of `64` independent `16×16` MMA-native tiles and one `binary16` scale, enabling zero-repack Column-TP and Row-TP sharding along any 128-aligned split.
5. **Single 4 KiB canonical codebook:** Every TFQ v5 checkpoint shares the same analytically derived 2,048-entry Gaussian bin-mean lookup table (`PWV5`), decoded with a 1-multiply golden-angle Weyl hash.
6. **Per-tensor integrity:** Every tensor's packed weight payload is protected by an exact `XXH64` (`seed = 0`) digest stored in its 128-byte metadata entry, enabling verified HTTP `Range:` pulls and instant corruption detection.

---

## 2. Normative Constants

| Constant | Value | Meaning |
|---|---:|---|
| `MAGIC_PWV5` | `0x35565750` (`"PWV5"`) | Codebook file magic (bytes `50 57 56 35`) |
| `MAGIC_TFP5` | `0x35504654` (`"TFP5"`) | Weight shard file magic (bytes `54 46 50 35`) |
| `FORMAT_VER` | `5` | Format version number |
| `ALIGN_16K` | `16384` | Mandatory section & file-end alignment in bytes |
| `LUT_SIZE` | `2048` | Number of entries in `lut_fp16` and `lut_e4m3` |
| `LUT_SHIFT` | `21` | Right-shift extracting top 11 bits (`32 - 11 = 21`) |
| `MUL_CONST` | `0x61C88647` | Weyl golden-angle multiplier `round((1 - phi^-1) * 2^32) \| 1` |
| `SEED_INIT` | `0x5A5A` | Initial 16-bit trellis shift-register seed per `16×16` tile |
| `FLAG_HAS_SU` | `0x00000001` (`1 << 0`) | Tensor has input-column equilibration vector `su[C]` (`binary16`) |
| `FLAG_HAS_SV` | `0x00000002` (`1 << 1`) | Tensor has output-row equilibration vector `sv[R]` (`binary16`) |
| `FLAG_PER_ROWBLK_RATE` | `0x00000004` (`1 << 2`) | Tensor uses per-128-row-block rates at `block_meta_off` (`rate_x2 == 0`) |
| `NO_VEC` | `0xFFFFFFFF` | Sentinel offset indicating absence of `su` or `sv` |

---

## 3. Canonical Codebook File (`pw_v5_tables.bin`, `PWV5` v5)

`pw_v5_tables.bin` has a fixed size of **16,384 bytes**.

### 3.1 Binary Layout (`PwV5Tables`, 16,384 bytes)

| Byte Offset | Size (bytes) | Type | Field | Normative Value / Rule |
|---:|---:|---|---|---|
| `0` | `4` | `uint32_t` | `magic` | `0x35565750` (`"PWV5"`) |
| `4` | `4` | `uint32_t` | `version` | `5` |
| `8` | `4` | `uint32_t` | `lut_size` | `2048` |
| `12` | `4` | `uint32_t` | `mul_const` | `0x61C88647` |
| `16` | `4` | `uint32_t` | `seed_init` | `0x5A5A` |
| `20` | `4` | `uint32_t` | `lut_shift` | `21` |
| `24` | `4` | `uint32_t` | `table_kind` | `0` (exact symmetric conditional-expectation normal bin-means) |
| `28` | `4` | `uint32_t` | `flags` | `0` |
| `32` | `8` | `uint64_t` | `payload_xxh64` | `XXH64(seed=0, bytes[64..6208))` (`lut_fp16 \|\| lut_e4m3`) |
| `40` | `24` | `uint32_t[6]` | `pad0` | All zero (`0`) |
| `64` | `4096` | `uint16_t[2048]` | `lut_fp16` | 2,048 IEEE-754 `binary16` codebook values (little-endian) |
| `4160` | `2048` | `uint8_t[2048]` | `lut_e4m3` | 2,048 OCP `float8_e4m3fn` companion values (FP8 prefill) |
| `6208` | `10176` | `uint8_t[10176]` | `pad1` | All zero (`0`) padding to `16,384` bytes |

### 3.2 Canonical LUT Derivation (`table_kind = 0`)

Let $N = 2048$, $M = N / 2 = 1024$, standard normal density $\phi(z) = \frac{1}{\sqrt{2\pi}} e^{-z^2/2}$, and inverse normal CDF $\Phi^{-1}(p)$.

1. **Positive half-bin conditional expectations (IEEE-754 `binary64`):**  
   For each $i \in \{0, 1, \dots, 1023\}$:
   $$a_i = \Phi^{-1}\!\left(\frac{1}{2} + \frac{i}{2048}\right), \qquad b_i = \begin{cases}\Phi^{-1}\!\left(\frac{1}{2} + \frac{i + 1}{2048}\right) & i < 1023 \\ +\infty & i = 1023\end{cases}$$
   $$\mu_i = \mathbb{E}[Z \mid a_i \le Z < b_i] = 2048 \cdot \bigl(\phi(a_i) - \phi(b_i)\bigr)$$
   with $\phi(+\infty) = 0$.
2. **Unit-RMS normalization (`binary64`):**
   $$\text{rms} = \sqrt{\frac{1}{1024}\sum_{i=0}^{1023} \mu_i^2}, \qquad \hat{\mu}_i = \frac{\mu_i}{\text{rms}}$$
3. **IEEE-754 `binary16` rounding & exact bit-level antisymmetry:**  
   Round each $\hat{\mu}_i$ to IEEE-754 `binary16` (round-to-nearest-even) to form the upper half:
   - `lut_fp16[1024 + i] = f64_to_f16_rne(mu_hat[i])` for `i = 0 .. 1023`.
   - `lut_fp16[i] = lut_fp16[2047 - i] ^ 0x8000` for `i = 0 .. 1023`.

   The resulting table is strictly finite, strictly non-decreasing from `lut_fp16[0] = 0xC31F` (`-3.560546875`) to `lut_fp16[2047] = 0x431F` (`+3.560546875`), and strictly antisymmetric around zero (`lut_fp16[1023] = 0x9103`, `lut_fp16[1024] = 0x1103`).
4. **Companion OCP `float8_e4m3fn` table (`lut_e4m3[2048]`):**  
   Convert each `lut_fp16[i]` to `binary32` and round-to-nearest-even to OCP `float8_e4m3fn` (1 sign bit, 4 exponent bits with bias 7, 3 mantissa bits, no infinity; `0x7F`/`0xFF` = NaN; finite values clamp to `±448.0 = 0x7E`/`0xFE`).

### 3.3 Canonical `PWV5` Reference Digests

- `payload_xxh64`: `0x199fbd51c959fd69`
- `XXH64(lut_fp16[4096 B])`: `0xd4cd964a0c5fe993`
- `XXH64(lut_e4m3[2048 B])`: `0xf85817b591d59aa9`
- `XXH64(pw_v5_tables.bin[16384 B])`: `0xd94ffc03d8b9c9d8`
- `SHA-256(pw_v5_tables.bin)`: `b1c5079b768b8ecfad7f8ee6c1fb5d23d16b719c4ea7fff176de285b2b849a3a`

---

## 4. Weight Shard Container (`*.tffp5`, `TFP5` v5)

### 4.1 Section Layout

```text
Offset                                  Section
------------------------------------------------------------------------------
[0 .. 64)                               Tfp5Header (64 bytes)
[off_meta .. off_meta + N*128)          Tfp5TensorMeta[num_tensors] (128 B each)
[... 0x00 padding to 16 KiB ...]
[off_scales .. off_scales + S*2)        uint16_t scales[total_scale_halfs] (fp16)
[... 0x00 padding to 16 KiB ...]
[off_su_sv .. off_su_sv + U*2)          uint16_t su_sv[] (fp16 su/sv vectors)
[... 0x00 padding to 8 bytes ...]
[bmeta_off .. bmeta_off + B)            Optional FLAG_PER_ROWBLK_RATE block_meta records
[... 0x00 padding to 16 KiB ...]
[off_weights .. off_weights + W*4)      uint32_t words[total_weight_words]
[... 0x00 padding to 16 KiB ...]        file_size % 16384 == 0
```

When no tensor sets `FLAG_PER_ROWBLK_RATE`, `block_meta` is empty and `off_weights = align_up_16k(off_su_sv + su_sv_bytes)`.

### 4.2 `Tfp5Header` (64 bytes)

| Byte Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `4` | `uint32_t` | `magic` | `0x35504654` (`"TFP5"`) |
| `4` | `4` | `uint32_t` | `version` | `5` |
| `8` | `4` | `uint32_t` | `num_tensors` | Number of `Tfp5TensorMeta` entries |
| `12` | `4` | `uint32_t` | `flags` | Reserved (`0`) |
| `16` | `8` | `uint64_t` | `off_meta` | Byte offset of metadata array (`>= 64`, canonically `64`) |
| `24` | `8` | `uint64_t` | `off_scales` | Byte offset of `scales` section (`% 16384 == 0`) |
| `32` | `8` | `uint64_t` | `off_su_sv` | Byte offset of `su_sv` section (`% 16384 == 0`) |
| `40` | `8` | `uint64_t` | `off_weights` | Byte offset of `weights` section (`% 16384 == 0`) |
| `48` | `8` | `uint64_t` | `total_scale_halfs` | Total `uint16_t` (`binary16`) elements in `scales` |
| `56` | `8` | `uint64_t` | `total_weight_words` | Total `uint32_t` words in `weights` |

### 4.3 `Tfp5TensorMeta` (128 bytes)

| Byte Offset | Size | Type | Field | Description |
|---:|---:|---|---|---|
| `0` | `56` | `char[56]` | `name` | NUL-terminated UTF-8 tensor name (1..55 non-NUL bytes, unique within shard) |
| `56` | `4` | `uint32_t` | `R` | Padded output rows (`R > 0`, `R % 128 == 0`) |
| `60` | `4` | `uint32_t` | `C` | Padded input columns (`C > 0`, `C % 128 == 0`) |
| `64` | `4` | `uint32_t` | `orig_R` | Unpadded output rows (`0` means `R`; else `0 < orig_R <= R` and `R - orig_R < 128`) |
| `68` | `4` | `uint32_t` | `orig_C` | Unpadded input columns (`0` means `C`; else `0 < orig_C <= C` and `C - orig_C < 128`) |
| `72` | `4` | `uint32_t` | `rate_x2` | `3..10` for uniform tensors; MUST be `0` when `flags & FLAG_PER_ROWBLK_RATE` |
| `76` | `4` | `uint32_t` | `flags` | Bitmask: `bit 0 = FLAG_HAS_SU`, `bit 1 = FLAG_HAS_SV`, `bit 2 = FLAG_PER_ROWBLK_RATE` |
| `80` | `4` | `uint32_t` | `sc_off` | Element offset in `scales[]` (`(R/128) * (C/128)` consecutive `binary16` values) |
| `84` | `4` | `uint32_t` | `su_off` | Element offset in `su_sv[]` (`C` consecutive `binary16` values), or `0xFFFFFFFF` if none |
| `88` | `4` | `uint32_t` | `sv_off` | Element offset in `su_sv[]` (`R` consecutive `binary16` values), or `0xFFFFFFFF` if none |
| `92` | `4` | `float` | `snr_db` | Encoder-reported SNR in dB (MUST be finite) |
| `96` | `8` | `uint64_t` | `word_off` | Element offset in `uint32_t weights[]` |
| `104` | `8` | `uint64_t` | `word_count` | Exact number of `uint32_t` weight words belonging to this tensor |
| `112` | `8` | `uint64_t` | `weight_xxh64` | `XXH64(seed=0)` over exact bytes `[off_weights + word_off*4 .. + word_count*4)` |
| `120` | `8` | `uint64_t` | `block_meta_off` | Absolute 8-byte-aligned file offset of `rowblk_meta` if `flags & 4`; MUST be `0` if uniform |

> **MoE Layer Shard Convention:** MoE converters write one shard per layer (`moe_L{ll}.tffp5`) containing routed expert tensors `e{eee}.gate`, `e{eee}.up`, `e{eee}.down` (and optionally `shared.gate`, `shared.up`, `shared.down`). Each shard obeys the exact same `TFP5` v5 binary schema.

### 4.4 Mixed-Row-Block Metadata (`FLAG_PER_ROWBLK_RATE`, `flags & 4`)

When `(meta.flags & FLAG_PER_ROWBLK_RATE) != 0`, `meta.rate_x2` MUST be `0` and `meta.block_meta_off` MUST point to an 8-byte-aligned record located strictly after all `su_sv` vector data and strictly before `off_weights`:

Let `nbr = R / 128`, `nbc = C / 128`, and `pad = (8 - (nbr & 7)) & 7`.  
Total record length is `rowblk_meta_bytes(nbr) = ((nbr + 7) & ~7) + (nbr + 1) * 8` bytes:

| Relative Offset | Size (bytes) | Type | Field | Normative Constraint |
|---:|---:|---|---|---|
| `0` | `nbr` | `uint8_t[nbr]` | `rowblk_rates` | Each `rowblk_rates[br] ∈ {3..10}` |
| `nbr` | `pad` | `uint8_t[pad]` | `zero_pad` | Every byte MUST be `0x00` |
| `nbr + pad` | `(nbr + 1) * 8` | `uint64_t[nbr + 1]` | `rowblk_word_offs` | Cumulative `uint32_t` word offsets relative to `meta.word_off` |

`rowblk_word_offs` MUST satisfy:
- `rowblk_word_offs[0] == 0`
- For each `br ∈ {0 .. nbr - 1}`: `rowblk_word_offs[br + 1] == rowblk_word_offs[br] + nbc * 256 * rowblk_rates[br]`
- `rowblk_word_offs[nbr] == meta.word_count`

---

## 5. Trellis Bit-Packing, State Extraction & Tile Placement

### 5.1 Unified 0.5 bpw Rate Ladder

For every valid `rate_x2 ∈ {3..10}`, even stream positions (`p & 1 == 0`) consume `k_even` bits and odd stream positions (`p & 1 == 1`) consume `k_odd` bits:

$$k_{\text{even}} = \left\lfloor \frac{\text{rate\_x2}}{2} \right\rfloor = \text{rate\_x2} \gg 1, \qquad k_{\text{odd}} = \left\lceil \frac{\text{rate\_x2}}{2} \right\rceil = (\text{rate\_x2} + 1) \gg 1$$

| `rate_x2` | Density (bpw) | `k_even` | `k_odd` | Bits / 16×16 Tile | Bytes / Tile | `u32` Words / Tile | `u32` Words / 128×128 Block |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `3` | `1.5` | `1` | `2` | `384` | `48` | `12` | `768` |
| `4` | `2.0` | `2` | `2` | `512` | `64` | `16` | `1024` |
| `5` | `2.5` | `2` | `3` | `640` | `80` | `20` | `1280` |
| `6` | `3.0` | `3` | `3` | `768` | `96` | `24` | `1536` |
| `7` | `3.5` | `3` | `4` | `896` | `112` | `28` | `1792` |
| `8` | `4.0` | `4` | `4` | `1024` | `128` | `32` | `2048` |
| `9` | `4.5` | `4` | `5` | `1152` | `144` | `36` | `2304` |
| `10` | `5.0` | `5` | `5` | `1280` | `160` | `40` | `2560` |

### 5.2 MSB-First Bit-Packing & Sequential Shift Register

Each `16×16` tile encodes 256 stream weights (`p = 0 .. 255`) into `tile_words = 4 * rate_x2` little-endian `uint32_t` words (`words[0 .. tile_words - 1]`). Bits within each `uint32_t` word are ordered **MSB-first** (bit `31` down to bit `0`):

- Bit position `bit_pos` (`0 <= bit_pos < 128 * rate_x2`) resides at `words[bit_pos >> 5]`, bit `31 - (bit_pos & 31)`.
- Starting from `state = SEED_INIT = 0x5A5A` and `bit_pos = 0`:
  For `p = 0 .. 255`:
  1. Let `k_p = (p & 1) ? k_odd : k_even`.
  2. Read the next `k_p` bits MSB-first into unsigned integer `sym_p ∈ [0, 2^{k_p} - 1]`.
  3. Shift into the 16-bit register:
     ```c
     state = ((state << k_p) | sym_p) & 0xFFFFu;
     ```
  4. Map `state` to the canonical LUT via the golden-angle Weyl hash:
     ```c
     uint32_t lut_idx = ((uint32_t)state * 0x61C88647u) >> 21;
     uint16_t q_fp16  = lut_fp16[lut_idx];
     ```

### 5.3 Equivalent Random-Access 32-Lane `uint64_t` Window Extraction

Because the 16-bit trellis state at stream index `p` is the exact 16-bit suffix of the bit stream prefixed by `SEED_INIT`, all 32 warp/simdgroup lanes (`l = 0 .. 31`, owning 8 consecutive stream indices `p = 8*l + 0 .. 8*l + 7`) decode in parallel with zero inter-lane dependencies:

Define the virtual word accessor `vw(idx)`:
- `vw(0) = 0x00005A5A` (`SEED_INIT` in the low 16 bits, virtual bits `16..31`)
- `vw(idx) = words[idx - 1]` for `1 <= idx <= 4 * rate_x2` (virtual bits `32..`)
- `vw(idx) = 0` otherwise

For lane `l ∈ {0 .. 31}`:
```c
uint32_t b0   = 16u + 4u * l * rate_x2 + k_even;
uint32_t widx = b0 >> 5;
uint32_t off  = b0 & 31u;
uint64_t hi   = ((uint64_t)vw(widx) << 32) | (uint64_t)vw(widx + 1u);
uint64_t bits = (off == 0u) ? hi : ((hi << off) | (((uint64_t)vw(widx + 2u) << off) >> 32));

for (uint32_t pair = 0u; pair < 4u; ++pair) {
    uint32_t s_even = (uint32_t)((bits >> (48u - pair * rate_x2)) & 0xFFFFu);
    uint32_t s_odd  = (uint32_t)((bits >> (48u - pair * rate_x2 - k_odd)) & 0xFFFFu);
    // p = 8*l + 2*pair -> s_even;  p = 8*l + 2*pair + 1 -> s_odd
}
```
At maximum `rate_x2 = 10` (`k_odd = 5`), the 8 states span `16 + 3 * 10 + 5 = 51 <= 64` bits, so a single `uint64_t` register suffices for every rate `3..10`. This extraction is **bit-identical** to the sequential shift register in §5.2 for all `256` stream positions.

### 5.4 MMA-Native `16×16` Tile Placement

Stream position `p ∈ {0 .. 255}` maps to local tile coordinates `(out_r, in_c) ∈ [0..15] × [0..15]` via:
```c
uint32_t l     = p >> 3;                                           // 0..31
uint32_t j     = p & 7u;                                           // 0..7
uint32_t out_r = (l >> 2) + 8u * (j >> 2);                         // 0..15
uint32_t in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);  // 0..15
```
This bijection places every lane's 8 decoded weights directly into `m16n8k16` Tensor Core B-fragment registers without shared-memory transpose.

---

## 6. Super-Block Layout, 2D FWHT-128 & `su`/`sv` Unrotation

A tensor of padded shape `[R, C]` has `nbr = R / 128` row super-blocks and `nbc = C / 128` column super-blocks (`br ∈ [0..nbr-1]`, `bc ∈ [0..nbc-1]`).

1. **Super-block indexing (`br`-major):**
   - Block scale: `S_blk = f16_to_f64(scales[meta.sc_off + br * nbc + bc])`.
   - Rate for row-block `br`: `r2 = (meta.flags & FLAG_PER_ROWBLK_RATE) ? rowblk_rates[br] : meta.rate_x2`.
   - Tile word count: `tw = 4 * r2`. Super-block word count: `64 * tw = 256 * r2`.
   - Super-block start word offset (relative to `meta.word_off`):
     - Uniform: `(br * nbc + bc) * 256 * r2`
     - Mixed: `rowblk_word_offs[br] + bc * 256 * r2`
2. **Tile ordering inside a 128×128 super-block (`tc8`-major):**  
   For `tc8 ∈ {0..7}` and `tr8 ∈ {0..7}`, tile index `t = 8 * tc8 + tr8` starts at word offset `blk_word_off + t * tw`. Its decoded `16×16` matrix populates:
   ```text
   Q_blk[16 * tr8 + out_r, 16 * tc8 + in_c] = f16_to_f64(q_fp16) * S_blk
   ```
3. **Orthonormal 2D Sylvester FWHT-128 (`H_128`):**  
   The 1D orthonormal Fast Walsh–Hadamard Transform of length `128` executes 7 radix-2 butterfly stages (`h = 1, 2, 4, 8, 16, 32, 64`):
   ```c
   for (int h = 1; h < 128; h <<= 1) {
       for (int i = 0; i < 128; i += 2 * h) {
           for (int j = 0; j < h; ++j) {
               double a = x[i + j];
               double b = x[i + j + h];
               x[i + j]     = a + b;
               x[i + j + h] = a - b;
           }
       }
   }
   double inv = 1.0 / sqrt(128.0);
   for (int i = 0; i < 128; ++i) x[i] *= inv;
   ```
   Apply 1D `FWHT-128` to each of the 128 rows of `Q_blk`, then to each of the 128 columns, producing `W_blk = H_128 @ (S_blk * Q_trellis) @ H_128^T` (placed at `W[128*br..+128, 128*bc..+128]`).
4. **Equilibration scaling (`su` / `sv`) & cropping:**
   $$W = \operatorname{diag}(s_v)\, H_{128}\, \bigl(S_{\text{blk}} \odot Q_{\text{trellis}}\bigr)\, H_{128}^T\, \operatorname{diag}(s_u)$$
   - If `meta.flags & FLAG_HAS_SV` (with `sv_off != NO_VEC`): multiply row `r ∈ [0..R-1]` by `f16_to_f64(su_sv[meta.sv_off + r])`.
   - If `meta.flags & FLAG_HAS_SU` (with `su_off != NO_VEC`): multiply col `c ∈ [0..C-1]` by `f16_to_f64(su_sv[meta.su_off + c])`.
   - The reconstructed matrix is cropped to `[eff_R, eff_C]` where `eff_R = orig_R ? orig_R : R` and `eff_C = orig_C ? orig_C : C`.

---

## 7. Integrity Verification (`XXH64`) & Mandatory Reader Checks

All checksums use canonical **XXH64** with `seed = 0`:
- Primes: `P1 = 0x9E3779B185EBCA87`, `P2 = 0xC2B2AE3D27D4EB4F`, `P3 = 0x165667B19E3779F9`, `P4 = 0x85EBCA77C2B2AE63`, `P5 = 0x27D4EB2F165667C5`.
- `PWV5` integrity: `payload_xxh64 == XXH64(0, file[64 .. 6208))`.
- `TFP5` integrity: for every tensor `i`, `meta[i].weight_xxh64 == XXH64(0, file[off_weights + word_off*4 .. + word_count*4))`.

A compliant reader MUST reject any file violating ANY of:
1. File truncation, wrong `magic`, wrong `version != 5`, or non-zero reserved header fields.
2. Any of `off_scales`, `off_su_sv`, `off_weights`, or `file_size` not divisible by `16,384`.
3. Any overlapping sections or 64-bit integer overflow in offset/length calculations.
4. Empty, unterminated, or duplicate tensor names within a shard.
5. Invalid dimensions (`R == 0`, `C == 0`, `R % 128 != 0`, `C % 128 != 0`, or invalid `orig_R` / `orig_C`), non-finite `snr_db`, or unknown `flags` bits (`flags & ~7u != 0`).
6. Out-of-bounds `sc_off`, `su_off`, `sv_off`, `word_off`, or `word_count`, or `NO_VEC` when `FLAG_HAS_SU` / `FLAG_HAS_SV` is set.
7. Uniform tensor with `rate_x2 ∉ {3..10}`, `block_meta_off != 0`, or `word_count != (R/128)*(C/128)*256*rate_x2`.
8. Mixed-row-block tensor with `rate_x2 != 0`, misaligned or out-of-bounds `block_meta_off` (including overlap with `su_sv`), non-zero padding in `rowblk_meta`, any `rowblk_rates[br] ∉ {3..10}`, or non-exact `rowblk_word_offs`.
9. Any `XXH64` mismatch in `PWV5` or `TFP5`, non-finite `lut_fp16` / `scales` / `su` / `sv`, or broken antisymmetry in `PWV5.lut_fp16`.

---

## 8. Normative C99 Reference Decoder

The standalone ISO C99 program below is normative and compiles cleanly with `cc -std=c99 -O2 -Wall -Wextra -Werror -lm` with zero warnings.

<!-- spec-c:begin -->
```c
/* TFQ v5 Normative Reference Validator & Decoder (ISO C99, zero dependencies).
 * Compile: cc -std=c99 -O2 -Wall -Wextra -Werror tfq5_ref_decoder.c -lm -o tfq5_ref_decoder
 */
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC_PWV5 0x35565750u
#define MAGIC_TFP5 0x35504654u
#define FORMAT_VER 5u
#define ALIGN_16K  16384u

#define LUT_SIZE   2048u
#define LUT_SHIFT  21u
#define MUL_CONST  0x61C88647u
#define SEED_INIT  0x5A5Au

#define FLAG_HAS_SU          (1u << 0)
#define FLAG_HAS_SV          (1u << 1)
#define FLAG_PER_ROWBLK_RATE (1u << 2)
#define NO_VEC               0xFFFFFFFFu

/* ---- Little-endian readers ---- */
static uint16_t read_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_le32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_le64(const uint8_t *p) {
    return (uint64_t)read_le32(p) | ((uint64_t)read_le32(p + 4) << 32);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t u = read_le32(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void write_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void write_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void write_le64(uint8_t *p, uint64_t v) {
    write_le32(p, (uint32_t)(v & 0xFFFFFFFFu));
    write_le32(p + 4, (uint32_t)(v >> 32));
}

/* ---- Exact XXH64 (seed = 0) ---- */
static uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static uint64_t xxh64_round(uint64_t acc, uint64_t inp) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    acc += inp * P2;
    acc = rotl64(acc, 31);
    acc *= P1;
    return acc;
}

static uint64_t xxh64_merge(uint64_t acc, uint64_t val) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    val = xxh64_round(0ULL, val);
    acc ^= val;
    acc = acc * P1 + P4;
    return acc;
}

static uint64_t xxh64(const uint8_t *data, size_t len, uint64_t seed) {
    static const uint64_t P1 = 0x9E3779B185EBCA87ULL;
    static const uint64_t P2 = 0xC2B2AE3D27D4EB4FULL;
    static const uint64_t P3 = 0x165667B19E3779F9ULL;
    static const uint64_t P4 = 0x85EBCA77C2B2AE63ULL;
    static const uint64_t P5 = 0x27D4EB2F165667C5ULL;

    const uint8_t *p = data;
    const uint8_t *end = data + len;
    uint64_t h64;

    if (len >= 32u) {
        const uint8_t *limit = end - 32u;
        uint64_t v1 = seed + P1 + P2;
        uint64_t v2 = seed + P2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - P1;
        do {
            v1 = xxh64_round(v1, read_le64(p + 0));
            v2 = xxh64_round(v2, read_le64(p + 8));
            v3 = xxh64_round(v3, read_le64(p + 16));
            v4 = xxh64_round(v4, read_le64(p + 24));
            p += 32;
        } while (p <= limit);
        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = xxh64_merge(h64, v1);
        h64 = xxh64_merge(h64, v2);
        h64 = xxh64_merge(h64, v3);
        h64 = xxh64_merge(h64, v4);
    } else {
        h64 = seed + P5;
    }

    h64 += (uint64_t)len;

    while (p + 8 <= end) {
        uint64_t k1 = xxh64_round(0ULL, read_le64(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h64 ^= (uint64_t)read_le32(p) * P1;
        h64 = rotl64(h64, 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h64 ^= (uint64_t)(*p) * P5;
        h64 = rotl64(h64, 11) * P1;
        ++p;
    }

    h64 ^= h64 >> 33;
    h64 *= P2;
    h64 ^= h64 >> 29;
    h64 *= P3;
    h64 ^= h64 >> 32;
    return h64;
}

/* ---- IEEE-754 binary16 & OCP float8_e4m3fn conversions ---- */
static bool f16_is_finite(uint16_t h) {
    return (h & 0x7C00u) != 0x7C00u;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            out = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &out, sizeof(f));
    return f;
}

static uint16_t f64_to_f16_rne(double x) {
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 48) & 0x8000u);
    int exp = (int)((u >> 52) & 0x7FFu) - 1023;
    uint64_t frac = u & 0x000FFFFFFFFFFFFFULL;
    if (exp == 1024) {
        if (frac == 0ULL) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u);
    }
    if (exp > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (exp >= -14) {
        uint64_t mant = frac >> 42;
        uint64_t rem  = frac & ((1ULL << 42) - 1ULL);
        uint64_t half = 1ULL << 41;
        if (rem > half || (rem == half && (mant & 1ULL))) {
            mant++;
            if (mant == 1024ULL) {
                mant = 0ULL;
                exp++;
                if (exp > 15) return (uint16_t)(sign | 0x7C00u);
            }
        }
        return (uint16_t)(sign | ((uint16_t)(exp + 15) << 10) | (uint16_t)mant);
    }
    if (exp < -25) {
        return sign;
    }
    int shift = -14 - exp + 42;
    uint64_t full = (1ULL << 52) | frac;
    uint64_t mant = full >> shift;
    uint64_t rem  = full & ((1ULL << shift) - 1ULL);
    uint64_t half = 1ULL << (shift - 1);
    if (rem > half || (rem == half && (mant & 1ULL))) {
        mant++;
    }
    return (uint16_t)(sign | (uint16_t)mant);
}

static uint8_t f32_to_e4m3fn(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t a = bits & 0x7FFFFFFFu;
    if (a > 0x7F800000u) return (uint8_t)(sign | 0x7Fu);
    if (a >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu);
    if (a >= 0x3C800000u) {
        uint32_t r = (a + 0x7FFFFu + ((a >> 20) & 1u)) & 0xFFF00000u;
        return (uint8_t)(sign | ((((r >> 23) - 120u) << 3) | ((r >> 20) & 7u)));
    }
    uint32_t e = a >> 23;
    if (e == 0u || e < 101u) return (uint8_t)sign;
    uint32_t s = 141u - e;
    uint32_t m = (a & 0x7FFFFFu) | 0x800000u;
    uint32_t half = 1u << (s - 1u);
    uint32_t rem = m & ((1u << s) - 1u);
    uint32_t n = m >> s;
    if (rem > half || (rem == half && (n & 1u))) n++;
    return (uint8_t)(sign | n);
}

/* ---- Canonical PWV5 LUT derivation (Acklam rational inverse normal CDF) ---- */
static double ndtri_exact(double p) {
    static const double a[6] = {
        -3.969683028665376e01,  2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01,  2.506628277459239e00
    };
    static const double b[5] = {
        -5.447609879822406e01,  1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00,   4.374664141464968e00,   2.938163982698783e00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e00,   3.754408661907416e00
    };
    const double p_low = 0.02425;
    const double p_high = 1.0 - p_low;
    if (p < p_low) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        double q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
}

static void derive_canonical_pwv5(uint8_t out_buf[ALIGN_16K]) {
    const double pi = 3.14159265358979323846;
    const double inv_sqrt_2pi = 1.0 / sqrt(2.0 * pi);
    double pos[LUT_SIZE / 2];
    double ss = 0.0;
    for (uint32_t i = 0u; i < LUT_SIZE / 2u; ++i) {
        double a = ndtri_exact(0.5 + (double)i / (double)LUT_SIZE);
        double phi_a = exp(-0.5 * a * a) * inv_sqrt_2pi;
        double phi_b = 0.0;
        if (i + 1u < LUT_SIZE / 2u) {
            double b = ndtri_exact(0.5 + (double)(i + 1u) / (double)LUT_SIZE);
            phi_b = exp(-0.5 * b * b) * inv_sqrt_2pi;
        }
        pos[i] = (double)LUT_SIZE * (phi_a - phi_b);
        ss += pos[i] * pos[i];
    }
    double rms = sqrt(ss / (double)(LUT_SIZE / 2u));
    uint16_t lut_fp16[LUT_SIZE];
    uint8_t  lut_e4m3[LUT_SIZE];
    for (uint32_t i = 0u; i < LUT_SIZE / 2u; ++i) {
        uint16_t h = f64_to_f16_rne(pos[i] / rms);
        lut_fp16[1024u + i] = h;
        lut_fp16[1023u - i] = (uint16_t)(h ^ 0x8000u);
    }
    for (uint32_t i = 0u; i < LUT_SIZE; ++i) {
        lut_e4m3[i] = f32_to_e4m3fn(f16_to_f32(lut_fp16[i]));
    }
    memset(out_buf, 0, ALIGN_16K);
    write_le32(out_buf +  0, MAGIC_PWV5);
    write_le32(out_buf +  4, FORMAT_VER);
    write_le32(out_buf +  8, LUT_SIZE);
    write_le32(out_buf + 12, MUL_CONST);
    write_le32(out_buf + 16, SEED_INIT);
    write_le32(out_buf + 20, LUT_SHIFT);
    write_le32(out_buf + 24, 0u);
    write_le32(out_buf + 28, 0u);
    for (uint32_t i = 0u; i < LUT_SIZE; ++i) {
        write_le16(out_buf + 64u + i * 2u, lut_fp16[i]);
    }
    memcpy(out_buf + 64u + 4096u, lut_e4m3, LUT_SIZE);
    uint64_t payload_hash = xxh64(out_buf + 64u, 4096u + 2048u, 0ULL);
    write_le64(out_buf + 32, payload_hash);
}

/* ---- File helper ---- */
static uint8_t *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open file '%s'\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        fprintf(stderr, "ERROR: fseek failed on '%s'\n", path);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0) {
        fclose(f);
        fprintf(stderr, "ERROR: ftell failed on '%s'\n", path);
        return NULL;
    }
    rewind(f);
    size_t n = (size_t)sz;
    uint8_t *buf = (uint8_t *)malloc(n > 0u ? n : 1u);
    if (!buf) {
        fclose(f);
        fprintf(stderr, "ERROR: out of memory reading '%s'\n", path);
        return NULL;
    }
    if (n > 0u && fread(buf, 1, n, f) != n) {
        free(buf);
        fclose(f);
        fprintf(stderr, "ERROR: short read on '%s'\n", path);
        return NULL;
    }
    fclose(f);
    *out_len = n;
    return buf;
}

/* ---- PWV5 validation ---- */
static bool load_and_validate_pwv5(const char *path, uint16_t lut_fp16[LUT_SIZE],
                                   uint8_t lut_e4m3[LUT_SIZE], uint64_t *out_file_xxh,
                                   uint64_t *out_payload_xxh) {
    size_t len = 0;
    uint8_t *buf = read_file_all(path, &len);
    if (!buf) return false;
    if (len != ALIGN_16K) {
        fprintf(stderr, "ERROR: PWV5 size must be %u bytes, got %zu\n", ALIGN_16K, len);
        free(buf);
        return false;
    }
    uint32_t magic     = read_le32(buf +  0);
    uint32_t version   = read_le32(buf +  4);
    uint32_t lut_size  = read_le32(buf +  8);
    uint32_t mul_const = read_le32(buf + 12);
    uint32_t seed_init = read_le32(buf + 16);
    uint32_t lut_shift = read_le32(buf + 20);
    uint32_t kind      = read_le32(buf + 24);
    uint32_t flags     = read_le32(buf + 28);
    uint64_t exp_hash  = read_le64(buf + 32);

    if (magic != MAGIC_PWV5 || version != FORMAT_VER) {
        fprintf(stderr, "ERROR: invalid PWV5 magic=0x%08x version=%u\n", magic, version);
        free(buf);
        return false;
    }
    if (lut_size != LUT_SIZE || mul_const != MUL_CONST ||
        seed_init != SEED_INIT || lut_shift != LUT_SHIFT ||
        kind != 0u || flags != 0u) {
        fprintf(stderr, "ERROR: invalid PWV5 parameters\n");
        free(buf);
        return false;
    }
    for (size_t i = 40u; i < 64u; ++i) {
        if (buf[i] != 0u) {
            fprintf(stderr, "ERROR: non-zero PWV5 header padding at byte %zu\n", i);
            free(buf);
            return false;
        }
    }
    for (size_t i = 64u + 4096u + 2048u; i < ALIGN_16K; ++i) {
        if (buf[i] != 0u) {
            fprintf(stderr, "ERROR: non-zero PWV5 trailing padding at byte %zu\n", i);
            free(buf);
            return false;
        }
    }
    uint64_t got_hash = xxh64(buf + 64u, 4096u + 2048u, 0ULL);
    if (got_hash != exp_hash) {
        fprintf(stderr, "ERROR: PWV5 payload XXH64 mismatch: got 0x%016llx, expected 0x%016llx\n",
                (unsigned long long)got_hash, (unsigned long long)exp_hash);
        free(buf);
        return false;
    }
    for (uint32_t i = 0u; i < LUT_SIZE; ++i) {
        lut_fp16[i] = read_le16(buf + 64u + i * 2u);
        if (!f16_is_finite(lut_fp16[i])) {
            fprintf(stderr, "ERROR: non-finite PWV5 lut_fp16[%u]\n", i);
            free(buf);
            return false;
        }
        lut_e4m3[i] = buf[64u + 4096u + i];
    }
    for (uint32_t i = 0u; i < LUT_SIZE / 2u; ++i) {
        if (lut_fp16[i] != (uint16_t)(lut_fp16[LUT_SIZE - 1u - i] ^ 0x8000u)) {
            fprintf(stderr, "ERROR: PWV5 lut_fp16 not antisymmetric at index %u\n", i);
            free(buf);
            return false;
        }
    }
    if (out_file_xxh) *out_file_xxh = xxh64(buf, ALIGN_16K, 0ULL);
    if (out_payload_xxh) *out_payload_xxh = got_hash;
    free(buf);
    return true;
}

/* ---- Trellis state decoding: sequential shift register & 32-lane uint64 window ---- */
static bool valid_rate_x2(uint32_t r) {
    return r >= 3u && r <= 10u;
}

static void decode_tile_states_seq(const uint32_t *words, uint32_t rate_x2, uint32_t states[256]) {
    uint32_t ke = rate_x2 >> 1;
    uint32_t ko = (rate_x2 + 1u) >> 1;
    uint32_t st = SEED_INIT;
    uint32_t bit_pos = 0u;
    for (uint32_t p = 0u; p < 256u; ++p) {
        uint32_t kp = (p & 1u) ? ko : ke;
        uint32_t sym = 0u;
        for (uint32_t b = 0u; b < kp; ++b) {
            uint32_t w = bit_pos >> 5;
            uint32_t off = 31u - (bit_pos & 31u);
            sym = (sym << 1) | ((words[w] >> off) & 1u);
            bit_pos++;
        }
        st = ((st << kp) | sym) & 0xFFFFu;
        states[p] = st;
    }
}

static uint32_t virtual_word(const uint32_t *words, uint32_t nwords, uint32_t idx) {
    if (idx == 0u) return SEED_INIT;
    if (idx <= nwords) return words[idx - 1u];
    return 0u;
}

static void decode_tile_states_lane(const uint32_t *words, uint32_t rate_x2, uint32_t states[256]) {
    uint32_t ke = rate_x2 >> 1;
    uint32_t ko = (rate_x2 + 1u) >> 1;
    uint32_t nwords = 4u * rate_x2;
    for (uint32_t l = 0u; l < 32u; ++l) {
        uint32_t b0 = 16u + 4u * l * rate_x2 + ke;
        uint32_t widx = b0 >> 5;
        uint32_t off = b0 & 31u;
        uint64_t t0 = (uint64_t)virtual_word(words, nwords, widx);
        uint64_t t1 = (uint64_t)virtual_word(words, nwords, widx + 1u);
        uint64_t t2 = (uint64_t)virtual_word(words, nwords, widx + 2u);
        uint64_t hi = (t0 << 32) | t1;
        uint64_t bits = (off == 0u) ? hi : ((hi << off) | ((t2 << off) >> 32));
        for (uint32_t pair = 0u; pair < 4u; ++pair) {
            uint32_t s_even = (uint32_t)((bits >> (48u - pair * rate_x2)) & 0xFFFFu);
            uint32_t s_odd  = (uint32_t)((bits >> (48u - pair * rate_x2 - ko)) & 0xFFFFu);
            states[8u * l + 2u * pair]      = s_even;
            states[8u * l + 2u * pair + 1u] = s_odd;
        }
    }
}

static bool decode_tile_u16(const uint32_t *words, uint32_t rate_x2,
                            const uint16_t lut_fp16[LUT_SIZE],
                            uint16_t tile_u16[256], uint32_t states_out[256]) {
    uint32_t st_seq[256];
    uint32_t st_lane[256];
    decode_tile_states_seq(words, rate_x2, st_seq);
    decode_tile_states_lane(words, rate_x2, st_lane);
    for (uint32_t p = 0u; p < 256u; ++p) {
        if (st_seq[p] != st_lane[p]) {
            fprintf(stderr, "ERROR: internal state mismatch at p=%u (seq=%u lane=%u)\n",
                    p, st_seq[p], st_lane[p]);
            return false;
        }
        uint32_t idx = (st_lane[p] * MUL_CONST) >> LUT_SHIFT;
        uint32_t l = p >> 3;
        uint32_t j = p & 7u;
        uint32_t out_r = (l >> 2) + 8u * (j >> 2);
        uint32_t in_c  = 2u * (l & 3u) + (j & 1u) + 8u * ((j >> 1) & 1u);
        tile_u16[out_r * 16u + in_c] = lut_fp16[idx];
        if (states_out) states_out[p] = st_lane[p];
    }
    return true;
}

/* ---- Orthonormal 1D / 2D FWHT-128 ---- */
static void fwht128_1d(double x[128]) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += h * 2) {
            for (int j = 0; j < h; ++j) {
                double a = x[i + j];
                double b = x[i + j + h];
                x[i + j]     = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    double inv = 1.0 / sqrt(128.0);
    for (int i = 0; i < 128; ++i) x[i] *= inv;
}

static void fwht128_2d(double blk[128 * 128]) {
    for (int r = 0; r < 128; ++r) {
        fwht128_1d(blk + (size_t)r * 128u);
    }
    double col[128];
    for (int c = 0; c < 128; ++c) {
        for (int r = 0; r < 128; ++r) col[r] = blk[(size_t)r * 128u + (size_t)c];
        fwht128_1d(col);
        for (int r = 0; r < 128; ++r) blk[(size_t)r * 128u + (size_t)c] = col[r];
    }
}

/* ---- Bounds & overflow helpers ---- */
static bool check_range_u64(uint64_t off, uint64_t len, uint64_t total) {
    return off <= total && len <= total - off;
}

static bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static uint64_t rowblk_meta_pad(uint32_t nbr) {
    return (8ULL - ((uint64_t)nbr & 7ULL)) & 7ULL;
}

static uint64_t rowblk_meta_bytes(uint32_t nbr) {
    return (((uint64_t)nbr + 7ULL) & ~7ULL) + ((uint64_t)nbr + 1ULL) * 8ULL;
}

typedef struct {
    char     name[56];
    uint32_t R;
    uint32_t C;
    uint32_t orig_R;
    uint32_t orig_C;
    uint32_t rate_x2;
    uint32_t flags;
    uint32_t sc_off;
    uint32_t su_off;
    uint32_t sv_off;
    float    snr_db;
    uint64_t word_off;
    uint64_t word_count;
    uint64_t weight_xxh64;
    uint64_t block_meta_off;
} Tfp5TensorMeta;

static bool parse_tensor_meta(const uint8_t *p, Tfp5TensorMeta *m) {
    memcpy(m->name, p, 56u);
    size_t nlen = 0u;
    while (nlen < 56u && m->name[nlen] != '\0') nlen++;
    if (nlen == 0u || nlen == 56u) return false;
    m->R              = read_le32(p +  56);
    m->C              = read_le32(p +  60);
    m->orig_R         = read_le32(p +  64);
    m->orig_C         = read_le32(p +  68);
    m->rate_x2        = read_le32(p +  72);
    m->flags          = read_le32(p +  76);
    m->sc_off         = read_le32(p +  80);
    m->su_off         = read_le32(p +  84);
    m->sv_off         = read_le32(p +  88);
    m->snr_db         = read_f32_le(p + 92);
    m->word_off       = read_le64(p +  96);
    m->word_count     = read_le64(p + 104);
    m->weight_xxh64   = read_le64(p + 112);
    m->block_meta_off = read_le64(p + 120);
    return true;
}

static bool check_orig_dim(uint32_t orig, uint32_t padded) {
    return orig == 0u || (orig <= padded && padded - orig < 128u);
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; *s; ++s) {
        if (*s == '"' || *s == '\\') putchar('\\');
        putchar(*s);
    }
    putchar('"');
}

/* ---- Subcommand: --check-pwv5 ---- */
static int cmd_check_pwv5(const char *pwv5_path) {
    uint16_t lut_fp16[LUT_SIZE];
    uint8_t  lut_e4m3[LUT_SIZE];
    uint64_t file_xxh = 0, payload_xxh = 0;
    if (!load_and_validate_pwv5(pwv5_path, lut_fp16, lut_e4m3, &file_xxh, &payload_xxh)) {
        return 1;
    }
    /* Cross-check analytical derivation reproduces exact canonical PWV5 bytes */
    uint8_t derived[ALIGN_16K];
    derive_canonical_pwv5(derived);
    size_t raw_len = 0;
    uint8_t *raw = read_file_all(pwv5_path, &raw_len);
    if (!raw) return 1;
    bool matches_derived = (raw_len == ALIGN_16K && memcmp(raw, derived, ALIGN_16K) == 0);
    uint64_t lut_fp16_xxh = xxh64(raw + 64u, 4096u, 0ULL);
    uint64_t lut_e4m3_xxh = xxh64(raw + 64u + 4096u, 2048u, 0ULL);
    free(raw);
    if (!matches_derived) {
        fprintf(stderr, "ERROR: PWV5 file does not match normative analytical derivation\n");
        return 1;
    }
    double ss = 0.0;
    for (uint32_t i = 0u; i < LUT_SIZE; ++i) {
        double v = (double)f16_to_f32(lut_fp16[i]);
        ss += v * v;
    }
    double rms = sqrt(ss / (double)LUT_SIZE);
    printf("{\"pwv5_xxh64\":\"0x%016llx\",\"payload_xxh64\":\"0x%016llx\","
           "\"lut_fp16_xxh64\":\"0x%016llx\",\"lut_e4m3_xxh64\":\"0x%016llx\","
           "\"lut_rms_f64\":%.17g,\"matches_derived\":true}\n",
           (unsigned long long)file_xxh,
           (unsigned long long)payload_xxh,
           (unsigned long long)lut_fp16_xxh,
           (unsigned long long)lut_e4m3_xxh,
           rms);
    return 0;
}

/* ---- Subcommand: --decode-tile ---- */
static int cmd_decode_tile(const char *pwv5_path, uint32_t rate_x2, int n_words, char **word_args) {
    if (!valid_rate_x2(rate_x2)) {
        fprintf(stderr, "ERROR: invalid rate_x2=%u (expected 3..10)\n", rate_x2);
        return 1;
    }
    uint32_t expect_words = 4u * rate_x2;
    if ((uint32_t)n_words != expect_words) {
        fprintf(stderr, "ERROR: expected %u words for rate_x2=%u, got %d\n",
                expect_words, rate_x2, n_words);
        return 1;
    }
    uint16_t lut_fp16[LUT_SIZE];
    uint8_t  lut_e4m3[LUT_SIZE];
    if (!load_and_validate_pwv5(pwv5_path, lut_fp16, lut_e4m3, NULL, NULL)) {
        return 1;
    }
    uint32_t words[40];
    for (uint32_t i = 0u; i < expect_words; ++i) {
        char *endp = NULL;
        unsigned long v = strtoul(word_args[i], &endp, 0);
        if (!endp || *endp != '\0') {
            fprintf(stderr, "ERROR: invalid hex word '%s'\n", word_args[i]);
            return 1;
        }
        words[i] = (uint32_t)v;
    }
    uint16_t tile_u16[256];
    uint32_t states[256];
    if (!decode_tile_u16(words, rate_x2, lut_fp16, tile_u16, states)) {
        return 1;
    }
    uint8_t tile_le[512];
    double sum = 0.0, l2 = 0.0;
    for (uint32_t i = 0u; i < 256u; ++i) {
        write_le16(tile_le + i * 2u, tile_u16[i]);
        double v = (double)f16_to_f32(tile_u16[i]);
        sum += v;
        l2 += v * v;
    }
    uint64_t tile_hash = xxh64(tile_le, sizeof(tile_le), 0ULL);

    printf("{\"rate_x2\":%u,\"first8_states\":[", rate_x2);
    for (int i = 0; i < 8; ++i) printf("%s%u", i ? "," : "", states[i]);
    printf("],\"last8_states\":[");
    for (int i = 248; i < 256; ++i) printf("%s%u", (i > 248) ? "," : "", states[i]);
    printf("],\"tile_f16_xxh64\":\"0x%016llx\",\"tile_sum_f64\":%.17g,\"tile_l2_f64\":%.17g}\n",
           (unsigned long long)tile_hash, sum, l2);
    return 0;
}

/* ---- Subcommand: --decode-shard ---- */
static int cmd_decode_shard(const char *pwv5_path, const char *shard_path) {
    uint16_t lut_fp16[LUT_SIZE];
    uint8_t  lut_e4m3[LUT_SIZE];
    if (!load_and_validate_pwv5(pwv5_path, lut_fp16, lut_e4m3, NULL, NULL)) {
        return 1;
    }
    size_t sz = 0;
    uint8_t *buf = read_file_all(shard_path, &sz);
    if (!buf) return 1;

    if (sz < 64u || (sz % ALIGN_16K) != 0u) {
        fprintf(stderr, "ERROR: TFP5 file size %zu is truncated or not 16 KiB aligned\n", sz);
        free(buf);
        return 1;
    }
    uint32_t magic       = read_le32(buf +  0);
    uint32_t version     = read_le32(buf +  4);
    uint32_t num_tensors = read_le32(buf +  8);
    uint32_t hdr_flags   = read_le32(buf + 12);
    uint64_t off_meta    = read_le64(buf + 16);
    uint64_t off_scales  = read_le64(buf + 24);
    uint64_t off_su_sv   = read_le64(buf + 32);
    uint64_t off_weights = read_le64(buf + 40);
    uint64_t tot_scales  = read_le64(buf + 48);
    uint64_t tot_words   = read_le64(buf + 56);

    if (magic != MAGIC_TFP5 || version != FORMAT_VER || hdr_flags != 0u) {
        fprintf(stderr, "ERROR: invalid TFP5 header (magic=0x%08x ver=%u flags=0x%x)\n",
                magic, version, hdr_flags);
        free(buf);
        return 1;
    }
    if ((off_scales % ALIGN_16K) != 0ULL ||
        (off_su_sv % ALIGN_16K) != 0ULL ||
        (off_weights % ALIGN_16K) != 0ULL) {
        fprintf(stderr, "ERROR: TFP5 sections are not 16 KiB aligned\n");
        free(buf);
        return 1;
    }
    uint64_t meta_bytes = 0, sc_bytes = 0, w_bytes = 0;
    if (!checked_mul_u64((uint64_t)num_tensors, 128ULL, &meta_bytes) ||
        !checked_mul_u64(tot_scales, 2ULL, &sc_bytes) ||
        !checked_mul_u64(tot_words, 4ULL, &w_bytes) ||
        off_meta < 64ULL ||
        !check_range_u64(off_meta, meta_bytes, off_scales) ||
        !check_range_u64(off_scales, sc_bytes, off_su_sv) ||
        off_su_sv > off_weights ||
        !check_range_u64(off_weights, w_bytes, (uint64_t)sz)) {
        fprintf(stderr, "ERROR: TFP5 section overlap or out-of-bounds\n");
        free(buf);
        return 1;
    }

    Tfp5TensorMeta *metas = NULL;
    if (num_tensors > 0u) {
        metas = (Tfp5TensorMeta *)calloc(num_tensors, sizeof(Tfp5TensorMeta));
        if (!metas) {
            fprintf(stderr, "ERROR: out of memory\n");
            free(buf);
            return 1;
        }
    }

    uint64_t susv_cap_halfs = (off_weights - off_su_sv) / 2ULL;
    uint64_t max_susv_end_byte = off_su_sv;
    for (uint32_t i = 0u; i < num_tensors; ++i) {
        if (!parse_tensor_meta(buf + off_meta + (uint64_t)i * 128ULL, &metas[i])) {
            fprintf(stderr, "ERROR: empty or unterminated tensor name at index %u\n", i);
            free(metas); free(buf);
            return 1;
        }
        for (uint32_t j = 0u; j < i; ++j) {
            if (strcmp(metas[i].name, metas[j].name) == 0) {
                fprintf(stderr, "ERROR: duplicate tensor name '%s'\n", metas[i].name);
                free(metas); free(buf);
                return 1;
            }
        }
        if ((metas[i].flags & ~7u) != 0u) {
            fprintf(stderr, "ERROR: unknown flags 0x%x on '%s'\n", metas[i].flags, metas[i].name);
            free(metas); free(buf);
            return 1;
        }
        if (!isfinite(metas[i].snr_db) ||
            metas[i].R == 0u || metas[i].C == 0u ||
            (metas[i].R % 128u) != 0u || (metas[i].C % 128u) != 0u ||
            !check_orig_dim(metas[i].orig_R, metas[i].R) ||
            !check_orig_dim(metas[i].orig_C, metas[i].C)) {
            fprintf(stderr, "ERROR: invalid dimensions or SNR on '%s'\n", metas[i].name);
            free(metas); free(buf);
            return 1;
        }
        if (metas[i].flags & FLAG_HAS_SU) {
            if (metas[i].su_off == NO_VEC ||
                !check_range_u64((uint64_t)metas[i].su_off, (uint64_t)metas[i].C, susv_cap_halfs)) {
                fprintf(stderr, "ERROR: out-of-bounds su vector on '%s'\n", metas[i].name);
                free(metas); free(buf);
                return 1;
            }
            uint64_t end_b = off_su_sv + ((uint64_t)metas[i].su_off + (uint64_t)metas[i].C) * 2ULL;
            if (end_b > max_susv_end_byte) max_susv_end_byte = end_b;
        }
        if (metas[i].flags & FLAG_HAS_SV) {
            if (metas[i].sv_off == NO_VEC ||
                !check_range_u64((uint64_t)metas[i].sv_off, (uint64_t)metas[i].R, susv_cap_halfs)) {
                fprintf(stderr, "ERROR: out-of-bounds sv vector on '%s'\n", metas[i].name);
                free(metas); free(buf);
                return 1;
            }
            uint64_t end_b = off_su_sv + ((uint64_t)metas[i].sv_off + (uint64_t)metas[i].R) * 2ULL;
            if (end_b > max_susv_end_byte) max_susv_end_byte = end_b;
        }
    }

    printf("{\"num_tensors\":%u,\"tensors\":[", num_tensors);
    for (uint32_t ti = 0u; ti < num_tensors; ++ti) {
        const Tfp5TensorMeta *m = &metas[ti];
        uint32_t nbr = m->R / 128u;
        uint32_t nbc = m->C / 128u;
        bool per_rb = (m->flags & FLAG_PER_ROWBLK_RATE) != 0u;

        uint8_t  *rb_rates = (uint8_t *)malloc(nbr);
        uint64_t *rb_offs  = (uint64_t *)malloc((size_t)(nbr + 1u) * sizeof(uint64_t));
        if (!rb_rates || !rb_offs) {
            fprintf(stderr, "ERROR: out of memory\n");
            free(rb_rates); free(rb_offs); free(metas); free(buf);
            return 1;
        }

        if (!per_rb) {
            if (!valid_rate_x2(m->rate_x2) || m->block_meta_off != 0ULL) {
                fprintf(stderr, "ERROR: invalid uniform rate_x2=%u or block_meta_off on '%s'\n",
                        m->rate_x2, m->name);
                free(rb_rates); free(rb_offs); free(metas); free(buf);
                return 1;
            }
            uint64_t exp_w = (uint64_t)nbr * (uint64_t)nbc * 256ULL * (uint64_t)m->rate_x2;
            if (m->word_count != exp_w) {
                fprintf(stderr, "ERROR: uniform word_count mismatch on '%s'\n", m->name);
                free(rb_rates); free(rb_offs); free(metas); free(buf);
                return 1;
            }
            rb_offs[0] = 0ULL;
            for (uint32_t br = 0u; br < nbr; ++br) {
                rb_rates[br] = (uint8_t)m->rate_x2;
                rb_offs[br + 1u] = rb_offs[br] + (uint64_t)nbc * 256ULL * (uint64_t)m->rate_x2;
            }
        } else {
            uint64_t bm_bytes = rowblk_meta_bytes(nbr);
            if (m->rate_x2 != 0u ||
                m->block_meta_off == 0ULL ||
                (m->block_meta_off & 7ULL) != 0ULL ||
                m->block_meta_off < max_susv_end_byte ||
                !check_range_u64(m->block_meta_off, bm_bytes, off_weights)) {
                fprintf(stderr, "ERROR: invalid mixed block_meta_off or rate_x2 on '%s'\n", m->name);
                free(rb_rates); free(rb_offs); free(metas); free(buf);
                return 1;
            }
            const uint8_t *bm = buf + m->block_meta_off;
            uint64_t pad = rowblk_meta_pad(nbr);
            for (uint64_t pi = 0ULL; pi < pad; ++pi) {
                if (bm[nbr + pi] != 0u) {
                    fprintf(stderr, "ERROR: non-zero padding in block_meta on '%s'\n", m->name);
                    free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
            }
            uint64_t offs_pos = (uint64_t)nbr + pad;
            uint64_t cur = 0ULL;
            rb_offs[0] = read_le64(bm + offs_pos);
            if (rb_offs[0] != 0ULL) {
                fprintf(stderr, "ERROR: rowblk_word_offs[0] != 0 on '%s'\n", m->name);
                free(rb_rates); free(rb_offs); free(metas); free(buf);
                return 1;
            }
            for (uint32_t br = 0u; br < nbr; ++br) {
                uint8_t r = bm[br];
                if (!valid_rate_x2(r)) {
                    fprintf(stderr, "ERROR: invalid rowblk_rates[%u]=%u on '%s'\n", br, r, m->name);
                    free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
                rb_rates[br] = r;
                cur += (uint64_t)nbc * 256ULL * (uint64_t)r;
                uint64_t nxt = read_le64(bm + offs_pos + (uint64_t)(br + 1u) * 8ULL);
                if (nxt != cur) {
                    fprintf(stderr, "ERROR: rowblk_word_offs[%u] mismatch on '%s'\n", br + 1u, m->name);
                    free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
                rb_offs[br + 1u] = nxt;
            }
            if (cur != m->word_count) {
                fprintf(stderr, "ERROR: rowblk_word_offs[%u] != word_count on '%s'\n", nbr, m->name);
                free(rb_rates); free(rb_offs); free(metas); free(buf);
                return 1;
            }
        }

        uint64_t n_sc = (uint64_t)nbr * (uint64_t)nbc;
        if (!check_range_u64((uint64_t)m->sc_off, n_sc, tot_scales) ||
            !check_range_u64(m->word_off, m->word_count, tot_words)) {
            fprintf(stderr, "ERROR: scale or weight range out of bounds on '%s'\n", m->name);
            free(rb_rates); free(rb_offs); free(metas); free(buf);
            return 1;
        }

        /* Verify exact per-tensor weight_xxh64 */
        const uint8_t *w_ptr = buf + off_weights + m->word_off * 4ULL;
        uint64_t got_w_xxh = xxh64(w_ptr, (size_t)(m->word_count * 4ULL), 0ULL);
        if (got_w_xxh != m->weight_xxh64) {
            fprintf(stderr, "ERROR: weight XXH64 mismatch on '%s': got 0x%016llx, expected 0x%016llx\n",
                    m->name, (unsigned long long)got_w_xxh, (unsigned long long)m->weight_xxh64);
            free(rb_rates); free(rb_offs); free(metas); free(buf);
            return 1;
        }

        /* Dequantize full [R, C] in binary64 */
        double *W = (double *)malloc((size_t)m->R * (size_t)m->C * sizeof(double));
        if (!W) {
            fprintf(stderr, "ERROR: out of memory allocating matrix '%s'\n", m->name);
            free(rb_rates); free(rb_offs); free(metas); free(buf);
            return 1;
        }
        double blk[128 * 128];
        uint32_t tile_w[40];
        uint16_t tile_u16[256];

        for (uint32_t br = 0u; br < nbr; ++br) {
            uint32_t r2 = rb_rates[br];
            uint32_t tw = 4u * r2;
            uint64_t rb_base = rb_offs[br];
            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                uint16_t sc_h = read_le16(buf + off_scales + ((uint64_t)m->sc_off + (uint64_t)br * nbc + bc) * 2ULL);
                if (!f16_is_finite(sc_h)) {
                    fprintf(stderr, "ERROR: non-finite scale on '%s'\n", m->name);
                    free(W); free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
                double sc = (double)f16_to_f32(sc_h);
                uint64_t blk_base = rb_base + (uint64_t)bc * 64ULL * (uint64_t)tw;
                for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
                    for (uint32_t tr8 = 0u; tr8 < 8u; ++tr8) {
                        uint64_t t_base = blk_base + (uint64_t)(8u * tc8 + tr8) * (uint64_t)tw;
                        for (uint32_t wi = 0u; wi < tw; ++wi) {
                            tile_w[wi] = read_le32(w_ptr + (t_base + wi) * 4ULL);
                        }
                        if (!decode_tile_u16(tile_w, r2, lut_fp16, tile_u16, NULL)) {
                            free(W); free(rb_rates); free(rb_offs); free(metas); free(buf);
                            return 1;
                        }
                        for (uint32_t rr = 0u; rr < 16u; ++rr) {
                            for (uint32_t cc = 0u; cc < 16u; ++cc) {
                                double qv = (double)f16_to_f32(tile_u16[rr * 16u + cc]);
                                blk[(size_t)(tr8 * 16u + rr) * 128u + (size_t)(tc8 * 16u + cc)] = qv * sc;
                            }
                        }
                    }
                }
                fwht128_2d(blk);
                for (uint32_t rr = 0u; rr < 128u; ++rr) {
                    double *dst = W + (size_t)(br * 128u + rr) * (size_t)m->C + (size_t)(bc * 128u);
                    memcpy(dst, blk + (size_t)rr * 128u, 128u * sizeof(double));
                }
            }
        }

        if (m->flags & FLAG_HAS_SV) {
            for (uint32_t r = 0u; r < m->R; ++r) {
                uint16_t sv_h = read_le16(buf + off_su_sv + ((uint64_t)m->sv_off + r) * 2ULL);
                if (!f16_is_finite(sv_h)) {
                    fprintf(stderr, "ERROR: non-finite sv on '%s'\n", m->name);
                    free(W); free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
                double sv = (double)f16_to_f32(sv_h);
                double *row = W + (size_t)r * (size_t)m->C;
                for (uint32_t c = 0u; c < m->C; ++c) row[c] *= sv;
            }
        }
        if (m->flags & FLAG_HAS_SU) {
            for (uint32_t c = 0u; c < m->C; ++c) {
                uint16_t su_h = read_le16(buf + off_su_sv + ((uint64_t)m->su_off + c) * 2ULL);
                if (!f16_is_finite(su_h)) {
                    fprintf(stderr, "ERROR: non-finite su on '%s'\n", m->name);
                    free(W); free(rb_rates); free(rb_offs); free(metas); free(buf);
                    return 1;
                }
                double su = (double)f16_to_f32(su_h);
                for (uint32_t r = 0u; r < m->R; ++r) {
                    W[(size_t)r * (size_t)m->C + (size_t)c] *= su;
                }
            }
        }

        uint32_t eff_R = m->orig_R ? m->orig_R : m->R;
        uint32_t eff_C = m->orig_C ? m->orig_C : m->C;
        double sum_f64 = 0.0, l2_sq = 0.0;
        for (uint32_t r = 0u; r < eff_R; ++r) {
            for (uint32_t c = 0u; c < eff_C; ++c) {
                float v = (float)W[(size_t)r * (size_t)m->C + (size_t)c];
                double vd = (double)v;
                sum_f64 += vd;
                l2_sq += vd * vd;
            }
        }
        double l2_norm = sqrt(l2_sq);

        /* Deterministic sample points covering corners, center, and last valid element */
        uint32_t sr[5] = { 0u, 0u, eff_R / 2u, eff_R - 1u, (eff_R * 3u) / 4u };
        uint32_t sc_idx[5] = { 0u, eff_C - 1u, eff_C / 2u, eff_C - 1u, eff_C / 3u };

        if (ti > 0u) putchar(',');
        printf("{\"name\":");
        print_json_escaped(m->name);
        printf(",\"R\":%u,\"C\":%u,\"orig_R\":%u,\"orig_C\":%u,"
               "\"rate_x2\":%u,\"flags\":%u,\"weight_xxh64\":\"0x%016llx\","
               "\"l2_norm_f64\":%.17g,\"sum_f64\":%.17g,\"samples\":[",
               m->R, m->C, eff_R, eff_C,
               m->rate_x2, m->flags, (unsigned long long)got_w_xxh,
               l2_norm, sum_f64);
        for (int s = 0; s < 5; ++s) {
            float sv = (float)W[(size_t)sr[s] * (size_t)m->C + (size_t)sc_idx[s]];
            printf("%s[%u,%u,%.9g]", s ? "," : "", sr[s], sc_idx[s], (double)sv);
        }
        printf("]}");

        free(W);
        free(rb_rates);
        free(rb_offs);
    }
    printf("]}\n");
    free(metas);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "--check-pwv5") == 0) {
        return cmd_check_pwv5(argv[2]);
    }
    if (argc >= 5 && strcmp(argv[1], "--decode-tile") == 0) {
        uint32_t rate_x2 = (uint32_t)strtoul(argv[3], NULL, 10);
        return cmd_decode_tile(argv[2], rate_x2, argc - 4, argv + 4);
    }
    if (argc >= 4 && strcmp(argv[1], "--decode-shard") == 0) {
        return cmd_decode_shard(argv[2], argv[3]);
    }
    fprintf(stderr,
            "Usage:\n"
            "  %s --check-pwv5 <pw_v5_tables.bin>\n"
            "  %s --decode-tile <pw_v5_tables.bin> <rate_x2> <hex_u32_words...>\n"
            "  %s --decode-shard <pw_v5_tables.bin> <shard.tffp5>\n",
            argv[0], argv[0], argv[0]);
    return 2;
}
```
<!-- spec-c:end -->

---

## 9. Normative Embedded Test Vectors

The JSON block below provides deterministic tile-level and codebook-level conformance vectors across all 8 rates (`rate_x2 = 3..10`, `1.5..5.0 bpw`). Full binary `.tffp5` shard fixtures and expected SHA-256 / L2 / sample values live in `spec/vectors/` and are verified jointly by `check_spec.py`.

<!-- spec-vectors:begin -->
```json
{
  "format": "TFQ5",
  "version": 5,
  "pwv5": {
    "bytes": 16384,
    "pwv5_xxh64": "0xd94ffc03d8b9c9d8",
    "payload_xxh64": "0x199fbd51c959fd69",
    "lut_fp16_xxh64": "0xd4cd964a0c5fe993",
    "lut_e4m3_xxh64": "0xf85817b591d59aa9",
    "sha256": "b1c5079b768b8ecfad7f8ee6c1fb5d23d16b719c4ea7fff176de285b2b849a3a",
    "lut_rms_f64": 0.9999972948480771
  },
  "rate_vectors": [
    {
      "rate_x2": 3,
      "bpw": 1.5,
      "k_even": 1,
      "k_odd": 2,
      "tile_words": 12,
      "words_hex": [
        "0x8d11a787", "0x4f15643e", "0x4ab11354", "0x10b9aa7e",
        "0xf6e7e079", "0xcbb69a61", "0x7858baad", "0xbe11defc",
        "0x2d4de36d", "0x8ae8ca7e", "0x4244c83f", "0x0daa3ae6"
      ],
      "first8_states": [46261, 53972, 42408, 38563, 11590, 46362, 27188, 43217],
      "last8_states": [46407, 54557, 43578, 43243, 20951, 18268, 36537, 15078],
      "tile_f16_xxh64": "0x53965213d895f9af",
      "tile_sum_f64": 6.3433990478515625,
      "tile_l2_f64": 238.94656304945238
    },
    {
      "rate_x2": 4,
      "bpw": 2.0,
      "k_even": 2,
      "k_odd": 2,
      "tile_words": 16,
      "words_hex": [
        "0x8f6043e2", "0xace565e5", "0x55c1394c", "0xd5f7ea54",
        "0x9ea22323", "0xd3a11d0e", "0x5314137d", "0x6d6f5997",
        "0xbbf8b298", "0x8cac8f09", "0x77ae2542", "0x963f734e",
        "0xa0fd8d60", "0xcd0fbb5f", "0x7b5974f9", "0x63406809"
      ],
      "first8_states": [26986, 42408, 38563, 23183, 27197, 43254, 41944, 36704],
      "last8_states": [36097, 13318, 53274, 16488, 416, 1664, 6658, 26633],
      "tile_f16_xxh64": "0x5d50abd81f58f8c5",
      "tile_sum_f64": -3.0795836448669434,
      "tile_l2_f64": 235.0395593416781
    },
    {
      "rate_x2": 5,
      "bpw": 2.5,
      "k_even": 2,
      "k_odd": 3,
      "tile_words": 20,
      "words_hex": [
        "0xf28dbce0", "0xa02cea9e", "0x71ab2d29", "0xff59aa53",
        "0x06848715", "0xf138ea79", "0x8c31ff51", "0x522aaf9b",
        "0x1cf18157", "0x38b4a19d", "0xf36f232a", "0xd96b8a73",
        "0xcc644a65", "0x7fcebb0c", "0xdd7a2534", "0x70a35217",
        "0x99e92b12", "0x3926de7b", "0xda643a13", "0x3c22eea8"
      ],
      "first8_states": [26987, 19294, 11641, 27594, 44840, 31046, 58651, 10459],
      "last8_states": [53000, 30789, 57623, 2235, 8942, 6005, 24021, 61096],
      "tile_f16_xxh64": "0x2b79d8f60bd743a7",
      "tile_sum_f64": 0.41742706298828125,
      "tile_l2_f64": 261.8003580237855
    },
    {
      "rate_x2": 6,
      "bpw": 3.0,
      "k_even": 3,
      "k_odd": 3,
      "tile_words": 24,
      "words_hex": [
        "0x540d785a", "0xb12ff9e8", "0x45702be0", "0x20e46193",
        "0x056f6143", "0xff55802c", "0x0f555f28", "0x2d5ab7ce",
        "0x4e0f69a3", "0x52b4af46", "0x59cdf972", "0xa13b1877",
        "0x9587d9ad", "0x11e831ad", "0x7675b074", "0x9233f6b0",
        "0x8a312f0b", "0xdd62e348", "0x0c9b0567", "0xfa9c1268",
        "0x600dd0cd", "0xf35bef9e", "0xd9b44212", "0x81489677"
      ],
      "first8_states": [53970, 38549, 46248, 42304, 10758, 20533, 33199, 3448],
      "last8_states": [37898, 41042, 657, 5257, 42059, 8793, 4814, 38519],
      "tile_f16_xxh64": "0x4677f4193a41968e",
      "tile_sum_f64": 22.054752349853516,
      "tile_l2_f64": 240.13332151110808
    },
    {
      "rate_x2": 7,
      "bpw": 3.5,
      "k_even": 3,
      "k_odd": 4,
      "tile_words": 28,
      "words_hex": [
        "0x0a0b3085", "0x6a2c62c6", "0xae3b6650", "0xcc53bb6a",
        "0xf1e93156", "0x55a7ed5c", "0xf751fe9f", "0xecbe844b",
        "0xc3b5de8b", "0xee70b6bd", "0xded6251e", "0x5db98759",
        "0x3c779966", "0xf15b282c", "0x9f581839", "0x347d631c",
        "0x94cbdb88", "0xb59a8116", "0xfd0e438d", "0xccf225a1",
        "0xa693b901", "0xe6c8032c", "0x928c7105", "0x10025f99",
        "0x5e2cccbd", "0x57f88906", "0xf3007223", "0x88ec07eb"
      ],
      "first8_states": [53968, 11525, 26664, 33410, 5142, 16742, 2864, 45832],
      "last8_states": [4548, 7239, 57915, 9136, 7552, 55311, 49278, 2027],
      "tile_f16_xxh64": "0x8a296a39636020a9",
      "tile_sum_f64": -19.656478881835938,
      "tile_l2_f64": 235.67801502812654
    },
    {
      "rate_x2": 8,
      "bpw": 4.0,
      "k_even": 4,
      "k_odd": 4,
      "tile_words": 32,
      "words_hex": [
        "0x3c2741a1", "0xc743cde1", "0xbde5024d", "0xaedcf9a8",
        "0x4a32a744", "0xfd4a93d4", "0x75b99695", "0x7db6bf62",
        "0x8541d739", "0x0f8f19aa", "0xa9a59de9", "0x8e7a4a11",
        "0xaea68626", "0x85dd9d19", "0x9e0da0ed", "0xf29f4fc4",
        "0xae919060", "0x1d177a9d", "0x720a4238", "0x5f2b144e",
        "0xebfb2684", "0x57667ff1", "0xa5662d5a", "0x79c39d8d",
        "0x9233824f", "0x033491e4", "0x75807b8b", "0x2cccd40a",
        "0xcdea4563", "0xf2b3d0bc", "0x7db8b578", "0x6d1c52fd"
      ],
      "first8_states": [42403, 23100, 41922, 15399, 49780, 10049, 29722, 16801],
      "last8_states": [22406, 30829, 34513, 27932, 53701, 7250, 50479, 21245],
      "tile_f16_xxh64": "0x5bf1796e93e4ef7a",
      "tile_sum_f64": 5.652426242828369,
      "tile_l2_f64": 248.1111319576405
    },
    {
      "rate_x2": 9,
      "bpw": 4.5,
      "k_even": 4,
      "k_odd": 5,
      "tile_words": 36,
      "words_hex": [
        "0x3519696a", "0xdbcd9bca", "0x53f07d95", "0xa257c646",
        "0xb1a6ff2f", "0xf2fdc024", "0x8369c9a4", "0x108937b1",
        "0x3ca5d7dc", "0x66e6b581", "0x52684619", "0xc34c7d49",
        "0xd401e04a", "0x5cbaf1c5", "0x4c5a8df1", "0x1db54e14",
        "0x5a557915", "0x6f5294e7", "0xd8b38112", "0x7f69cf53",
        "0x4d8bfe99", "0xf5de5b15", "0x8d93f528", "0x14932e33",
        "0x1ab4dea0", "0x06e4d203", "0xe35084c4", "0x7eaa8d6c",
        "0x647c0604", "0xf4166cc1", "0x909a53ce", "0x5639f80b",
        "0xfde6d9f4", "0x98b5925d", "0xfe209a7a", "0xec2ead63"
      ],
      "first8_states": [42403, 46186, 18083, 54373, 18010, 52043, 46261, 38573],
      "last8_states": [39546, 20317, 62936, 47883, 45242, 5974, 30059, 44387],
      "tile_f16_xxh64": "0x757185cefff71a8b",
      "tile_sum_f64": -26.919475555419922,
      "tile_l2_f64": 244.31199850760459
    },
    {
      "rate_x2": 10,
      "bpw": 5.0,
      "k_even": 5,
      "k_odd": 5,
      "tile_words": 40,
      "words_hex": [
        "0xff979114", "0x222b33a2", "0xbd5d8ea0", "0x61133f7e",
        "0xd9740baf", "0x006b71c1", "0x85f33025", "0xeeb9fa3a",
        "0x998c609b", "0x2b773d4f", "0xf3ab58ea", "0x937b5d32",
        "0x7b4ecdc4", "0x3515b61d", "0x014200ad", "0xc9e3b314",
        "0xa12a4687", "0x3570aa7d", "0xdf1f6fa1", "0xad823f1e",
        "0xf178ad84", "0x3ac39a97", "0xb0d79ed4", "0x4f753cad",
        "0x90a0730d", "0xd989dc9d", "0xeb320f31", "0xc7335d40",
        "0xfbaf4e5b", "0x59381cec", "0xe9e53f0b", "0xd783237f",
        "0x301feabe", "0xd10a3957", "0x5e852668", "0xe5b14a02",
        "0x2875400e", "0x70997aa2", "0x0de11a7a", "0x73d1b264"
      ],
      "first8_states": [19295, 27646, 32715, 63865, 12066, 58437, 34977, 5154],
      "last8_states": [9039, 27113, 15673, 42813, 59299, 62572, 36243, 45668],
      "tile_f16_xxh64": "0x6d215f3d84c40a85",
      "tile_sum_f64": -3.203188896179199,
      "tile_l2_f64": 300.30814600429676
    }
  ]
}
```
<!-- spec-vectors:end -->
