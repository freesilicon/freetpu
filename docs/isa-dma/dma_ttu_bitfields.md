# Tensor G5 (`buenos_a0`) & Tensor G6 (`santafe_a0`) DMA, TTU & SRAM Tiling Bitfields

Sections 1-9 describe Tensor G5. [Section 10](#10-tensor-g6-santafe_a0-packet-widths) lists what changes on Tensor G6. Both are implemented by the profile-driven encoders in [`edgetpu_packets.hpp`](../../freetile/include/freetile/edgetpu_packets.hpp).

Exact offline-recovered `buenos_a0` DMA, Tensor Traversal Unit (TTU), DIVE IR binding, and SRAM scaling specification across **77 compiled `.dgc0` artifacts** (`3` baseline + `27` Batch 0 + `35` Batch 1 + `12` Batch 2, spanning `1 B .. 262,144 B`).

- **Machine-verified decoder**: [verify_dma_decoder.py](../../tools/verify_dma_decoder.py) (`0` failures across all `77` `.dgc0`s: `74` TPU models + `3` RV64-only `Reshape` models)
- **Hardware config source**: `compiler__buenos_a0_config.txt` (`2` cores, `16` tiles `[4x4 snake]`, `786,432 B` narrow memory/core, `1,048,576 B` shared memory unit, `1` instruction queue, `1` DMA descriptor queue, `1` DMA data queue, `4` sync watchers)

---

## 1. DIVE VM IR -> Hardware Chunk DMA Lifecycle

All `buenos_a0` `.dgc0` binaries carry an RV64 DIVE interpreter (`tensor[3]`) and a `DIVE` module (`tensor[2]`, `"dive_vm_ir"`). Hardware execution follows strict chunk staging:

### Chunk Topologies Observed

| Topology | Chunk Count | Models Observed | Chunk Sequence |
|---|---:|---|---|
| **RV64 `Copy` only (`Reshape`)** | `0` | All 3 `dma_reshape_*` | Pure RV64 DIVE `Copy` op (`output_0`); `hardware_instruction_chunks = []`. |
| **Unary / aligned `Slice`** | `5` | `Quantize`, `Relu`, `Logistic`, aligned `Slice` (`origin`, `4_4`, `h_contig`, `c_off4`, `c_off16`, `w_off3`) | `ch[0]` prolog (`320 B`) -> `ch[1]` `before_flexible_dma__tpu_input` (`80 B`) -> `ch[2]` `after_request_flexible_dma` input (`64 B`) -> `ch[3]` `before_flexible_dma__tpu_output` -> `ch[4]` `after_request_flexible_dma` output + `finish_and_sleep`. |
| **Dual-input (`Add`, `Mul`, `Concat`) / Parameterized (`FC`, `Conv2D`, unaligned `Slice`)** | `7` | `Add`, `Mul`, `Concat` (`axis=1,2,3`), `FC`, `Conv2D`, `b2_slice_c_off1` | `ch[0]` prolog -> `ch[1..2]` `input_0` -> `ch[3..4]` `input_1` or `parameter` -> `ch[5..6]` `output_0` + `finish_and_sleep`. |
| **2-Op Graph (`Conv1x1 + Add`)** | `9` | `pipe2_conv1x1_add_1x16x16x16` | Prolog + `in0` (`1,2`) + `param` (`3,4`) + `in1` (`5,6`) + `out` (`7,8`). Note: `pipe2_add_logistic` and `pipe2_fc_relu` fuse compute into `7` chunks. |

### Exact DIVE Host <-> TPU Sequence (FC Example)

1. Host caches cleaned/invalidated via `CacheCleanInvalidate` (`op_type=61`), base pointers retrieved via `GetTensorAddress` (`op_type=59`).
2. `DispatchHardwareInstruction` (`op_type=47`) sends `chunk[0]` (`program_prolog_hw_instructions_0`, always `320 B`).
3. **For each DMA stream** (`input_0`, optional `input_1`/`parameter`, `output_0`):
   - `DispatchHardwareInstruction` sends **`before_flexible_dma_*`**: prepares narrow/wide SRAM ring + TTU traversal (`0x940`, `0x980`). On `input_0`, `chunk[1]` is always `80 B` (`0x680` prolog guard + `48 B` `0x940`).
   - **`PutBits` (`op_type=50`)**: patches `chunk_index = k`, **`offset = 37`, `bit_width = 64`** inside the next chunk's `0xa40` descriptor with the runtime DRAM tensor address. The offset counts **bits** (`word = offset >> 6`, `shift = offset & 63`), so the address lands in `[100:37]`.
   - `DispatchHardwareInstruction` sends **`after_request_flexible_dma_*`** (`chunk[k]`): issues the `64 B` **`0xa40`** flexible DMA request. For `output_0`, the final chunk also appends the `64 B` **`0x9c0`** output DMA tail immediately at `[64:128]` followed by narrow-to-wide unpack / sync / `finish_and_sleep`.
4. `WaitForFenceCompletion` (`op_type=51`, `"halt"`) + final `CacheCleanInvalidate`.

> **Important `dgc0_dump.py` caveat**: [dgc0_dump.py](../../tools/dgc0/dgc0_dump.py#L628-L629) applies a 13-bit mask `0x1FFF` to `w6 >> 51` when printing `decoded_dma_head_64b`, which truncates transfers `> 8,192 B`. The true `0xa40` size fields span **32 bits** across `w6:w7`.

---

## 2. Flexible DMA 64-Byte Descriptor (`opcode = 0xa40`)

Emitted at `chunk[2]`, `chunk[4]`, ..., and `chunk[-1][0:64]`. Verified across **184 / 184 instances** (`89` inputs, `21` params, `74` outputs) with `0` failures.

| Global Bits | `[word:bits]` | Width | Field | Verified Value / Formula |
|---|---|---:|---|---|
| `[11:0]` | `w0[11:0]` | 12 | `opcode` | `0xa40` (`[5:0]=0`, `[11:6]=0x29`) |
| `[31:12]` | `w0[31:12]` | 20 | `hw_seq_id` | Monotonic per-instruction sequence counter (`9` on `ch[2]`, increments through program). Upper 4 bits `0` in every verified packet |
| `[34:32]` | `w0[34:32]` | 3 | `kind` | `1`=input, `2`=parameter, `3`=output |
| `[36:35]` | `w0[36:35]` | 2 | flags | Always `0` |
| **`[100:37]`** | `(w0 >> 37) \| (w1[36:0] << 27)` | **64** | **`dram_base_addr`** | **Bit offset `37`, width `64`**, patched by DIVE `PutBits` at runtime. At rest it holds the DMA slot number, which is why `w0[39:32]` reads as the channel tag `(slot << 5) \| kind` (`0x01`, `0x21`, `0x41`, `0x22`, `0x23`, `0x43`, `0x63`) |
| `[360:101]` | `w1[63:37], w2, w3, w4, w5[40:0]` | 4 x 65 | `loops` | Four loops of 33-bit stride + 32-bit trip. Loop 0 has stride `1` (`w1 = 0x00000020_00000000`); everything else is `0` |
| `[364:361]` | `w5[44:41]` | 4 | `affects_address` | Per-loop mask, always `0x1` (`w5[63:40] = 0x2`) |
| `[430:365]` | `w5[63:45], w6[46:0]` | 66 | `reserved` | Always `0` |
| `[434:431]` | `w6[50:47]` | 4 | `slot_b431` | Always `0x1` (`w6[50:0] = 0x00008000_00000000`) |
| **`[466:435]`** | `((w6 >> 51) \| ((w7 & 0x7FFFF) << 13)) & 0xFFFFFFFF` | **32** | **`prod_dma_bytes - 1`** | Total AXI/DMA transfer byte count minus 1 |
| **`[498:467]`** | `(w7 >> 19) & 0xFFFFFFFF` | **32** | **`cons_dma_bytes - 1`** | Equals `prod_dma_bytes - 1` on all `184` verified descriptors |
| `[499]` | `w7[51]` | 1 | `flag` | `0` in every verified packet |
| `[501:500]` | `w7[53:52]` | 2 | `slc_invalidate_hints` | Two system-level-cache invalidation hints, `0` in every verified packet |
| `[511:502]` | `w7[63:54]` | 10 | padding | Always `0` |

> **Correction:** earlier revisions read offset `37` as a byte offset and placed `dram_base_addr` at `[359:296]`. Those bits belong to a loop counter. Runtimes that let DIVE apply `PutBits` were never affected; an emitter that writes the address itself must use `[100:37]`.

This is the compact 64-byte (4-flit) form. The 96-byte (6-flit) form inserts a 194-bit decompression block at `[692:499]` and moves the 3-bit tail to `[695:693]` (see [`phase8_huffman_w4a16_spec.md`](../isa-gemm/phase8_huffman_w4a16_spec.md)).

### Exact Transfer Size Alignment Rule

- **Inputs (`kind == 1`) & Parameters (`kind == 2`)**: `dma_bytes = exact_tensor_bytes` (no alignment padding; verified down to `1 B`, `5 B`, `17 B`, `49 B`, `65 B`, `96 B`, `4128 B`, `16,640 B`, `262,144 B`).
- **Outputs (`kind == 3`)**: **rounded UP to 4-byte multiple**:
  ```python
  out_dma_bytes = ((out_bytes + 3) // 4) * 4
  ```
  Verified on unaligned `Quantize` sweeps: `1->4`, `5->8`, `17->20`, `49->52`, `65->68`, and exact multiples (`4..262144`).

---

## 3. Output DMA Tail 64-Byte Descriptor (`opcode = 0x9c0`)

Immediately follows the output `0xa40` at `chunk[-1][64:128]` (words `w8..w15`). Verified across **74 / 74 outputs** (`4 B .. 262,144 B` aligned DMA bytes) with `0` failures.

| Global Bits (from `0x9c0` base) | `[rel_word:bits]` | Width | Field | Verified Value / Formula |
|---|---|---:|---|---|
| `[11:0]` | `w8[11:0]` | 12 | `opcode` | `0x9c0` (`[5:0]=0`, `[11:6]=0x27`) |
| `[27:12]` | `w8[27:12]` | 16 | `hw_seq_id` | Always `output_0xa40.hw_seq_id + 1` |
| `[49:28]` | `w8[49:28]` | 22 | `reserved_0` | Always `0` |
| **`[50]`** | `w8[50]` | 1 | **`single_beat_le32`** | `1` iff `out_dma_bytes <= 32` (`ceil(out_dma_bytes / 32) == 1`), else `0` |
| `[63:51]` | `w8[63:51]` | 13 | `reserved_1` | Always `0` |
| **`[127:64]`** | `w9[63:0]` | 64 | **`beat32_count_m1_shl5`** | `(((out_dma_bytes + 31) // 32) - 1) << 5` (`0` for `4..32 B`, `0x20` for `52/64 B`, `0x40` for `68 B`, `0x17fe0` for `98,304 B`, `0x3ffe0` for `262,144 B`) |
| `[255:128]` | `w10, w11` | 128 | `reserved_2` | Always `0` |
| `[300:256]` | `w12[44:0]` | 45 | `reserved_3` | Always `0` |
| **`[301]`** | `w12[45]` | 1 | **`multi_beat_gt32`** | `1` iff `out_dma_bytes > 32`, else `0` (`1 ^ w8[50]`) |
| `[303:302]` | `w12[47:46]` | 2 | `reserved_4` | Always `0` |
| `[307:304]` | `w12[51:48]` | 4 | `const_0xc` | Always `0xC` |
| **`[310:306]`** *(overlaps top bits of `0xC` via `[51:50]`)* | `w12[54:50]` | 5 | **`tail_beat_bytes_m1`** | `(out_dma_bytes - 1) % 32` (`3` for `4 B` / `68 B`, `19` for `20 B` / `52 B`, `31` for `32 B` / `4128 B` / `>=32 B` multiples; bit `1` of `0xC` at `[51:50]=0b11` encodes `(rem % 4 == 3)`!) |
| **`[315:311]`** | `w12[59:55]` | 5 | **`first_beat_cap_m1`** | `min(out_dma_bytes, 32) - 1` (`3` for `4 B`, `19` for `20 B`, `31` for `>=32 B`) |
| `[319:316]` | `w12[63:60]` | 4 | `reserved_5` | Always `0` |
| `[383:320]` | `w13` | 64 | `reserved_6` | Always `0` |
| **`[447:384]`** | `w14[63:0]` | 64 | **`dma_byte_len_tag`** | **`(out_dma_bytes << 15) \| 0x4040`** (`4 B -> 0x24040`, `20 B -> 0xa4040`, `52 B -> 0x1a4040`, `68 B -> 0x224040`, `98304 B -> 0xc0004040`, `262144 B -> 0x200004040`) |
| `[511:448]` | `w15` | 64 | `reserved_7` | Always `0` |

*Note on `w12[51:48]` vs `w12[54:50]`*: Because `out_dma_bytes` is always 4-byte aligned, `(out_dma_bytes - 1) & 3 == 3`, so `w12[51:50] == 0b11` and `w12[49:48] == 0b00` (`w12[51:48] == 0xC`) holds unconditionally across all `74` outputs.

---

## 4. `chunk[1]` (`before_flexible_dma__tpu_input_from_input_0`, `80 B`)

Verified identically across **74 / 74** TPU models (`10 x u64`):

- **`w0..w3` (`bytes [0:32]`)**: Fixed `32 B` prolog/fence guard (`opcode = 0x680` + `0x3c0` sync):
  - `w0 = 0x00000000_7FFFF680`
  - `w1 = 0x000FFFF8_000003C0`
  - `w2 = 0x00000000_00000000`
  - `w3 = 0x00000000_00000000`
- **`w4..w9` (`bytes [32:80]`)**: Standard **48-byte `0x940`** descriptor configuring `input_0` (`hw_seq_id = 0x0008`).

---

## 5. Narrow SRAM Ring & TTU Loop Setup (`opcode = 0x940`, `48 B` / `6 x u64`)

Appears in `chunk[1][32:80]` (`input_0`), at tails of `before_flexible_dma__tpu_input1` (`Add`/`Mul`/`Concat`), and at heads of `before_flexible_dma__tpu_output` for parameterized kernels (`FC`, `Conv2D`, `b2_slice_c_off1`). Verified across **110 / 110 instances** (`89` inputs, `21` params) with `0` failures.

The packet is **323 bits**. Let `R` be the ring size in 32 B rows (`512` = 16 KiB for activations, `4096` = 128 KiB for parameters), `rows = ceil(bytes / 32)`, `passes = ceil(rows / R)`, `rem = rows % R` and `base = sram_byte_off / 32`.

| Global Bits | `[word:bits]` | Width | Field | Value |
|---|---|---:|---|---|
| `[11:0]` | `w0[11:0]` | 12 | `opcode` | `0x940` (`[5:0]=0`, `[11:6]=0x25`) |
| `[31:12]` | `w0[31:12]` | 20 | `hw_seq_id` | `0x0008` on `ch[1]`; monotonic afterwards |
| `[32]` | `w0[32]` | 1 | `is_input_flag` | `1` activations, `0` parameters |
| **`[47:33]`** | `w0[47:33]` | 15 | **`base_row`** | `base % (2 * R)`: activations wrap at 32 KiB, parameters at 256 KiB |
| `[202:48]` | `w0[63:48], w1, w2, w3[10:0]` | 5 x 31 | **`loops`** | Five loops, innermost first: 16-bit signed residual stride, then 15-bit trip |
| `[207:203]` | `w3[15:11]` | 5 | `affects_address` | `0x1` (loop 0 only) |
| `[210:208]` | `w3[18:16]` | 3 | constant | `1` |
| **`[225:211]`** | `w3[33:19]` | 15 | **`ring_rows`** | `R` |
| `[226]` | `w3[34]` | 1 | flag | `0` |
| **`[241:227]`** | `w3[49:35]` | 15 | **`last_pass_rows - 1`** | `rem - 1` if `rows > 1` and `rem != 0`, else `0` |
| `[244:242]` | `w3[52:50]` | 3 | `last_pass_loop` | `1` if `rows > 1` and `rem != 0`, else `0` |
| **`[259:245]`** | `w3[63:53], w4[3:0]` | 15 | **`last_pass_skipped_rows`** | `R - rem` if `rows > 1` and `rem != 0`, else `0` |
| `[263:260]` | `w4[7:4]` | 4 | constant | `1` |
| `[268:264]` | `w4[12:8]` | 5 | `sync_flag` | `2` activations, `3` parameters |
| `[271:269]` | `w4[15:13]` | 3 | sync mode | `0` |
| **`[296:272]`** | `w4[40:16]` | 25 | **`sync_target`** | Signed **`4*M + base - 2*R`** (`M = 1` for parameters) |
| `[297]` | `w4[41]` | 1 | `sync_present` | `1` |
| `[321:298]` | `w4[63:42], w5[1:0]` | 24 | `reserved` | `0` |
| `[322]` | `w5[2]` | 1 | final flag | `1` (`w5 = 4`) |

**Residual strides.** Hardware adds a loop's stride after the inner loops have already moved the address, so each stride is emitted net of that movement:

```text
emitted_stride[i] = stride[i] - sum(limit[j] for inner loops j < i that affect the address)
limit[j]          = trip[j] * stride[j]
```

Loop 0 walks one ring pass (`stride = 1`, `trip = R - 1`, or `trip = 0` when `rows == 1`). Loop 1 repeats it `passes - 1` times without moving the base, so its stride is emitted as `-(R - 1)`, and unused loops 2-4 carry the same value. For activations `R - 1 = 511`, so the repeated 31-bit word `0x7F008000` is stride `-511` with trip `0`. For parameters `0x78008000` is stride `-4095` with trip `0`.

**Sync target.** For activations at `base = 0` the target is `4*M - 1024`, which is negative. The `0xFFFF` that earlier revisions listed as `bank_ring_base` at `[297:282]` is that number's sign extension plus the `sync_present` bit. The `0x8000` variant is the same field once `base >= 2*R` makes the target non-negative.

> **Correction:** the parameter ring is 128 KiB (`4096` rows of 32 B), not 64 KiB.

---

## 6. Per-Tile / Quarter-Ring TTU Setup (`opcode = 0x980`, `80 B` / `10 x u64`)

Inside `before_flexible_dma` chunks (`ch[3]`, `ch[5]`), the compiler emits `80 B` **`0x980`** TTU descriptors with `w0[63:49] == 1` (`338` verified instances across `74` TPU models; distinguish from non-DMA `0x980` conv3x3 compute ops with `w0[63:49] = 0x1000` and `stride = 26 x u64`):

> **Correction:** the "+1 bit shift" against `0x940` is a field width. The kind field is **2 bits** wide in `0x980` (`[33:32]`: 0 parameter, 1 activation, 2 scalar-core memory) and 1 bit wide in `0x940`. The base row is therefore `[48:34]`, in 32 B rows. The full layout is in [Tensor G6 GEMM packets](../isa-gemm/tensor_g6_gemm_packets.md#3-0x980-ringinfeed-511-bits-g5-546).

- **Same loop fields as `0x940`, one bit later**: the `4 x 31`-bit `dims` and `w3` payload start at **`bit 65`** (`(w1 \| (w2 << 64)) >> 1` and `(w3 \| (w4 << 64)) >> 1`), decoding via the exact same `0x940` formulas for that **tile slice** (`quarter_bytes = total_bytes / 4`, or `par_bytes / 2` when `N=64` FC splits across dual banks)!
- **Key addressing & multicast fields**:
  - `w0[33:32]`: kind, `1` (input/narrow) vs `0` (param).
  - `w0[48:34]`: base row, **`(sram_byte_off % 32768) // 32`**. The hex values below include bit 33, which is always 0 here, so they read `(sram_byte_off % 32768) // 16` (e.g. `add 4K`: `0x000, 0x040, 0x080, 0x0c0`; `b2_q 96K`: `0x000, 0x600, 0x400, 0x200`).
  - `w0[63:49]`: `0x0001` (`bit 49 = 1`).
  - **`w5[63:42]`**: **Absolute narrow SRAM byte offset divided by 64** (`sram_byte_off // 64` -> `w5` increases by `quarter_bytes << 36`! Verified on `b1_add_1x512` where `in1` starts at `32,768 B -> w5[63:42] = 0x200..0x380` even while `w0[48:33]` wraps mod `32 KiB`).
  - **`w7[63:56] \| (w8[7:0] << 8)` (`[519:504]`)**: **16-tile multicast bitmask** (`0x000f, 0x00f0, 0x0f00, 0xf000` for 4x4 clusters in `<=32 KiB`; unicast `0x0001, 0x0080, 0x0100, 0x8000` at corner tiles in `>=64 KiB` loop schedules; `0xffff` on all-tile broadcast). `w9 == 0`.

---

## 7. DMA Ops (`Reshape`, `Slice`, `Concat`) & `>= 64 KiB` Regime Shift

1. **`RESHAPE`**: Zero TPU instructions (`chunks = 0`). Lowers purely to RV64 DIVE `Copy`.
2. **`SLICE`**:
   - **Aligned (`begin[3] % 4 == 0`, `size[3]` lane-friendly)**: Compiles in **`5` chunks** using TTU `0x980` (`b1_slice_origin`, `b1_slice_c_off4`, `b1_slice_c_off16`, `b1_slice_h_contig`, `b2_slice_w_off3`, and Batch 0 slices). No parameter tensor is emitted.
   - **Unaligned channel offset (`b2_slice_c_off1`, `begin=[0,0,0,1], size=[1,8,8,8]`)**: Lowers to a **`7`-chunk parameterized kernel** (`output_0.padding.identity_conv::parameter`, **`params = 96 B`**), with `ch[3..4]` DMA'ing the packed `96 B` filter/pad table!
3. **`CONCAT` (`axis=1, 2, 3`)**: Compiles in **`7` chunks** regardless of axis or unaligned channels (`4 + 8 = 12` in `b2_concat_c_4_8`); `in1` shares the narrow SRAM buffer via `sram_off_32b` when total inputs fit in `< 32 KiB`, or rolls to the `0x8000` second bank (`32 KiB` boundary).
4. **`>= 64 KiB` Hardware Loop Regime Shift** (`QUANTIZE` sweep `4..262,144 B`):
   - `<= 32 KiB`: Computes via unrolled `0x900` instructions (`ch[4]` grows linearly: `2,272 B` at `1K`, `6,112 B` at `4K`, `21,472 B` at `16K`, **`41,952 B` at `32K`**).
   - **`>= 64 KiB` (`64K`, `96K`, `128K`, `256K`)**: Compiler switches to a **fixed-size hardware loop schedule** (`ch[3] = 6,176 B`, `ch[4] = 3,616 B`, `.dgc0 = 660,096 B` identical across `64K..256K`!). Inside `ch[4]`, `16` per-tile `0x400` slots (`stride = 14 x u64 = 112 B`) scale ONLY at:
     - `w17 + 14*k`: `0x2_0000_0000 | ((dma_bytes // 512) << 20)` (`128, 192, 256, 512` per-tile 32B beats)
     - `w23 + 14*k`: `[8:0] = (passes_of_32K - 1)` (`1, 2, 3, 7`), `[22:9] = (dma_bytes // 16) - 1` (`0xfff, 0x17ff, 0x1fff, 0x3fff`).

### Host Scratchpad (`dive_scratch_<N>`) & `Executable.scalars.field_14`

- **`dive_scratch` allocation** (4 KiB pages):
  - `184,320 B` (`180 KiB`) base for RV64-only small `Reshape` (`256 B`).
  - `192,512 B` (`188 KiB`) floor for all TPU ops `<= 1,024 B` (quantize/slice/concat small) and **every** `FC` model (even `par = 16,640 B`).
  - Scales cleanly by `4,096 B` pages above the floor: for `Quantize` (`4K..256K`): `192,512 + 2 * ceil_4k(N_bytes)` (`4K -> 200,704`, `16K -> 225,280`, `32K -> 258,048`, `64K -> 323,584`, `96K -> 389,120`, `128K -> 454,656`, `256K -> 716,800`). For `Add`: `192,512 + 3 * N_bytes` at `4K` (`204,800`) and `32K` (`290,816`).
- **`field_14`** (cycles / cost scalar in `Executable.scalars`): for `Quantize >= 4,096 B`, exact `8 * N_elems + 832` (`4096->33600`, `32768->262976`, `65536->525120`, `98304->787264`, `131072->1049408`, `262144->2097984`).

---

## 8. `[M, K, N]` FC Patching Recipe (for `the GEMM ISA spec`)

To patch an existing 7-chunk INT8 `FULLY_CONNECTED` template (`in = M*K`, `out = M*N`, `par = packed_bytes`, `out_dma = ((M*N+3)//4)*4`):

1. **`chunk[1]` (`80 B`, `[32:80]` `0x940` input_0)**:
   - Update the 31-bit loop words `(w1 | w2 << 64) >> 31*i` (`0` if `M*K<=32`, else `[0x7f0081ff, 0x7f008000 | d1, 0x7f008000, 0x7f008000]` with `d1 = passes - 1`).
   - Update `w3_hi32` (`0` if `M*K<=32 or M*K>=16384`, else `((0x400 - ceil32(M*K)//16)<<20) | (1<<18) | (((ceil32(M*K)//32)-1)<<3)`).
   - **Update `w4[25:16] = M << 2`** (`w4 = 0x000003ff_fc000210 | ((M << 2) << 16)`).
2. **`chunk[2]` (`64 B` `0xa40` input_0)**: Keep `PutBits(ch=2, off=37, w=64)` target zeroed; set `[466:435]` & `[498:467]` = `M*K - 1`.
3. **`chunk[3]` (`before_flexible_dma__parameter`)**: Notice `ch[3]` emits `M` row-wise `0x980` setups (and `K`-tile splits above `K > 32`); coordinate with `the GEMM ISA spec` matmul instruction patching inside `ch[3]` and `ch[5]`!
4. **`chunk[4]` (`64 B` `0xa40` param)**: Set `[466:435]` & `[498:467]` = `par_bytes - 1`. Keep the address bits of `[100:37]` above the slot number zeroed.
5. **`chunk[5][0:48]` (`0x940` param)**: Set `w3_hi32 = ((0x1000 - ceil32(par_bytes)//16)<<20) | (1<<18) | (((ceil32(par_bytes)//32)-1)<<3)` (`par_bytes <= 64 KiB`). At `chunk[5][48:128]` (`0x980` param), note `N=64` emits dual half-bank `0x980` descriptors (`par_bytes // 2` per bank when `> 8 KiB` / wide `N`).
6. **`chunk[6]` (`output_0`)**: Patch `0xa40` (`[0:64]`) `[466:435]` & `[498:467]` = `out_dma - 1`, and **`0x9c0` (`[64:128]`)** using `w8[50]`, `w9`, `w12`, `w14` formulas in §3, plus update DGC0 FlatBuffer port `size_bytes_u32/u64`, `executable_hash` / `model_hash` if checked, and `dive_scratch_<N>` (`192,512` holds for all tested FC sizes up to `1x256x64`).

---

## 9. Observed vs Inferred vs Unknowns Ledger

| Claim | Classification | Evidence Scope |
|---|---|---|
| `0xa40` 32-bit `prod-1`/`cons-1` at `[466:435]`/`[498:467]`, `tag` `[39:32]`, `PutBits` bit offset `37` len=`64`, `out` 4-byte ceiling alignment | **Observed** | Verified `184/184` across all `74` TPU `.dgc0` models (`1 B..262,144 B`) |
| `0x9c0` `w8[50]`, `w9`, `w12` (`[45]`, `[54:50]`, `[59:55]`), `w14 = (out_dma<<15)\|0x4040`, `w10=w11=w13=w15=0` | **Observed** | Verified `74/74` output tails (`4..262,144 B` DMA sizes) |
| `0x940` 31-bit loop words, `16 KiB`/`128 KiB` ring and short-last-pass fields, sync target `4*M + base - 2*R`, `chunk[1]` `0x680` header | **Observed** | Verified `110/110` `0x940` packets (`89` in, `21` par) |
| `0x980` 2-bit kind `[33:32]` (1 bit in `0x940`), base row `[48:34]` mod 32 KiB, `w5[63:42]` abs `//64`, `w7:w8` `[519:504]` 16-tile mask | **Observed** | Verified `338/338` DMA `0x980` packets across `74` TPU models |
| `Reshape` RV64-only (`0` chunks), unaligned `Slice` lowering to `96 B` `identity_conv`, `>=64 KiB` loop shift (`w17`, `w23`) | **Observed** | Verified by live `rango` compile+execute+verify (`27+35+12`) + diff inspection |
| Hardware semantics of constant flag `w6[47]` (`0xa40`) and `w5[40:0]` `0x8400` vs `0x8c00` (`0x980` at exact `64 KiB`) | **Inferred** | Consistent across all sweeps (`0x8400` appears solely at exact single-pass `16 KiB/tile` = `64 KiB`), not perturbed standalone via `dgc0_patcher` live run |
| Exact `0xa40` behavior for `prod_dma_bytes != cons_dma_bytes`, async multi-core split (`core_or_cluster_count=2` with DMA `seq` spanning >256 KiB SRAM spill), and `> 256 KiB` / `> 768 KiB` narrow memory spill | **Unknown** | All `77` models stayed `<= 716,800 B` scratchpad (`<= 256 KiB` tensor) and had `prod_dma_bytes == cons_dma_bytes` |

---

## 10. Tensor G6 (`santafe_a0`) Packet Widths

Tensor G6 keeps the G5 field order. Field widths follow four hardware parameters:

| Parameter | `buenos_a0` | `santafe_a0` | Affects |
|---|---:|---:|---|
| Shared-memory row / ring beat | 32 B | **64 B** | `0x940` row counts, `0x9c0` beat counts |
| Shared-memory rows (address bits) | 32,768 (15) | **8,192 (13)** | `0x940` base, loops, ring |
| Shared-memory size | 1 MiB | **512 KiB** | - |
| Ring channels | 8 | **6** | `0x9c0` channel mask |
| Tensorop cores per tile | 4 | **6** | `0x640` core mask, work split |

### 10.1 `0xa40` flexible DMA: same fields

Every field in section 2 is unchanged, including the DRAM base at **`[100:37]`**. The verified G6 packets use the 96-byte form with an all-zero decompression block.

### 10.2 `0x940` PopInput: 323 -> 295 bits

| Field | `buenos_a0` | `santafe_a0` |
|---|---|---|
| `base_row` | `[47:33]` (15) | **`[45:33]`** (13) |
| Loop 0 stride / trip | `[63:48]` / `[78:64]` | **`[59:46]`** / **`[72:60]`** |
| Bits per loop (5 loops) | 31 | **27** |
| `affects_address` | `[207:203]` | **`[185:181]`** |
| Constant `1` | `[210:208]` | `[188:186]` |
| `ring_rows` | `[225:211]` | **`[201:189]`** |
| Flag | `[226]` | `[202]` |
| `last_pass_rows - 1` | `[241:227]` | `[215:203]` |
| `last_pass_loop` | `[244:242]` | `[218:216]` |
| `last_pass_skipped_rows` | `[259:245]` | `[231:219]` |
| Constant `1` | `[263:260]` | `[235:232]` |
| `sync_flag` | `[268:264]` | **`[240:236]`** |
| Sync mode | `[271:269]` | `[243:241]` |
| `sync_target` (signed 25-bit) | `[296:272]` | **`[268:244]`** |
| `sync_present` | `[297]` | `[269]` |
| Final flag | `[322]` | **`[294]`** |

The formulas in section 5 apply with 64 B rows, so `R = 256` for the 16 KiB activation ring and `R = 2048` for the 128 KiB parameter ring. The activation sync target at `base = 0` becomes `4*M - 512`.

Reference vector for `M = 1`, 16 KiB of input and `hw_seq_id = 8` (`6 x u64`):

```text
0xf000400100008940 0x8003f010007e020f 0x042000fc04001f80
0xe040210000000020 0x0000004000003fff 0x0000000000000000
```

### 10.3 `0x9c0` RingOutfeed: 423 bits, wider beat fields

| Field | `buenos_a0` | `santafe_a0` |
|---|---|---|
| Narrow-memory base | `[49:32]` (18) | unchanged |
| Five loops (19-bit stride + 18-bit trip) | `[234:50]` | unchanged |
| `affects_address` | `[239:235]` | unchanged |
| Multi-beat loop select | `[303:301]` | unchanged |
| Last beat bytes - 1 | `[310:306]` (5) | **`[311:306]`** (6) |
| First beat bytes - 1 | `[315:311]` (5) | **`[317:312]`** (6) |
| Channel mask | `[397:390]` (8) | **`[397:392]`** (6) |
| Constant `1` | `[398]` | unchanged |
| Byte count | `[422:399]` (24) | unchanged |

Loop 0 trip is `ceil(bytes / row) - 1` with 64 B rows. The two extra beat-count bits shift everything between them and the channel mask up by 2; the narrower channel mask absorbs the shift, so the byte count does not move.

### 10.4 `0x640` spline table: same layout

| Bits | Field |
|---|---|
| `76 + 160*i + 32*j` | FP32 coefficient `j` (`0..4`) of segment `i` (`0..7`) |
| `1356 + 32*i` | FP32 threshold `i` (`0..6`) between segments |
| `[1582:1580]` | Polynomial degree |
| `[1590:1583]` | Per-segment flags, `0` in every verified packet |
| `[1591+cores-1 : 1591]` | Core mask: `0xF` on G5 (the `0x7804` tail), **`[1596:1591]`** on G6 |

Eight segments need seven thresholds, so the packet is **1,597 bits** on G6 and is padded to 208 B. The thresholds are a repeated field: a table carrying an eighth threshold would be 1,629 bits with its core mask at `[1628:1623]`, but that form moves the degree field off `[1582:1580]` and does not match any packet verified on hardware.

### 10.5 IDP

IDP is an optional prefetcher that walks a buffer in 4 KiB pages to warm IOMMU translations ahead of DMA. It moves no tensor data and is not needed for functional GEMM bring-up.

### 10.6 Evidence and open items

| Item | Status |
|---|---|
| `0xa40`, `0x940` and `0x9c0` as emitted for `M = 1` GEMM (INT8 `64`, `128`, `512`; W8A16 `512..2048`) | **Observed**: the encoders match, bit for bit, the `libfreetpu` packets [executed on Tensor G6](../../proof/malibu-tensor-g6-phase2-bringup/PROOF.md) |
| `0x940` with `M > 1` or several activation passes | **Observed**: up to 72 rows of 512 B |
| `0x940` with a non-zero base; `0x9c0` with a partial last beat or more than one channel | **Derived** from the field widths, not yet run on Tensor G6 |
| `0x640` on Tensor G6 | **Derived**, not yet run on Tensor G6 |
| `0x040`, `0x200`, `0x240`, `0x980`, `0x5c0` and the other tile DMA packets in those streams | **Observed**: layouts in [Tensor G6 GEMM packets](../isa-gemm/tensor_g6_gemm_packets.md); decode and re-encode is bit-exact against `libfreetpu` |
| `0x700` (`LoadTtu`) | **Derived**: layout known, not used by any GEMM stream |
| More than one core per tile | **Observed**: [results](../isa-gemm/tensor_g6_gemm_packets.md#results-on-tensor-g6) |
