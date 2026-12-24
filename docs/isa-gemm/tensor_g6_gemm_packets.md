# Tensor G6 (`santafe_a0`) GEMM Packets, Weight Packing and Multi-Core Streams

Bit layouts of the TensorOp, ring infeed and tile DMA packets, with the Tensor G5 (`buenos_a0`) positions where they differ. Both chips share one field order, so [`edgetpu_gemm_packets.hpp`](../../freetile/include/freetile/edgetpu_gemm_packets.hpp) has one codec for both. [`gemm_stream.hpp`](../../freetile/include/freetile/gemm_stream.hpp) packs weights and builds the GEMM body of a stream.

| Tag | Meaning |
|---|---|
| `[OBSERVED]` | Present in `libfreetpu` streams, or fixed by the packet sizes and field round trips |
| `[INFERRED]` | Consistent with every known stream, not tested on its own |
| `[OPEN]` | Not established |

> **Status:** single-core streams match the packets [executed on Tensor G6](../../proof/malibu-tensor-g6-phase2-bringup/PROOF.md). Multi-core and `M > 1` streams have also run on Tensor G6 with bit-exact results for the shapes in [section 6](#results-on-tensor-g6). They stay opt-in.

---

## 1. Common blocks

### 1.1 Tile header

Used by every tile packet except `0x6c0`.

| Bits | Field |
|---|---|
| `[4:0]`, `[5]` | Predicate, flag (0) |
| `[11:6]` | Opcode; packet tag = opcode << 6 |
| `[27:12]` | Tile mask, natural order |
| `[38:28]` | Overwrite info (0) |
| `[67:48]` | Sequence ID |
| `[75:68]` | **Per-core base-register enables**: bit 68 activation, bit 70 output. This is not a core mask; core masks are in the packet bodies |
| `[76]` | 1 = delta form (section 2.2) |

`0x980` and `0x900` use the scalar header: opcode `[11:6]`, sequence ID `[31:12]`. **`0x900` is ScalarFence**, a scalar instruction, not a tensor operation.

### 1.2 Traversal (address generator)

Start bit `b`, address width `a`, `n` loops, loop-ID width `L`:

| Field | Width | Position |
|---|---|---|
| Base | `a` | `b` |
| Stride `i`, signed residual | `a + 1` | `b + a + i(2a + 1)` |
| Trip `i` (iterations - 1) | `a` | `b + 2a + 1 + i(2a + 1)` |
| Affects-address bits | `n` | `E = b + a + n(2a + 1)` |
| Ring loop, ring size, unknown flag | `L`, `a`, 1 | `E + n` |
| Short pass: last trip, loop, skip | `a`, `L`, `a` | |
| Prologue: enable, loop, 4 addresses, bytes - 1 | 1, `L`, `4a`, - | some packets |
| Tail mask, tail bytes - 1, beat bytes - 1 | - | some packets |

- Residual stride: `stride[i] = step[i] - sum(step[j] * trip[j])` over inner loops that affect the address. Unused loops carry the negative sum.
- Short pass: on the final pass of `last_loop`, loop 0 stops at `last_trip`, and `last_skip = (trip[0] - last_trip) * step[0]`.

| Packet | Traversal | `b` | `a` | `n` | `L` | Prologue bytes | Tail mask / bytes |
|---|---|---:|---:|---:|---:|---:|---|
| TensorOp | activation, output | 206, 645 | 20 | 8 | 3 | - | 8 / 4, 8 / 20 |
| | weight | 1116 | 20 | 8 | 3 | - | - |
| | accumulator | 1539 | 12 | 8 | 3 | - | - |
| `0x980` | shared memory | 34 | 13 (G5 15) | 5 | 3 | 6 (G5 5) | 5 / 6 (G5 5) |
| `0x5c0` | source, destination | 77, 419 | 20 | 5 | 3 | - | 5 / 20 |
| `0x400`, `0x440`, `0x480` | narrow memory | 77 | 20 | 4 | 2 | 20 | 4 / 20 |
| `0x4c0` | source, destination | 77, 566 | 20, 12 | 6, 4 | 3, 2 | 20, 7 | 6 / 20, 4 / 7 |
| `0x500` | source, destination | 77, 306 | 18 | 4, 6 | 2, 3 | none; destination has a prologue without a byte field | - |
| `0x3c0` | source, destination | 77, 374 | 20 | 4 | 2 | - | 4 / 20 |
| `0x700` | loaded traversal | 77 | 26 | 8 | 3 | - | no ring fields |

### 1.3 Sync watcher

`flag` (5), unknown (1), `loop` (L), `target` (signed 25), `increment` (25), `enable` (1), `sub_flag` (3; G5 2), and in the tile DMA packets a destination bit. `0x980` has neither the unknown bit nor the sub-flag. The `sync_present` bit in older notes is the low bit of `increment`.

`sub_flag` is the **core index** `[OBSERVED]`: four-core Tensor G5 streams put one watcher per core in each wide-memory receive.

**Receive count.** Flag 14 counts the `0x440` completions on a tile. The MAC and the `0x500` bias move wait for the same count: one completion for each activation receive plus the first weight pass, which brings the bias row. Tensor G6 INT8 streams receive one broadcast for each 32 B of `K`, so the count is `K/32 + 1`: 3, 5 and 17 at `K = 64`, `128` and `512`. A bias move that waits for less reads the bias of the previous call.

| Watchers | G6 | G5 |
|---|---:|---:|
| TensorOp | 6 | 6 |
| `0x5c0` | 16 | 12 |
| `0x400`, `0x440`, `0x480`, `0x4c0`, `0x500` | 8 | 6 |
| `0x3c0`, source + destination | 10 + 10 | 8 + 8 |
| `0x980` | 2 | 2 |

---

## 2. TensorOp: `0x040`, `0x100`, `0x200`, `0x240`

### 2.1 Full form, 2,532 bits (G5 2,524)

MAC, PARALLEL_DOT_PRODUCT, HIGH_BANDWIDTH_MAC and PARTIAL_SUM_ADD share this layout.

| G6 bits | G5 bits | Field |
|---|---|---|
| `[188:77]` | same | Shared trips, 8 x 14 bits |
| `[202:189]`, `[205:203]` | same | Short pass: trip, loop |
| `[1801:206]` | same | Four traversals |
| `[1821:1802]` | same | Sync produce, 4 x (enable, 4-bit loop): output, weight, accumulator, activation |
| `[2199:1822]` | `[2193:1822]` | 6 watchers |
| **`[2232:2227]`** | `[2224:2221]` | **Core enable** |
| `[2238:2236]`, `[2241:2239]` | `[2230:2228]`, `[2233:2231]` | Activation type, weight type |
| `[2225:2223]` | `[2219:2217]` | Compressed weights: 0 off, 1-7 bitmap modes (section 2.3) |
| `[2242]` | `[2234]` | Wide weight read (section 2.3) |
| `[2246:2243]` | `[2238:2235]` | Element mode, a lane-disable mask on Tensor G6 (section 2.3) |
| `[2247]` | `[2239]` | Subtracts the first weight of the row (section 2.3) |
| `[2263:2248]`, `[2279:2264]` | `[2255:2240]`, `[2271:2256]` | Weight and activation zero point (+128 for INT8) |
| `[2301:2299]` | `[2293:2291]` | Loops inside one output block `[INFERRED]` |
| `[2309:2302]` | `[2301:2294]` | Mask of the loops that sum over K `[INFERRED]` |
| `[2314:2310]`, `[2319:2315]` | `[2306:2302]`, `[2311:2307]` | Active cells - 1, two copies |
| `[2321]`, `[2322]` | `[2313]`, `[2314]` | Short pass applies to loop 1: activation, weight |
| `[2369:2362]` | `[2361:2354]` | Output functions (section 2.3) |
| `[2372:2370]` | `[2364:2362]` | Output type |
| `[2404:2373]` | `[2396:2365]` | Output scale, fp32 |
| `[2437:2406]`, `[2474:2443]` | `[2429:2398]`, `[2466:2435]` | Clamp max, clamp min, fp32 |
| `[2511:2480]` | `[2503:2472]` | Offset; `0x80000000` with float output |
| `[2527:2512]` | `[2519:2504]` | Output zero point (+128 for INT8) |
| `[2528]` | `[2520]` | Layer has a bias |

Operand types: `0` INT8, `1` INT16, `2` BF16, `3` FP16, `4` FP32, `5` INT32. Output types: `0` INT8, `1` INT16, `2` INT32, `3` BF16, `4` FP16, `5` FP32. W8A16 uses FP16 activations, BF16 weights and FP32 output.

### 2.2 Delta form

Bits `[2531:77]` act as 25-bit registers: register `r` is bits `[101 + 25r : 77 + 25r]`. The "CSR" IDs in the Tensor G5 notes are these slices, so one register often holds parts of several fields.

| Bits | Field |
|---|---|
| `[75:0]` | Normal header |
| `[76]` | 1 |
| `[83:77]` | Entry count |
| `[95:84]` | 0 |
| `96 + 32i` | Entry `i`: register `[6:0]`, value `[31:7]`, ascending |

The base is the last TensorOp issued, **even if it went to other tiles** `[OBSERVED]`. A stream that issues one MAC for tiles 0-4 and another for tile 5 must encode the second against the first. On Tensor G6 a delta against the last TensorOp of tile 5 itself inherits the core mask and the receive count of the first MAC and hangs.

### 2.3 Weight and output modes on Tensor G6

Single-field changes to working `1x512x512` streams, read back with one-hot activations, so output `[n, k]` is the weight the MAC used. Every cell of the 512 x 512 matrix was compared unless a row says otherwise. Not tested on Tensor G5.

| Field | Values | Behavior | Status |
|---|---|---|---|
| `[2246:2243]` element mode | 1-15, INT8 | Bit `i` makes weights with `k mod 4 = i` zero | `[OBSERVED]` exact for all 15 |
| | bits 0 and 2, W8A16 | Zero even and odd `k` | `[OBSERVED]` exact |
| | bits 1 and 3, W8A16 | Wrong products | do not use |
| `[2241:2239]` weight type | 3, W8A16 | The 16 weight bits are read as FP16 | `[OBSERVED]` exact |
| | others, W8A16 | Same output as BF16 | `[OBSERVED]` |
| `[2242]` | 1, W8A16 | Cells 0-7 of each 32 read the weights of cell `4n`. Cells 8-31 are 0 | `[OBSERVED]` exact, except 256 fixed positions in cells 8-15 that are not 0 |
| | 1, INT8 | Hangs, with every weight type and activation type | `[OBSERVED]` |
| `[2247]` | 1, INT8 | `y[n] = clamp(sum over k of a[k] * (w[n, k] - w[n, 0]), -128, 127)` | `[OBSERVED]` exact, also with random activations (32,768 outputs) |
| | 1, W8A16 | Wrong products | do not use |
| `[2221:2220]` | 1 | Used by every working stream | `[OBSERVED]` |
| | 0, 2, 3 | Wrong sums. With 2 the errors are small | do not use |
| `[2235:2233]` | 1, 2, 4, 7, INT8 | No effect, with every weight type | `[OBSERVED]` |
| `[2225:2223]` | 1-7 | Reads a bitmap of non-zero weights from the front of the weight bytes, then packed payload **bytes** | `[INFERRED]`, see below |
| `[2365]` | 1 | Population count of the 32-bit result (INT32, or the FP32 bits) | `[OBSERVED]` exact |
| `[2362]` | 1 | FP32: biased exponent. INT8: 0 | `[OBSERVED]` exact |
| `[2364]` | 1 | FP32: no change. INT8: 0 | `[OBSERVED]` exact |
| `[2367]` | 1 | INT8: result plus 128, wrapped. FP32: 0 | `[OBSERVED]` exact |
| `[2363]`, `[2366]`, `[2368]`, `[2369]` | 1 | Change the output value; function unknown | `[OPEN]` |

**Bitmap modes.** Each cell takes four mask bits per K step from the start of its own weight bytes. A set bit consumes the next payload byte and a clear bit gives 0. Mode 5 has one bit per weight, mode 4 one per pair and mode 3 one per group of four. The first row follows this rule for 94-97% of cells in modes 4 and 5. Later rows are not explained, and results change by 2-6% between runs, because the reader is not synchronized with the 12-row weight ring. This is sparsity, not a narrower weight type. Weights below 8 bits are widened by `0x4c0` instead (section 4.1).

---

## 3. `0x980` RingInfeed: 511 bits (G5 546)

| G6 bits | G5 bits | Field |
|---|---|---|
| `[33:32]` | same | **Kind, 2 bits**: 0 parameter, 1 activation, 2 scalar-core memory |
| `[46:34]` | `[48:34]` | Shared-memory base in rows (64 B; G5 32 B) |
| `[324:320]`, `[352:328]` | `[357:353]`, `[385:361]` | Watcher 0 flag, target |
| `[377:353]`, `[378]` | `[410:386]`, `[411]` | Watcher 0 increment, enable |
| `[462:438]` | `[495:471]` | Constant 1 |
| `[468:463]` | `[503:496]` | Ring channel mask |
| `[485:469]` | `[520:504]` | Target mask: 16 tiles, then the shared-memory endpoint |
| `[497:486]` | `[532:521]` | No effect seen on weight streams |
| `[498]`, `[506:499]` | `[533]`, `[541:534]` | UINT8 to BF16 unpack, zero point |
| `[507]` | `[542]` | FP8 to BF16 unpack; overrides `[498]` and ignores the zero point |
| `[508]` | `[543]` | FP8 format: 0 E5M2, 1 E4M3FN |
| `[510:509]` | `[545:544]` | 1 and 2 change nothing, 3 hangs the stream |

The target mask is in ring order: tile `t` is bit `SNAKE[t]` with `SNAKE = 0,1,2,3,7,6,5,4,8,9,10,11,15,14,13,12`.

A weight stream starts at byte `off` and holds `rows = bytes / 64`. The ring has 2,048 rows:

| Field | Value |
|---|---|
| Base | `(off / 64) mod 4096` |
| Trips | `2047`, `ceil(rows / 2048) - 1` |
| Short pass, if `rows mod 2048 != 0` | `rows mod 2048 - 1`, loop 1, skip `2048 - rows mod 2048` |
| Watcher 0 | flag 1, target `1 + off / 64`, increment 1 |

### 3.1 Weight formats of a 16-bit GEMM (Tensor G6)

The MAC, the receives and the element order are the same for every row. Only the unpack bits and the number of stored bytes change.

| Stored weight | `[498]` | `[507]` | `[508]` | Bytes per weight | Value |
|---|---|---|---|---:|---|
| UINT8 | 1 | 0 | 0 | 1 | `byte - [506:499]` |
| FP8 E5M2 | any | 1 | 0 | 1 | IEEE-style, bias 15. Exponent 31 holds infinities and NaNs |
| FP8 E4M3FN | any | 1 | 1 | 1 | Bias 7. `0x7F` and `0xFF` are NaN, no infinities |
| BF16 | 0 | 0 | 0 | 2 | Little-endian BF16 |

Weight `[n, k]` is element `(n / 32) * 32 * K + (k / 2) * 64 + (n % 32) * 2 + k % 2` for all four, with integer division. Multiply by 2 for the BF16 byte offset.

- **FP8** `[OBSERVED]`: all 256 codes, including subnormals and signed zeros, match the format definition on every weight of `512x512`, `1536x512` and `512x1536` streams. Products with random activations are exact for the same shapes (64 rows each).
- **BF16** `[OBSERVED]`: subnormals become a signed zero. With exponent 255, mantissa bit 6 set gives NaN and clear gives a signed infinity, even if other mantissa bits are set. All 262,144 weights match this rule.
- A weight that is infinity or NaN does not affect the output when its activation is 0 `[OBSERVED]`.
- FP8 takes the same time as UINT8: 38 us of hardware time for `512x512` and 51-52 us for the two larger shapes. BF16 takes 38 and 54 us.
- 4-bit and 2-bit weights do not decode here. No value of `[510:498]` that was tried splits a byte, and every stream with half or a quarter of the bytes hung unless a `0x4c0` widened it (section 4.1).

---

## 4. Tile DMA, `0x700` and `0x6c0`

| Packet | Bits (G5) | Fields after the traversals |
|---|---:|---|
| `0x5c0` mesh | 1,828 (1,560) | Produce `[765:762]`, `[769:766]`; watchers from 770; mask `[1826:1795]` (`[1558:1527]`): 34 on G6, 18 on G5 |
| `0x400` ring transmit | 1,013 (883) | Produce `[481:478]`, `[485:482]`; watchers from 486; channel mask `[995:990]` (`[865:858]`); target mask `[1012:996]` (`[882:866]`) in ring order |
| `0x440`, `0x480` ring receive | 1,079 (947) | Produce `[481:478]`; watchers from 482; channel mask `[991:986]` (`[861:854]`); **to wide memory** `[992]` (`[862]`); byte filter from 993 (863); **core mask** `[1078:1073]` (`[946:943]`) |
| `0x4c0` narrow to wide | 1,405 (1,269) | Produce `[803:800]`; watchers from 804; unpack `[1398:1385]` (`[1264:1251]`, section 4.1); core mask `[1404:1399]` (`[1268:1265]`) |
| `0x500` wide to narrow | 1,250 (1,114) | Produce `[693:690]`; watchers from 694; core mask `[1249:1244]` (`[1113:1110]`) |
| `0x3c0` narrow copy | 1,971 (1,707) | Produce `[675:672]`, `[679:676]`; watchers from 680 and 1300 (1168); fill bytes `[1931:1924]`, `[1939:1932]` (`[1667:1660]`, `[1675:1668]`) |
| `0x700` LoadTtu | 596 (594) | Short pass `[560:535]`, `[563:561]`, `[589:564]`; core mask `[595:590]` (`[593:590]`) |
| `0x6c0` TileLoadStore | 126 (124) | Tile mask `[27:12]`; sequence ID `[47:28]`; address `[66:49]`; register `[78:73]`; write `[79]`; data `[111:80]`; core mask `[125:120]` (`[123:120]`) |

- **`0x400` to shared memory** `[OBSERVED]`: a burst starts only after the scalar core has passed the `0x900` drain fence of the burst before it. Tiles cannot take turns without a fence, so a burst that loops over rows and waits for its turn on each row hangs.
- A tile can hold **two** such bursts that wait. A third blocks the packets behind it, and if the fences are among them the program hangs. Fence the oldest burst before queuing a third.
- One burst can carry at most **2,048 B**. Longer ones hang.
- `0x5c0` occupies **17 flits (272 B)** on Tensor G6 although its fields fill 15. Keep the two zero flits `[OPEN: reason]`.
- With "to wide memory" set, `0x440` addresses count 128 B rows, one row across 32 cells.
- `0x6c0` registers: 0 activation base, 2 output base. Known streams set the packet base to 0, so it is not established whether the register replaces the base or adds to it. Keep it 0.

### 4.1 Unpack in `0x4c0`: 1-, 2-, 4- and 8-bit weights (Tensor G6)

`0x4c0` can widen elements while it copies them from narrow memory to the 128 B wide rows that the MAC reads. The positions for Tensor G5 follow from the shared field order. The behavior was tested on Tensor G6 only.

| G6 bits | G5 bits | Field |
|---|---|---|
| `[1386:1385]` | `[1252:1251]` | Conversion. 1: the element minus the zero point, as BF16. 0, 2 and 3 act the same and use `[1398:1397]` |
| `[1394:1387]` | `[1260:1253]` | Zero point, used by conversion 1 only |
| `[1396:1395]` | `[1262:1261]` | Source element width: 0, 1, 2, 3 = 1, 2, 4, 8 bits |
| `[1397]` | `[1263]` | 0: zero-extend the element to a byte. 1: read the element as an FP8 code and convert it to BF16 |
| `[1398]` | `[1264]` | FP8 format: 0 E5M2, 1 E4M3FN. No effect when `[1397]` is 0 |

- Elements are packed **lowest bits first**. Element `e` is `(bytes[e * bits / 8] >> (e * bits % 8)) & (2^bits - 1)`.
- `e` is the element index of the 8-bit stream: section 5 without a bias.
- The source beat must hold exactly one wide row, or the packet hangs: `beat = 128 * source bits / output bits`. That is 32 B for 4-bit to BF16, 16 B for 2-bit to BF16, 64 B for 4-bit to bytes and 32 B for 2-bit to bytes.
- `[OBSERVED]`: every combination above that is needed for a weight format was read back with one-hot activations on a `512x512` stream, with no mismatch in 262,144 weights.

**A stream with 4-bit or 2-bit weights** differs from an 8-bit one in four places. `build_gemm_stream` makes it when `GemmStreamDesc::weight_bits` is 4 or 2.

| Packet | Change |
|---|---|
| `0x980` | No unpack: `[510:498]` = 0. The stream has `K * N * bits / 8` bytes |
| `0x440` | Writes narrow memory in 64 B beats with a core mask of 1. One completion (flag 14) for each 12-step pass |
| `0x4c0` | One packet for all tiles, before the MAC. Pass `p` waits for flag 14 = activation receives + 1 + `p`, and for the MAC to free the 12-row ring: flag 1, target `p - 1`, with the unknown watcher bit **clear**. With that bit set, as in `0x440`, it hangs |
| MAC | Waits for the `0x4c0` completions: **flag 13**, target 1, increment 1. INT8 weight zero point 8 (4-bit) or 2 (2-bit) |

A 16-bit GEMM uses conversion 1 with zero point 8 or 2. An INT8 GEMM uses conversion 0.

Hardware time of `1xKx512` with 16-bit activations, median of 256 launches, in microseconds. Two runs agree to 1 us. All 131,072 outputs of each run are exact and the kernel log has no TPU faults.

| `K` | 8-bit, unpack in `0x980` | 8-bit, unpack in `0x4c0` | 4-bit | 2-bit |
|---:|---:|---:|---:|---:|
| 512 | 38 | 35 | 33 | 32-33 |
| 1024 | 44-45 | 40 | 36 | 34 |
| 1536 | 51 | 44-45 | 39 | 36 |
| 2048 | 58 | 49 | 41-42 | 38 |

`0x4c0` is faster than `0x980` for the same 8-bit weights. The likely reason is that `0x980` doubles the bytes before the ring and `0x4c0` after it `[INFERRED]`.

With INT8 activations, `1x512x512` takes 33 us with 4-bit weights, 32 us with 2-bit weights and 35 us with ordinary 8-bit weights. All 131,072 outputs of each run are exact, including those that saturate.

**Limits.** Built and tested for `M = 1`, one core, no bias and `N <= 512`, which is one output block per tile. A larger `N` needs another loop in both `0x4c0` traversals. The packed weights of a tile must fit in narrow memory together with its activations and outputs.

---

## 5. Weight packing

```text
g      = 4 for INT8 activations, 2 for 16-bit activations
B      = (bias ? 128 : 0) + 32*K                 bytes per 32-channel block
offset = (oc/32)*B + (bias ? 128 : 0) + (ic/g)*32*g + (oc%32)*g + ic%g
byte   = uint8(weight) ^ 0x80
```

This is a reshape to `[N/32, 32, K/g, g]` and a permute `(0, 2, 1, 3)`. The bias header is 32 little-endian `int32`. Missing channels are raw `0x00`. With `C` cores splitting channels, `block = (tile*C + core)*I + iter`, where `I` is the number of blocks each core computes.

---

## 6. Multi-core streams (experimental)

By default a stream enables core 0 only, so it can use at most one sixth of the Tensor G6 MACs. `GemmStreamOptions::num_cores` selects more, and the builder returns an error unless `allow_unverified` is also set. `libfreetpu` uses this path only when [`FREETPU_GEMM_CORES`](../env-vars.md#experimental--low-level-tuning-variables) is 2 to 6 ([details](#in-libfreetpu)).

| | `M > 1` (prefill): split rows | `M = 1` (decode): split channels |
|---|---|---|
| Weights | `0x440` with every core in the mask; one wide-memory watcher per active core | `0x440` with a one-hot core mask, one per (iteration, 12-step pass, core) |
| Bases | `0x6c0` activation and output base per core; header bits 68 and 70 | Same registers; the activation base is the same on every core |
| MAC core mask | `(1 << num_cores) - 1` | Same; a last tile with fewer blocks gets its own MAC packet |
| MAC weight wait | One receive per pass | One receive per core and pass |
| Weight order | Section 5 | Same block placement; the cores of a tile are interleaved pass by pass |
| Rows per core | 1 to 39 (accumulators). With more than one block per core, at least 2: a single row returned wrong values on Tensor G6 | 1 |

**Why decode interleaves the weights.** Wide memory holds two passes per core and the cores run in lockstep. If a tile received all weights of core 0 first, core 0 would fill its two passes and stall, and the MAC would never start because core 1 has no weights yet. For the same reason the MAC is issued before the receives, and each tile's receives follow its own `0x980`. Only the first receive of a tile comes earlier, with the MAC: every `0x980` that has run found a receive already queued on its tile.

**Cost.** Decode needs `cores * passes * iterations` receive packets of 144 B per tile. At `K = 512` that is 66 packets (9.3 KiB) for 96 KiB of weights with six cores.

**Limits:** `K` a multiple of 16 with at least two passes, `N` a multiple of 32, zero points 0. Bias needs INT8 and one core.

### In `libfreetpu`

`FREETPU_GEMM_CORES` is read when a context is created. The default, 1, keeps every stream and weight buffer unchanged.

| GEMM | With 2 to 6 cores |
|---|---|
| INT8, `M = 1`, `K` = 64, 128 or 512 | Channels split. `N` is padded to a multiple of 64, so every 64 B output row is full |
| INT8, `K = N = 64`, `M <= cores` | One row per core. Larger `M` runs in slices of `cores` rows |
| INT8, `M >= 8`, `K` and `N` from 192 | **Row batch**: up to 72 rows with `K = 512` and `N` = 512 to 2,048 in one launch, the same number on each core. Smaller tiles are padded. Used when the call has at least 2 M multiply-adds for each launch plus 2 M; less work stays on the CPU |
| W8A16, `M = 1`, `K` and `N` in {512, 1024, 1536, 2048} | Channels split |
| Everything else, and any GEMM with an on-device bias | Unchanged |

Quantized GEMMs (`freetpu_gemm_matmul_f32_quant_batch`) use W8A16 by default on Tensor G6. Row batches and the `K = 64` row split go first. Rows and shapes they leave run as `M = 1` W8A16 tiles, not on the CPU. With `FREETPU_W8A16=0` only the INT8 rows of the table apply.

The stages around the GEMM body are the single-core packets with these edits:

| Stage | Change |
|---|---|
| Activation infeed, copy, conversion, broadcast | `M > 1` adds a row loop. The `0x200` and gather loops equal those of the Tensor G5 `M > 1` streams. Every 32 B row stays a ring beat of its own |
| Output conversion | One loop over the 32 B rows of a full tile |
| Output drain | INT8 keeps one 32 B burst per 32-channel block, in output order. W8A16 sends one burst per tile |
| Executable field 14 | Reserves the larger outputs of a tile |
| Row batch: activations | Every tile receives all rows (`M * 512` B, wrapping in the 16 KiB ring), copies its own 32 B column out of each, converts it and broadcasts it, as `K = 64` does with two tiles |
| Row batch: output drain | One burst of up to 2 KiB for each tile. The output is `[16, m, N / 16]` for each group of `m` rows, and the runtime puts the rows in order |
| DIVE scratch | 175,360 B plus the size of the DIVE module, the rule of the large `M = 1` Tensor G5 streams |

### Host checks

| Test | Covers |
|---|---|
| [`test_edgetpu_gemm.cpp`](../../freetile/tests/test_edgetpu_gemm.cpp) | The GEMM body on a per-tile model: in-order receives, sync targets, two-pass wide memory, per-core bases, and a bias that changes on every call. Field positions, packing and packets of the FP8, 4-bit and 2-bit streams |
| [`freetpu_malibu_multicore_test.cpp`](../../libfreetpu/tests/freetpu_malibu_multicore_test.cpp) | Whole programs, all seven chunks, with random interleavings of the tile engines. The model accepts the single-core streams that ran on hardware, computes exact results for every split and rejects broken streams. A simulated device behind the runtime covers weight packing, registration and submission |
| [`test_buenos_parity.cpp`](../../freetile/tests/test_buenos_parity.cpp) | Packets against `libfreetpu` and against the Tensor G5 row loops |

The models encode the sync rules in this document. They only know what a run on hardware has shown: the drain and delta rules above came from streams that an earlier version of the model accepted.

### Results on Tensor G6

All runs compare every output with an exact reference: random dense weights and activations, new activations on every call. INT8 rows also use new weights on every call. 0 mismatches and no TPU faults in the kernel log for each row below.

| GEMM | Shapes | Cores | Calls per shape |
|---|---|---|---:|
| INT8 row split, one row per core | `2..6 x 64 x 64` | 2-6 | 100 |
| INT8 channel split | `1x64x{96,192}`, `1x128x128`, `1x512x{128,384,448,512,1024,2048}` | 2-6 (`64x192` from 3) | 100 |
| INT8 row batch | `60x512x{512,1024,1536,2048}` and 17 more from `4x512x1024` to `72x512x2048` | 2-6 | 100 |
| W8A16 channel split | `K` and `N` in {512, 1024, 1536, 2048}, all 16 | 2 and 6, some also 3-5 | 30 |
| INT8 on-device bias (`0x500`), new bias on every call | `1x64x64`, `1x128x128`, `1x512x512` | 1 | 200 |

- The full form of `0x040` and DIVE modules of up to 808 KB run.
- A bias move that waits for 3 receives, as before the fix, returned wrong values for 97 % of the outputs at `K` = 128 and 512.

**Hardware time, `60 x 512 x N`, microseconds**

| Cores | `N` = 512 | 1024 | 1536 | 2048 |
|---:|---:|---:|---:|---:|
| 2 | 82 | 137 | 192 | 246 |
| 3 | 67 | 105 | 143 | 180 |
| 4 | 60 | 89 | 118 | 147 |
| 5 | 56 | 80 | 104 | 128 |
| 6 | **52** | **74** | **94** | **114** |

**When to use it.** More cores help only when many rows share one weight stream. A launch costs about 30 us of hardware time and 100 us of round trip, whatever it computes.

| Call | One core | Six cores |
|---|---|---|
| Q8_0 `64x896x896`, wall time | 2,540 us (CPU, `FREETPU_W8A16=0`) | **403 us** |
| W8A16 `1x2048x2048`, hardware time | **144 us** | 212 us |
| INT8 `1x512x512`, hardware time | **36 us** | 37 us |
| INT8 `6x64x64`, wall time | **2 us** (CPU) | 140 us |

With `M = 1` every weight is used once, so the weight stream sets the time, and the one-hot receives add packets. Leave `FREETPU_GEMM_CORES` unset for decode.

### Open items

| Item | Status |
|---|---|
| One row per core with `N > 512` | Wrong values on Tensor G6, cause unknown. The planner does not build it |
| Time per row | About 1.5 us for each row of `512 x 512` on a core, some 15 times the peak MAC rate. Cause unknown |
| Row batches with `K` other than 512, or for W8A16 | Not built |
| Fence bit 718 before `0x980` | Not known whether it waits for the previous infeed. The model passes with both readings |
| Unknown TensorOp fields | `[2222]`, `[2219:2200]`, `[2226]`, `[2298:2280]`, `[2361:2356]`, `[2363]`, `[2366]`, `[2369:2368]`: values copied from working streams |
