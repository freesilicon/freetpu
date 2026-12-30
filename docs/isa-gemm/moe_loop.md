# Multi-Expert MoE Loop

One launch runs the same GEMM for several experts. The host passes the weight offsets in a small header, so the start cost is paid once.

> **Status:** the header and its host-side validation are implemented in [`moe_loop.h`](../../freetile/include/freetile/moe_loop.h). **No DIVE program reads the header yet.** The loop needs DIVE ops whose encoding is not established ([section 3](#3-what-the-device-loop-still-needs)).

## 1. Header

528 bytes, little-endian, at a 64-byte aligned offset in the input buffer behind the pass inputs. The offset is fixed when the program is built. The host writes the header before each launch.

| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `u32` | `version` | `1` |
| 4 | `u32` | `pass_count` | Passes to run, up to `MOE_MAX_PASSES` (64) |
| 8 | `u32` | `input_stride` | Bytes between pass inputs, `0` = same input every pass |
| 12 | `u32` | `output_stride` | Bytes between pass outputs |
| 16 | `u64[64]` | `weight_offset` | Bytes from the start of the weight buffer, multiple of 64 |

Pass `i` reads its input at `i * input_stride`, its weights at `weight_offset[i]`, and writes at `i * output_stride`. All passes share the GEMM shape and the output scale. Per-row scales belong in each expert's weight block. An offset may repeat.

## 2. Guards

`moe_loop_plan()` returns the passes a header runs. It returns 0 passes, never a part of them, if:

- `version` is not `1`, or `pass_count` is `0` or above 64;
- the last input would reach the header, or the last output the end of its buffer;
- a used weight offset is not a multiple of 64, or its block ends outside the weight buffer.

Offsets past `pass_count` are ignored. Overlapping outputs are not rejected. The check protects a launch only if the host runs it on the header it submits; the device loop must repeat the same guards.

## 3. What the device loop still needs

The emitters use seven DIVE ops: `Add` with an immediate, `Copy`, `DispatchHardwareInstruction`, `PutBits`, `WaitForFenceCompletion`, `GetTensorAddress` and `CacheCleanInvalidate`. All programs are straight lines, and none of these ops reads a value from memory.

| Needed for | DIVE op | Known | `[OPEN]` |
|---|---|---|---|
| Read the header | `Load` (27) | Index and name | Address operand, width, detail table |
| Guards | `Equal`, `Less`, `LessEqual`, `BitwiseAnd` (17, 20, 21, 6) | Index and name | Operand order, result type, immediate form |
| Address of a pass | `Add` (3) with two values | Immediate form only | Two-operand form |
| Loop and early exit | `BlockEntrance`, `Branch` (1, 2) | Index and name | Targets, condition, loop-carried values |

It is also `[OPEN]` whether chunks can be dispatched again within one launch: their sequence numbers would repeat, and the last chunk ends with `finish_and_sleep`.

These have to come from independent hardware observation, for example one-field changes to a working program on a Tensor G5 and a Tensor G6. An encoding that was only guessed could hang the TPU, and an offline test would only confirm the guess. `moe_loop_plan()` is the reference trace for the device loop once the ops are known.
