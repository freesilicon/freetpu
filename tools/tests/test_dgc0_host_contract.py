#!/usr/bin/env python3
"""Deterministic, zero-dependency offline contract tests for tools/dgc0/* host utilities.

Constructs spec-valid synthetic DGC0 / DMG0 / DWS0 / DGD0 / DIVE containers in memory
(no TPU hardware, no external pip dependencies, no checked-in binary fixtures) and
verifies parser bounds safety, 32-bit 0xa40 DMA header decoding, bit-exact repacking,
FC parameter packing/unpacking, external-buffer resizing, VLIW patching, and XOR diffs.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = _REPO_ROOT / "tools"
_DGC0_DIR = _TOOLS_DIR / "dgc0"
for _p in (str(_DGC0_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bitstream_diff  # noqa: E402
import dgc0_builder  # noqa: E402
import dgc0_dump  # noqa: E402
import dgc0_patcher  # noqa: E402
import multitile_synth as ms  # noqa: E402
import sweep_gen  # noqa: E402
import verify_dma_decoder  # noqa: E402


def _align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


class _ExtendedFBBuilder(sweep_gen.FlatBufferBuilder):
    """Extends sweep_gen.FlatBufferBuilder with forced-slot & u64 helpers for tests."""

    def place_u64(self, x: int) -> None:
        self.prep(8, 0)
        self._place_bytes(struct.pack("<Q", x & 0xFFFFFFFFFFFFFFFF))

    def add_u8_force(self, field_id: int, val: int) -> None:
        self.place_u8(val)
        self._slot(field_id)

    def add_i32_force(self, field_id: int, val: int) -> None:
        self.place_i32(val)
        self._slot(field_id)

    def add_u32_force(self, field_id: int, val: int) -> None:
        self.place_u32(val)
        self._slot(field_id)

    def add_u64_force(self, field_id: int, val: int) -> None:
        self.place_u64(val)
        self._slot(field_id)

    def create_u32_vector(self, vals: Sequence[int]) -> int:
        n = len(vals)
        self.prep(4, n * 4)
        for v in reversed(vals):
            self.place_u32(v)
        self.place_u32(n)
        return self.offset()


def _build_synthetic_dgd0() -> bytes:
    fb = _ExtendedFBBuilder()
    fb.start_table(3)
    fb.add_u32_force(0, 0)
    fb.add_u32_force(1, 0)
    fb.add_u32_force(2, 0)
    t0 = fb.end_table()
    tvec = fb.create_uoffset_vector([t0])

    fb.start_table(2)
    fb.add_uoffset(0, tvec)
    root = fb.end_table()
    return fb.finish(root, b"DGD0")


def _build_synthetic_multi_executable(param_bytes: int) -> bytes:
    fb = _ExtendedFBBuilder()
    p_name = fb.create_string("fc_params")
    fb.start_table(4)
    fb.add_u32_force(1, param_bytes)
    fb.add_uoffset(2, p_name)
    fb.add_u64_force(3, param_bytes)
    p0 = fb.end_table()
    params_vec = fb.create_uoffset_vector([p0])

    ex_name = fb.create_string("fc_exec_0")
    ex_arch = fb.create_string("buenos_a0")
    fb.start_table(25)
    fb.add_uoffset(0, ex_name)
    fb.add_uoffset(1, ex_arch)
    fb.add_u32_force(14, 4096)
    fb.add_uoffset(20, params_vec)
    fb.add_u32_force(21, 0xA5A55A5A)
    fb.add_u64_force(22, 0x0123456789ABCDEF)
    ex0 = fb.end_table()
    ex_vec = fb.create_uoffset_vector([ex0])

    fb.start_table(2)
    fb.add_uoffset(1, ex_vec)
    root = fb.end_table()
    return fb.finish(root, b"MEX0")


def _build_synthetic_protobuf() -> bytes:
    """Build a minimal valid protobuf blob covering varint, fixed64, string, fixed32."""
    out = bytearray()
    # field 1, wire_type 0 (varint) = 42
    out.extend(bytes([(1 << 3) | 0, 42]))
    # field 2, wire_type 2 (string) = "buenos"
    s = b"buenos"
    out.extend(bytes([(2 << 3) | 2, len(s)]) + s)
    # field 3, wire_type 5 (fixed32) = 0x11223344
    out.append((3 << 3) | 5)
    out.extend(struct.pack("<I", 0x11223344))
    # field 4, wire_type 1 (fixed64) = 0x0102030405060708
    out.append((4 << 3) | 1)
    out.extend(struct.pack("<Q", 0x0102030405060708))
    return bytes(out)


def _build_synthetic_dws0(
    ext_sizes: Sequence[int],
    cluster_ids: Sequence[int] = (2,),
    binding_slot6_mode: str = "absent",
    multi_executable_bytes: Optional[bytes] = None,
) -> bytes:
    fb = _ExtendedFBBuilder()

    # Header table
    arch_s = fb.create_string("buenos_a0")
    fb.start_table(2)
    fb.add_uoffset(0, arch_s)
    hdr_off = fb.end_table()

    # Tensors: 0=input_0, 1=output_0, 2=ext[0] dive_vm_ir, 3=ext[1] interpreter, 4=ext[2] fc_params
    tensor_offs: List[int] = []
    specs = [
        ("input_0", [1, 16], 1, 1, False, 0),
        ("output_0", [1, 16], 1, 1, False, 0),
        ("dive_vm_ir", [ext_sizes[0]], 2, 5, True, 0),
        ("interpreter_rv64", [ext_sizes[1]], 2, 5, True, 1),
        ("fc_params", [ext_sizes[2]], 2, 5, True, 2),
    ]
    for name, dims, dtype, storage, is_ext, eidx in specs:
        d_off = fb.create_u32_vector(dims)
        n_off = fb.create_string(name)
        fb.start_table(14)
        fb.add_uoffset(0, d_off)
        fb.add_u8_force(1, dtype)
        fb.add_uoffset(2, n_off)
        fb.add_i32_force(3, -1)
        fb.add_u8_force(5, storage)
        if is_ext:
            fb.add_u8_force(12, 1)
            fb.add_u64_force(13, eidx)
        tensor_offs.append(fb.end_table())
    tensors_vec = fb.create_uoffset_vector(tensor_offs)

    def _tref(idx: int) -> int:
        fb.start_table(1)
        fb.add_u32_force(0, idx)
        return fb.end_table()

    sg_in = fb.create_uoffset_vector([_tref(0)])
    sg_out = fb.create_uoffset_vector([_tref(1)])

    # Operation 0 with MultiExecutable detail (detail_type == 2)
    me_bytes = (
        multi_executable_bytes
        if multi_executable_bytes is not None
        else _build_synthetic_multi_executable(ext_sizes[2])
    )
    me_vec = fb.create_byte_vector(me_bytes)
    b_res = fb.create_uoffset_vector([_tref(2), _tref(3)])
    b_par = fb.create_uoffset_vector([_tref(4)])
    b_scr = _tref(5)
    b_itp = _tref(3)
    b_ir = _tref(2)
    b_slot6 = None
    if binding_slot6_mode == "vector":
        b_slot6 = fb.create_uoffset_vector([_tref(0), _tref(1)])
    elif binding_slot6_mode == "legacy_table":
        b_slot6 = _tref(0)
    elif binding_slot6_mode == "legacy_empty_table":
        fb.start_table(1)
        b_slot6 = fb.end_table()
    fb.start_table(9)
    fb.add_uoffset(0, b_res)
    fb.add_uoffset(4, b_par)
    fb.add_uoffset(5, b_scr)
    if b_slot6 is not None:
        fb.add_uoffset(6, b_slot6)
    fb.add_uoffset(7, b_itp)
    fb.add_uoffset(8, b_ir)
    bnd0 = fb.end_table()
    bnds_vec = fb.create_uoffset_vector([bnd0])

    fb.start_table(2)
    fb.add_uoffset(0, me_vec)
    fb.add_uoffset(1, bnds_vec)
    det_off = fb.end_table()

    op_name = fb.create_string("custom_fc_op")
    op_in = fb.create_uoffset_vector([_tref(0)])
    op_out = fb.create_uoffset_vector([_tref(1)])
    fb.start_table(6)
    fb.add_u8_force(0, 2)
    fb.add_uoffset(1, det_off)
    fb.add_uoffset(3, op_in)
    fb.add_uoffset(4, op_out)
    fb.add_uoffset(5, op_name)
    op0 = fb.end_table()
    ops_vec = fb.create_uoffset_vector([op0])

    sg_name = fb.create_string("main")
    fb.start_table(5)
    fb.add_uoffset(0, tensors_vec)
    fb.add_uoffset(1, sg_in)
    fb.add_uoffset(2, sg_out)
    fb.add_uoffset(3, ops_vec)
    fb.add_uoffset(4, sg_name)
    sg0 = fb.end_table()
    sgs_vec = fb.create_uoffset_vector([sg0])

    model_id = fb.create_string("synthetic_fc_16x16")
    rel_ver = fb.create_string("0.0.0-offline")
    cluster_ids_vec = fb.create_u32_vector(cluster_ids)
    pb_vec = fb.create_byte_vector(_build_synthetic_protobuf())

    fb.start_table(19)
    fb.add_u32_force(0, 1)
    fb.add_u8_force(1, 1)
    fb.add_uoffset(2, hdr_off)
    fb.add_uoffset(3, sgs_vec)
    fb.add_uoffset(4, model_id)
    fb.add_u64_force(10, 123456)
    fb.add_uoffset(11, cluster_ids_vec)
    fb.add_uoffset(15, pb_vec)
    fb.add_uoffset(18, rel_ver)
    root = fb.end_table()
    return fb.finish(root, b"DWS0")


def _build_synthetic_dive(chunks: Sequence[bytes]) -> bytes:
    fb = _ExtendedFBBuilder()

    # Build hardware instruction chunks (slot 3)
    chunk_tables: List[int] = []
    for raw_c in chunks:
        bvec = fb.create_byte_vector(raw_c)
        fb.start_table(1)
        fb.add_uoffset(0, bvec)
        chunk_tables.append(fb.end_table())
    chunks_vec = fb.create_uoffset_vector(chunk_tables)

    # Build functions[0] with DispatchHardwareInstruction (47) and PutBits (50)
    op_offs: List[int] = []
    for idx in range(len(chunks)):
        fb.start_table(2)
        fb.add_u32_force(0, idx)
        fb.add_u32_force(1, idx + 1)
        d_off = fb.end_table()
        oname = fb.create_string(f"dispatch_chunk_{idx}")
        fb.start_table(5)
        fb.add_u8_force(0, 47)
        fb.add_uoffset(1, d_off)
        fb.add_uoffset(4, oname)
        op_offs.append(fb.end_table())

    # PutBits op targeting chunk 0 @ offset 37, width 64
    fb.start_table(3)
    fb.add_u32_force(0, 0)
    fb.add_u64_force(1, 37)
    fb.add_u32_force(2, 64)
    pb_det = fb.end_table()
    pb_name = fb.create_string("patch_dram_addr")
    fb.start_table(5)
    fb.add_u8_force(0, 50)
    fb.add_uoffset(1, pb_det)
    fb.add_uoffset(4, pb_name)
    op_offs.append(fb.end_table())
    ops_vec = fb.create_uoffset_vector(op_offs)

    fn_name = fb.create_string("entry")
    in_vals = fb.create_i32_vector([0])
    out_vals = fb.create_i32_vector([1])
    fb.start_table(5)
    fb.add_uoffset(1, in_vals)
    fb.add_uoffset(2, out_vals)
    fb.add_uoffset(3, ops_vec)
    fb.add_uoffset(4, fn_name)
    fn0 = fb.end_table()
    fns_vec = fb.create_uoffset_vector([fn0])

    p_in = fb.create_i32_vector([0])
    p_out = fb.create_i32_vector([1])
    fb.start_table(9)
    fb.add_uoffset(1, fns_vec)
    fb.add_uoffset(3, chunks_vec)
    fb.add_uoffset(4, p_in)
    fb.add_uoffset(5, p_out)
    root = fb.end_table()
    return fb.finish(root, b"DIVE")


def _build_synthetic_dgc0(
    *,
    dma_transfer_bytes: int = 16384,
    alignment: int = 64,
    pad_byte: int = 0x0A,
    weights_nk: Optional[Sequence[Sequence[int]]] = None,
    bias_n: Optional[Sequence[int]] = None,
    cluster_ids: Sequence[int] = (2,),
    binding_slot6_mode: str = "absent",
    multi_executable_bytes: Optional[bytes] = None,
) -> bytes:
    """Assemble a spec-valid synthetic DGC0 container with exact 4096 B DGD0 and 64 B DWS0/ext alignment."""
    if weights_nk is None or bias_n is None:
        weights_nk = [[((r * 7 + c * 3) % 255) - 128 for c in range(16)] for r in range(16)]
        bias_n = [r * 100 - 500 for r in range(16)]

    chunk0 = ms.build_dma_a40_chunk(pid=9, n_bytes=dma_transfer_bytes, f0_hi_word=0x01)
    chunk1 = bytes((i * 13 + 7) & 0xFF for i in range(64))
    ext0 = _build_synthetic_dive([chunk0, chunk1])
    # Synthetic marker header matching dgc0_dump's rv64_dive_interpreter detector (not real code)
    ext1 = bytes.fromhex("6f0040036f00c001") + bytes(56)
    ext2 = dgc0_patcher.pack_buenos_fc_params(weights_nk, bias_n)
    exts = [ext0, ext1, ext2]

    dgd0 = _build_synthetic_dgd0()
    dws0 = _build_synthetic_dws0(
        [len(e) for e in exts],
        cluster_ids=cluster_ids,
        binding_slot6_mode=binding_slot6_mode,
        multi_executable_bytes=multi_executable_bytes,
    )

    # Manual FlatBuffer header layout so DGD0 starts at exact 0x1000 (4096 B) and DWS0 is 64 B aligned.
    # Layout inside header:
    #   0x0000: u32 root_offset (= 0x0020)
    #   0x0004: b"DGC0"
    #   0x0008: root vtable (20 B: vt_size=20, obj_size=44, 8 slots)
    #   0x0020: root table (44 B)
    #   0x0050: extbuf shared vtable (8 B: vt_size=8, obj_size=20, slot0=4, slot1=12)
    #   0x0060: extbufs uoffset vector (4 + 3*4 = 16 B)
    #   0x0070: extbuf[0..2] tables (3 * 20 = 60 B -> ends at 0x00ac)
    #   0x0ffc: u32 len(dgd0), followed by dgd0 at 0x1000 (4096 B aligned)
    #   dws_off - 4: u32 len(dws0), followed by dws0 at dws_off (64 B aligned)
    dgd_off = 4096
    dws_off = _align_up(dgd_off + len(dgd0) + 4, 64)
    eff_align = alignment if alignment > 0 else 64
    header_end = _align_up(dws_off + len(dws0), max(eff_align, 64))

    hdr = bytearray(header_end)
    root_pos = 0x0020
    root_vt = 0x0008
    struct.pack_into("<I", hdr, 0, root_pos)
    hdr[4:8] = b"DGC0"

    # Root table field layout (relative to root_pos=0x20):
    #   +0:  soff (i32) = root_pos - root_vt = 0x18
    #   +4:  slot 0 (dws0 uoffset)
    #   +8:  slot 1 (dgd0 uoffset)
    #   +12: slot 3 (version u32)
    #   +16: slot 4 (model_hash u64)
    #   +24: slot 5 (compiler_cl u64)
    #   +32: slot 6 (alignment u32)
    #   +36: slot 7 (external_buffers uoffset)
    #   total obj_size = 40
    struct.pack_into("<10H", hdr, root_vt, 20, 40, 4, 8, 0, 12, 16, 24, 32, 36)
    struct.pack_into("<i", hdr, root_pos, root_pos - root_vt)
    struct.pack_into("<I", hdr, root_pos + 4, (dws_off - 4) - (root_pos + 4))
    struct.pack_into("<I", hdr, root_pos + 8, (dgd_off - 4) - (root_pos + 8))
    struct.pack_into("<I", hdr, root_pos + 12, 2)
    struct.pack_into("<Q", hdr, root_pos + 16, 0xCAFEBABE12345678)
    struct.pack_into("<Q", hdr, root_pos + 24, 987654321)
    struct.pack_into("<I", hdr, root_pos + 32, alignment)

    ext_vec_pos = 0x0060
    struct.pack_into("<I", hdr, root_pos + 36, ext_vec_pos - (root_pos + 36))

    # Shared ExternalBuffer vtable & tables
    ext_vt = 0x0050
    struct.pack_into("<4H", hdr, ext_vt, 8, 20, 4, 12)
    struct.pack_into("<I", hdr, ext_vec_pos, len(exts))

    # Compute external buffer offsets after header_end
    ext_offs: List[int] = []
    cur = header_end
    for eb in exts:
        cur = _align_up(cur, eff_align)
        ext_offs.append(cur)
        cur += len(eb)

    for idx, (eo, eb) in enumerate(zip(ext_offs, exts)):
        ep = 0x0070 + idx * 20
        slot_pos = ext_vec_pos + 4 + 4 * idx
        struct.pack_into("<I", hdr, slot_pos, ep - slot_pos)
        struct.pack_into("<i", hdr, ep, ep - ext_vt)
        struct.pack_into("<Q", hdr, ep + 4, eo)
        struct.pack_into("<Q", hdr, ep + 12, len(eb))

    # Write DGD0 and DWS0 byte vectors
    struct.pack_into("<I", hdr, dgd_off - 4, len(dgd0))
    hdr[dgd_off : dgd_off + len(dgd0)] = dgd0
    struct.pack_into("<I", hdr, dws_off - 4, len(dws0))
    hdr[dws_off : dws_off + len(dws0)] = dws0

    # Assemble full container with pad_byte in external gaps and trailing alignment
    out = bytearray(hdr)
    for eo, eb in zip(ext_offs, exts):
        if eo > len(out):
            out.extend(bytes([pad_byte]) * (eo - len(out)))
        out.extend(eb)
    final_len = _align_up(len(out), eff_align)
    if final_len > len(out):
        out.extend(bytes([pad_byte]) * (final_len - len(out)))
    return bytes(out)


def _build_synthetic_dmg0(dgc0_blobs: Sequence[Tuple[str, bytes]]) -> bytes:
    fb = _ExtendedFBBuilder()
    graph_tables: List[int] = []
    for name, dgc0_raw in dgc0_blobs:
        n_off = fb.create_string(name)
        b_off = fb.create_byte_vector(dgc0_raw)
        fb.start_table(2)
        fb.add_uoffset(0, n_off)
        fb.add_uoffset(1, b_off)
        graph_tables.append(fb.end_table())
    g_vec = fb.create_uoffset_vector(graph_tables)

    fb.start_table(4)
    fb.add_u64_force(0, 1)
    fb.add_uoffset(2, g_vec)
    fb.add_u32_force(3, 7)
    root = fb.end_table()
    return fb.finish(root, b"DMG0")


class TestDmaHeaderDecoder(unittest.TestCase):
    """Verify 32-bit 0xa40 DMA transfer byte decoding matches verify_dma_decoder."""

    def test_32bit_transfer_sizes_above_8kib(self) -> None:
        # Previously truncated via 13-bit mask (0x1FFF), wrapping 8193 -> 1 and 16384 -> 8192.
        for n_bytes in (1, 16, 4096, 8192, 8193, 16384, 65536, 262144, 16777216, (1 << 32)):
            chunk = ms.build_dma_a40_chunk(pid=17, n_bytes=n_bytes, f0_hi_word=0x22)
            dec = dgc0_dump.decode_buenos_dma_header(chunk)
            self.assertIsNotNone(dec)
            assert dec is not None
            ref = verify_dma_decoder.decode_0xa40(verify_dma_decoder.read_u64_words(chunk))
            self.assertEqual(dec["producer_transfer_bytes"], n_bytes)
            self.assertEqual(dec["consumer_transfer_bytes"], n_bytes)
            self.assertEqual(dec["producer_transfer_bytes"], ref["prod_bytes"])
            self.assertEqual(dec["consumer_transfer_bytes"], ref["cons_bytes"])
            self.assertEqual(dec["hw_seq_id"], 17)
            self.assertEqual(dec["dma_channel_tag"], "0x22")

    def test_dram_base_occupies_bits_100_to_37(self) -> None:
        chunk = ms.build_dma_a40_chunk(pid=9, n_bytes=4096, f0_hi_word=0x01)
        at_rest = verify_dma_decoder.decode_0xa40(verify_dma_decoder.read_u64_words(chunk))
        self.assertEqual(at_rest["addr_slot_64"], 0)

        base = 0x123456789ABCDEF0
        patched = int.from_bytes(chunk, "little") | (base << 37)
        dec = verify_dma_decoder.decode_0xa40(
            verify_dma_decoder.read_u64_words(patched.to_bytes(len(chunk), "little"))
        )
        self.assertEqual(dec["addr_slot_64"], base)
        for key in ("w2", "w3", "w4", "w5_lo40", "prod_bytes", "cons_bytes"):
            self.assertEqual(dec[key], at_rest[key], key)

    def test_non_dma_or_short_chunk_returns_none(self) -> None:
        self.assertIsNone(dgc0_dump.decode_buenos_dma_header(b"\x40\x0a" + b"\x00" * 61))
        self.assertIsNone(dgc0_dump.decode_buenos_dma_header(b"\x00" * 64))


class TestDiveOpTables(unittest.TestCase):
    """Verify DIVE op names cover all 76 indices without gaps or shifts."""

    def test_names_align_with_type_map(self) -> None:
        self.assertEqual(sorted(dgc0_dump.DIVE_OP_TYPE_MAP), list(range(76)))
        self.assertEqual(dict(enumerate(dgc0_dump.DIVE_OP_NAMES)), dgc0_dump.DIVE_OP_TYPE_MAP)
        self.assertEqual(len(set(dgc0_dump.DIVE_OP_NAMES)), 76)
        for idx, name in ((16, "Sub"), (17, "Equal"), (18, "Greater"), (24, "NotEqual"),
                          (25, "Copy"), (47, "DispatchHardwareInstruction"), (75, "Fill")):
            self.assertEqual(dgc0_dump.DIVE_OP_NAMES[idx], name)


class TestFBReaderAndContainerBounds(unittest.TestCase):
    """Verify FBReader and container parsers fail closed on malformed / truncated inputs."""

    def test_negative_offset_does_not_wrap_around(self) -> None:
        r = dgc0_dump.FBReader(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        with self.assertRaises(ValueError):
            r.u8(-1)
        with self.assertRaises(ValueError):
            r.u16(-2)
        with self.assertRaises(ValueError):
            r.u32(-4)
        with self.assertRaises(ValueError):
            r.u64(-8)

    def test_negative_vtable_pointer_raises(self) -> None:
        # Table at offset 8 with soff = +100 -> vt_pos = 8 - 100 = -92
        buf = bytearray(32)
        struct.pack_into("<I", buf, 0, 8)
        struct.pack_into("<i", buf, 8, 100)
        r = dgc0_dump.FBReader(bytes(buf))
        with self.assertRaises(ValueError):
            r.read_vtable(8)

    def test_truncated_byte_vector_and_string_raise(self) -> None:
        fb = _ExtendedFBBuilder()
        s = fb.create_string("hello_world")
        b = fb.create_byte_vector(b"abcdefghijkl")
        fb.start_table(2)
        fb.add_uoffset(0, s)
        fb.add_uoffset(1, b)
        root = fb.end_table()
        raw = fb.finish(root, b"TEST")

        # Valid parse succeeds
        r_ok = dgc0_dump.FBReader(raw)
        rt = r_ok.root_offset()
        self.assertEqual(r_ok.string(r_ok.field_pos(rt, 0)), "hello_world")
        _, blen, bbytes = r_ok.byte_vector(r_ok.field_pos(rt, 1))
        self.assertEqual((blen, bbytes), (12, b"abcdefghijkl"))

        # Truncating the tail must raise ValueError on both string and byte_vector
        fb_str = _ExtendedFBBuilder()
        s_only = fb_str.create_string("hello_world_long_string")
        fb_str.start_table(1)
        fb_str.add_uoffset(0, s_only)
        raw_str = fb_str.finish(fb_str.end_table(), b"TEST")
        r_str_bad = dgc0_dump.FBReader(raw_str[:-4])
        with self.assertRaises(ValueError):
            r_str_bad.string(r_str_bad.field_pos(r_str_bad.root_offset(), 0))

        fb_bv = _ExtendedFBBuilder()
        b_only = fb_bv.create_byte_vector(b"0123456789abcdef")
        fb_bv.start_table(1)
        fb_bv.add_uoffset(0, b_only)
        raw_bv = fb_bv.finish(fb_bv.end_table(), b"TEST")
        r_bv_bad = dgc0_dump.FBReader(raw_bv[:-4])
        with self.assertRaises(ValueError):
            r_bv_bad.byte_vector(r_bv_bad.field_pos(r_bv_bad.root_offset(), 0))

    def test_truncated_dgc0_external_buffer_rejected(self) -> None:
        raw = _build_synthetic_dgc0()
        truncated = raw[:-128]
        with self.assertRaises(ValueError):
            dgc0_dump.parse_dgc0(truncated)
        with self.assertRaises(ValueError):
            dgc0_patcher.Dgc0Image(truncated)

    def test_invalid_magic_and_short_blob_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dgc0_dump.parse_container(b"short")
        with self.assertRaises(ValueError):
            dgc0_dump.parse_container(b"\x00\x00\x00\x00NOPE\x00\x00\x00\x00")


class TestDgc0DumpAndDmg0Contract(unittest.TestCase):
    """End-to-end offline tests for dgc0_dump on synthetic DGC0 & DMG0 containers."""

    def test_parse_dgc0_and_extract(self) -> None:
        raw = _build_synthetic_dgc0(dma_transfer_bytes=32768)
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extracted"
            parsed = dgc0_dump.parse_container(raw, extract_dir=ext_dir)
            self.assertEqual(parsed["container_type"], "DGC0")
            self.assertEqual(parsed["version"], 2)
            self.assertEqual(parsed["alignment"], 64)
            self.assertEqual(parsed["package_dws0"]["header"]["target_architecture"], "buenos_a0")
            self.assertEqual(parsed["package_dws0"]["model_identifier"], "synthetic_fc_16x16")
            self.assertEqual(parsed["package_dws0"]["cluster_ids"], [2])
            me_exec0 = parsed["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["multi_executable"]["executables"][0]
            self.assertEqual(me_exec0["scalars"]["field_21"], 0xA5A55A5A)
            self.assertEqual(me_exec0["scalars"]["executable_hash"], "0x0123456789abcdef")
            pb_fields = parsed["package_dws0"]["compiler_options_pb"]["fields"]
            self.assertEqual(pb_fields[0], {"field": 1, "wire_type": "varint", "value": 42})
            self.assertEqual(pb_fields[1], {"field": 2, "wire_type": "string", "value": "buenos"})

            ebs = parsed["external_buffers"]
            self.assertEqual(len(ebs), 3)
            self.assertEqual(ebs[0]["kind"], "dive_vm_ir")
            self.assertEqual(ebs[1]["kind"], "rv64_dive_interpreter")
            self.assertEqual(ebs[2]["kind"], "tpu_parameters")
            self.assertEqual(ebs[2]["size_bytes"], 320)

            ch0 = ebs[0]["dive_module"]["hardware_instruction_chunks"][0]
            self.assertEqual(ch0["dispatch_op_name"], "dispatch_chunk_0")
            self.assertEqual(ch0["decoded_dma_head_64b"]["producer_transfer_bytes"], 32768)
            self.assertEqual(ch0["decoded_dma_head_64b"]["consumer_transfer_bytes"], 32768)

            # Verify extracted artifacts exist and match hashes
            self.assertTrue((ext_dir / "dws0.bin").is_file())
            self.assertTrue((ext_dir / "dgd0.bin").is_file())
            self.assertTrue((ext_dir / "multi_executable.bin").is_file())
            self.assertTrue((ext_dir / "compiler_options.pb").is_file())
            self.assertTrue((ext_dir / "ext_0_dive.bin").is_file())
            self.assertTrue((ext_dir / "ext_1_interpreter_rv64.bin").is_file())
            self.assertTrue((ext_dir / "ext_2_params.bin").is_file())
            self.assertTrue((ext_dir / "vliw_chunks" / "chunk_00_dispatch_chunk_0.bin").is_file())

            summary = dgc0_dump.format_summary(parsed)
            self.assertIn("[DGC0]", summary)
            self.assertIn("bytes=32768", summary)

        raw_cluster0 = _build_synthetic_dgc0(cluster_ids=(0,))
        parsed_c0 = dgc0_dump.parse_container(raw_cluster0)
        self.assertEqual(parsed_c0["package_dws0"]["cluster_ids"], [0])

        # Schema-valid ExecutableBinding slot 6 vector<TensorRef>
        raw_vec6 = _build_synthetic_dgc0(binding_slot6_mode="vector")
        parsed_vec6 = dgc0_dump.parse_container(raw_vec6)
        bnd_vec6 = parsed_vec6["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["executable_bindings"][0]
        self.assertEqual(bnd_vec6["aux_tensors_id6"], [0, 1])

        # Legacy v0.2.2 single-table TensorRef in ExecutableBinding slot 6 (explicit and empty vtable)
        for mode in ("legacy_table", "legacy_empty_table"):
            raw_leg6 = _build_synthetic_dgc0(binding_slot6_mode=mode)
            parsed_leg6 = dgc0_dump.parse_container(raw_leg6)
            bnd_leg6 = parsed_leg6["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["executable_bindings"][0]
            self.assertEqual(bnd_leg6["aux_tensor_id6"], 0)

        # Negative vtable displacement in legacy slot-6 table (shared vtable after table, as emitted by C++ FbBuilder)
        raw_neg_vt = bytearray(_build_synthetic_dgc0(binding_slot6_mode="legacy_empty_table"))
        # Locate DWS0 inside DGC0 and relocate slot-6 table's vtable past the table so soff < 0
        r_dgc = dgc0_dump.FBReader(bytes(raw_neg_vt))
        dws_start, dws_len, dws_bytes = r_dgc.byte_vector(r_dgc.field_pos(r_dgc.root_offset(), 0))
        dws_mut = bytearray(dws_bytes)
        r_dws = dgc0_dump.FBReader(bytes(dws_mut))
        sg0 = r_dws.uoffset_vector(r_dws.field_pos(r_dws.root_offset(), 3))[0]
        op0 = r_dws.uoffset_vector(r_dws.field_pos(sg0, 3))[0]
        det0 = r_dws.uoffset(r_dws.field_pos(op0, 1))
        bnd0 = r_dws.uoffset_vector(r_dws.field_pos(det0, 1))[0]
        tref_pos = r_dws.uoffset(r_dws.field_pos(bnd0, 6))
        vt_pos, vt_sz, _, _ = r_dws.read_vtable(tref_pos)
        new_vt_pos = len(dws_mut)
        dws_mut.extend(dws_mut[vt_pos : vt_pos + vt_sz])
        struct.pack_into("<i", dws_mut, tref_pos, tref_pos - new_vt_pos)
        # Verify parse_dws0 directly handles negative-displacement legacy slot-6 table
        pkg_neg, _, _ = dgc0_dump.parse_dws0(bytes(dws_mut))
        self.assertEqual(
            pkg_neg["sub_graphs"][0]["operations"][0]["detail"]["executable_bindings"][0]["aux_tensor_id6"],
            0,
        )

    def test_parse_dmg0_multi_graph(self) -> None:
        g0 = _build_synthetic_dgc0(dma_transfer_bytes=16384)
        g1 = _build_synthetic_dgc0(dma_transfer_bytes=65536)
        dmg0 = _build_synthetic_dmg0([("prefill", g0), ("decode", g1)])
        parsed = dgc0_dump.parse_container(dmg0)
        self.assertEqual(parsed["container_type"], "DMG0")
        self.assertEqual(len(parsed["graphs"]), 2)
        self.assertEqual(parsed["graphs"][0]["name"], "prefill")
        self.assertEqual(
            parsed["graphs"][1]["dgc0"]["external_buffers"][0]["dive_module"]["hardware_instruction_chunks"][0][
                "decoded_dma_head_64b"
            ]["producer_transfer_bytes"],
            65536,
        )
        self.assertIn("[DMG0]", dgc0_dump.format_summary(parsed))


class TestDgc0PatcherContract(unittest.TestCase):
    """Offline tests for FC parameter pack/unpack, Dgc0Image round-trip, and patching."""

    def test_fc_params_bijection_and_edge_cases(self) -> None:
        for N, K in ((4, 8), (16, 16), (3, 12)):
            w = [[-128 if (r + c) % 5 == 0 else (127 if (r + c) % 7 == 0 else ((r * 19 - c * 11) % 255) - 128) for c in range(K)] for r in range(N)]
            b = [-2147483648 if r == 0 else (2147483647 if r == N - 1 else r * -37) for r in range(N)]
            blob = dgc0_patcher.pack_buenos_fc_params(w, b)
            self.assertEqual(len(blob), 4 * N + N * K)
            uw, ub = dgc0_patcher.unpack_buenos_fc_params(blob, N, K)
            self.assertEqual(uw, w)
            self.assertEqual(ub, b)

        # Verify validation rejects invalid dimensions & values instead of silent truncation
        with self.assertRaises(ValueError):
            dgc0_patcher.unpack_buenos_fc_params(bytes(4 * 2 + 2 * 5), N=2, K=5)
        with self.assertRaises(ValueError):
            dgc0_patcher.unpack_buenos_fc_params(b"", N=0, K=4)
        with self.assertRaises(ValueError):
            dgc0_patcher.unpack_buenos_fc_params(b"", N=4, K=0)
        with self.assertRaises(ValueError):
            dgc0_patcher.pack_buenos_fc_params([[], [1, 2, 3, 4]], [0, 0])
        with self.assertRaises(ValueError):
            dgc0_patcher.pack_buenos_fc_params([[0, 0, 0, 128]], [0])
        with self.assertRaises(ValueError):
            dgc0_patcher.pack_buenos_fc_params([[0, 0, 0, 0]], [2147483648])

    def test_roundtrip_bit_exact_and_patch_operations(self) -> None:
        raw = _build_synthetic_dgc0(dma_transfer_bytes=16384)
        orig_sha = hashlib.sha256(raw).hexdigest()

        # 1. Exact bit-for-bit round-trip
        img = dgc0_patcher.Dgc0Image(raw)
        rt = img.repack()
        self.assertEqual(rt, raw)
        self.assertEqual(hashlib.sha256(rt).hexdigest(), orig_sha)

        # 2. Resize ExternalBuffer[2] (320 B -> 512 B) and verify DWS0 + MultiExecutable updates
        bigger_w = [[1 if r == c % 16 else -1 for c in range(28)] for r in range(16)]
        bigger_b = [r for r in range(16)]
        bigger_params = dgc0_patcher.pack_buenos_fc_params(bigger_w, bigger_b)
        self.assertEqual(len(bigger_params), 512)
        img.patch_external_buffer(2, bigger_params)
        resized = img.repack()
        self.assertEqual(len(resized) % 64, 0)
        parsed = dgc0_dump.parse_dgc0(resized)
        self.assertEqual(parsed["external_buffers"][2]["size_bytes"], 512)
        param_tensor = parsed["package_dws0"]["sub_graphs"][0]["tensors"][4]
        self.assertEqual(param_tensor["dims"], [512])
        me_param = parsed["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["multi_executable"][
            "executables"
        ][0]["parameters"][0]
        self.assertEqual(me_param["size_bytes_u32"], 512)
        self.assertEqual(me_param["size_bytes_u64"], 512)

        # 3. In-place VLIW chunk patch (identity preserves SHA-256; modified updates DMA bytes; wrong len raises)
        img2 = dgc0_patcher.Dgc0Image(raw)
        c0_meta = dgc0_dump.parse_dgc0(raw)["external_buffers"][0]["dive_module"]["hardware_instruction_chunks"][0]
        c0_orig = raw[c0_meta["offset_in_dgc0"] : c0_meta["offset_in_dgc0"] + c0_meta["size_bytes"]]
        img2.patch_vliw_chunk(0, c0_orig)
        self.assertEqual(hashlib.sha256(img2.repack()).hexdigest(), orig_sha)

        c0_new = ms.build_dma_a40_chunk(pid=9, n_bytes=262144, f0_hi_word=0x01)
        img2.patch_vliw_chunk(0, c0_new)
        vliw_patched = img2.repack()
        vliw_parsed = dgc0_dump.parse_dgc0(vliw_patched)
        self.assertEqual(
            vliw_parsed["external_buffers"][0]["dive_module"]["hardware_instruction_chunks"][0][
                "decoded_dma_head_64b"
            ]["producer_transfer_bytes"],
            262144,
        )
        with self.assertRaises(ValueError):
            img2.patch_vliw_chunk(0, c0_new[:-8])

    def test_rejects_non_power_of_two_alignment_and_overlapping_extbufs(self) -> None:
        raw = bytearray(_build_synthetic_dgc0())
        # Corrupt alignment field (root_pos=0x20, slot 6 at +32) to 48 (not a power of two)
        bad_align = bytearray(raw)
        struct.pack_into("<I", bad_align, 0x20 + 32, 48)
        with self.assertRaises(ValueError):
            dgc0_patcher.Dgc0Image(bytes(bad_align))

        # Corrupt ExternalBuffer[1].offset (at 0x70 + 20 + 4) to overlap ExternalBuffer[0]
        bad_overlap = bytearray(raw)
        ext0_off = struct.unpack_from("<Q", raw, 0x70 + 4)[0]
        struct.pack_into("<Q", bad_overlap, 0x70 + 20 + 4, ext0_off)
        with self.assertRaises(ValueError):
            dgc0_patcher.Dgc0Image(bytes(bad_overlap))


class TestBitstreamDiffContract(unittest.TestCase):
    """Offline tests for bitstream_diff VLIW XOR diffing and container comparison."""

    def test_diff_vliw_chunks_full_words_and_non_8b_tail(self) -> None:
        a = bytes(range(16))
        self.assertTrue(bitstream_diff.diff_vliw_chunks(a, a)["identical"])

        # Flip 2 bits in word 1 (byte 8, bits 0 and 1 -> global bits 64..65)
        b = bytearray(a)
        b[8] ^= 0x03
        d = bitstream_diff.diff_vliw_chunks(a, bytes(b))
        self.assertFalse(d["identical"])
        self.assertEqual(d["changed_u64_words"], 1)
        self.assertEqual(d["changed_bits_in_common"], 2)
        self.assertEqual(d["word_diffs"][0]["word_bit_ranges"], [[0, 1]])
        self.assertEqual(d["word_diffs"][0]["global_bit_ranges"], [[64, 65]])

        # Non-8-byte-aligned trailing byte diff (10 B chunks differing only at byte 9, bit 2 -> global bit 74)
        ta = bytes(10)
        tb = bytearray(10)
        tb[9] = 0x04
        dt = bitstream_diff.diff_vliw_chunks(ta, bytes(tb))
        self.assertFalse(dt["identical"])
        self.assertEqual(dt["changed_u64_words"], 1)
        self.assertEqual(dt["changed_bits_in_common"], 1)
        self.assertEqual(dt["word_diffs"][0]["byte_offset"], 8)
        self.assertEqual(dt["word_diffs"][0]["global_bit_ranges"], [[74, 74]])

        with self.assertRaises(ValueError):
            bitstream_diff.diff_vliw_chunks(a, a, max_words=-1)

    def test_compare_pair_and_cli_roundtrip(self) -> None:
        base_raw = _build_synthetic_dgc0(dma_transfer_bytes=16384)
        img = dgc0_patcher.Dgc0Image(base_raw)
        img.patch_vliw_chunk(0, ms.build_dma_a40_chunk(pid=9, n_bytes=65536, f0_hi_word=0x01))
        targ_raw = img.repack()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_p = tmp_dir / "base.dgc0"
            targ_p = tmp_dir / "targ.dgc0"
            out_p = tmp_dir / "patched.dgc0"
            json_p = tmp_dir / "diff.json"
            base_p.write_bytes(base_raw)
            targ_p.write_bytes(targ_raw)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_dump = dgc0_dump.main([str(base_p), "--stdout-json"])
                rc_rt = dgc0_patcher.main([str(base_p), "--roundtrip"])
                rc_patch = dgc0_patcher.main([str(base_p), "--patch-fc-identity", "16", "-o", str(out_p)])
                rc_diff = bitstream_diff.main([str(base_p), str(targ_p), "--json", str(json_p)])

            self.assertEqual((rc_dump, rc_rt, rc_patch, rc_diff), (0, 0, 0, 0))
            self.assertTrue(out_p.is_file())
            self.assertEqual(len(out_p.read_bytes()), len(base_raw))
            reports = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertEqual(len(reports), 1)
            self.assertTrue(reports[0]["rv64_interpreter_parity"]["identical"])
            self.assertTrue(reports[0]["parameters_diff"]["identical"])
            ch0_diff = reports[0]["vliw_chunk_diffs"][0]
            self.assertEqual(ch0_diff["baseline_dma_head"]["producer_transfer_bytes"], 16384)
            self.assertNotEqual(out_p.read_bytes(), base_raw)
            self.assertEqual(ch0_diff["target_dma_head"]["producer_transfer_bytes"], 65536)
            self.assertFalse(ch0_diff["vliw_xor"]["identical"])
            self.assertGreater(ch0_diff["vliw_xor"]["changed_bits_in_common"], 0)


class TestSweepGenOfflineValidation(unittest.TestCase):
    """Verify sweep_gen's pure-Python TFLite v3 FlatBuffer builder & schema validator offline."""

    def test_generated_tflite_v3_models_validate_strictly(self) -> None:
        for builder in (
            lambda: sweep_gen.make_relu([1, 16], "test_relu"),
            lambda: sweep_gen.make_fc_int8(1, 16, 16, "test_fc_1x16x16"),
        ):
            blob, in_bytes, ref_bytes, meta = builder()
            self.assertEqual(blob[4:8], b"TFL3")
            self.assertGreater(len(in_bytes), 0)
            self.assertGreater(len(ref_bytes), 0)
            self.assertIn("op", meta)
            report = sweep_gen.validate_tflite_strict(blob)
            self.assertEqual(report["version"], 3)
            self.assertGreaterEqual(len(report["operators"]), 1)

            bad_magic = bytearray(blob)
            bad_magic[4:8] = b"NOPE"
            with self.assertRaises(AssertionError):
                sweep_gen.validate_tflite_strict(bytes(bad_magic))


class TestDgc0BuilderContract(unittest.TestCase):
    """Offline tests for tools/dgc0_builder.py DWS0/MultiExecutable patching."""

    @staticmethod
    def _build_multi_executable(
        exec_specs: Optional[Sequence[Dict[str, object]]],
    ) -> bytes:
        fb = _ExtendedFBBuilder()

        def _make_layer_vec(layer_name: str, nbytes: int) -> int:
            name_off = fb.create_string(layer_name)
            fb.start_table(4)
            fb.add_u32_force(1, nbytes)
            fb.add_uoffset(2, name_off)
            fb.add_u64_force(3, nbytes)
            item = fb.end_table()
            return fb.create_uoffset_vector([item])

        ex_vec: Optional[int] = None
        if exec_specs is not None:
            ex_offs: List[int] = []
            for idx, spec in enumerate(exec_specs):
                in_vec = _make_layer_vec(f"in_{idx}", int(spec.get("input_bytes", 16)))
                out_vec = _make_layer_vec(f"out_{idx}", int(spec.get("output_bytes", 16)))
                param_vec = _make_layer_vec(f"param_{idx}", int(spec.get("param_bytes", 320)))
                ex_name = fb.create_string(str(spec.get("name", f"fc_exec_{idx}")))
                ex_arch = fb.create_string("buenos_a0")

                num_slots = int(spec.get("num_slots", 25))
                slot22_first = bool(spec.get("slot22_first", False))
                exec_hash = spec.get("exec_hash", 0x0123456789ABCDEF)

                fb.start_table(num_slots)
                if slot22_first and exec_hash is not None:
                    fb.add_u64_force(22, int(exec_hash))
                fb.add_u32_force(21, int(spec.get("field_21", 0xA5A55A5A)))
                fb.add_uoffset(20, param_vec)
                fb.add_u32_force(14, int(spec.get("field_14", 4096)))
                fb.add_uoffset(4, out_vec)
                fb.add_uoffset(3, in_vec)
                fb.add_uoffset(1, ex_arch)
                fb.add_uoffset(0, ex_name)
                if not slot22_first and exec_hash is not None:
                    fb.add_u64_force(22, int(exec_hash))
                ex_offs.append(fb.end_table())
            ex_vec = fb.create_uoffset_vector(ex_offs)

        fb.start_table(2)
        if ex_vec is not None:
            fb.add_uoffset(1, ex_vec)
        root = fb.end_table()
        return fb.finish(root, b"MEX0")

    @staticmethod
    def _locate_me_exec_vtable(
        img: dgc0_patcher.Dgc0Image, exec_idx: int = 0
    ) -> Tuple[int, int, int, List[int]]:
        dws_view = bytes(img.header[img.dws_off : img.dws_off + img.dws_len])
        r = dgc0_dump.FBReader(dws_view)
        sgp = r.uoffset_vector(r.field_pos(r.root_offset(), 3))[0]
        op = r.uoffset_vector(r.field_pos(sgp, 3))[0]
        det = r.uoffset(r.field_pos(op, 1))
        me_off, _, me_bytes = r.byte_vector(r.field_pos(det, 0))
        mr = dgc0_dump.FBReader(me_bytes)
        ep = mr.uoffset_vector(mr.field_pos(mr.root_offset(), 1))[exec_idx]
        vt_pos, vt_size, obj_size, slots = mr.read_vtable(ep)
        return img.dws_off + me_off + vt_pos, vt_size, obj_size, slots

    def test_dgc0_builder_executable_hash_slot_22_roundtrip(self) -> None:
        raw = _build_synthetic_dgc0()
        img = dgc0_patcher.Dgc0Image(raw)
        want_hash = 0x1122334455667788
        self.assertGreater(want_hash, 0xFFFFFFFF)
        dgc0_builder._patch_dws0_in_header(
            header=img.header,
            dws_off=img.dws_off,
            dws_len=img.dws_len,
            M=16,
            K=16,
            N=16,
            ext0_size=len(img.ext_slots[0].payload),
            ext2_size=len(img.ext_slots[2].payload),
            exec_hash=want_hash,
            token_19_digits="1234567890123456789",
        )
        parsed = dgc0_dump.parse_container(img.repack())
        me_exec0 = parsed["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["multi_executable"][
            "executables"
        ][0]
        self.assertEqual(me_exec0["scalars"]["executable_hash"], f"0x{want_hash:016x}")
        self.assertEqual(me_exec0["scalars"]["field_21"], 0xA5A55A5A)
        self.assertEqual(me_exec0["scalars"]["field_14"], dgc0_builder.compute_exec_field14(16, 16, 16))

    def test_dgc0_builder_patches_all_multi_executables(self) -> None:
        me_bytes = self._build_multi_executable(
            [
                {
                    "name": "fc_exec_0",
                    "input_bytes": 16,
                    "output_bytes": 16,
                    "param_bytes": 320,
                    "field_14": 4096,
                    "field_21": 0xA5A55A5A,
                    "exec_hash": 0x0123456789ABCDEF,
                },
                {
                    "name": "fc_exec_1",
                    "input_bytes": 32,
                    "output_bytes": 48,
                    "param_bytes": 640,
                    "field_14": 8192,
                    "field_21": 0x3C3CC3C3,
                    "exec_hash": 0xFEDCBA9876543210,
                },
            ]
        )
        raw = _build_synthetic_dgc0(multi_executable_bytes=me_bytes)
        img = dgc0_patcher.Dgc0Image(raw)
        want_hash = 0xCAFEBABE_11223344
        want_m, want_k, want_n = 8, 32, 64
        want_ext2 = 1024
        dgc0_builder._patch_dws0_in_header(
            header=img.header,
            dws_off=img.dws_off,
            dws_len=img.dws_len,
            M=want_m,
            K=want_k,
            N=want_n,
            ext0_size=len(img.ext_slots[0].payload),
            ext2_size=want_ext2,
            exec_hash=want_hash,
            token_19_digits="1234567890123456789",
        )
        parsed = dgc0_dump.parse_container(img.repack())
        execs = parsed["package_dws0"]["sub_graphs"][0]["operations"][0]["detail"]["multi_executable"][
            "executables"
        ]
        self.assertEqual(len(execs), 2)
        want_f14 = dgc0_builder.compute_exec_field14(want_m, want_k, want_n)
        for ex, sentinel_21 in zip(execs, (0xA5A55A5A, 0x3C3CC3C3)):
            self.assertEqual(ex["scalars"]["executable_hash"], f"0x{want_hash:016x}")
            self.assertEqual(ex["scalars"]["field_14"], want_f14)
            self.assertEqual(ex["scalars"]["field_21"], sentinel_21)
            self.assertEqual(ex["inputs"][0]["size_bytes_u32"], want_m * want_k)
            self.assertEqual(ex["inputs"][0]["size_bytes_u64"], want_m * want_k)
            self.assertEqual(ex["outputs"][0]["size_bytes_u32"], want_m * want_n)
            self.assertEqual(ex["outputs"][0]["size_bytes_u64"], want_m * want_n)
            self.assertEqual(ex["parameters"][0]["size_bytes_u32"], want_ext2)
            self.assertEqual(ex["parameters"][0]["size_bytes_u64"], want_ext2)

    def test_dgc0_builder_rejects_malformed_slot_22_without_mutating_header(self) -> None:
        base_me = self._build_multi_executable(
            [
                {
                    "name": "fc_exec_0",
                    "field_21": 0xA5A55A5A,
                    "exec_hash": 0x0123456789ABCDEF,
                    "slot22_first": True,
                }
            ]
        )
        base_raw = _build_synthetic_dgc0(multi_executable_bytes=base_me)

        def _make_corrupted(mutator) -> dgc0_patcher.Dgc0Image:
            img = dgc0_patcher.Dgc0Image(base_raw)
            abs_vt, _, obj_size, slots = self._locate_me_exec_vtable(img, 0)
            mutator(img.header, abs_vt, obj_size, slots)
            return img

        cases = [
            (
                "truncated_obj_size",
                lambda hdr, vt, obj_sz, slots: struct.pack_into("<H", hdr, vt + 2, slots[22] + 4),
                "exceeds object_size",
            ),
            (
                "rel_less_than_4",
                lambda hdr, vt, obj_sz, slots: struct.pack_into("<H", hdr, vt + 4 + 2 * 22, 2),
                "soffset",
            ),
            (
                "overlap_slot21_same_offset",
                lambda hdr, vt, obj_sz, slots: struct.pack_into("<H", hdr, vt + 4 + 2 * 22, slots[21]),
                "overlaps",
            ),
            (
                "overlap_slot21_interior",
                lambda hdr, vt, obj_sz, slots: struct.pack_into("<H", hdr, vt + 4 + 2 * 22, slots[21] + 2),
                "overlaps",
            ),
        ]
        for label, mutator, expected_msg in cases:
            with self.subTest(case=label):
                img = _make_corrupted(mutator)
                before = bytes(img.header)
                with self.assertRaises(ValueError) as ctx:
                    dgc0_builder._patch_dws0_in_header(
                        header=img.header,
                        dws_off=img.dws_off,
                        dws_len=img.dws_len,
                        M=16,
                        K=16,
                        N=16,
                        ext0_size=len(img.ext_slots[0].payload),
                        ext2_size=len(img.ext_slots[2].payload),
                        exec_hash=0x1122334455667788,
                        token_19_digits="1234567890123456789",
                    )
                self.assertIn(expected_msg, str(ctx.exception))
                self.assertEqual(bytes(img.header), before)

    def test_dgc0_builder_rejects_missing_slot_22_without_mutating_header(self) -> None:
        cases = [
            (
                "short_vtable_22_slots",
                self._build_multi_executable(
                    [{"field_21": 0xA5A55A5A, "exec_hash": None, "num_slots": 22}]
                ),
                "missing slot 22",
            ),
            (
                "zero_slot_22_entry",
                self._build_multi_executable(
                    [{"field_21": 0xA5A55A5A, "exec_hash": None, "num_slots": 25}]
                ),
                "missing slot 22",
            ),
            (
                "second_exec_missing_slot_22_atomic",
                self._build_multi_executable(
                    [
                        {"field_21": 0xA5A55A5A, "exec_hash": 0x0123456789ABCDEF},
                        {"field_21": 0x3C3CC3C3, "exec_hash": None, "num_slots": 22},
                    ]
                ),
                "missing slot 22",
            ),
            (
                "missing_executables_vector",
                self._build_multi_executable(None),
                "missing executables vector",
            ),
            (
                "empty_executables_vector",
                self._build_multi_executable([]),
                "contains no executables",
            ),
        ]
        for label, me_bytes, expected_msg in cases:
            with self.subTest(case=label):
                raw = _build_synthetic_dgc0(multi_executable_bytes=me_bytes)
                img = dgc0_patcher.Dgc0Image(raw)
                before = bytes(img.header)
                with self.assertRaises(ValueError) as ctx:
                    dgc0_builder._patch_dws0_in_header(
                        header=img.header,
                        dws_off=img.dws_off,
                        dws_len=img.dws_len,
                        M=16,
                        K=16,
                        N=16,
                        ext0_size=len(img.ext_slots[0].payload),
                        ext2_size=len(img.ext_slots[2].payload),
                        exec_hash=0x1122334455667788,
                        token_19_digits="1234567890123456789",
                    )
                self.assertIn(expected_msg, str(ctx.exception))
                self.assertEqual(bytes(img.header), before)


if __name__ == "__main__":
    unittest.main()
