#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline regression tests for Ironwood Day-1 qualification scripts."""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


DAY1_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DAY1_DIR.parent.parent
PJRT_INC_DIR = REPO_ROOT / "libopentpu" / "third_party" / "openxla"
STEP00 = str(DAY1_DIR / "00_pci_vfio_survey.sh")
STEP01 = str(DAY1_DIR / "01_ggml_cloudtpu_ops_bench.sh")
STEP02 = str(DAY1_DIR / "02_libopentpu_vfio_probe.sh")
BASH_BIN = shutil.which("bash") or "/bin/bash"
CXX_BIN = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")


_FAKE_PJRT_CPP = r"""
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "pjrt_c_api.h"

struct PJRT_DeviceDescription {
  int id = 0;
  std::string kind;
  std::array<int64_t, 3> coords{};
  int64_t core_on_chip = 0;
  std::vector<PJRT_NamedValue> attrs;
};

struct PJRT_Device {
  PJRT_DeviceDescription desc;
};

struct PJRT_Client {
  std::vector<std::unique_ptr<PJRT_Device>> devices;
  std::vector<PJRT_Device*> dev_ptrs;
};

namespace {

void fake_err_destroy(PJRT_Error_Destroy_Args*) {}

void fake_err_msg(PJRT_Error_Message_Args* args) {
  static const char kMsg[] = "simulated fake pjrt failure";
  if (!args) return;
  args->message = kMsg;
  args->message_size = sizeof(kMsg) - 1;
}

PJRT_Error* fake_plugin_init(PJRT_Plugin_Initialize_Args*) { return nullptr; }

PJRT_Error* fake_client_create(PJRT_Client_Create_Args* args) {
  const char* n_env = std::getenv("FAKE_PJRT_N");
  const char* kind_env = std::getenv("FAKE_PJRT_KIND");
  const int n = n_env ? std::atoi(n_env) : 8;
  const std::string kind = (kind_env && kind_env[0]) ? kind_env : "TPU v7x";
  if (n < 0) {
    static PJRT_Error kStaticErr{};
    return &kStaticErr;
  }
  auto* c = new PJRT_Client();
  for (int i = 0; i < n; ++i) {
    auto d = std::make_unique<PJRT_Device>();
    const int pkg = i / 2;
    const int y = pkg / 2;
    const int x = (y % 2 == 0) ? (pkg % 2) : (1 - (pkg % 2));
    d->desc.id = i;
    d->desc.kind = kind;
    d->desc.coords = {x, y, 0};
    d->desc.core_on_chip = i % 2;

    PJRT_NamedValue c_attr{};
    c_attr.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    c_attr.name = "coords";
    c_attr.name_size = 6;
    c_attr.type = PJRT_NamedValue_kInt64List;
    c_attr.int64_array_value = d->desc.coords.data();
    c_attr.value_size = d->desc.coords.size();
    d->desc.attrs.push_back(c_attr);

    PJRT_NamedValue core_attr{};
    core_attr.struct_size = PJRT_NamedValue_STRUCT_SIZE;
    core_attr.name = "core_on_chip";
    core_attr.name_size = 12;
    core_attr.type = PJRT_NamedValue_kInt64;
    core_attr.int64_value = d->desc.core_on_chip;
    core_attr.value_size = 1;
    d->desc.attrs.push_back(core_attr);

    c->dev_ptrs.push_back(d.get());
    c->devices.push_back(std::move(d));
  }
  args->client = c;
  return nullptr;
}

PJRT_Error* fake_client_destroy(PJRT_Client_Destroy_Args* args) {
  if (args) delete args->client;
  return nullptr;
}

PJRT_Error* fake_client_addr_devs(PJRT_Client_AddressableDevices_Args* args) {
  args->addressable_devices = args->client->dev_ptrs.data();
  args->num_addressable_devices = args->client->dev_ptrs.size();
  return nullptr;
}

PJRT_Error* fake_dev_local_hw_id(PJRT_Device_LocalHardwareId_Args* args) {
  args->local_hardware_id = args->device->desc.id;
  return nullptr;
}

PJRT_Error* fake_dev_get_desc(PJRT_Device_GetDescription_Args* args) {
  args->device_description = &args->device->desc;
  return nullptr;
}

PJRT_Error* fake_desc_id(PJRT_DeviceDescription_Id_Args* args) {
  args->id = args->device_description->id;
  return nullptr;
}

PJRT_Error* fake_desc_kind(PJRT_DeviceDescription_Kind_Args* args) {
  args->device_kind = args->device_description->kind.c_str();
  args->device_kind_size = args->device_description->kind.size();
  return nullptr;
}

PJRT_Error* fake_desc_attrs(PJRT_DeviceDescription_Attributes_Args* args) {
  args->attributes = args->device_description->attrs.data();
  args->num_attributes = args->device_description->attrs.size();
  return nullptr;
}

}  // namespace

extern "C" __attribute__((visibility("default"))) const PJRT_Api* GetPjrtApi() {
  static PJRT_Api api = []() {
    PJRT_Api a{};
    a.struct_size = PJRT_Api_STRUCT_SIZE;
    a.pjrt_api_version.struct_size = PJRT_Api_Version_STRUCT_SIZE;
    a.pjrt_api_version.major_version = PJRT_API_MAJOR;
    a.pjrt_api_version.minor_version = PJRT_API_MINOR;
    a.PJRT_Error_Destroy = fake_err_destroy;
    a.PJRT_Error_Message = fake_err_msg;
    a.PJRT_Plugin_Initialize = fake_plugin_init;
    a.PJRT_Client_Create = fake_client_create;
    a.PJRT_Client_Destroy = fake_client_destroy;
    a.PJRT_Client_AddressableDevices = fake_client_addr_devs;
    a.PJRT_Device_LocalHardwareId = fake_dev_local_hw_id;
    a.PJRT_Device_GetDescription = fake_dev_get_desc;
    a.PJRT_DeviceDescription_Id = fake_desc_id;
    a.PJRT_DeviceDescription_Kind = fake_desc_kind;
    a.PJRT_DeviceDescription_Attributes = fake_desc_attrs;
    return a;
  }();
  return &api;
}
"""


def _compile_fake_pjrt(tmp_dir: pathlib.Path) -> pathlib.Path:
    src = tmp_dir / "fake_pjrt.cpp"
    so = tmp_dir / "libfake_pjrt.so"
    src.write_text(_FAKE_PJRT_CPP, encoding="utf-8")
    subprocess.run(
        [
            CXX_BIN,
            "-std=c++17",
            "-O2",
            "-shared",
            "-fPIC",
            f"-I{PJRT_INC_DIR}",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return so


def _make_ep(
    root: pathlib.Path,
    bdf: str,
    did: str,
    *,
    cls: str = "0xff0000",
    chip_id=None,
    numa_node=None,
):
    d = root / bdf
    d.mkdir(parents=True, exist_ok=True)
    (d / "vendor").write_text("0x1ae0\n", encoding="utf-8")
    (d / "device").write_text(f"{did}\n", encoding="utf-8")
    (d / "class").write_text(f"{cls}\n", encoding="utf-8")
    if chip_id is not None:
        if isinstance(chip_id, bytes):
            (d / "chip_id").write_bytes(chip_id)
        else:
            (d / "chip_id").write_text(f"{chip_id}\n", encoding="utf-8")
    if numa_node is not None:
        if isinstance(numa_node, bytes):
            (d / "numa_node").write_bytes(numa_node)
        else:
            (d / "numa_node").write_text(f"{numa_node}\n", encoding="utf-8")
    return d


def _build_no_python_path(dst: pathlib.Path) -> pathlib.Path:
    dst.mkdir(parents=True, exist_ok=True)
    for tool in (
        "bash", "tr", "awk", "sed", "grep", "date", "tee", "mkdir",
        "dirname", "basename", "cat", "head", "tail", "find", "sort", "wc",
        "ls", "readlink", "hostname", "uname",
    ):
        pt = shutil.which(tool)
        if pt and not (dst / tool).exists():
            (dst / tool).symlink_to(pt)
    return dst


def _build_offline_py_env(root: pathlib.Path) -> dict:
    """Return an env dict that isolates offline tests from any host jax/libtpu installation."""
    stub_dir = root / "offline_no_jax"
    jax_pkg = stub_dir / "jax"
    jax_pkg.mkdir(parents=True, exist_ok=True)
    (jax_pkg / "__init__.py").write_text(
        'raise ImportError("offline test: host JAX TPU backend disabled")\n',
        encoding="utf-8",
    )
    dummy_so = root / "no_host_libtpu.so"
    if not dummy_so.exists():
        dummy_so.write_bytes(b"\x00")
    return {
        **os.environ,
        "LIBTPU_PATH": str(dummy_so),
        "LIBTPU_DEST": str(dummy_so),
        "PYTHONPATH": str(stub_dir),
    }


class IronwoodDay1Tests(unittest.TestCase):
    def test_step01_capacity_surveys_spmd_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_bin = _build_no_python_path(root / "no_py_bin")
            nopy_env = {"PATH": str(fake_bin), "HOME": os.environ.get("HOME", "/tmp")}
            py_env = _build_offline_py_env(root)

            pci_4x75 = root / "pci_4x75"
            for i in range(4):
                _make_ep(pci_4x75, f"0000:00:{4 + i:02x}.0", "0x0075", cls="0x120000")

            # Stale 4-pkg live survey does NOT enable 671B on 1-pkg 0x0076 host.
            out_stale = root / "out_stale"
            subprocess.run(
                [BASH_BIN, STEP00, "--out-dir", str(out_stale), "--allow-no-pjrt"],
                env={**py_env, "PCI_SYSFS_DIR": str(pci_4x75)},
                check=True,
                capture_output=True,
            )
            with open(out_stale / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                fh.write('PJRT_DEVICE index=0 id=0 local_hardware_id=0 kind="TPU v7x" coords=[0,0,0] core_on_chip=0\n')
                fh.write("PJRT_LOGICAL_DEVICES=8\n")
                fh.write("STATUS: PJRT_TOPOLOGY_CAPTURED (pci_tpu_packages=4 pci_tpu_functions=4 incomplete_pci_functions=0)\n")
            pci_1x76 = root / "pci_1x76"
            for fn in (0, 1):
                _make_ep(pci_1x76, f"0000:00:04.{fn}", "0x0076", cls="0x120000")
            p_stale = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_stale)],
                env={**py_env, "PCI_SYSFS_DIR": str(pci_1x76)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_stale.returncode, 0, p_stale.stderr + p_stale.stdout)
            self.assertIn(
                "effective_chips=2 ironwood_chips=2 run_671b_tier=0",
                (out_stale / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

            # Missing sysfs directory with saved survey NEVER enables 671B automatically in live mode.
            p_missing = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_stale)],
                env={**py_env, "PCI_SYSFS_DIR": str(root / "no_such_sysfs")},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_missing.returncode, 0, p_missing.stderr + p_missing.stdout)
            self.assertIn(
                "effective_chips=0 ironwood_chips=0 run_671b_tier=0",
                (out_stale / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

            # Mock mode reports 8|8|1 regardless of empty host sysfs.
            pci_empty = root / "pci_empty"
            pci_empty.mkdir()
            out_mock = root / "out_mock"
            p_mock = subprocess.run(
                [BASH_BIN, STEP01, "--mock", "--dry-run", "--out-dir", str(out_mock)],
                env={**py_env, "PCI_SYSFS_DIR": str(pci_empty)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_mock.returncode, 0, p_mock.stderr + p_mock.stdout)
            self.assertIn(
                "effective_chips=8 ironwood_chips=8 run_671b_tier=1",
                (out_mock / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

            # 8 unpaired 0x0076 .0 slots without chip_ids -> 0|0|0 (Python + shell fallback).
            pci_unp = root / "pci_8unp"
            for i in range(8):
                _make_ep(pci_unp, f"0000:00:{4 + i:02x}.0", "0x0076", cls="0x120000")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_unp)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_unp)})):
                out_unp = root / f"out_unp_{tag}"
                pu = subprocess.run(
                    [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_unp)],
                    env=env,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(pu.returncode, 0, pu.stderr + pu.stdout)
                self.assertIn(
                    "effective_chips=0 ironwood_chips=0 run_671b_tier=0",
                    (out_unp / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
                )

            # Contradictory PJRT (TPU v6 lite) or explicit PJRT_LOGICAL_DEVICES=0 disables 671B.
            for tag, lines in (
                (
                    "v6lite",
                    'PJRT_DEVICE index=0 id=0 local_hardware_id=0 kind="TPU v6 lite" coords=[0,0,0] core_on_chip=-1\n'
                    "PJRT_LOGICAL_DEVICES=8\nSTATUS: PJRT_TOPOLOGY_MISMATCH\n",
                ),
                (
                    "zero_devs",
                    "PJRT_LOGICAL_DEVICES=0\nSTATUS: PJRT_TOPOLOGY_UNAVAILABLE\n",
                ),
            ):
                out_neg = root / f"out_{tag}"
                subprocess.run(
                    [BASH_BIN, STEP00, "--out-dir", str(out_neg), "--allow-no-pjrt"],
                    env={**py_env, "PCI_SYSFS_DIR": str(pci_4x75)},
                    check=True,
                    capture_output=True,
                )
                with open(out_neg / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                    fh.write(lines)
                pn = subprocess.run(
                    [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_neg)],
                    env={**py_env, "PCI_SYSFS_DIR": str(pci_4x75)},
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(pn.returncode, 0, pn.stderr + pn.stdout)
                self.assertIn(
                    "ironwood_chips=0 run_671b_tier=0",
                    (out_neg / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
                )

            # Unlisted DID 0x0077: 4x 2-fn slots -> 4 pkgs & 8|8|1; 2x 2-fn slots -> 2 pkgs (MISMATCH) & tier=0.
            for n_slots, exp_status, exp_tier in ((4, "STATUS: PJRT_TOPOLOGY_CAPTURED", "run_671b_tier=1"), (2, "STATUS: PJRT_TOPOLOGY_MISMATCH", "run_671b_tier=0")):
                pci_unl = root / f"pci_unl_{n_slots}"
                for s in range(n_slots):
                    for fn in (0, 1):
                        _make_ep(pci_unl, f"0000:00:{4 + s:02x}.{fn}", "0x0077")
                out_u = root / f"out_unl_{n_slots}"
                subprocess.run(
                    [BASH_BIN, STEP00, "--out-dir", str(out_u), "--allow-no-pjrt"],
                    env={**py_env, "PCI_SYSFS_DIR": str(pci_unl)},
                    check=True,
                    capture_output=True,
                )
                txt00 = (out_u / "00_pci_vfio_survey.txt").read_text()
                self.assertIn(f"total_tpu_pci_packages={n_slots} total_tpu_pci_functions={2 * n_slots}", txt00)
                with open(out_u / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                    fh.write('PJRT_DEVICE index=0 id=0 local_hardware_id=0 kind="TPU v7x" coords=[0,0,0] core_on_chip=0\n')
                    fh.write("PJRT_LOGICAL_DEVICES=8\n")
                    fh.write(f"{exp_status} (pci_tpu_packages={n_slots} pci_tpu_functions={2 * n_slots} incomplete_pci_functions=0)\n")
                pu = subprocess.run(
                    [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_u)],
                    env={**py_env, "PCI_SYSFS_DIR": str(pci_unl)},
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(pu.returncode, 0, pu.stderr + pu.stdout)
                self.assertIn(exp_tier, (out_u / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            # --spmd rejects malformed ('1x'), >max ('17'), and >avail ('9' on 8-chip) before staging.
            for bad_spmd in ("1x", "17", "9"):
                out_bad = root / f"out_bad_{bad_spmd}"
                pb = subprocess.run(
                    [BASH_BIN, STEP01, "--dry-run", "--spmd", bad_spmd, "--out-dir", str(out_bad)],
                    env={**os.environ, "PCI_SYSFS_DIR": str(pci_4x75)},
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(pb.returncode, 2, (bad_spmd, pb.returncode, pb.stderr, pb.stdout))

            # No-Python: NUMA 0 vs 00 normalization + whitespace chip_id parity + libtpu*.so glob + Step 00 4-pkg verified.
            pci_numa = root / "pci_numa"
            for idx, (cid, numa) in enumerate((("0", "0"), ("0", "00"), ("1", "0"), ("1", "00"))):
                _make_ep(pci_numa, f"0000:00:{4 + idx:02x}.0", "0x0075", cls="0x120000", chip_id=cid, numa_node=numa)
            out_numa = root / "out_numa"
            pn = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_numa)],
                env={**nopy_env, "PCI_SYSFS_DIR": str(pci_numa)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(pn.returncode, 0, pn.stderr + pn.stdout)
            self.assertIn("effective_chips=4 ironwood_chips=4 run_671b_tier=0", (out_numa / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            pci_ws = root / "pci_ws"
            for idx, raw_b in enumerate((b"\r1\n", b"\n1\n", b"2\n", b"2\n\n")):
                _make_ep(pci_ws, f"0000:00:{4 + idx:02x}.0", "0x0075", cls="0x120000", chip_id=raw_b)
            out_ws = root / "out_ws"
            out_ws.mkdir()
            fake_so = out_ws / "libtpu-0.0.53.1.so"
            fake_so.write_bytes(b"ELF")
            pw = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_ws)],
                env={**nopy_env, "PCI_SYSFS_DIR": str(pci_ws)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(pw.returncode, 0, pw.stderr + pw.stdout)
            t_ws = (out_ws / "01_ggml_cloudtpu_ops_bench.txt").read_text()
            self.assertIn("effective_chips=4 ironwood_chips=4 run_671b_tier=0", t_ws)
            self.assertIn(f"LIBTPU_PATH={fake_so}", t_ws)

            pci_4x2_76 = root / "pci_4x2_76"
            for s in range(4):
                for fn in (0, 1):
                    _make_ep(pci_4x2_76, f"0000:00:{4 + s:02x}.{fn}", "0x0076")
            out_s0 = root / "out_s0_nopy"
            ps0 = subprocess.run(
                [BASH_BIN, STEP00, "--out-dir", str(out_s0), "--allow-no-pjrt"],
                env={**nopy_env, "PCI_SYSFS_DIR": str(pci_4x2_76)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(ps0.returncode, 0, ps0.stderr + ps0.stdout)
            self.assertIn(
                "total_tpu_pci_packages=4 total_tpu_pci_functions=8 incomplete_pci_functions=0 pkg_count_verified=1 ironwood_pci_packages=4 ironwood_pci_functions=8",
                (out_s0 / "00_pci_vfio_survey.txt").read_text(),
            )

    def test_step02_class_selection_and_pre_open_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            drv_root = root / "drv"
            (drv_root / "vfio-pci").mkdir(parents=True)
            pci_s2 = root / "pci_s2"
            ep_12 = _make_ep(pci_s2, "0000:00:04.0", "0x0075", cls="0x120000")
            ep_ff = _make_ep(pci_s2, "0000:00:05.0", "0x0063", cls="0xff0000")
            (ep_12 / "driver").symlink_to(drv_root / "vfio-pci")
            (ep_ff / "driver").symlink_to(drv_root / "vfio-pci")
            stub = root / "stub_smoke.sh"
            stub.write_text(
                "#!/bin/sh\n"
                "echo 'BDFS_ARGS:' \"$*\"\n"
                "echo 'MAPS_LIBTPU=0 MAPS_LIBPYTHON=0'\n"
                "exit 0\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            out_sel = root / "out_sel"
            ps = subprocess.run(
                [BASH_BIN, STEP02, "--live-vfio", "--out-dir", str(out_sel)],
                env={**os.environ, "SKIP_BUILD": "1", "SMOKE_BIN": str(stub), "PCI_SYSFS_DIR": str(pci_s2)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(ps.returncode, 0, ps.stderr + ps.stdout)
            log_sel = (out_sel / "02_libopentpu_vfio_probe.txt").read_text()
            self.assertIn("BDFS_ARGS: --bdf 0000:00:05.0", log_sel)
            self.assertIn("LIVE_VFIO_PROBE_STATUS=PASS", log_sel)

            # Pre-open Unsupported TPU PCI device refusal (0x0075/0x0076, class=0xff0000 or 0x120000) accepted cleanly.
            pci_ref = root / "pci_ref"
            ep_ref = _make_ep(pci_ref, "0000:00:04.0", "0x0075", cls="0x120000")
            (ep_ref / "driver").symlink_to(drv_root / "vfio-pci")
            stub_ref = root / "stub_ref.sh"
            stub_ref.write_text(
                "#!/bin/sh\n"
                "echo 'MAPS_LIBTPU=0 MAPS_LIBPYTHON=0'\n"
                "echo 'ot_context_create failed: UNSUPPORTED — Unsupported TPU PCI device 0000:00:04.0 (0x1ae0:0x0075 class=0x120000); only validated v5e (0x1ae0:0x0063 class=0xff0000) is supported' >&2\n"
                "exit 1\n",
                encoding="utf-8",
            )
            stub_ref.chmod(0o755)
            out_ref = root / "out_ref"
            pr = subprocess.run(
                [BASH_BIN, STEP02, "--live-vfio", "--out-dir", str(out_ref)],
                env={**os.environ, "SKIP_BUILD": "1", "SMOKE_BIN": str(stub_ref), "PCI_SYSFS_DIR": str(pci_ref)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(pr.returncode, 0, pr.stderr + pr.stdout)
            self.assertIn("LIVE_VFIO_PROBE_STATUS=EXPECTED_UNVALIDATED_DEVICE_REFUSAL", (out_ref / "02_libopentpu_vfio_probe.txt").read_text())

    def test_step00_native_pjrt_probe_and_jax_zero_fallback(self) -> None:
        if not CXX_BIN:
            self.skipTest("C++ compiler required for fake PJRT shared-library fixture")
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_pjrt = _compile_fake_pjrt(root / "pjrt_build" if (root / "pjrt_build").exists() else root)
            pci_4x75 = root / "pci_4x75"
            for i in range(4):
                _make_ep(pci_4x75, f"0000:00:{4 + i:02x}.0", "0x0075", cls="0x120000")

            # Live native C++ PJRT probe: 8x TPU v7x -> PJRT_TOPOLOGY_CAPTURED + 671B tier=1.
            out_ok = root / "out_native_ok"
            p_ok = subprocess.run(
                [BASH_BIN, STEP00, "--out-dir", str(out_ok)],
                env={
                    **os.environ,
                    "PCI_SYSFS_DIR": str(pci_4x75),
                    "LIBTPU_PATH": str(fake_pjrt),
                    "FAKE_PJRT_N": "8",
                    "FAKE_PJRT_KIND": "TPU v7x",
                },
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr + p_ok.stdout)
            txt_ok = (out_ok / "00_pci_vfio_survey.txt").read_text()
            self.assertIn(f"PJRT_LIBRARY={fake_pjrt}", txt_ok)
            self.assertIn("PJRT_LOGICAL_DEVICES=8", txt_ok)
            self.assertIn('PJRT_DEVICE index=7 id=7 local_hardware_id=7 kind="TPU v7x" coords=[0,1,0] core_on_chip=1', txt_ok)
            self.assertIn("STATUS: PJRT_TOPOLOGY_CAPTURED (pci_tpu_packages=4 pci_tpu_functions=4 incomplete_pci_functions=0", txt_ok)

            p01_ok = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_ok)],
                env={**os.environ, "PCI_SYSFS_DIR": str(pci_4x75), "LIBTPU_PATH": str(fake_pjrt)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p01_ok.returncode, 0, p01_ok.stderr + p01_ok.stdout)
            self.assertIn(
                "effective_chips=8 ironwood_chips=8 run_671b_tier=1",
                (out_ok / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

            # Native C++ PJRT probe returning wrong device kind ("TPU v6 lite") -> MISMATCH & tier=0.
            out_badkind = root / "out_native_badkind"
            p_bk = subprocess.run(
                [BASH_BIN, STEP00, "--out-dir", str(out_badkind)],
                env={
                    **os.environ,
                    "PCI_SYSFS_DIR": str(pci_4x75),
                    "LIBTPU_PATH": str(fake_pjrt),
                    "FAKE_PJRT_N": "8",
                    "FAKE_PJRT_KIND": "TPU v6 lite",
                },
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_bk.returncode, 0, p_bk.stderr + p_bk.stdout)
            txt_bk = (out_badkind / "00_pci_vfio_survey.txt").read_text()
            self.assertIn('kind="TPU v6 lite"', txt_bk)
            self.assertIn("STATUS: PJRT_TOPOLOGY_MISMATCH", txt_bk)
            p01_bk = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_badkind)],
                env={**os.environ, "PCI_SYSFS_DIR": str(pci_4x75)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p01_bk.returncode, 0, p01_bk.stderr + p01_bk.stdout)
            self.assertIn(
                "ironwood_chips=0 run_671b_tier=0",
                (out_badkind / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

            # Stub jax returning [] guarantees FAKE_PJRT_N=0 cases never depend on host jax packages (R17 #6).
            stub_jax = root / "stub_jax" / "jax"
            stub_jax.mkdir(parents=True)
            (stub_jax / "__init__.py").write_text("def local_devices(backend=None):\n    return []\n", encoding="utf-8")

            # Native C++ PJRT probe returning 0 devices -> fails without --allow-no-pjrt; with --allow-no-pjrt disables 671B.
            out_z_fail = root / "out_native_zero_fail"
            p_zf = subprocess.run(
                [BASH_BIN, STEP00, "--out-dir", str(out_z_fail)],
                env={
                    **os.environ,
                    "PCI_SYSFS_DIR": str(pci_4x75),
                    "LIBTPU_PATH": str(fake_pjrt),
                    "FAKE_PJRT_N": "0",
                    "PYTHONPATH": str(root / "stub_jax"),
                },
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(p_zf.returncode, 0)
            out_z_allow = root / "out_native_zero_allow"
            p_za = subprocess.run(
                [BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_z_allow)],
                env={
                    **os.environ,
                    "PCI_SYSFS_DIR": str(pci_4x75),
                    "LIBTPU_PATH": str(fake_pjrt),
                    "FAKE_PJRT_N": "0",
                    "PYTHONPATH": str(root / "stub_jax"),
                },
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_za.returncode, 0, p_za.stderr + p_za.stdout)
            txt_za = (out_z_allow / "00_pci_vfio_survey.txt").read_text()
            self.assertIn("PJRT_LOGICAL_DEVICES=0", txt_za)
            self.assertIn("STATUS: PJRT_TOPOLOGY_UNAVAILABLE", txt_za)

            # JAX fallback returning [] emits PJRT_LOGICAL_DEVICES=0 + zero-device message (R16 #4).
            out_jax0 = root / "out_jax0"
            pj0 = subprocess.run(
                [BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_jax0)],
                env={
                    **os.environ,
                    "PCI_SYSFS_DIR": str(pci_4x75),
                    "LIBTPU_PATH": str(root / "nonexistent_libtpu.so"),
                    "PYTHONPATH": str(root / "stub_jax"),
                },
                text=True,
                capture_output=True,
            )
            self.assertEqual(pj0.returncode, 0, pj0.stderr + pj0.stdout)
            txt_j0 = (out_jax0 / "00_pci_vfio_survey.txt").read_text()
            self.assertIn("PJRT_LOGICAL_DEVICES=0", txt_j0)
            self.assertIn("JAX TPU backend returned 0 devices", txt_j0)
            p01_j0 = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_jax0)],
                env={**os.environ, "PCI_SYSFS_DIR": str(pci_4x75)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p01_j0.returncode, 0, p01_j0.stderr + p01_j0.stdout)
            self.assertIn(
                "ironwood_chips=0 run_671b_tier=0",
                (out_jax0 / "01_ggml_cloudtpu_ops_bench.txt").read_text(),
            )

    def test_round16_regressions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            fake_bin = _build_no_python_path(root / "no_py_bin")
            nopy_env = {"PATH": str(fake_bin), "HOME": os.environ.get("HOME", "/tmp")}
            py_env = _build_offline_py_env(root)

            # R16 #2: chip_id=0 on a full 2-fn slot collides with separate .0 slots claiming chip_id=0
            # (3 verified pkgs -> effective_chips=6, NOT 4 pkgs / 8 chips / tier=1).
            pci_reuse = root / "pci_reuse"
            _make_ep(pci_reuse, "0000:00:04.0", "0x0076", chip_id="0")
            _make_ep(pci_reuse, "0000:00:04.1", "0x0076", chip_id="0")
            _make_ep(pci_reuse, "0000:00:05.0", "0x0076", chip_id="0")
            _make_ep(pci_reuse, "0000:00:06.0", "0x0076", chip_id="0")
            _make_ep(pci_reuse, "0000:00:07.0", "0x0076", chip_id="2")
            _make_ep(pci_reuse, "0000:00:08.0", "0x0076", chip_id="2")
            _make_ep(pci_reuse, "0000:00:09.0", "0x0076", chip_id="3")
            _make_ep(pci_reuse, "0000:00:0a.0", "0x0076", chip_id="3")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_reuse)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_reuse)})):
                out_r = root / f"out_reuse_{tag}"
                p0 = subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_r)], env=env, text=True, capture_output=True)
                self.assertEqual(p0.returncode, 0, p0.stderr + p0.stdout)
                txt_r = (out_r / "00_pci_vfio_survey.txt").read_text()
                self.assertIn("total_tpu_pci_packages=3 total_tpu_pci_functions=8 incomplete_pci_functions=2", txt_r)
                self.assertIn("ironwood_pci_packages=3 ironwood_pci_functions=8", txt_r)
                p1 = subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_r)], env=env, text=True, capture_output=True)
                self.assertEqual(p1.returncode, 0, p1.stderr + p1.stdout)
                self.assertIn("effective_chips=6 ironwood_chips=0 run_671b_tier=0", (out_r / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            # R16 #3: mixed 0x0075 + unlisted DID (0x0077 2-fn) -> stale 4-pkg survey does not promote; matching 3-pkg survey caps ironwood_chips at 6 (tier=0).
            pci_4x75_ref = root / "pci_4x75_ref"
            for i in range(4):
                _make_ep(pci_4x75_ref, f"0000:00:{4 + i:02x}.0", "0x0075", cls="0x120000")
            pci_mix3 = root / "pci_mix3"
            _make_ep(pci_mix3, "0000:00:04.0", "0x0075", cls="0x120000")
            _make_ep(pci_mix3, "0000:00:05.0", "0x0075", cls="0x120000")
            _make_ep(pci_mix3, "0000:00:06.0", "0x0077")
            _make_ep(pci_mix3, "0000:00:06.1", "0x0077")
            for tag, env_prefix in (("py", py_env), ("sh", nopy_env)):
                out_m_stale = root / f"out_mix3_stale_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_m_stale)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_4x75_ref)}, check=True, capture_output=True)
                with open(out_m_stale / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                    fh.write('PJRT_DEVICE index=0 id=0 local_hardware_id=0 kind="TPU v7x" coords=[0,0,0] core_on_chip=0\n')
                    fh.write("PJRT_LOGICAL_DEVICES=8\n")
                    fh.write("STATUS: PJRT_TOPOLOGY_CAPTURED (pci_tpu_packages=4 pci_tpu_functions=4 incomplete_pci_functions=0)\n")
                p_ms = subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_m_stale)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_mix3)}, text=True, capture_output=True)
                self.assertEqual(p_ms.returncode, 0, p_ms.stderr + p_ms.stdout)
                self.assertIn("effective_chips=6 ironwood_chips=4 run_671b_tier=0", (out_m_stale / "01_ggml_cloudtpu_ops_bench.txt").read_text())

                out_m_cap = root / f"out_mix3_cap_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_m_cap)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_mix3)}, check=True, capture_output=True)
                with open(out_m_cap / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                    fh.write('PJRT_DEVICE index=0 id=0 local_hardware_id=0 kind="TPU v7x" coords=[0,0,0] core_on_chip=0\n')
                    fh.write("PJRT_LOGICAL_DEVICES=8\n")
                    fh.write("STATUS: PJRT_TOPOLOGY_CAPTURED (pci_tpu_packages=3 pci_tpu_functions=4 incomplete_pci_functions=0)\n")
                p_mc = subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_m_cap)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_mix3)}, text=True, capture_output=True)
                self.assertEqual(p_mc.returncode, 0, p_mc.stderr + p_mc.stdout)
                self.assertIn("effective_chips=8 ironwood_chips=6 run_671b_tier=0", (out_m_cap / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            # R16 #5: unrelated PCI lines (non-1ae0 or 0x02* network class) in survey are ignored.
            pci_1x75 = root / "pci_1x75"
            _make_ep(pci_1x75, "0000:00:04.0", "0x0075", cls="0x120000")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_1x75)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_1x75)})):
                out_unrel = root / f"out_unrel_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_unrel)], env=env, check=True, capture_output=True)
                with open(out_unrel / "00_pci_vfio_survey.txt", "a", encoding="utf-8") as fh:
                    fh.write("0000:00:08.0 vendor=0x1234 device=0x0063 class=0x020000\n")
                    fh.write("0000:00:09.0 vendor=0x1ae0 device=0x0075 class=0x020000\n")
                    fh.write("0000:00:0a.0 vendor=0x1ae0 device=0x0075 class=0x020001\n")
                p_un = subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_unrel)], env=env, text=True, capture_output=True)
                self.assertEqual(p_un.returncode, 0, p_un.stderr + p_un.stdout)
                self.assertIn("effective_chips=2 ironwood_chips=2 run_671b_tier=0", (out_unrel / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            # R16 #7: Step 00 (Python + no-Python) verifies 4x 0x0075 (pkg_count_verified=1) and flags 4x unpaired 0x0076 (0 pkgs / 4 inc).
            pci_4x75_s0 = root / "pci_4x75_s0"
            pci_4x76_unp = root / "pci_4x76_unp"
            for i in range(4):
                _make_ep(pci_4x75_s0, f"0000:00:{4 + i:02x}.0", "0x0075", cls="0x120000")
                _make_ep(pci_4x76_unp, f"0000:00:{4 + i:02x}.0", "0x0076")
            for tag, env_prefix in (("py", py_env), ("sh", nopy_env)):
                out_s0_75 = root / f"out_s0_{tag}_75"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_s0_75)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_4x75_s0)}, check=True, capture_output=True)
                self.assertIn(
                    "total_tpu_pci_packages=4 total_tpu_pci_functions=4 incomplete_pci_functions=0 pkg_count_verified=1 ironwood_pci_packages=4 ironwood_pci_functions=4",
                    (out_s0_75 / "00_pci_vfio_survey.txt").read_text(),
                )
                out_s0_76u = root / f"out_s0_{tag}_76u"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_s0_76u)], env={**env_prefix, "PCI_SYSFS_DIR": str(pci_4x76_unp)}, check=True, capture_output=True)
                self.assertIn(
                    "total_tpu_pci_packages=0 total_tpu_pci_functions=4 incomplete_pci_functions=4 pkg_count_verified=1 ironwood_pci_packages=0 ironwood_pci_functions=4",
                    (out_s0_76u / "00_pci_vfio_survey.txt").read_text(),
                )

            # R16 #8: --spmd integer-overflow digit string exits 2 without bash overflow.
            out_ovf = root / "out_ovf"
            p_ovf = subprocess.run(
                [BASH_BIN, STEP01, "--dry-run", "--spmd", "18446744073709551624", "--out-dir", str(out_ovf)],
                env={**py_env, "PCI_SYSFS_DIR": str(pci_4x75_s0)},
                text=True,
                capture_output=True,
            )
            self.assertEqual(p_ovf.returncode, 2, p_ovf.stderr + p_ovf.stdout)

            # R16 #9 & R18 #3: NUMA "1 0" vs "10" and malformed b"1\xff\n" vs b"1\n" stay distinct;
            # "\n1\n", " 1\n", and "1\r\n" normalize identically across Python and awk.
            pci_numa_sp = root / "pci_numa_sp"
            _make_ep(pci_numa_sp, "0000:00:04.0", "0x0076", cls="0xff0000", chip_id="0", numa_node="1 0")
            _make_ep(pci_numa_sp, "0000:00:05.0", "0x0076", cls="0xff0000", chip_id="0", numa_node="10")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_numa_sp)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_numa_sp)})):
                out_ns = root / f"out_numa_sp_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_ns)], env=env, check=True, capture_output=True)
                self.assertIn("total_tpu_pci_packages=0 total_tpu_pci_functions=2 incomplete_pci_functions=2", (out_ns / "00_pci_vfio_survey.txt").read_text())
                subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_ns)], env=env, check=True, capture_output=True)
                self.assertIn("effective_chips=0 ironwood_chips=0 run_671b_tier=0", (out_ns / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            pci_numa_badb = root / "pci_numa_badb"
            _make_ep(pci_numa_badb, "0000:00:04.0", "0x0076", cls="0xff0000", chip_id="0", numa_node=b"1\xff\n")
            _make_ep(pci_numa_badb, "0000:00:05.0", "0x0076", cls="0xff0000", chip_id="0", numa_node=b"1\n")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_numa_badb)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_numa_badb)})):
                out_nb = root / f"out_numa_badb_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_nb)], env=env, check=True, capture_output=True)
                self.assertIn("total_tpu_pci_packages=0 total_tpu_pci_functions=2 incomplete_pci_functions=2", (out_nb / "00_pci_vfio_survey.txt").read_text(encoding="utf-8", errors="replace"))
                subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_nb)], env=env, check=True, capture_output=True)
                self.assertIn("effective_chips=0 ironwood_chips=0 run_671b_tier=0", (out_nb / "01_ggml_cloudtpu_ops_bench.txt").read_text())

            pci_numa_nl = root / "pci_numa_nl"
            _make_ep(pci_numa_nl, "0000:00:04.0", "0x0075", cls="0x120000", numa_node=b"\n1\n")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_numa_nl)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_numa_nl)})):
                out_nl = root / f"out_numa_nl_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_nl)], env=env, check=True, capture_output=True)
                self.assertIn("total_tpu_pci_packages=1 total_tpu_pci_functions=1 incomplete_pci_functions=0 pkg_count_verified=1", (out_nl / "00_pci_vfio_survey.txt").read_text())

            pci_numa_tr = root / "pci_numa_tr"
            _make_ep(pci_numa_tr, "0000:00:04.0", "0x0076", cls="0xff0000", chip_id="0", numa_node=b" 1\n")
            _make_ep(pci_numa_tr, "0000:00:05.0", "0x0076", cls="0xff0000", chip_id="0", numa_node=b"1\r\n")
            for tag, env in (("py", {**py_env, "PCI_SYSFS_DIR": str(pci_numa_tr)}), ("sh", {**nopy_env, "PCI_SYSFS_DIR": str(pci_numa_tr)})):
                out_nt = root / f"out_numa_tr_{tag}"
                subprocess.run([BASH_BIN, STEP00, "--allow-no-pjrt", "--out-dir", str(out_nt)], env=env, check=True, capture_output=True)
                self.assertIn("total_tpu_pci_packages=1 total_tpu_pci_functions=2 incomplete_pci_functions=0 pkg_count_verified=1", (out_nt / "00_pci_vfio_survey.txt").read_text())
                subprocess.run([BASH_BIN, STEP01, "--dry-run", "--out-dir", str(out_nt)], env=env, check=True, capture_output=True)
                self.assertIn("effective_chips=2", (out_nt / "01_ggml_cloudtpu_ops_bench.txt").read_text())
                self.assertIn("run_671b_tier=0", (out_nt / "01_ggml_cloudtpu_ops_bench.txt").read_text())


if __name__ == "__main__":
    unittest.main()
