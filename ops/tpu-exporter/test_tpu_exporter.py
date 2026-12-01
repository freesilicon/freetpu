#!/usr/bin/env python3
"""Deterministic offline self-tests for ops/tpu-exporter/tpu_exporter.py."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.request

EXPORTER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPORTER_DIR))

import tpu_exporter  # noqa: E402


@contextlib.contextmanager
def _mock_vfio_char_lstat():
    """Patch os.lstat so synthetic non-symlink `<dev_root>/vfio/*` files behave as char devices."""
    orig_lstat = os.lstat

    def _char_lstat(path_arg, *args, **kwargs):
        st = orig_lstat(path_arg, *args, **kwargs)
        p = Path(os.fspath(path_arg))
        if p.parent.name == "vfio" and not stat.S_ISLNK(st.st_mode):
            fake = mock.MagicMock()
            fake.st_mode = stat.S_IFCHR | 0o600
            if p.name == "vfio":
                fake.st_rdev = os.makedev(10, 196)
            elif p.name.isdigit():
                fake.st_rdev = os.makedev(242, int(p.name))
            else:
                fake.st_rdev = os.makedev(242, 250)
            return fake
        return st

    with mock.patch("tpu_exporter.os.lstat", side_effect=_char_lstat):
        yield


def _make_mock_pci_tree(
    root: Path,
    devices: list[dict[str, str]],
    *,
    create_vfio_container: bool = True,
    create_vfio_nodes: list[str] | None = None,
) -> tuple[Path, Path, Path]:
    sysfs_root = root / "sys"
    dev_root = root / "dev"
    proc_root = root / "proc"

    pci_devices = sysfs_root / "bus" / "pci" / "devices"
    pci_devices.mkdir(parents=True, exist_ok=True)
    iommu_groups = sysfs_root / "kernel" / "iommu_groups"
    iommu_groups.mkdir(parents=True, exist_ok=True)
    drivers_vfio = sysfs_root / "bus" / "pci" / "drivers" / "vfio-pci"
    drivers_vfio.mkdir(parents=True, exist_ok=True)

    vfio_dir = dev_root / "vfio"
    vfio_dir.mkdir(parents=True, exist_ok=True)
    if create_vfio_container:
        (vfio_dir / "vfio").write_text("", encoding="utf-8")
        misc_dev = sysfs_root / "class" / "misc" / "vfio" / "dev"
        misc_dev.parent.mkdir(parents=True, exist_ok=True)
        misc_dev.write_text("10:196\n", encoding="utf-8")

    for node in create_vfio_nodes or []:
        (vfio_dir / node).write_text("", encoding="utf-8")
        minor = int(node) if node.isdigit() else 250
        grp_dev = sysfs_root / "class" / "vfio" / node / "dev"
        grp_dev.parent.mkdir(parents=True, exist_ok=True)
        grp_dev.write_text(f"242:{minor}\n", encoding="utf-8")

    proc_root.mkdir(parents=True, exist_ok=True)

    for dev in devices:
        bdf = dev["bdf"]
        d = pci_devices / bdf
        d.mkdir(parents=True, exist_ok=True)
        (d / "vendor").write_text(dev["vendor"] + "\n", encoding="utf-8")
        (d / "device").write_text(dev["device"] + "\n", encoding="utf-8")
        if "subsystem_device" in dev:
            (d / "subsystem_device").write_text(dev["subsystem_device"] + "\n", encoding="utf-8")
        (d / "enable").write_text(dev.get("enable", "1") + "\n", encoding="utf-8")
        if "numa_node" in dev:
            (d / "numa_node").write_text(dev["numa_node"] + "\n", encoding="utf-8")
        if "chip_id" in dev:
            (d / "chip_id").write_text(dev["chip_id"] + "\n", encoding="utf-8")
        if dev.get("iommu_group"):
            grp = iommu_groups / dev["iommu_group"]
            grp_devs = grp / "devices"
            grp_devs.mkdir(parents=True, exist_ok=True)
            (grp_devs / bdf).write_text("", encoding="utf-8")
            os.symlink(str(grp), d / "iommu_group")
        if dev.get("driver"):
            drv_dir = sysfs_root / "bus" / "pci" / "drivers" / dev["driver"]
            drv_dir.mkdir(parents=True, exist_ok=True)
            os.symlink(str(drv_dir), d / "driver")

    return sysfs_root, dev_root, proc_root


class TpuExporterTests(unittest.TestCase):
    def test_parse_tpu_info_unicode_and_ascii_tables(self) -> None:
        sample = """
TPU Chips
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━┓
┃ Chip        ┃ Type         ┃ Devices ┃ PID  ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━┩
│ /dev/vfio/0 │ TPU v5e chip │ 1       │ 4242 │
│ /dev/vfio/1 │ TPU v6e chip │ 1       │ None │
└─────────────┴──────────────┴─────────┴──────┘

TPU Runtime Utilization
| Chip | HBM Usage (GiB)       | Duty cycle |
|------|-----------------------|------------|
| 0    | 8.00 GiB / 15.75 GiB  | 87.50%     |
| 1    | 16.00 GiB / 31.25 GiB | 0.00%      |

TensorCore Utilization
| Chip | TensorCore Utilization |
|------|------------------------|
| 0    | 99.00%                 |
| 1    | 75.50%                 |
"""
        rows = tpu_exporter.parse_tpu_info_output(sample)
        self.assertIn("/dev/vfio/0", rows)
        self.assertEqual(rows["/dev/vfio/0"].pids, [4242])
        self.assertEqual(rows["/dev/vfio/1"].pids, [])
        self.assertEqual(rows["0"].hbm_used_bytes, 8 * 1024**3)
        self.assertEqual(rows["0"].hbm_total_bytes, int(round(15.75 * 1024**3)))
        # Must NOT be overwritten by TensorCore Utilization percentages below it.
        self.assertAlmostEqual(rows["0"].duty_cycle_percent or 0.0, 87.5)
        self.assertEqual(rows["1"].hbm_used_bytes, 16 * 1024**3)
        self.assertAlmostEqual(rows["1"].duty_cycle_percent or 0.0, 0.0)

    def test_parse_tpu_info_dashboard_device_status_and_process_monitor(self) -> None:
        # Upstream tpu-info uses literal `|` characters inside `[|||||.....]` gauges
        # even inside ASCII `|` tables (tpu_info/cli_helper.py:ascii_bar_gauge).
        dashboard = """
\x1b[1mTPU Device Status\x1b[0m
+-----------+---------------------------+--------------------+--------------------+-----------------------+
| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |
+-----------+---------------------------+--------------------+--------------------+-----------------------+
| 0         | 8.00 GiB / 15.75 GiB      | [|||||.....] 50.8% | [||........] 20.0% | [|||||||||.] 87.5%    |
| 1         | N/A                       | [..........] N/A   | [..........] N/A   | [..........] N/A      |
| 2         | 15.75 GiB / 15.75 GiB     | [||||||||||] 100.0%| [||||||....] 60.0% | [||||||||||] 100.0%   |
+-----------+---------------------------+--------------------+--------------------+-----------------------+

TPU Process Monitor
+-----------+-------------------------+------+--------------+-------------------+
| Device ID | Device Path / VFIO Path | PID  | Process Name | Memory Allocation |
+-----------+-------------------------+------+--------------+-------------------+
| 0         | /dev/vfio/0             | 4242 | python3      | 8.00 GiB          |
| 1         | /dev/vfio/2             | None | N/A          | N/A               |
+-----------+-------------------------+------+--------------+-------------------+
"""
        rows = tpu_exporter.parse_tpu_info_output(dashboard)
        self.assertIn("0", rows)
        self.assertTrue(rows["0"].in_util_table)
        self.assertEqual(rows["0"].hbm_used_bytes, 8 * 1024**3)
        self.assertEqual(rows["0"].hbm_total_bytes, int(round(15.75 * 1024**3)))
        # Must read TensorCore Duty Cycle (87.5%), not Memory Bar Gauge (50.8%) or HBM BW (20.0%).
        self.assertAlmostEqual(rows["0"].duty_cycle_percent or 0.0, 87.5)

        # Fully-filled 10-pipe `[||||||||||]` gauges must also parse cleanly.
        self.assertIn("2", rows)
        self.assertAlmostEqual(rows["2"].duty_cycle_percent or 0.0, 100.0)

        # N/A rows must stay unset (None), never fabricated as 0.
        self.assertIn("1", rows)
        self.assertIsNone(rows["1"].hbm_used_bytes)
        self.assertIsNone(rows["1"].hbm_total_bytes)
        self.assertIsNone(rows["1"].duty_cycle_percent)

        self.assertIn("/dev/vfio/0", rows)
        self.assertTrue(rows["/dev/vfio/0"].in_chips_table)
        self.assertEqual(rows["/dev/vfio/0"].pids, [4242])
        self.assertIn("/dev/vfio/2", rows)
        self.assertEqual(rows["/dev/vfio/2"].pids, [])

        # Also verify Unicode box-drawing borders with literal `|` gauges inside cells.
        unicode_dash = """
TPU Device Status
│ Device ID │ Memory Usage (Used/Total) │ Memory Bar Gauge   │ HBM Bandwidth Util │ TensorCore Duty Cycle │
│ 0         │ 4.00 GiB / 16.00 GiB      │ [|||.......] 25.0% │ [|.........] 10.0% │ [||||||....] 62.5%    │
"""
        u_rows = tpu_exporter.parse_tpu_info_output(unicode_dash)
        self.assertEqual(u_rows["0"].hbm_used_bytes, 4 * 1024**3)
        self.assertAlmostEqual(u_rows["0"].duty_cycle_percent or 0.0, 62.5)

    def test_unparseable_and_na_tpu_info_leaves_utilization_unset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "1",
                    }
                ],
                create_vfio_nodes=["0"],
            )

            # Case 1: tpu-info exits 0 with unrecognized format (must NOT fabricate 0s).
            unknown_cli = root / "mock-unknown-tpu-info.sh"
            unknown_cli.write_text(
                "#!/bin/sh\necho 'Some Future Unrecognized Dashboard Format'\n",
                encoding="utf-8",
            )
            unknown_cli.chmod(0o755)

            snap_unknown = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(unknown_cli),
                chip_id_map={"0000:00:06.0": "0"},
            )
            self.assertFalse(snap_unknown.tpu_info_available)
            self.assertIsNone(snap_unknown.devices[0].hbm_used_bytes)
            self.assertIsNone(snap_unknown.devices[0].duty_cycle_percent)
            prom_unknown = tpu_exporter.format_prometheus_metrics(snap_unknown)
            self.assertNotIn("freetpu_tpu_hbm_used_bytes{", prom_unknown)
            self.assertNotIn("freetpu_tpu_duty_cycle_percent{", prom_unknown)

            # Case 2: Dashboard outputs TPU Device Status with N/A readings (must stay unset).
            na_cli = root / "mock-na-tpu-info.sh"
            na_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | N/A                       | [..........] N/A   | [..........] N/A   | [..........] N/A      |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            na_cli.chmod(0o755)

            snap_na = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(na_cli),
                chip_id_map={"0000:00:06.0": "0"},
            )
            self.assertTrue(snap_na.tpu_info_available)
            self.assertIsNone(snap_na.devices[0].hbm_used_bytes)
            self.assertIsNone(snap_na.devices[0].duty_cycle_percent)
            self.assertEqual(snap_na.runtime_utilization, [])
            prom_na = tpu_exporter.format_prometheus_metrics(snap_na)
            self.assertNotIn("freetpu_tpu_hbm_used_bytes{", prom_na)
            self.assertNotIn("freetpu_tpu_duty_cycle_percent{", prom_na)

    def test_discovery_filters_gvnic_and_avoids_unverified_runtime_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "virtio-pci",
                        "iommu_group": "1",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0042",  # Google gVNIC NIC must be skipped!
                        "driver": "gve",
                    },
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "1",
                        "numa_node": "0",
                    },
                    {
                        "bdf": "0000:00:07.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                        "enable": "0",  # idle vfio-pci TPU must still be healthy!
                        "numa_node": "0",
                    },
                ],
                create_vfio_nodes=["0", "2"],
            )

            # Synthetic /proc/9001/fd/3 and /proc/7777/fd/3 -> <dev_root>/vfio/0 (char device 242:0)
            # with real open flags (O_RDWR|O_CLOEXEC = 02000002, non-O_PATH).
            for pid_str in ("7777", "9001"):
                fd_dir = proc_root / pid_str / "fd"
                fdinfo_dir = proc_root / pid_str / "fdinfo"
                fd_dir.mkdir(parents=True, exist_ok=True)
                fdinfo_dir.mkdir(parents=True, exist_ok=True)
                os.symlink(str(dev_root / "vfio" / "0"), fd_dir / "3")
                (fdinfo_dir / "3").write_text("pos:\t0\nflags:\t02000002\n", encoding="utf-8")

            # Google v6e-style output: VFIO groups 0 & 2, runtime IDs 8 & 12 (unmapped)
            # plus TensorCore table that must not leak into duty cycle.
            mock_tpu_info = root / "mock-tpu-info.sh"
            mock_tpu_info.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Chips\n"
                "| Chip        | Type         | Devices | PID  |\n"
                "|-------------|--------------|---------|------|\n"
                "| /dev/vfio/0 | TPU v5e chip | 1       | 7777 |\n"
                "| /dev/vfio/2 | TPU v6e chip | 1       | None |\n"
                "TPU Runtime Utilization\n"
                "| Chip | HBM Usage (GiB)       | Duty cycle |\n"
                "|------|-----------------------|------------|\n"
                "| 8    | 4.00 GiB / 15.75 GiB  | 64.25%     |\n"
                "| 12   | 0.00 GiB / 31.25 GiB  | 0.00%      |\n"
                "TensorCore Utilization\n"
                "| Chip | TensorCore Utilization |\n"
                "|------|------------------------|\n"
                "| 8    | 99.00%                 |\n"
                "| 12   | 42.00%                 |\n"
                "EOF\n",
                encoding="utf-8",
            )
            mock_tpu_info.chmod(0o755)

            import stat as _stat
            from unittest import mock

            orig_os_stat = os.stat
            orig_os_lstat = os.lstat
            vfio0_st = orig_os_stat(dev_root / "vfio" / "0")
            vfio2_st = orig_os_stat(dev_root / "vfio" / "2")
            vfioc_st = orig_os_stat(dev_root / "vfio" / "vfio")
            vfio0_id = (vfio0_st.st_dev, vfio0_st.st_ino)
            vfio2_id = (vfio2_st.st_dev, vfio2_st.st_ino)
            vfioc_id = (vfioc_st.st_dev, vfioc_st.st_ino)

            def _maybe_char(st):
                if (st.st_dev, st.st_ino) == vfio0_id:
                    fake = mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 0)
                    return fake
                if (st.st_dev, st.st_ino) == vfio2_id:
                    fake = mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 2)
                    return fake
                if (st.st_dev, st.st_ino) == vfioc_id:
                    fake = mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(10, 196)
                    return fake
                return st

            def _char_stat(path_arg, *args, **kwargs):
                return _maybe_char(orig_os_stat(path_arg, *args, **kwargs))

            def _char_lstat(path_arg, *args, **kwargs):
                st = orig_os_lstat(path_arg, *args, **kwargs)
                return st if _stat.S_ISLNK(st.st_mode) else _maybe_char(st)

            # Without verified mapping: runtime IDs 8/12 must NOT be attached or fabricated as 0.
            with (
                mock.patch("tpu_exporter.os.stat", side_effect=_char_stat),
                mock.patch("tpu_exporter.os.lstat", side_effect=_char_lstat),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(mock_tpu_info),
                )
            self.assertTrue(snap.tpu_info_available)
            self.assertEqual(len(snap.devices), 2)

            v5e = snap.devices[0]
            self.assertEqual(v5e.pci_bdf, "0000:00:06.0")
            self.assertEqual(v5e.generation, "v5e")
            self.assertTrue(v5e.healthy)
            self.assertTrue(v5e.pci_enabled)
            self.assertEqual(v5e.active_pids, [7777, 9001])
            self.assertIsNone(v5e.hbm_used_bytes)
            self.assertIsNone(v5e.duty_cycle_percent)

            v6e = snap.devices[1]
            self.assertEqual(v6e.pci_bdf, "0000:00:07.0")
            self.assertEqual(v6e.generation, "v6e")
            self.assertTrue(v6e.healthy)
            self.assertFalse(v6e.pci_enabled)
            self.assertEqual(v6e.active_pids, [])
            self.assertIsNone(v6e.hbm_used_bytes)
            self.assertIsNone(v6e.duty_cycle_percent)

            prom = tpu_exporter.format_prometheus_metrics(snap)
            self._assert_valid_prometheus_text(prom)
            self.assertIn("freetpu_tpu_devices_discovered 2", prom)
            self.assertIn('runtime_chip="8",pci_bdf="unmapped"} 64.25', prom)
            self.assertNotIn('runtime_chip="8",pci_bdf="unmapped"} 99', prom)

            # With verified chip_id_map, runtime readings attach deterministically.
            # Unverified stock CLI `0.00%` on chip 12 is stripped by default to prevent
            # false collapse alerts from unset protobuf gauges; explicit
            # `trust_tpu_info_cli_duty=True` preserves trusted wrapper `0.0%`.
            snap_mapped = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(mock_tpu_info),
                chip_id_map={"0000:00:06.0": "8", "0000:00:07.0": "12"},
            )
            self.assertEqual(snap_mapped.devices[0].hbm_used_bytes, 4 * 1024**3)
            self.assertAlmostEqual(snap_mapped.devices[0].duty_cycle_percent or 0.0, 64.25)
            self.assertIsNone(snap_mapped.devices[1].duty_cycle_percent)

            snap_mapped_trusted = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(mock_tpu_info),
                chip_id_map={"0000:00:06.0": "8", "0000:00:07.0": "12"},
                trust_tpu_info_cli_duty=True,
            )
            self.assertAlmostEqual(snap_mapped_trusted.devices[1].duty_cycle_percent or 0.0, 0.0)

    def test_sysfs_fallback_and_unhealthy_device(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x005e",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "1",
                    },
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0062",
                        "driver": "unbound",
                        "iommu_group": "1",
                        "enable": "0",
                    },
                ],
                create_vfio_nodes=["0"],  # group 1 node intentionally absent
            )

            with _mock_vfio_char_lstat():
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(root / "nonexistent-tpu-info"),
                )
            self.assertFalse(snap.tpu_info_available)
            self.assertEqual(len(snap.devices), 2)
            self.assertTrue(snap.devices[0].healthy)
            self.assertEqual(snap.devices[0].generation, "v4")
            self.assertEqual(snap.devices[0].hbm_total_bytes, 32 * 1024**3)
            self.assertFalse(snap.devices[1].healthy)
            self.assertEqual(snap.devices[1].generation, "v5p")

    def test_cli_once_json_and_http_server(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )

            script = EXPORTER_DIR / "tpu_exporter.py"
            res_once = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--once",
                    "--sysfs-root",
                    str(sysfs_root),
                    "--dev-root",
                    str(dev_root),
                    "--proc-root",
                    str(proc_root),
                    "--tpu-info-bin",
                    "",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self._assert_valid_prometheus_text(res_once.stdout)
            self.assertIn("freetpu_tpu_devices_discovered 1", res_once.stdout)

            res_json = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--once",
                    "--json",
                    "--sysfs-root",
                    str(sysfs_root),
                    "--dev-root",
                    str(dev_root),
                    "--proc-root",
                    str(proc_root),
                    "--tpu-info-bin",
                    "",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            payload = json.loads(res_json.stdout)
            self.assertEqual(len(payload["devices"]), 1)
            self.assertEqual(payload["devices"][0]["device_id"], "0x0063")

            server = tpu_exporter._ExporterServer(
                ("127.0.0.1", 0),
                tpu_exporter._ExporterHandler,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=None,
                tpu_info_timeout_s=2.0,
                max_workers=2,
            )
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode("utf-8")
                    self._assert_valid_prometheus_text(body)
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz") as resp:
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(json.loads(resp.read().decode("utf-8"))["status"], "ok")
            finally:
                server.shutdown()
                server.server_close()
                t.join(timeout=2.0)

    def test_unreadable_proc_fd_marks_pid_telemetry_unavailable(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            (proc_root / "1234" / "fd").mkdir(parents=True)

            orig_scandir = os.scandir

            def _guarded_scandir(p):
                pp = Path(os.fspath(p))
                if pp.name == "fd" and pp.parent.name == "1234":
                    raise PermissionError("simulated EACCES without CAP_SYS_PTRACE")
                return orig_scandir(p)

            with (
                _mock_vfio_char_lstat(),
                mock.patch("tpu_exporter.os.scandir", side_effect=_guarded_scandir),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )

            self.assertFalse(snap.pid_telemetry_available)
            self.assertFalse(snap.devices[0].pid_telemetry_available)
            self.assertTrue(snap.devices[0].healthy)  # idle enable=0 still healthy
            prom = tpu_exporter.format_prometheus_metrics(snap)
            self.assertIn("freetpu_tpu_pid_telemetry_available{", prom)
            self.assertIn("} 0", prom)
            self.assertNotIn("freetpu_tpu_active_pids{", prom)

            # Bounded FD scan timeout marks PID telemetry unavailable without throwing,
            # even when a single `os.stat` blocks on an unresponsive filesystem (e.g. hung NFS).
            release_blocked = threading.Event()
            (proc_root / "2345" / "fd").mkdir(parents=True)
            os.symlink(str(root / "hung-nfs-file"), proc_root / "2345" / "fd" / "3")

            orig_stat_fn = os.stat

            def _hung_nfs_stat(path_arg, *args, **kwargs):
                if "2345" in os.fspath(path_arg):
                    release_blocked.wait(timeout=5.0)
                return orig_stat_fn(path_arg, *args, **kwargs)

            try:
                with (
                    _mock_vfio_char_lstat(),
                    mock.patch("tpu_exporter.os.stat", side_effect=_hung_nfs_stat),
                ):
                    _, ok_to, unrd_to, _ = tpu_exporter._scan_proc_vfio_pids(
                        proc_root,
                        [str(dev_root / "vfio" / "0")],
                        expected_devnums={str(dev_root / "vfio" / "0"): "242:0"},
                        scan_timeout_s=0.1,
                    )
                self.assertFalse(ok_to)
                self.assertGreaterEqual(unrd_to, 1)
            finally:
                release_blocked.set()

            # Even when tpu-info returns a matching chip row with PID=None, an
            # unreadable /proc scan MUST keep PID telemetry unavailable (no false 0).
            mock_none_pid = root / "mock-tpu-info-none-pid.sh"
            mock_none_pid.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Chips\n"
                "| Chip        | Type         | Devices | PID  |\n"
                "|-------------|--------------|---------|------|\n"
                "| /dev/vfio/0 | TPU v5e chip | 1       | None |\n"
                "EOF\n",
                encoding="utf-8",
            )
            mock_none_pid.chmod(0o755)
            with (
                _mock_vfio_char_lstat(),
                mock.patch("tpu_exporter.os.scandir", side_effect=_guarded_scandir),
            ):
                snap_with_cli = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(mock_none_pid),
                )
            self.assertTrue(snap_with_cli.tpu_info_available)
            self.assertFalse(snap_with_cli.pid_telemetry_available)
            self.assertFalse(snap_with_cli.devices[0].pid_telemetry_available)
            prom_with_cli = tpu_exporter.format_prometheus_metrics(snap_with_cli)
            self.assertNotIn("freetpu_tpu_active_pids{", prom_with_cli)

    def test_http_worker_cap_rejects_excess_scrapes_while_keeping_healthz_alive(self) -> None:
        import http.client
        import time as _time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            server = tpu_exporter._ExporterServer(
                ("127.0.0.1", 0),
                tpu_exporter._ExporterHandler,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=None,
                tpu_info_timeout_s=2.0,
                max_workers=1,
            )
            health_server = tpu_exporter._HealthServer(("127.0.0.1", 0))
            gate = threading.Event()
            release = threading.Event()
            orig_scrape = server.scrape

            def _slow_scrape():
                gate.set()
                release.wait(timeout=2.0)
                return orig_scrape()

            server.scrape = _slow_scrape  # type: ignore[method-assign]
            port = server.server_address[1]
            health_port = health_server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            th = threading.Thread(target=health_server.serve_forever, daemon=True)
            t.start()
            th.start()
            try:
                holder_status: list[int] = []

                def _hold() -> None:
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
                    conn.request("GET", "/metrics")
                    holder_status.append(conn.getresponse().status)
                    conn.close()

                t1 = threading.Thread(target=_hold, daemon=True)
                t1.start()
                self.assertTrue(gate.wait(timeout=2.0))
                _time.sleep(0.05)

                # Excess concurrent /metrics scrape must be rejected with 503.
                conn_metrics = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                conn_metrics.request("GET", "/metrics")
                resp_metrics = conn_metrics.getresponse()
                self.assertEqual(resp_metrics.status, 503)
                conn_metrics.close()

                # /healthz on the main port stays 200 even when scrape slots are saturated.
                conn_hz = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
                conn_hz.request("GET", "/healthz")
                resp_hz = conn_hz.getresponse()
                self.assertEqual(resp_hz.status, 200)
                conn_hz.close()

                # Dedicated health listener stays 200 independently of scrape traffic.
                conn_dedicated = http.client.HTTPConnection("127.0.0.1", health_port, timeout=2.0)
                conn_dedicated.request("GET", "/healthz")
                resp_dedicated = conn_dedicated.getresponse()
                self.assertEqual(resp_dedicated.status, 200)
                conn_dedicated.close()

                release.set()
                t1.join(timeout=2.0)
                self.assertEqual(holder_status, [200])
            finally:
                release.set()
                server.shutdown()
                server.server_close()
                health_server.shutdown()
                health_server.server_close()
                t.join(timeout=2.0)
                th.join(timeout=2.0)

    def test_shared_vfio_group_requires_pci_bdf_chip_id_map_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "12",
                        "enable": "1",
                    },
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "12",  # shares /dev/vfio/12 with 0000:00:05.0
                        "enable": "1",
                    },
                ],
                create_vfio_nodes=["12"],
            )

            mock_tpu_info = root / "mock-tpu-info-shared.sh"
            mock_tpu_info.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 10.00 GiB / 31.25 GiB     | [|||.......] 32.0% | [||........] 20.0% | [||||||....] 60.0%    |\n"
                "| 1         | 20.00 GiB / 31.25 GiB     | [||||||....] 64.0% | [||||......] 40.0% | [||||||||..] 80.0%    |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            mock_tpu_info.chmod(0o755)

            # Ambiguous VFIO-path mapping for shared /dev/vfio/12 must be rejected.
            with self.assertRaisesRegex(ValueError, "shared VFIO group"):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(mock_tpu_info),
                    chip_id_map={"/dev/vfio/12": "0"},
                )

            # CLI must also fail cleanly (non-zero exit) on shared VFIO-path map.
            bad_map = root / "bad-map.json"
            bad_map.write_text(json.dumps({"/dev/vfio/12": "0"}), encoding="utf-8")
            script = EXPORTER_DIR / "tpu_exporter.py"
            cli_res = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--once",
                    "--sysfs-root",
                    str(sysfs_root),
                    "--dev-root",
                    str(dev_root),
                    "--proc-root",
                    str(proc_root),
                    "--tpu-info-bin",
                    str(mock_tpu_info),
                    "--chip-id-map",
                    str(bad_map),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(cli_res.returncode, 0)
            self.assertIn("shared VFIO group", cli_res.stderr)

            # Explicit PCI BDF keys map each chip unambiguously without duplication.
            snap = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(mock_tpu_info),
                chip_id_map={"0000:00:05.0": "0", "0000:00:06.0": "1"},
            )
            self.assertEqual(snap.devices[0].pci_bdf, "0000:00:05.0")
            self.assertEqual(snap.devices[0].hbm_used_bytes, 10 * 1024**3)
            self.assertAlmostEqual(snap.devices[0].duty_cycle_percent or 0.0, 60.0)
            self.assertEqual(snap.devices[1].pci_bdf, "0000:00:06.0")
            self.assertEqual(snap.devices[1].hbm_used_bytes, 20 * 1024**3)
            self.assertAlmostEqual(snap.devices[1].duty_cycle_percent or 0.0, 80.0)
            rt_map = {r.runtime_chip: r.mapped_pci_bdf for r in snap.runtime_utilization}
            self.assertEqual(rt_map, {"0": "0000:00:05.0", "1": "0000:00:06.0"})

    def test_legacy_0x0027_groups_dual_functions_and_resolves_v2_v3_subsystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    # One TPU v2 chip (subsystem 0x004e) exposing two PCI core functions (.0 and .1).
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "accel",
                        "enable": "1",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "accel",
                        "enable": "1",
                    },
                    # One TPU v3 chip (subsystem 0x004f) exposing two PCI core functions (.0 and .1).
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004f",
                        "driver": "accel",
                        "enable": "0",
                    },
                    {
                        "bdf": "0000:00:05.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004f",
                        "driver": "accel",
                        "enable": "1",
                    },
                ],
                create_vfio_container=False,
                create_vfio_nodes=[],
            )
            # Write PCIe AER counters to BOTH functions (.0 and collapsed sibling .1)
            # of the legacy v2 chip so we prove per-function AER export isn't lost.
            (sysfs_root / "bus/pci/devices/0000:00:04.0/aer_dev_correctable").write_text(
                "RxErr 2\nTOTAL_ERR_COR 2\n", encoding="utf-8"
            )
            (sysfs_root / "bus/pci/devices/0000:00:04.0/aer_dev_fatal").write_text(
                "DLP 0\nTOTAL_ERR_FATAL 0\n", encoding="utf-8"
            )
            (sysfs_root / "bus/pci/devices/0000:00:04.1/aer_dev_correctable").write_text(
                "RxErr 5\nTOTAL_ERR_COR 5\n", encoding="utf-8"
            )
            (sysfs_root / "bus/pci/devices/0000:00:04.1/aer_dev_fatal").write_text(
                "DLP 1\nTOTAL_ERR_FATAL 1\n", encoding="utf-8"
            )
            with _mock_vfio_char_lstat():
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )
            # 4 PCI functions -> exactly 2 physical chips (1 v2 + 1 v3).
            self.assertEqual(len(snap.devices), 2)

            v2 = snap.devices[0]
            self.assertEqual(v2.pci_bdf, "0000:00:04.0")
            self.assertEqual(v2.generation, "v2")
            self.assertEqual(v2.model_name, "TPU v2")
            self.assertEqual(v2.hbm_total_bytes, 16 * 1024**3)
            self.assertFalse(v2.healthy)
            self.assertEqual(v2.aer_correctable_total, 2)
            self.assertEqual(v2.aer_fatal_total, 0)
            self.assertEqual(v2.sibling_aer_counters.get("0000:00:04.1"), (5, 1))
            prom_legacy = tpu_exporter.format_prometheus_metrics(snap)
            self._assert_valid_prometheus_text(prom_legacy)
            self.assertIn(
                'freetpu_pcie_aer_correctable_total{pci_bdf="0000:00:04.0",device_id="0x0027",generation="v2"} 2',
                prom_legacy,
            )
            self.assertIn(
                'freetpu_pcie_aer_correctable_total{pci_bdf="0000:00:04.1",device_id="0x0027",generation="v2"} 5',
                prom_legacy,
            )
            self.assertIn(
                'freetpu_pcie_aer_fatal_total{pci_bdf="0000:00:04.1",device_id="0x0027",generation="v2"} 1',
                prom_legacy,
            )

            v3 = snap.devices[1]
            self.assertEqual(v3.pci_bdf, "0000:00:05.0")
            self.assertEqual(v3.generation, "v3")
            self.assertEqual(v3.model_name, "TPU v3")
            self.assertEqual(v3.hbm_total_bytes, 32 * 1024**3)
            self.assertTrue(v3.pci_enabled)
            self.assertFalse(v3.healthy)

            # When a legacy 0x0027 dual-function chip's two PCI functions have
            # SEPARATE VFIO groups (10 and 11), `/proc/<pid>/fd` scanning MUST
            # inspect BOTH sibling VFIO paths so a workload holding only the
            # collapsed sibling's VFIO device is still captured in `active_pids`!
            sib_root = root / "legacy_sibling_vfio_pid"
            sib_sys, sib_dev, sib_proc = _make_mock_pci_tree(
                sib_root,
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "10",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "11",
                    },
                ],
                create_vfio_nodes=["10", "11"],
            )
            fd_dir = sib_proc / "9999" / "fd"
            fdinfo_dir = sib_proc / "9999" / "fdinfo"
            fd_dir.mkdir(parents=True)
            fdinfo_dir.mkdir(parents=True)
            os.symlink(str(sib_dev / "vfio" / "11"), fd_dir / "3")
            (fdinfo_dir / "3").write_text("pos:\t0\nflags:\t02\n", encoding="utf-8")
            import stat as _stat
            from unittest import mock as _mock

            orig_stat = os.stat
            st11 = orig_stat(sib_dev / "vfio" / "11")
            id11 = (st11.st_dev, st11.st_ino)

            def _mock_sib_stat(path_arg, *args, **kwargs):
                st = orig_stat(path_arg, *args, **kwargs)
                if (st.st_dev, st.st_ino) == id11:
                    fake = _mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 11)
                    return fake
                return st

            with _mock_vfio_char_lstat(), _mock.patch.object(os, "stat", side_effect=_mock_sib_stat):
                sib_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sib_sys,
                    dev_root=sib_dev,
                    proc_root=sib_proc,
                    tpu_info_bin=None,
                )
            self.assertEqual(len(sib_snap.devices), 1)
            self.assertEqual(sib_snap.devices[0].sibling_iommu_groups, ["11"])
            self.assertTrue(sib_snap.devices[0].pid_telemetry_available)
            self.assertEqual(sib_snap.devices[0].active_pids, [9999])

    def test_proc_vfio_pid_matches_by_char_dev_rdev_not_pathname(self) -> None:
        import stat as _stat
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "12",
                        "enable": "1",
                    }
                ],
                create_vfio_nodes=["12"],
            )
            host_vfio12 = dev_root / "vfio" / "12"

            # PID 5001: regular file at a decoy /dev/vfio/12 path (different mount ns) -> MUST NOT match.
            decoy_reg = root / "container_ns" / "dev" / "vfio" / "12"
            decoy_reg.parent.mkdir(parents=True, exist_ok=True)
            decoy_reg.write_text("not a vfio device", encoding="utf-8")
            (proc_root / "5001" / "fd").mkdir(parents=True, exist_ok=True)
            (proc_root / "5001" / "fdinfo").mkdir(parents=True, exist_ok=True)
            os.symlink(str(decoy_reg), proc_root / "5001" / "fd" / "3")
            (proc_root / "5001" / "fdinfo" / "3").write_text("pos:\t0\nflags:\t02000002\n", encoding="utf-8")

            # PID 5002: bind-mounted char device under a completely different path (/custom/tpu0)
            # with the SAME st_rdev (242:12) as host /dev/vfio/12 and real open flags -> MUST match!
            bind_mounted = root / "custom" / "tpu0"
            bind_mounted.parent.mkdir(parents=True, exist_ok=True)
            bind_mounted.write_text("", encoding="utf-8")
            (proc_root / "5002" / "fd").mkdir(parents=True, exist_ok=True)
            (proc_root / "5002" / "fdinfo").mkdir(parents=True, exist_ok=True)
            os.symlink(str(bind_mounted), proc_root / "5002" / "fd" / "4")
            (proc_root / "5002" / "fdinfo" / "4").write_text("pos:\t0\nflags:\t02000002\n", encoding="utf-8")

            # PID 5003: different char device (242:99) -> MUST NOT match.
            other_char = root / "dev" / "vfio" / "99"
            other_char.write_text("", encoding="utf-8")
            (proc_root / "5003" / "fd").mkdir(parents=True, exist_ok=True)
            (proc_root / "5003" / "fdinfo").mkdir(parents=True, exist_ok=True)
            os.symlink(str(other_char), proc_root / "5003" / "fd" / "5")
            (proc_root / "5003" / "fdinfo" / "5").write_text("pos:\t0\nflags:\t02000002\n", encoding="utf-8")

            # PID 5004: path-only O_PATH descriptor (010000000) to host /dev/vfio/12 -> MUST NOT match!
            (proc_root / "5004" / "fd").mkdir(parents=True, exist_ok=True)
            (proc_root / "5004" / "fdinfo").mkdir(parents=True, exist_ok=True)
            os.symlink(str(host_vfio12), proc_root / "5004" / "fd" / "3")
            (proc_root / "5004" / "fdinfo" / "3").write_text(
                "pos:\t0\nflags:\t010000000\n", encoding="utf-8"
            )

            # PID 5005: missing fdinfo for matching char device -> fail closed, MUST NOT match!
            (proc_root / "5005" / "fd").mkdir(parents=True, exist_ok=True)
            os.symlink(str(host_vfio12), proc_root / "5005" / "fd" / "3")

            # PID 5006: holds BOTH an O_PATH fd (3) AND a real open fd (4) -> MUST match!
            (proc_root / "5006" / "fd").mkdir(parents=True, exist_ok=True)
            (proc_root / "5006" / "fdinfo").mkdir(parents=True, exist_ok=True)
            os.symlink(str(host_vfio12), proc_root / "5006" / "fd" / "3")
            (proc_root / "5006" / "fdinfo" / "3").write_text(
                "pos:\t0\nflags:\t010000000\n", encoding="utf-8"
            )
            os.symlink(str(host_vfio12), proc_root / "5006" / "fd" / "4")
            (proc_root / "5006" / "fdinfo" / "4").write_text(
                "pos:\t0\nflags:\t02000002\n", encoding="utf-8"
            )

            orig_os_stat = os.stat
            st12 = orig_os_stat(host_vfio12)
            st_bind = orig_os_stat(bind_mounted)
            st_other = orig_os_stat(other_char)
            ids_12 = {(st12.st_dev, st12.st_ino), (st_bind.st_dev, st_bind.st_ino)}
            id_other = (st_other.st_dev, st_other.st_ino)

            def _mock_os_stat(path_arg, *args, **kwargs):
                st = orig_os_stat(path_arg, *args, **kwargs)
                key = (st.st_dev, st.st_ino)
                if key in ids_12:
                    fake = mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 12)
                    return fake
                if key == id_other:
                    fake = mock.MagicMock()
                    fake.st_mode = _stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 99)
                    return fake
                return st

            orig_os_lstat = os.lstat

            def _mock_os_lstat(path_arg, *args, **kwargs):
                st = orig_os_lstat(path_arg, *args, **kwargs)
                if not _stat.S_ISLNK(st.st_mode):
                    key = (st.st_dev, st.st_ino)
                    if key in ids_12:
                        fake = mock.MagicMock()
                        fake.st_mode = _stat.S_IFCHR | 0o600
                        fake.st_rdev = os.makedev(242, 12)
                        return fake
                    if key == id_other:
                        fake = mock.MagicMock()
                        fake.st_mode = _stat.S_IFCHR | 0o600
                        fake.st_rdev = os.makedev(242, 99)
                        return fake
                return st

            with (
                mock.patch("tpu_exporter.os.stat", side_effect=_mock_os_stat),
                mock.patch("tpu_exporter.os.lstat", side_effect=_mock_os_lstat),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )

            self.assertTrue(snap.pid_telemetry_available)
            self.assertEqual(snap.devices[0].active_pids, [5002, 5006])

            # Even when tpu-info reports decoy PID 5001, O_PATH PID 5004, and missing-fdinfo
            # PID 5005 alongside real holders 5002/5006, only active non-O_PATH opens count.
            mock_cli = root / "mock-tpu-info-decoy.sh"
            mock_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Chips\n"
                "| Chip         | Type         | Devices | PID                    |\n"
                "|--------------|--------------|---------|------------------------|\n"
                "| /dev/vfio/12 | TPU v5e chip | 1       | 5001, 5002, 5004, 5005 |\n"
                "EOF\n",
                encoding="utf-8",
            )
            mock_cli.chmod(0o755)
            with (
                mock.patch("tpu_exporter.os.stat", side_effect=_mock_os_stat),
                mock.patch("tpu_exporter.os.lstat", side_effect=_mock_os_lstat),
            ):
                snap_cli = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(mock_cli),
                )
            self.assertTrue(snap_cli.tpu_info_available)
            self.assertEqual(snap_cli.devices[0].active_pids, [5002, 5006])

    def test_ambiguous_combined_sysfs_and_chip_id_map_leaves_runtime_unmapped(self) -> None:
        self.assertEqual(tpu_exporter.build_arg_parser().parse_args([]).health_host, "127.0.0.1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",  # sysfs assigns runtime ID 0 to chip A
                    },
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            mock_cli = root / "mock-tpu-info-ambig.sh"
            mock_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 10.00 GiB / 16.00 GiB     | [||||||....] 62.5% | [|||.......] 30.0% | [||||||||..] 75.0%    |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            mock_cli.chmod(0o755)

            # Explicit map assigns runtime ID 0 to chip B while sysfs assigns 0 to chip A:
            # collision must leave BOTH chips without per-PCI metrics and keep row 0 unmapped.
            snap = tpu_exporter.collect_snapshot(
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=str(mock_cli),
                chip_id_map={"0000:00:06.0": "0"},
            )
            self.assertIsNone(snap.devices[0].hbm_used_bytes)
            self.assertIsNone(snap.devices[0].duty_cycle_percent)
            self.assertIsNone(snap.devices[1].hbm_used_bytes)
            self.assertIsNone(snap.devices[1].duty_cycle_percent)
            self.assertEqual(len(snap.runtime_utilization), 1)
            self.assertEqual(snap.runtime_utilization[0].runtime_chip, "0")
            self.assertIsNone(snap.runtime_utilization[0].mapped_pci_bdf)
            prom = tpu_exporter.format_prometheus_metrics(snap)
            self.assertNotIn("freetpu_tpu_duty_cycle_percent{", prom)
            self.assertIn('freetpu_tpu_runtime_duty_cycle_percent{runtime_chip="0",pci_bdf="unmapped"} 75', prom)

    def test_sidecar_runtime_metrics_succeed_without_proc_or_vfio_access(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Sidecar pod: NO /dev/vfio mounted, NO shareProcessNamespace, NO SYS_PTRACE.
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "enable": "1",
                    }
                ],
                create_vfio_container=False,
                create_vfio_nodes=[],
            )
            (proc_root / "999" / "fd").mkdir(parents=True)

            captured_calls: list[tuple[object, str]] = []

            class _FakeTpuChip:
                V6E = "v6e_enum"

            def _fake_get_chip_usage(chip_type, addr="127.0.0.1:8431"):
                captured_calls.append((chip_type, addr))
                return [
                    SimpleNamespace(
                        device_id=0,
                        memory_usage=12 * 1024**3,
                        total_memory=32 * 1024**3,
                        duty_cycle_pct=71.5,
                    )
                ]

            fake_tpu_info = SimpleNamespace()
            fake_device_mod = SimpleNamespace(TpuChip=_FakeTpuChip)
            fake_metrics_mod = SimpleNamespace(get_chip_usage=_fake_get_chip_usage)

            # 1. --no-pid-scan sidecar mode: never scans /proc and succeeds via loopback gRPC.
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": fake_tpu_info,
                        "tpu_info.device": fake_device_mod,
                        "tpu_info.metrics": fake_metrics_mod,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_scan_proc_vfio_pids",
                    side_effect=AssertionError("must not scan /proc in --no-pid-scan mode"),
                ),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                )

            self.assertTrue(snap.tpu_info_available)
            self.assertFalse(snap.pid_telemetry_available)
            self.assertEqual(captured_calls, [("v6e_enum", "127.0.0.1:8431")])
            self.assertEqual(len(snap.runtime_utilization), 1)
            self.assertEqual(snap.runtime_utilization[0].hbm_used_bytes, 12 * 1024**3)
            self.assertAlmostEqual(snap.runtime_utilization[0].duty_cycle_percent or 0.0, 71.5)
            prom = tpu_exporter.format_prometheus_metrics(snap)
            self.assertIn('freetpu_tpu_runtime_duty_cycle_percent{runtime_chip="0",pci_bdf="unmapped"} 71.5', prom)
            self.assertNotIn("freetpu_tpu_active_pids{", prom)

            # 2. Default mode fallback: even if `tpu-info` CLI aborts due to cross-profile
            #    `/proc` PermissionError under containerd AppArmor, fallback to `tpu_info.metrics`
            #    preserves live HBM and duty-cycle telemetry.
            failing_cli = root / "mock-apparmor-eacces-tpu-info.sh"
            failing_cli.write_text(
                "#!/bin/sh\necho 'PermissionError: [Errno 13] Permission denied: /proc/999/fd/3' >&2\nexit 1\n",
                encoding="utf-8",
            )
            failing_cli.chmod(0o755)
            captured_calls.clear()
            with mock.patch.dict(
                sys.modules,
                {
                    "tpu_info": fake_tpu_info,
                    "tpu_info.device": fake_device_mod,
                    "tpu_info.metrics": fake_metrics_mod,
                },
            ):
                snap_fb = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(failing_cli),
                    skip_pid_scan=False,
                    runtime_metrics_addr="127.0.0.1:8431",
                    chip_id_map={"0000:00:06.0": "0"},
                )

            self.assertTrue(snap_fb.tpu_info_available)
            self.assertEqual(captured_calls, [("v6e_enum", "127.0.0.1:8431")])
            self.assertEqual(snap_fb.devices[0].hbm_used_bytes, 12 * 1024**3)
            self.assertAlmostEqual(snap_fb.devices[0].duty_cycle_percent or 0.0, 71.5)

            # 3. In --no-pid-scan mode, when direct runtime metrics return empty/unavailable
            #    (e.g. before libtpu initializes), exporter MUST NOT fall back to `tpu-info` CLI.
            empty_metrics_mod = SimpleNamespace(get_chip_usage=lambda chip_type, addr="": [])
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": fake_tpu_info,
                        "tpu_info.device": fake_device_mod,
                        "tpu_info.metrics": empty_metrics_mod,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_run_tpu_info",
                    side_effect=AssertionError("must not invoke tpu-info CLI in --no-pid-scan mode"),
                ),
            ):
                snap_empty = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                )
            self.assertFalse(snap_empty.tpu_info_available)
            self.assertEqual(len(snap_empty.devices), 1)
            self.assertEqual(snap_empty.runtime_utilization, [])

            # 4. Hanging direct `tpu_info.metrics.get_chip_usage` (in a real subprocess package)
            #    must be terminated by hard deadline, return fallback snapshot, and release
            #    `_ExporterServer._scrape_lock` so subsequent scrapes do not hang.
            fake_pkg_root = root / "fake_site"
            fake_pkg = fake_pkg_root / "tpu_info"
            fake_pkg.mkdir(parents=True, exist_ok=True)
            (fake_pkg / "__init__.py").write_text("", encoding="utf-8")
            (fake_pkg / "device.py").write_text(
                "class TpuChip:\n    V6E = 'v6e'\n", encoding="utf-8"
            )
            (fake_pkg / "metrics.py").write_text(
                "import time\ndef get_chip_usage(chip_type, addr='127.0.0.1:8431'):\n    time.sleep(30)\n",
                encoding="utf-8",
            )
            env_with_fake = dict(os.environ)
            prev_pp = env_with_fake.get("PYTHONPATH", "")
            env_with_fake["PYTHONPATH"] = (
                f"{fake_pkg_root}{os.pathsep}{prev_pp}" if prev_pp else str(fake_pkg_root)
            )
            import time as _time

            server = tpu_exporter._ExporterServer(
                ("127.0.0.1", 0),
                tpu_exporter._ExporterHandler,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin="tpu-info",
                tpu_info_timeout_s=0.25,
                skip_pid_scan=True,
                runtime_metrics_addr="127.0.0.1:8431",
            )
            try:
                with (
                    mock.patch("tpu_exporter.importlib.util.find_spec", return_value=object()),
                    mock.patch.dict(os.environ, {"PYTHONPATH": env_with_fake["PYTHONPATH"]}),
                ):
                    t_start = _time.monotonic()
                    snap_to = server.scrape()
                    elapsed = _time.monotonic() - t_start
                self.assertLess(elapsed, 3.0)
                self.assertFalse(snap_to.tpu_info_available)
                self.assertIn("timed out", snap_to.tpu_info_error or "")
                self.assertEqual(len(snap_to.devices), 1)
                # Scrape lock MUST be released after timeout so a subsequent scrape succeeds.
                self.assertTrue(server._scrape_lock.acquire(blocking=False))
                server._scrape_lock.release()
            finally:
                server.server_close()

    def test_vfio_group_exclusive_requires_verified_full_iommu_group_membership(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    # Chip 0 (group 0): sole member of /sys/kernel/iommu_groups/0/devices -> exclusive=True
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    # Chip 1 (group 1): shares IOMMU group 1 with a non-TPU PCI device -> exclusive=False
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                    {
                        "bdf": "0000:00:06.1",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                    # Chip 2 (group 2): missing /sys/kernel/iommu_groups/2/devices -> fail closed exclusive=False
                    {
                        "bdf": "0000:00:07.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                    },
                    # Chips 3 & 4 (group 3): two TPUs sharing IOMMU group 3 -> both exclusive=False
                    {
                        "bdf": "0000:00:08.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "3",
                        "enable": "2",
                    },
                    {
                        "bdf": "0000:00:09.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "3",
                    },
                    # Chip 5 (group 4): TPU bound to vfio-pci sharing IOMMU group with host-driver endpoint -> healthy=False
                    {
                        "bdf": "0000:00:0a.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "4",
                    },
                    {
                        "bdf": "0000:00:0a.1",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "virtio-pci",
                        "iommu_group": "4",
                    },
                ],
                create_vfio_nodes=["0", "1", "2", "3", "4"],
            )
            # Remove /sys/kernel/iommu_groups/2/devices to simulate unreadable/missing group dir.
            grp2_devs = sysfs_root / "kernel" / "iommu_groups" / "2" / "devices"
            for child in list(grp2_devs.iterdir()):
                child.unlink()
            grp2_devs.rmdir()

            with _mock_vfio_char_lstat():
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )
            by_bdf = {d.pci_bdf: d for d in snap.devices}
            self.assertTrue(by_bdf["0000:00:05.0"].vfio_group_exclusive)
            self.assertTrue(by_bdf["0000:00:05.0"].healthy)
            self.assertFalse(by_bdf["0000:00:06.0"].vfio_group_exclusive)
            self.assertTrue(by_bdf["0000:00:06.0"].healthy)
            self.assertFalse(by_bdf["0000:00:07.0"].vfio_group_exclusive)
            self.assertFalse(by_bdf["0000:00:07.0"].healthy)
            self.assertFalse(by_bdf["0000:00:08.0"].vfio_group_exclusive)
            self.assertTrue(by_bdf["0000:00:08.0"].healthy)
            # Sysfs PCI enable count > 1 (e.g. "2") must report pci_enabled=True.
            self.assertTrue(by_bdf["0000:00:08.0"].pci_enabled)
            self.assertFalse(by_bdf["0000:00:09.0"].vfio_group_exclusive)
            self.assertTrue(by_bdf["0000:00:09.0"].healthy)
            # Non-viable VFIO group (sibling endpoint bound to host driver) must report healthy=False.
            self.assertFalse(by_bdf["0000:00:0a.0"].vfio_group_exclusive)
            self.assertFalse(by_bdf["0000:00:0a.0"].healthy)

            prom = tpu_exporter.format_prometheus_metrics(snap)
            self._assert_valid_prometheus_text(prom)
            self.assertIn('pci_bdf="0000:00:05.0"', prom)
            self.assertIn('iommu_group="0",vfio_group_exclusive="true"', prom)
            self.assertIn('iommu_group="1",vfio_group_exclusive="false"', prom)
            self.assertIn('iommu_group="2",vfio_group_exclusive="false"', prom)
            self.assertIn('iommu_group="3",vfio_group_exclusive="false"', prom)

    def test_unverified_vfio_node_marks_pid_telemetry_unavailable(self) -> None:
        import stat
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    {
                        "bdf": "0000:00:07.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                ],
                # Only group 0 has a host /dev/vfio/0 node; group 1 node is missing,
                # and group 0 is a regular file (non-char) unless mocked as S_ISCHR.
                create_vfio_nodes=["0"],
            )
            orig_stat = os.stat
            orig_lstat = os.lstat
            vfio0 = str(dev_root / "vfio" / "0")
            vfio_ctrl = str(dev_root / "vfio" / "vfio")

            def _only_group0_is_char_stat(path, *args, **kwargs):
                st = orig_stat(path, *args, **kwargs)
                if os.fspath(path) == vfio0:
                    fake = mock.MagicMock()
                    fake.st_mode = stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 0)
                    return fake
                if os.fspath(path) == vfio_ctrl:
                    fake = mock.MagicMock()
                    fake.st_mode = stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(10, 196)
                    return fake
                return st

            def _only_group0_is_char_lstat(path, *args, **kwargs):
                st = orig_lstat(path, *args, **kwargs)
                if stat.S_ISLNK(st.st_mode):
                    return st
                if os.fspath(path) == vfio0:
                    fake = mock.MagicMock()
                    fake.st_mode = stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(242, 0)
                    return fake
                if os.fspath(path) == vfio_ctrl:
                    fake = mock.MagicMock()
                    fake.st_mode = stat.S_IFCHR | 0o600
                    fake.st_rdev = os.makedev(10, 196)
                    return fake
                return st

            with (
                mock.patch("tpu_exporter.os.stat", side_effect=_only_group0_is_char_stat),
                mock.patch("tpu_exporter.os.lstat", side_effect=_only_group0_is_char_lstat),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )

            by_bdf = {d.pci_bdf: d for d in snap.devices}
            self.assertTrue(by_bdf["0000:00:06.0"].healthy)
            self.assertFalse(by_bdf["0000:00:07.0"].healthy)
            self.assertTrue(by_bdf["0000:00:06.0"].pid_telemetry_available)
            self.assertFalse(by_bdf["0000:00:07.0"].pid_telemetry_available)
            self.assertFalse(snap.pid_telemetry_available)

            prom = tpu_exporter.format_prometheus_metrics(snap)
            self._assert_valid_prometheus_text(prom)
            self.assertIn('freetpu_tpu_pid_telemetry_available{chip="0",pci_bdf="0000:00:06.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/0"} 1', prom)
            self.assertIn('freetpu_tpu_pid_telemetry_available{chip="1",pci_bdf="0000:00:07.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/1"} 0', prom)
            self.assertIn('freetpu_tpu_active_pids{chip="0",pci_bdf="0000:00:06.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/0"} 0', prom)
            self.assertNotIn('freetpu_tpu_active_pids{chip="1",pci_bdf="0000:00:07.0"', prom)

            # Mismatched kernel sysfs /sys/class/vfio/0/dev (242:99 vs char st_rdev 242:0)
            # MUST mark the device unhealthy AND suppress PID telemetry and active PID counts.
            (sysfs_root / "class" / "vfio" / "0" / "dev").write_text("242:99\n", encoding="utf-8")
            with (
                mock.patch("tpu_exporter.os.stat", side_effect=_only_group0_is_char_stat),
                mock.patch("tpu_exporter.os.lstat", side_effect=_only_group0_is_char_lstat),
            ):
                snap_mm = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                )
            by_bdf_mm = {d.pci_bdf: d for d in snap_mm.devices}
            self.assertFalse(by_bdf_mm["0000:00:06.0"].healthy)
            self.assertFalse(by_bdf_mm["0000:00:06.0"].pid_telemetry_available)
            prom_mm = tpu_exporter.format_prometheus_metrics(snap_mm)
            self.assertNotIn('freetpu_tpu_active_pids{chip="0",pci_bdf="0000:00:06.0"', prom_mm)

    def test_runtime_telemetry_fallback_shares_single_scrape_deadline(self) -> None:
        import time as _time
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                ],
                create_vfio_nodes=["0"],
            )

            # When CLI exhausts the shared timeout budget, Python fallback MUST be skipped
            # rather than spending a second full timeout_s.
            py_called = []

            def _slow_cli(*args, **kwargs):
                _time.sleep(0.25)
                return False, "tpu-info timed out", {}

            def _record_py(*args, **kwargs):
                py_called.append(kwargs.get("timeout_s"))
                return True, None, {}

            with (
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_slow_cli),
                mock.patch.object(tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_record_py),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.2,
                    runtime_metrics_addr="127.0.0.1:8431",
                )
            self.assertEqual(py_called, [])
            self.assertFalse(snap.tpu_info_available)

            # 2. Direct gRPC MUST cap each individual RPC's timeout AND reserve scrape
            #    budget for CLI fallback so a stalled first RPC (dutycycle) neither
            #    starves independent HBM RPCs nor prevents CLI fallback when all RPCs fail.
            from types import SimpleNamespace

            seen_grpc_timeouts: list[tuple[str, float]] = []

            def _make_simple_item(chip_id: int, as_int: int) -> SimpleNamespace:
                val = SimpleNamespace(
                    int_attr=chip_id,
                    string_attr="",
                    WhichOneof=lambda _g: "int_attr",
                    HasField=lambda f: f == "int_attr",
                )
                gauge = SimpleNamespace(
                    as_int=as_int,
                    as_double=0.0,
                    WhichOneof=lambda _g: "as_int",
                    HasField=lambda f: f == "as_int",
                )
                return SimpleNamespace(
                    attribute=SimpleNamespace(key="device_id", value=val),
                    gauge=gauge,
                )

            class _SlowDutyFastHbmStub:
                def __init__(self, _channel):
                    pass

                def GetRuntimeMetric(self, req, timeout=None):
                    seen_grpc_timeouts.append((req.metric_name, float(timeout or 0.0)))
                    if req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        raise RuntimeError("DEADLINE_EXCEEDED")
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        return SimpleNamespace(
                            metric=SimpleNamespace(metrics=[_make_simple_item(0, 12 * 1024**3)])
                        )
                    if req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        return SimpleNamespace(
                            metric=SimpleNamespace(metrics=[_make_simple_item(0, 32 * 1024**3)])
                        )
                    return SimpleNamespace(metric=SimpleNamespace(metrics=[]))

            fake_grpc = SimpleNamespace(
                LocalConnectionType=SimpleNamespace(LOCAL_TCP="LOCAL_TCP", UDS="UDS"),
                local_channel_credentials=lambda conn_type: SimpleNamespace(conn_type=conn_type),
                secure_channel=lambda addr, creds, options=None: SimpleNamespace(addr=addr),
            )
            fake_pb2 = SimpleNamespace(
                MetricRequest=lambda metric_name: SimpleNamespace(metric_name=metric_name)
            )
            fake_pb2_grpc = SimpleNamespace(RuntimeMetricServiceStub=_SlowDutyFastHbmStub)

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter._GRPC_CHANNELS, {}, clear=True),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
            ):
                partial_grpc_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:06.0": "0"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            # First RPC (dutycycle) was capped well below full 2.0s budget (<= 2.0 * 0.65 / 4),
            # and HBM RPCs still succeeded despite dutycycle failing!
            self.assertEqual(len(seen_grpc_timeouts), 4)
            self.assertLessEqual(seen_grpc_timeouts[0][1], 0.5)
            self.assertEqual(partial_grpc_snap.devices[0].hbm_used_bytes, 12 * 1024**3)
            self.assertEqual(partial_grpc_snap.devices[0].hbm_total_bytes, 32 * 1024**3)

            # 2b. When direct gRPC returns HBM without duty-cycle (partial reply),
            #     fallback MUST run with the remaining scrape budget, fill in the
            #     missing duty-cycle, AND preserve direct gRPC's HBM readings
            #     (both in host CLI fallback mode and sidecar Python fallback mode)!
            partial_cli_calls: list[float] = []

            def _fill_duty_cli(*args, **kwargs):
                partial_cli_calls.append(float(kwargs.get("timeout_s", 0.0)))
                rows = tpu_exporter.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 9.00 GiB / 32.00 GiB | 61.50%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter._GRPC_CHANNELS, {}, clear=True),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_fill_duty_cli),
            ):
                filled_host_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:06.0": "0"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(partial_cli_calls), 1)
            self.assertGreater(partial_cli_calls[0], 0.5)
            # Preserved direct-gRPC HBM (12 GiB, not overwritten by CLI's 9 GiB) + filled duty (61.5%).
            self.assertEqual(filled_host_snap.devices[0].hbm_used_bytes, 12 * 1024**3)
            self.assertEqual(filled_host_snap.devices[0].hbm_total_bytes, 32 * 1024**3)
            self.assertAlmostEqual(filled_host_snap.devices[0].duty_cycle_percent or 0.0, 61.5)

            partial_py_calls: list[float] = []

            def _fill_duty_py(*args, **kwargs):
                partial_py_calls.append(float(kwargs.get("timeout_s", 0.0)))
                rows = tpu_exporter.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 7.00 GiB / 32.00 GiB | 58.00%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter._GRPC_CHANNELS, {}, clear=True),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
                mock.patch.object(
                    tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_fill_duty_py
                ),
            ):
                filled_sidecar_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:06.0": "0"},
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(partial_py_calls), 1)
            self.assertEqual(filled_sidecar_snap.devices[0].hbm_used_bytes, 12 * 1024**3)
            self.assertEqual(filled_sidecar_snap.devices[0].hbm_total_bytes, 32 * 1024**3)
            self.assertAlmostEqual(filled_sidecar_snap.devices[0].duty_cycle_percent or 0.0, 58.0)

            # Conversely, when direct gRPC returns duty-cycle only (HBM timed out),
            # fallback fills missing HBM while preserving gRPC's duty-cycle reading.
            duty_only_row = tpu_exporter._TpuInfoRow(
                chip_key="0",
                duty_cycle_percent=73.0,
                in_util_table=True,
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, {"0": duty_only_row}),
                ),
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_fill_duty_cli),
            ):
                filled_hbm_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:06.0": "0"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(filled_hbm_snap.devices[0].hbm_used_bytes, 9 * 1024**3)
            self.assertEqual(filled_hbm_snap.devices[0].hbm_total_bytes, 32 * 1024**3)
            self.assertAlmostEqual(filled_hbm_snap.devices[0].duty_cycle_percent or 0.0, 73.0)

            # 2c. Per-device completeness check: one complete row (or HBM on chip 0 +
            #     duty on chip 1) MUST NOT suppress fallback when another runtime device
            #     is missing HBM or duty-cycle, AND fallback merges strictly missing
            #     fields while preserving already-collected gRPC readings per row!
            cross_row_partial = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=12 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=None,
                    in_util_table=True,
                ),
                "1": tpu_exporter._TpuInfoRow(
                    chip_key="1",
                    hbm_used_bytes=None,
                    hbm_total_bytes=None,
                    duty_cycle_percent=82.0,
                    in_util_table=True,
                ),
            }
            self.assertFalse(tpu_exporter._has_complete_utilization(cross_row_partial))

            one_complete_one_partial = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=12 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=40.0,
                    in_util_table=True,
                ),
                "1": tpu_exporter._TpuInfoRow(
                    chip_key="1",
                    hbm_used_bytes=18 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=None,
                    in_util_table=True,
                ),
            }
            self.assertFalse(tpu_exporter._has_complete_utilization(one_complete_one_partial))

            multi_cli_calls: list[float] = []

            def _fill_multi_cli(*args, **kwargs):
                multi_cli_calls.append(float(kwargs.get("timeout_s", 0.0)))
                rows = tpu_exporter.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 5.00 GiB / 32.00 GiB | 25.00%     |\n"
                    "| 1    | 6.00 GiB / 32.00 GiB | 67.50%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, one_complete_one_partial),
                ),
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_fill_multi_cli),
            ):
                multi_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:06.0": "0"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(multi_cli_calls), 1)
            rt_by_chip = {r.runtime_chip: r for r in multi_snap.runtime_utilization}
            # Chip 0 keeps direct-gRPC HBM (12 GiB), duty (40%), and pure "libtpu-grpc" provenance;
            # chip 1 keeps gRPC HBM (18 GiB), fills missing duty (67.5%), and records "libtpu-grpc+tpu-info"!
            self.assertEqual(rt_by_chip["0"].hbm_used_bytes, 12 * 1024**3)
            self.assertAlmostEqual(rt_by_chip["0"].duty_cycle_percent or 0.0, 40.0)
            self.assertEqual(rt_by_chip["0"].telemetry_source, "libtpu-grpc")
            self.assertEqual(multi_snap.devices[0].telemetry_source, "libtpu-grpc")
            self.assertEqual(rt_by_chip["1"].hbm_used_bytes, 18 * 1024**3)
            self.assertAlmostEqual(rt_by_chip["1"].duty_cycle_percent or 0.0, 67.5)
            self.assertEqual(rt_by_chip["1"].telemetry_source, "libtpu-grpc+tpu-info")

            # Multi-device provenance check: when gRPC returns a partial row for chip 0
            # and NO row for chip 1, and fallback CLI supplies chip 1 completely,
            # chip 0 MUST record "libtpu-grpc+tpu-info" and chip 1 MUST record "tpu-info"
            # (NEVER stamping global "libtpu-grpc" onto fallback-only chip 1)!
            prov_root = root / "per_device_source_provenance"
            prov_sys, prov_dev, prov_proc = _make_mock_pci_tree(
                prov_root,
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    },
                    {
                        "bdf": "0000:00:07.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "chip_id": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            grpc_chip0_only_partial = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=12 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=None,
                    in_util_table=True,
                )
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, grpc_chip0_only_partial),
                ),
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_fill_multi_cli),
            ):
                prov_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=prov_sys,
                    dev_root=prov_dev,
                    proc_root=prov_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=prov_root / "no-shm",
                )
            self.assertEqual(prov_snap.devices[0].telemetry_source, "libtpu-grpc+tpu-info")
            self.assertEqual(prov_snap.devices[1].telemetry_source, "tpu-info")
            prov_prom = tpu_exporter.format_prometheus_metrics(prov_snap)
            self.assertIn(
                'pci_bdf="0000:00:06.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/0",'
                'vendor="0x1ae0",model="TPU v6e (Trillium)",driver="vfio-pci",iommu_group="0",'
                'vfio_group_exclusive="true",telemetry_source="libtpu-grpc+tpu-info"',
                prov_prom,
            )
            self.assertIn(
                'pci_bdf="0000:00:07.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/1",'
                'vendor="0x1ae0",model="TPU v6e (Trillium)",driver="vfio-pci",iommu_group="1",'
                'vfio_group_exclusive="true",telemetry_source="tpu-info"',
                prov_prom,
            )

            # 3. When gRPC consumes its reserved 65% slice and fails completely, CLI
            #    fallback MUST still receive the reserved ~35% budget and succeed!
            cli_timeouts: list[float] = []

            def _stalled_grpc(*args, **kwargs):
                grpc_to = float(kwargs.get("timeout_s", 0.0))
                self.assertLessEqual(grpc_to, 0.27)
                _time.sleep(min(0.12, grpc_to))
                return False, "gRPC timed out", {}

            def _ok_cli(*args, **kwargs):
                cli_timeouts.append(float(kwargs.get("timeout_s", 0.0)))
                rows = tpu_exporter.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 6.00 GiB / 32.00 GiB | 45.00%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", side_effect=_stalled_grpc),
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_ok_cli),
            ):
                fb_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.4,
                    chip_id_map={"0000:00:06.0": "0"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(cli_timeouts), 1)
            self.assertGreaterEqual(cli_timeouts[0], 0.1)
            self.assertTrue(fb_snap.tpu_info_available)
            self.assertEqual(fb_snap.devices[0].duty_cycle_percent, 45.0)

            # 4. Sidecar (`skip_pid_scan=True`) and non-default runtime-address modes
            #    MUST ALSO reserve ~35% of the shared budget for the Python fallback!
            sidecar_py_timeouts: list[float] = []

            def _ok_py(*args, **kwargs):
                sidecar_py_timeouts.append(float(kwargs.get("timeout_s", 0.0)))
                rows = tpu_exporter.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 8.00 GiB / 32.00 GiB | 55.00%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", side_effect=_stalled_grpc),
                mock.patch.object(tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_ok_py),
            ):
                sc_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.4,
                    chip_id_map={"0000:00:06.0": "0"},
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(sidecar_py_timeouts), 1)
            self.assertGreaterEqual(sidecar_py_timeouts[0], 0.1)
            self.assertTrue(sc_snap.tpu_info_available)
            self.assertEqual(sc_snap.devices[0].duty_cycle_percent, 55.0)

            # When CLI fails fast, Python fallback receives strictly the remaining shared budget.
            def _fast_fail_cli(*args, **kwargs):
                _time.sleep(0.05)
                return False, "PermissionError", {}

            with (
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_fast_fail_cli),
                mock.patch.object(tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_record_py),
            ):
                snap2 = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.5,
                    runtime_metrics_addr="127.0.0.1:8431",
                )
            self.assertEqual(len(py_called), 1)
            self.assertLess(py_called[0], 0.5)
            self.assertGreater(py_called[0], 0.05)
            self.assertTrue(snap2.tpu_info_available)

            # When CLI exits 0 with ONLY inventory/N/A rows (no live utilization) on the default
            # runtime endpoint, preserve inventory rows and query runtime_metrics_addr within budget.
            py_called.clear()

            def _cli_inventory_only(*args, **kwargs):
                return (
                    True,
                    None,
                    {
                        "/dev/vfio/0": tpu_exporter._TpuInfoRow(
                            chip_key="/dev/vfio/0",
                            chip_type="TPU v6e chip",
                            pids=[],
                            in_chips_table=True,
                        )
                    },
                )

            def _py_live_util(*args, **kwargs):
                py_called.append(kwargs.get("addr"))
                return (
                    True,
                    None,
                    {
                        "0": tpu_exporter._TpuInfoRow(
                            chip_key="0",
                            hbm_used_bytes=4 * 1024**3,
                            hbm_total_bytes=32 * 1024**3,
                            duty_cycle_percent=55.0,
                            in_util_table=True,
                        )
                    },
                )

            with (
                mock.patch.object(tpu_exporter, "_run_tpu_info", side_effect=_cli_inventory_only),
                mock.patch.object(tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_py_live_util),
            ):
                snap3 = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.5,
                    runtime_metrics_addr="127.0.0.1:8431",
                )
            self.assertEqual(py_called, ["127.0.0.1:8431"])
            self.assertTrue(snap3.tpu_info_available)
            self.assertEqual(len(snap3.runtime_utilization), 1)
            self.assertEqual(snap3.runtime_utilization[0].hbm_used_bytes, 4 * 1024**3)
            self.assertAlmostEqual(snap3.runtime_utilization[0].duty_cycle_percent or 0.0, 55.0)

            # When an explicit non-default `--runtime-metrics-addr` is supplied (with PID scanning
            # enabled), query it directly without invoking `tpu-info` CLI against default port 8431.
            py_called.clear()
            with (
                mock.patch.object(
                    tpu_exporter,
                    "_run_tpu_info",
                    side_effect=AssertionError("must not call CLI against default 8431 when explicit addr set"),
                ),
                mock.patch.object(tpu_exporter, "_query_tpu_info_python_metrics", side_effect=_py_live_util),
            ):
                snap4 = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=0.5,
                    runtime_metrics_addr="127.0.0.1:9999",
                )
            self.assertEqual(py_called, ["127.0.0.1:9999"])
            self.assertTrue(snap4.tpu_info_available)

            # Empty/None `tpu_info_bin` disables Python gRPC runtime telemetry even in
            # `--no-pid-scan` or explicit `--runtime-metrics-addr` mode.
            with mock.patch.object(
                tpu_exporter,
                "_query_tpu_info_python_metrics",
                side_effect=AssertionError("must not query Python metrics when tpu_info_bin is disabled"),
            ):
                snap_disabled = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:9999",
                )
            self.assertFalse(snap_disabled.tpu_info_available)

            # Negative classic/dashboard `tpu-info` readings must be omitted (never
            # parsed as positive magnitudes via unsigned regex search).
            neg_classic = """
TPU Runtime Utilization
+------+------------------------+------------+
| Chip | HBM Usage              | Duty Cycle |
+------+------------------------+------------+
| 0    | -1.00 GiB / 32.00 GiB  | -1.00%     |
| 1    | 4.00 GiB / -32.00 GiB  | 0.00%      |
| 2    | 8.00 GiB / 32.00 GiB   | 42.50%     |
+------+------------------------+------------+
"""
            neg_rows = tpu_exporter.parse_tpu_info_output(neg_classic)
            self.assertIsNone(neg_rows["0"].hbm_used_bytes)
            self.assertIsNone(neg_rows["0"].hbm_total_bytes)
            self.assertIsNone(neg_rows["0"].duty_cycle_percent)
            self.assertIsNone(neg_rows["1"].hbm_used_bytes)
            self.assertIsNone(neg_rows["1"].hbm_total_bytes)
            self.assertEqual(neg_rows["1"].duty_cycle_percent, 0.0)
            self.assertEqual(neg_rows["2"].hbm_used_bytes, 8 * 1024**3)
            self.assertEqual(neg_rows["2"].hbm_total_bytes, 32 * 1024**3)
            self.assertEqual(neg_rows["2"].duty_cycle_percent, 42.5)

            # `--pid-scan` cleanly overrides an earlier `--no-pid-scan` (e.g. Docker ENTRYPOINT).
            parser = tpu_exporter.build_arg_parser()
            self.assertTrue(parser.parse_args(["--no-pid-scan"]).no_pid_scan)
            self.assertFalse(parser.parse_args(["--no-pid-scan", "--pid-scan"]).no_pid_scan)

            # Timing out a `tpu-info` CLI process must kill its entire process group
            # (including grandchildren spawned without their own timeout).
            child_pid_file = root / "grandchild.pid"
            stalling_cli = root / "stalling-tpu-info"
            stalling_cli.write_text(
                f"#!{sys.executable}\n"
                "import subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
                f"open({str(child_pid_file)!r}, 'w').write(str(child.pid))\n"
                "child.wait()\n",
                encoding="utf-8",
            )
            stalling_cli.chmod(0o755)
            ok_stall, err_stall, _rows_stall = tpu_exporter._run_tpu_info(
                str(stalling_cli), timeout_s=0.5
            )
            self.assertFalse(ok_stall)
            self.assertIn("timed out", (err_stall or "").lower())
            self.assertTrue(child_pid_file.exists())
            grandchild_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            # Wait briefly for kernel process reaping after SIGKILL to process group.
            # Treat both missing processes (ProcessLookupError) and un-reaped zombies
            # (e.g. in containers without an init reaper) as terminated.
            import time as _time2
            deadline_reap = _time2.monotonic() + 2.0
            alive = True
            while _time2.monotonic() < deadline_reap:
                try:
                    os.kill(grandchild_pid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                proc_stat = Path(f"/proc/{grandchild_pid}/stat")
                if proc_stat.exists():
                    try:
                        stat_text = proc_stat.read_text(encoding="utf-8", errors="replace")
                        rparen = stat_text.rfind(")")
                        if rparen != -1:
                            state_fields = stat_text[rparen + 1 :].split()
                            if state_fields and state_fields[0] in ("Z", "X", "x"):
                                alive = False
                                break
                    except OSError:
                        alive = False
                        break
                else:
                    ps_res = subprocess.run(
                        ["ps", "-o", "stat=", "-p", str(grandchild_pid)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    st = ps_res.stdout.strip()
                    if ps_res.returncode != 0 or not st or st.startswith("Z"):
                        alive = False
                        break
                _time2.sleep(0.05)
            self.assertFalse(alive, f"grandchild pid {grandchild_pid} survived tpu-info timeout")

            # Procfs `hidepid=2` / `hidepid=invisible` must mark PID telemetry unavailable
            # unless the caller holds the configured bypass group (or root for default gid=0).
            self_dir = proc_root / "self"
            self_dir.mkdir(parents=True, exist_ok=True)
            mountinfo = self_dir / "mountinfo"
            mountinfo.write_text(
                "26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=2,gid=999999\n",
                encoding="utf-8",
            )
            self.assertTrue(tpu_exporter._procfs_hides_pids(proc_root))
            mountinfo.write_text(
                "26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=invisible,gid=999999\n",
                encoding="utf-8",
            )
            self.assertTrue(tpu_exporter._procfs_hides_pids(proc_root))
            mountinfo.write_text(
                f"26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=2,gid={os.getegid()}\n",
                encoding="utf-8",
            )
            self.assertFalse(tpu_exporter._procfs_hides_pids(proc_root))
            # `hidepid=ptraceable` / `4` checks ptrace before `gid=`, so even matching gid must fail closed.
            mountinfo.write_text(
                f"26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=ptraceable,gid={os.getegid()}\n",
                encoding="utf-8",
            )
            self.assertTrue(tpu_exporter._procfs_hides_pids(proc_root))
            mountinfo.write_text(
                f"26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=4,gid={os.getegid()}\n",
                encoding="utf-8",
            )
            self.assertTrue(tpu_exporter._procfs_hides_pids(proc_root))
            mountinfo.write_text(
                "26 20 0:23 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw,hidepid=0\n",
                encoding="utf-8",
            )
            self.assertFalse(tpu_exporter._procfs_hides_pids(proc_root))
            mountinfo.unlink()

            # Server mode must handle SIGTERM cleanly (e.g. when running as container PID 1).
            srv_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(EXPORTER_DIR / "tpu_exporter.py"),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "0",
                    "--health-host",
                    "127.0.0.1",
                    "--health-port",
                    "0",
                    "--sysfs-root",
                    str(sysfs_root),
                    "--dev-root",
                    str(dev_root),
                    "--proc-root",
                    str(proc_root),
                    "--no-pid-scan",
                    "--tpu-info-bin",
                    "",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert srv_proc.stderr is not None
                ready_lines = []
                for _ in range(2):
                    line = srv_proc.stderr.readline()
                    ready_lines.append(line)
                    if "listening on" in line and "/metrics" in line:
                        break
                self.assertTrue(
                    any("/metrics" in ln for ln in ready_lines),
                    f"exporter did not report readiness: {ready_lines!r}",
                )
                srv_proc.terminate()
                rc = srv_proc.wait(timeout=3.0)
                self.assertEqual(rc, 0)
            finally:
                if srv_proc.poll() is None:
                    srv_proc.kill()
                    srv_proc.wait(timeout=2.0)
                for p in (srv_proc.stdout, srv_proc.stderr):
                    if p is not None:
                        p.close()

            # Oversized HTTP headers (> MAX_HTTP_HEADER_BYTES) are rejected with 431 before scrape.
            import socket as _socket

            srv = tpu_exporter._ExporterServer(
                ("127.0.0.1", 0),
                tpu_exporter._ExporterHandler,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                proc_root=proc_root,
                tpu_info_bin=None,
                tpu_info_timeout_s=1.0,
            )
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                port = srv.server_address[1]
                with _socket.create_connection(("127.0.0.1", port), timeout=3.0) as s:
                    big = b"GET /metrics HTTP/1.1\r\nHost: x\r\nX-Pad: " + (b"A" * (tpu_exporter.MAX_HTTP_HEADER_BYTES + 128)) + b"\r\n\r\n"
                    s.sendall(big)
                    resp = s.recv(1024)
                self.assertIn(b"431", resp)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_direct_grpc_runtime_metric_service_no_subprocess_and_graceful_fallback(self) -> None:
        from types import SimpleNamespace
        import tpu_exporter as _te

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:0b.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",  # TPU v6e (devices_per_chip=1)
                        "driver": "vfio-pci",
                        "iommu_group": "3",
                        "chip_id": "0",
                    },
                    {
                        "bdf": "0000:00:0c.0",
                        "vendor": "0x1ae0",
                        "device": "0x0062",  # TPU v5p (devices_per_chip=1)
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                        "chip_id": "1",
                    },
                    {
                        "bdf": "0000:00:0d.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",  # TPU v5e (devices_per_chip=1)
                        "driver": "vfio-pci",
                        "iommu_group": "4",
                    },
                ],
                create_vfio_nodes=["3", "2", "4"],
            )

            created_channels: list[tuple[str, object, object]] = []
            rpc_calls: list[tuple[str, float]] = []

            class _FakeLocalConnType:
                LOCAL_TCP = "LOCAL_TCP"
                UDS = "UDS"

            class _FakeGrpc:
                LocalConnectionType = _FakeLocalConnType

                @staticmethod
                def local_channel_credentials(conn_type):
                    return ("local_creds", conn_type)

                @staticmethod
                def secure_channel(addr: str, creds, options=None):
                    created_channels.append((addr, creds, list(options or [])))
                    return SimpleNamespace(addr=addr, creds=creds, options=options)

                @staticmethod
                def insecure_channel(addr: str, options=None):
                    raise AssertionError(
                        f"must use local_channel_credentials + secure_channel, not insecure_channel({addr!r})"
                    )

            class _FakeMetricRequest:
                def __init__(self, metric_name: str):
                    self.metric_name = metric_name

            # Realistic proto3-semantics stubs matching published `tpu_metric_service.proto`:
            # - `AttrValue` uses `int_attr` / `string_attr` (oneof `attr`), NOT `int_value`/`string_value`.
            # - `Gauge` uses `as_int` / `as_double` (oneof `value`).
            # - Unset fields default to 0 / "" / 0.0 and WhichOneof returns None.
            class _ProtoAttrValue:
                __slots__ = ("string_attr", "int_attr", "_which")

                def __init__(self, *, string_attr=None, int_attr=None):
                    self.string_attr = ""
                    self.int_attr = 0
                    self._which = None
                    if string_attr is not None:
                        self.string_attr = string_attr
                        self._which = "string_attr"
                    elif int_attr is not None:
                        self.int_attr = int_attr
                        self._which = "int_attr"

                def WhichOneof(self, name: str):
                    if name == "attr":
                        return self._which
                    raise ValueError(name)

            class _ProtoAttribute:
                __slots__ = ("key", "value")

                def __init__(self, key: str, value: _ProtoAttrValue):
                    self.key = key
                    self.value = value

            class _ProtoGauge:
                __slots__ = ("as_double", "as_int", "_which")

                def __init__(self, *, as_double=None, as_int=None):
                    self.as_double = 0.0
                    self.as_int = 0
                    self._which = None
                    if as_double is not None:
                        self.as_double = float(as_double)
                        self._which = "as_double"
                    elif as_int is not None:
                        self.as_int = int(as_int)
                        self._which = "as_int"

                def WhichOneof(self, name: str):
                    if name == "value":
                        return self._which
                    raise ValueError(name)

            class _ProtoMetric:
                __slots__ = ("attribute", "gauge")

                def __init__(self, attribute: _ProtoAttribute, gauge: _ProtoGauge):
                    self.attribute = attribute
                    self.gauge = gauge

            def _make_item(chip_id, *, as_int=None, as_double=None):
                gauge = _ProtoGauge(as_int=as_int, as_double=as_double)
                if isinstance(chip_id, str):
                    val = _ProtoAttrValue(string_attr=chip_id)
                elif isinstance(chip_id, int):
                    val = _ProtoAttrValue(int_attr=chip_id)
                else:
                    val = _ProtoAttrValue()
                return _ProtoMetric(_ProtoAttribute("device_id", val), gauge)

            class _FakeStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    rpc_calls.append((req.metric_name, float(timeout or 0)))
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [
                            _make_item(0, as_int=16 * 1024**3),
                            _make_item("1", as_int=64 * 1024**3),
                            _make_item(2, as_int=8 * 1024**3),
                            _make_item(None, as_int=999),  # unset AttrValue must be ignored
                            _make_item(99),  # unset Gauge must be ignored
                        ]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [
                            _make_item(0, as_int=32 * 1024**3),
                            _make_item("1", as_int=96 * 1024**3),
                            _make_item(2, as_int=16 * 1024**3),
                        ]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item(0, as_double=72.5),
                            _make_item("1", as_double=88.0),
                            _make_item(2, as_double=25.0),
                        ]
                    elif req.metric_name == "tpu.runtime.hbm.utilization.percent":
                        items = [
                            _make_item(0, as_double=63.2),
                            _make_item("1", as_double=41.0),
                            _make_item(2, as_double=19.5),
                        ]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            fake_pb2 = SimpleNamespace(MetricRequest=_FakeMetricRequest)
            fake_pb2_grpc = SimpleNamespace(RuntimeMetricServiceStub=_FakeStub)

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_pb2_grpc,
                    },
                ),
                mock.patch.object(
                    _te,
                    "_run_tpu_info",
                    side_effect=AssertionError("must not spawn tpu-info subprocess when direct gRPC succeeds"),
                ),
            ):
                snap1 = _te.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
                snap2 = _te.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )

            self.assertTrue(snap1.tpu_info_available)
            self.assertTrue(snap2.tpu_info_available)
            # Persistent local-transport channel reused across scrapes with proxy disabled.
            self.assertEqual(
                created_channels,
                [
                    (
                        "127.0.0.1:8431",
                        ("local_creds", "LOCAL_TCP"),
                        [("grpc.enable_http_proxy", 0)],
                    )
                ],
            )
            # Non-local gRPC targets MUST be rejected before opening a channel.
            with (
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_pb2_grpc,
                    },
                ),
            ):
                ok_remote, err_remote, rows_remote = _te._query_grpc_runtime_metrics(
                    snap1.devices, addr="10.0.0.5:8431"
                )
            self.assertFalse(ok_remote)
            self.assertIn("non-local", err_remote or "")
            self.assertEqual(rows_remote, {})
            self.assertEqual(snap1.devices[0].telemetry_source, "libtpu-grpc")
            self.assertEqual(snap1.devices[0].hbm_used_bytes, 16 * 1024**3)
            self.assertAlmostEqual(snap1.devices[0].duty_cycle_percent or 0.0, 72.5)
            self.assertAlmostEqual(
                snap1.devices[0].hbm_bandwidth_utilization_percent or 0.0, 63.2
            )
            self.assertEqual(snap1.devices[1].device_id, "0x0062")
            self.assertEqual(snap1.devices[1].generation, "v5p")
            self.assertEqual(snap1.devices[1].hbm_used_bytes, 64 * 1024**3)
            self.assertEqual(snap1.devices[1].hbm_total_bytes, 96 * 1024**3)
            self.assertAlmostEqual(
                snap1.devices[1].hbm_bandwidth_utilization_percent or 0.0, 41.0
            )
            self.assertEqual(snap1.devices[2].device_id, "0x0063")
            self.assertEqual(snap1.devices[2].generation, "v5e")
            self.assertEqual(snap1.devices[2].hbm_nominal_bytes, 16 * 1024**3)
            self.assertEqual(snap1.devices[2].hbm_total_bytes, 16 * 1024**3)
            # Unset AttrValue and unset Gauge entries must not appear in runtime_utilization.
            self.assertEqual(
                sorted(rt.runtime_chip for rt in snap1.runtime_utilization),
                ["0", "1", "2"],
            )
            self.assertIn(
                "tpu.runtime.hbm.utilization.percent",
                [name for name, _ in rpc_calls],
            )

            prom = _te.format_prometheus_metrics(snap1)
            self._assert_valid_prometheus_text(prom)
            self.assertIn("freetpu_tpu_hbm_bandwidth_utilization_percent{", prom)
            self.assertIn("freetpu_tpu_runtime_hbm_bandwidth_utilization_percent{", prom)

            # When grpcio is absent, _query_grpc_runtime_metrics fails gracefully without raising.
            with mock.patch.object(_te, "_load_grpc_runtime_modules", return_value=None):
                ok_fb, err_fb, rows_fb = _te._query_grpc_runtime_metrics(snap1.devices)
            self.assertFalse(ok_fb)
            self.assertIn("unavailable", err_fb or "")
            self.assertEqual(rows_fb, {})

            # Crash-prone `tpu-info < 0.14.2` MUST NOT be imported in-process by
            # `_load_grpc_runtime_modules` (preventing import-time exporter termination).
            self.assertFalse(_te._parse_safe_tpu_info_version("0.14.1"))
            self.assertFalse(_te._parse_safe_tpu_info_version("0.14.2rc1"))
            self.assertFalse(_te._parse_safe_tpu_info_version("0.14.2.dev0"))
            self.assertTrue(_te._parse_safe_tpu_info_version("0.14.2"))
            self.assertTrue(_te._parse_safe_tpu_info_version("0.14.2.post1"))
            self.assertTrue(_te._parse_safe_tpu_info_version("0.15.0"))

            attempted_imports: list[str] = []

            def _guarded_import(name: str):
                attempted_imports.append(name)
                if name.startswith("tpu_info"):
                    raise AssertionError(f"must not import {name} in-process on tpu-info < 0.14.2")
                raise ModuleNotFoundError(name)

            with (
                mock.patch.dict(sys.modules, {"grpc": _FakeGrpc}),
                mock.patch("importlib.metadata.version", return_value="0.14.1"),
                mock.patch("importlib.import_module", side_effect=_guarded_import),
            ):
                # Ensure tpu_info.proto.* are absent from sys.modules during this check.
                sys.modules.pop("tpu_info.proto.tpu_metric_service_pb2", None)
                sys.modules.pop("tpu_info.proto.tpu_metric_service_pb2_grpc", None)
                self.assertIsNone(_te._load_grpc_runtime_modules())
            self.assertFalse(any(m.startswith("tpu_info") for m in attempted_imports))
            self.assertIn("tpu_metric_service_pb2", attempted_imports)

            # Ironwood (tpu7x, 0x0076) exposes 2 logical runtime cores per physical chip:
            # HBM is reported per core (0..7) while duty cycle is reported per physical chip
            # (0..3). Verify chip c's duty cycle maps onto cores (2*c, 2*c+1) rather than
            # misassigning chip 1's duty cycle onto core 1 of chip 0.
            iw_root = root / "ironwood_grpc"
            iw_sysfs, iw_dev, iw_proc = _make_mock_pci_tree(
                iw_root,
                devices=[
                    {
                        "bdf": f"0000:00:{4 + (i // 2):02x}.{i % 2}",
                        "vendor": "0x1ae0",
                        "device": "0x0075" if i == 7 else "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )

            class _IronwoodStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 10 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        # 4 physical chips (0..3), NOT 8 logical cores!
                        items = [
                            _make_item(0, as_double=12.5),
                            _make_item(1, as_double=37.5),
                            _make_item(2, as_double=62.5),
                            _make_item(3, as_double=87.5),
                        ]
                    elif req.metric_name == "tpu.runtime.hbm.utilization.percent":
                        items = [_make_item(c, as_double=50.0 + c) for c in range(8)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            iw_pb2_grpc = SimpleNamespace(RuntimeMetricServiceStub=_IronwoodStub)
            # In default `auto` mode on Ironwood (`tpu7x`), upstream `tpu-info` uses
            # a per-device duty-cycle path (`metrics.get_chip_usage_new`), so 4 duty
            # IDs `{0..3}` alongside 8 HBM IDs `{0..7}` is ambiguous with a partial
            # per-core reply. `auto` MUST keep them unjoined (NOT copy 4 readings
            # across 8 cores) and allow fallback to run!
            iw_auto_fallback_calls: List[str] = []

            def _failing_iw_fallback(*args, **kwargs):
                iw_auto_fallback_calls.append("cli")
                return False, "tpu-info unavailable", {}

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": iw_pb2_grpc,
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_failing_iw_fallback),
            ):
                iw_auto_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(len(iw_auto_snap.devices), 8)
            self.assertEqual(iw_auto_fallback_calls, ["cli"])
            self.assertTrue(all(d.duty_cycle_percent is None for d in iw_auto_snap.devices))
            self.assertEqual(
                iw_auto_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )
            iw_auto_prom = _te.format_prometheus_metrics(iw_auto_snap)
            self.assertNotIn("freetpu_tpu_runtime_unjoined_duty_cycle_complete", iw_auto_prom)
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_auto_snap.devices],
                [(c + 1) * 10 * 1024**3 for c in range(8)],
            )

            # With explicit `--grpc-duty-layout=per-chip`, the operator opts in to
            # per-chip expansion (`chip c -> cores 2*c, 2*c+1`) directly over gRPC
            # without spawning fallback subprocesses.
            parsed_layout_args = _te.build_arg_parser().parse_args(
                ["--grpc-duty-layout", "per-chip"]
            )
            self.assertEqual(parsed_layout_args.grpc_duty_layout, "per-chip")
            with self.assertRaises(ValueError):
                _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin=None,
                    grpc_duty_layout="bogus",
                )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": iw_pb2_grpc,
                    },
                ),
                mock.patch.object(
                    _te,
                    "_run_tpu_info",
                    side_effect=AssertionError(
                        "must not spawn fallback when explicit --grpc-duty-layout=per-chip completes over gRPC"
                    ),
                ),
            ):
                iw_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    grpc_duty_layout="per-chip",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(len(iw_snap.devices), 8)
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_snap.devices],
                [12.5, 12.5, 37.5, 37.5, 62.5, 62.5, 87.5, 87.5],
            )
            self.assertEqual(iw_snap.runtime_unjoined_duty_cycle, {})
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_snap.devices],
                [(c + 1) * 10 * 1024**3 for c in range(8)],
            )
            self.assertTrue(all(d.telemetry_source == "libtpu-grpc" for d in iw_snap.devices))

            # In `tpu_info.metrics` Python fallback on Ironwood (`V7X`), prefer
            # upstream `get_chip_usage_new` over legacy `get_chip_usage` when available.
            v7x_py_calls: List[str] = []

            def _v7x_get_chip_usage_new(chip_type, addr="localhost:8431"):
                v7x_py_calls.append(f"new:{chip_type}:{addr}")
                return [
                    SimpleNamespace(
                        device_id=c,
                        memory_usage=(c + 1) * 1024**3,
                        total_memory=96 * 1024**3,
                        duty_cycle_pct=10.0 + c,
                    )
                    for c in range(8)
                ]

            def _v7x_get_chip_usage_old(*args, **kwargs):
                raise AssertionError("must prefer get_chip_usage_new for V7X when available")

            with mock.patch.dict(
                sys.modules,
                {
                    "tpu_info.device": SimpleNamespace(TpuChip=SimpleNamespace(V7X="V7X")),
                    "tpu_info.metrics": SimpleNamespace(
                        get_chip_usage=_v7x_get_chip_usage_old,
                        get_chip_usage_new=_v7x_get_chip_usage_new,
                    ),
                },
            ):
                py_ok, py_err, py_rows = _te._query_tpu_info_python_metrics(
                    iw_snap.devices,
                    addr="127.0.0.1:8431",
                    timeout_s=1.0,
                )
            self.assertTrue(py_ok, py_err)
            self.assertEqual(v7x_py_calls, ["new:V7X:127.0.0.1:8431"])
            self.assertEqual(len(py_rows), 8)

            # When `get_chip_usage_new` fails on Ironwood (`AssertionError` because
            # 4 physical-chip duty rows != 8 HBM rows), fall back to `get_chip_usage`
            # so usable HBM telemetry is NEVER lost (keeping raw duty unjoined in
            # `auto` mode and joined in explicit `per-chip` mode).
            v7x_fb_calls: List[str] = []

            def _v7x_new_asserts(*args, **kwargs):
                v7x_fb_calls.append("new_assert")
                raise AssertionError("Metrics not found for all chips")

            def _v7x_legacy_per_chip(chip_type, addr="localhost:8431"):
                v7x_fb_calls.append(f"legacy:{chip_type}:{addr}")
                return [
                    SimpleNamespace(
                        device_id=c,
                        memory_usage=(c + 1) * 2 * 1024**3,
                        total_memory=96 * 1024**3,
                        duty_cycle_pct=12.5 + (c // 2) * 25.0,
                    )
                    for c in range(8)
                ]

            with mock.patch.dict(
                sys.modules,
                {
                    "tpu_info.device": SimpleNamespace(TpuChip=SimpleNamespace(V7X="V7X")),
                    "tpu_info.metrics": SimpleNamespace(
                        get_chip_usage=_v7x_legacy_per_chip,
                        get_chip_usage_new=_v7x_new_asserts,
                    ),
                },
            ):
                fb_ok, fb_err, fb_rows = _te._query_tpu_info_python_metrics(
                    iw_snap.devices,
                    addr="127.0.0.1:8431",
                    timeout_s=1.0,
                    grpc_duty_layout="auto",
                )
                pc_ok, pc_err, pc_rows = _te._query_tpu_info_python_metrics(
                    iw_snap.devices,
                    addr="127.0.0.1:8431",
                    timeout_s=1.0,
                    grpc_duty_layout="per-chip",
                )
            self.assertTrue(fb_ok, fb_err)
            self.assertEqual(
                v7x_fb_calls,
                ["new_assert", "legacy:V7X:127.0.0.1:8431", "legacy:V7X:127.0.0.1:8431"],
            )
            self.assertEqual(len(fb_rows), 8)
            self.assertEqual(fb_rows["7"].hbm_used_bytes, 16 * 1024**3)
            # In `auto` mode, legacy `get_chip_usage` fallback preserves HBM rows
            # ONLY and MUST NOT infer raw duty IDs from HBM `device_id`s!
            self.assertTrue(
                all(
                    r.duty_cycle_percent is None and r.unjoined_duty_cycle_percent is None
                    for r in fb_rows.values()
                )
            )
            self.assertTrue(pc_ok, pc_err)
            self.assertEqual(
                [pc_rows[str(c)].duty_cycle_percent for c in range(8)],
                [12.5, 12.5, 37.5, 37.5, 62.5, 62.5, 87.5, 87.5],
            )

            # Sidecar without PCI inventory (`devices=[]`): `_sanitize_fallback_duty_rows`
            # MUST preserve valid duty-cycle readings from the Python fallback!
            sidecar_rows = {
                "0": _te._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=8 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=64.0,
                    in_util_table=True,
                )
            }
            kept_sidecar = _te._sanitize_fallback_duty_rows(sidecar_rows, [])
            self.assertAlmostEqual(kept_sidecar["0"].duty_cycle_percent or 0.0, 64.0)

            # Ironwood per-core duty-cycle response (8 entries 0..7 matching 8 HBM cores)
            # MUST preserve 1:1 per-core readings and NEVER double/fabricate rows 8..15!
            class _IronwoodPerCoreStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 8 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=11.0 * (c + 1)) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.utilization.percent":
                        items = [_make_item(c, as_double=40.0 + c) for c in range(8)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            iw_percore_pb2_grpc = SimpleNamespace(RuntimeMetricServiceStub=_IronwoodPerCoreStub)
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": iw_percore_pb2_grpc,
                    },
                ),
            ):
                iw_pc_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(len(iw_pc_snap.runtime_utilization), 8)
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_pc_snap.devices],
                [11.0 * (c + 1) for c in range(8)],
            )

            # Ironwood per-core duty-cycle response with 8 raw IDs (0..7) where only
            # cores 0..3 have valid readings and cores 4..7 have unset/NaN gauges MUST
            # stay per-core 1:1 (never doubling 0..3 into 8 cores or fabricating 4..7!).
            class _IronwoodPartialValidPerCoreStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item(c, as_double=11.0 * (c + 1)) for c in range(4)
                        ] + [
                            _make_item(4),  # unset gauge
                            _make_item(5, as_double=float("nan")),
                            _make_item(6, as_double=-1.0),
                            _make_item(7),  # unset gauge
                        ]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodPartialValidPerCoreStub
                        ),
                    },
                ),
            ):
                iw_partial_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_partial_snap.devices],
                [11.0, 22.0, 33.0, 44.0, None, None, None, None],
            )

            # When direct gRPC reports an explicitly UNSET duty gauge for core 7
            # (even when core 7 also misses HBM, forcing stock fallback to run),
            # stock fallback returning `0.0` for that unset protobuf gauge MUST NOT
            # overwrite core 7's unknown duty with a false `0.0%` collapse reading!
            class _IronwoodOneUnsetDutyAndMissingHbmStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        # Core 7 omits HBM usage so fallback runs!
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(7)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item(c, as_double=11.0 * (c + 1)) for c in range(7)
                        ] + [_make_item(7)]  # unset protobuf gauge!
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            stock_fb_rows = {
                str(c): _te._TpuInfoRow(
                    chip_key=str(c),
                    hbm_used_bytes=(c + 1) * 4 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    duty_cycle_percent=(11.0 * (c + 1) if c < 7 else 0.0),  # protobuf default 0.0!
                    in_util_table=True,
                )
                for c in range(8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodOneUnsetDutyAndMissingHbmStub
                        ),
                    },
                ),
                mock.patch.object(
                    _te, "_run_tpu_info", return_value=(True, None, stock_fb_rows)
                ),
                mock.patch.object(
                    _te, "_query_tpu_info_python_metrics", return_value=(True, None, stock_fb_rows)
                ),
            ):
                iw_unset_fb_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(iw_unset_fb_snap.devices[7].hbm_used_bytes, 32 * 1024**3)
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_unset_fb_snap.devices],
                [11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, None],
            )

            # Ambiguous partial response (only raw IDs {0, 1} on an 8-core / 4-chip host)
            # MUST omit ambiguous duty-cycle readings instead of guessing chip vs core.
            class _IronwoodAmbiguousDutyStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(0, as_double=50.0), _make_item(1, as_double=60.0)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodAmbiguousDutyStub
                        ),
                    },
                ),
            ):
                iw_ambig_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual([d.duty_cycle_percent for d in iw_ambig_snap.devices], [None] * 8)
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_ambig_snap.devices],
                [(c + 1) * 4 * 1024**3 for c in range(8)],
            )

            # Ironwood sliced partition exposing duty-cycle IDs `{2, 3}` and HBM core
            # IDs `{4, 5, 6, 7}`: without an explicit layout flag, never guess per-chip
            # expansion across cores; keep `{2, 3}` in `runtime_unjoined_duty_cycle`
            # while preserving HBM cores `4..7` cleanly!
            class _IronwoodSlicedChips23Stub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 5 * 1024**3) for c in (4, 5, 6, 7)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in (4, 5, 6, 7)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(2, as_double=42.5), _make_item(3, as_double=84.0)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodSlicedChips23Stub
                        ),
                    },
                ),
            ):
                iw_slice_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual([d.duty_cycle_percent for d in iw_slice_snap.devices], [None] * 8)
            self.assertEqual(
                iw_slice_snap.runtime_unjoined_duty_cycle,
                {"2": 42.5, "3": 84.0},
            )
            self.assertEqual(
                sorted(rt.runtime_chip for rt in iw_slice_snap.runtime_utilization),
                ["4", "5", "6", "7"],
            )

            # Partial HBM response (`0..5`, missing cores `6..7`) alongside physical-chip
            # duty cycle (`0..3`) MUST be classified as ambiguous and omit duty cycle
            # rather than misclassifying `{0..3}` as per-core and assigning chip 1 to core 1!
            class _IronwoodPartialHbmDutyStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(6)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(6)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=20.0 * (c + 1)) for c in range(4)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodPartialHbmDutyStub
                        ),
                    },
                ),
            ):
                iw_partial_hbm_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual([d.duty_cycle_percent for d in iw_partial_hbm_snap.devices], [None] * 8)
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_partial_hbm_snap.devices[:6]],
                [(c + 1) * 4 * 1024**3 for c in range(6)],
            )

            # Partial HBM response `{0, 1, 2, 3}` alongside EQUAL duty-cycle IDs `{0, 1, 2, 3}`
            # on an 8-core / 4-chip Ironwood host is STILL ambiguous (could be physical chips
            # 0..3 rather than cores 0..3!) and MUST omit duty cycle rather than assigning
            # chip 1's duty reading to core 1 of chip 0!
            class _IronwoodEqualPartialHbmDutyStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(4)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(4)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=20.0 * (c + 1)) for c in range(4)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodEqualPartialHbmDutyStub
                        ),
                    },
                ),
            ):
                iw_eq_partial_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual([d.duty_cycle_percent for d in iw_eq_partial_snap.devices], [None] * 8)
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_eq_partial_snap.devices[:4]],
                [(c + 1) * 4 * 1024**3 for c in range(4)],
            )

            # Conclusive per-core duty-cycle response (8 distinct IDs 0..7 on a 4-chip /
            # 8-core Ironwood host) MUST keep all 8 duty readings even when HBM RPCs
            # return only 6 partial cores (0..5)!
            class _IronwoodFullPerCoreDutyPartialHbmStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in range(6)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(6)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=10.0 * (c + 1)) for c in range(8)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodFullPerCoreDutyPartialHbmStub
                        ),
                    },
                ),
            ):
                iw_full_duty_partial_hbm_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_full_duty_partial_hbm_snap.devices],
                [10.0 * (c + 1) for c in range(8)],
            )
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_full_duty_partial_hbm_snap.devices[:6]],
                [(c + 1) * 4 * 1024**3 for c in range(6)],
            )

            # Sidecar WITHOUT PCI inventory (`devices=[]`): MUST NOT default
            # `devices_per_chip=1` and misjoin 4 physical-chip Ironwood duty readings
            # `{0..3}` onto 8 logical-core HBM rows `{0..7}` (putting chip 1's duty
            # onto core 1 of chip 0)! HBM rows stay intact and duty is kept unjoined.
            self.assertIsNone(_te._infer_devices_per_chip([]))
            with (
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodStub
                        ),
                    },
                ),
            ):
                no_pci_ok, no_pci_err, no_pci_rows = _te._query_grpc_runtime_metrics(
                    [], addr="127.0.0.1:8431"
                )
            self.assertTrue(no_pci_ok, no_pci_err)
            self.assertEqual(sorted(no_pci_rows.keys(), key=int), [str(c) for c in range(8)])
            for core_idx in range(8):
                self.assertEqual(
                    no_pci_rows[str(core_idx)].hbm_used_bytes, (core_idx + 1) * 10 * 1024**3
                )
                self.assertIsNone(no_pci_rows[str(core_idx)].duty_cycle_percent)
            # Raw duty-cycle readings MUST still be preserved in the separate unjoined
            # runtime series keyed by reported ID so sidecars without PCI inventory or
            # `tpu-info` fallback never lose duty-cycle monitoring.
            empty_pci_root = root / "sidecar_no_pci"
            (empty_pci_root / "sys" / "bus" / "pci" / "devices").mkdir(parents=True)
            (empty_pci_root / "dev").mkdir(parents=True)
            (empty_pci_root / "proc").mkdir(parents=True)
            with (
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodStub
                        ),
                    },
                ),
            ):
                no_pci_snap = _te.collect_snapshot(
                    sysfs_root=empty_pci_root / "sys",
                    dev_root=empty_pci_root / "dev",
                    proc_root=empty_pci_root / "proc",
                    tpu_info_bin="tpu-info",
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=empty_pci_root / "no-shm",
                )
            self.assertTrue(no_pci_snap.tpu_info_available)
            self.assertEqual(len(no_pci_snap.runtime_utilization), 8)
            self.assertTrue(all(rt.duty_cycle_percent is None for rt in no_pci_snap.runtime_utilization))
            self.assertEqual(
                no_pci_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )
            no_pci_prom = _te.format_prometheus_metrics(no_pci_snap)
            self._assert_valid_prometheus_text(no_pci_prom)
            self.assertNotIn("freetpu_tpu_runtime_duty_cycle_percent{", no_pci_prom)
            self.assertIn(
                'freetpu_tpu_runtime_unjoined_duty_cycle_percent{runtime_device_id="0"} 12.5',
                no_pci_prom,
            )
            self.assertIn(
                'freetpu_tpu_runtime_unjoined_duty_cycle_percent{runtime_device_id="3"} 87.5',
                no_pci_prom,
            )
            self.assertNotIn("freetpu_tpu_runtime_unjoined_duty_cycle_complete", no_pci_prom)

            # Ironwood (8 PCI functions) with duty-cycle IDs `{0..3}` and NO HBM IDs:
            # MUST NOT assume physical-chip granularity and expand across all 8 cores
            # (a 4-core sliced runtime also reports per-core IDs 0..3). Keep unjoined!
            class _IronwoodDutyOnlyNoHbmStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item(0, as_double=12.5),
                            _make_item(1, as_double=37.5),
                            _make_item(2, as_double=62.5),
                            _make_item(3, as_double=87.5),
                        ]
                        return SimpleNamespace(metric=SimpleNamespace(metrics=items))
                    return SimpleNamespace(metric=SimpleNamespace(metrics=[]))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodDutyOnlyNoHbmStub
                        ),
                    },
                ),
            ):
                iw_no_hbm_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertTrue(all(d.duty_cycle_percent is None for d in iw_no_hbm_snap.devices))
            self.assertEqual(
                iw_no_hbm_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )

            # Offset Ironwood physical-chip duty IDs `{4, 5}` without HBM IDs MUST ALSO
            # stay unjoined rather than being treated as logical cores 4 & 5 just because
            # `4 >= expected_chip_count (4)`!
            class _IronwoodOffsetDutyNoHbmStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item(4, as_double=22.5),
                            _make_item(5, as_double=77.5),
                        ]
                        return SimpleNamespace(metric=SimpleNamespace(metrics=items))
                    return SimpleNamespace(metric=SimpleNamespace(metrics=[]))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodOffsetDutyNoHbmStub
                        ),
                    },
                ),
            ):
                iw_offset_no_hbm_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertTrue(all(d.duty_cycle_percent is None for d in iw_offset_no_hbm_snap.devices))
            self.assertEqual(
                iw_offset_no_hbm_snap.runtime_unjoined_duty_cycle,
                {"4": 22.5, "5": 77.5},
            )

            # Incomplete 6-function Ironwood PCI inventory (2 intact pairs + 2 orphaned
            # functions spanning 4 physical chips!): MUST NOT divide `6 // 2 = 3` and
            # conclude 4 per-chip duty IDs `{0..3}` exceed chip count! Keep unjoined!
            iw6_root = root / "ironwood_incomplete_6fn"
            iw6_bdfs = [
                "0000:00:04.0",
                "0000:00:04.1",
                "0000:00:05.0",
                "0000:00:05.1",
                "0000:00:06.0",  # orphan from chip 2
                "0000:00:07.0",  # orphan from chip 3
            ]
            iw6_sysfs, iw6_dev, iw6_proc = _make_mock_pci_tree(
                iw6_root,
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i, bdf in enumerate(iw6_bdfs)
                ],
                create_vfio_nodes=[str(i) for i in range(6)],
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodPartialHbmDutyStub
                        ),
                    },
                ),
            ):
                iw6_snap = _te.collect_snapshot(
                    sysfs_root=iw6_sysfs,
                    dev_root=iw6_dev,
                    proc_root=iw6_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw6_root / "no-shm",
                )
            self.assertIsNone(_te._verified_dual_function_chip_count(iw6_snap.devices, 2))
            self.assertEqual([d.duty_cycle_percent for d in iw6_snap.devices], [None] * 6)
            self.assertEqual(
                iw6_snap.runtime_unjoined_duty_cycle,
                {"0": 20.0, "1": 40.0, "2": 60.0, "3": 80.0},
            )

            # Partial fallback after ambiguous gRPC duty-cycle: if CLI supplies joined
            # duty for ONLY 1 device ("0"), MUST retain the raw unjoined series so the
            # remaining 3 readings do not disappear; full joined coverage clears it.
            def _partial_1row_cli(*args, **kwargs):
                rows = _te.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                    "|------|----------------------|------------|\n"
                    "| 0    | 10.00 GiB / 96.00 GiB | 12.50%    |\n"
                )
                return True, None, rows

            def _partial_4row_cli(*args, **kwargs):
                # Logical cores 0..3 cover only physical chips 0 and 1 on a
                # dual-function host (`devices_per_chip=2`), NOT chips 2 and 3!
                lines = [
                    "TPU Runtime Utilization",
                    "| Chip | HBM Usage (GiB)       | Duty cycle |",
                    "|------|-----------------------|------------|",
                ] + [
                    f"| {c}    | 10.00 GiB / 96.00 GiB | {12.5 + (c // 2) * 25.0:.2f}%     |"
                    for c in range(4)
                ]
                return True, None, _te.parse_tpu_info_output("\n".join(lines) + "\n")

            def _full_8row_cli(*args, **kwargs):
                lines = [
                    "TPU Runtime Utilization",
                    "| Chip | HBM Usage (GiB)       | Duty cycle |",
                    "|------|-----------------------|------------|",
                ] + [
                    f"| {c}    | 10.00 GiB / 96.00 GiB | {12.5 + (c // 2) * 25.0:.2f}%     |"
                    for c in range(8)
                ]
                return True, None, _te.parse_tpu_info_output("\n".join(lines) + "\n")

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodDutyOnlyNoHbmStub
                        ),
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_partial_1row_cli),
            ):
                iw_partial_fb_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(
                iw_partial_fb_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodDutyOnlyNoHbmStub
                        ),
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_partial_4row_cli),
            ):
                iw_partial4_fb_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            # Partial 4-row fallback on an 8-core Ironwood host cannot prove that
            # upstream `tpu_info` positional zipping matched duty IDs to HBM core IDs;
            # strip unverified fallback duty so no PCI device receives misattributed
            # duty and all 4 raw gRPC readings remain preserved as unjoined.
            self.assertTrue(all(d.duty_cycle_percent is None for d in iw_partial4_fb_snap.devices))
            self.assertEqual(
                iw_partial4_fb_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )

            # Partial 2-row Ironwood fallback where upstream `get_chip_usage_new`
            # positionally zipped HBM cores `{2, 3}` with chip duty `{0, 1}` MUST NOT
            # publish chip 0/1 duty onto cores 2/3, while still preserving HBM `{2, 3}`!
            def _partial_2row_cores23_cli(*args, **kwargs):
                rows = _te.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)       | Duty cycle |\n"
                    "|------|-----------------------|------------|\n"
                    "| 2    | 30.00 GiB / 96.00 GiB | 12.50%     |\n"
                    "| 3    | 40.00 GiB / 96.00 GiB | 37.50%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodDutyOnlyNoHbmStub
                        ),
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_partial_2row_cores23_cli),
            ):
                iw_partial2_fb_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(iw_partial2_fb_snap.devices[2].hbm_used_bytes, 30 * 1024**3)
            self.assertEqual(iw_partial2_fb_snap.devices[3].hbm_used_bytes, 40 * 1024**3)
            self.assertTrue(all(d.duty_cycle_percent is None for d in iw_partial2_fb_snap.devices))
            self.assertEqual(
                iw_partial2_fb_snap.runtime_unjoined_duty_cycle,
                {"0": 12.5, "1": 37.5, "2": 62.5, "3": 87.5},
            )

            # Custom telemetry wrapper (`--tpu-info-bin /path/to/custom-wrapper`) MUST
            # retain partial-core Ironwood duty-cycle rows ONLY when `--trust-tpu-info-cli-duty`
            # is explicitly set (without the flag, stock Ironwood sanitization still applies).
            custom_iw_wrapper = iw_root / "custom-wrapper.sh"
            custom_iw_wrapper.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Runtime Utilization\n"
                "| Chip | HBM Usage (GiB)       | Duty cycle |\n"
                "|------|-----------------------|------------|\n"
                "| 2    | 30.00 GiB / 96.00 GiB | 12.50%     |\n"
                "| 3    | 40.00 GiB / 96.00 GiB | 37.50%     |\n"
                "EOF\n",
                encoding="utf-8",
            )
            custom_iw_wrapper.chmod(0o755)
            with _mock_vfio_char_lstat():
                iw_custom_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin=str(custom_iw_wrapper),
                    trust_tpu_info_cli_duty=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertAlmostEqual(iw_custom_snap.devices[2].duty_cycle_percent or 0.0, 12.5)
            self.assertAlmostEqual(iw_custom_snap.devices[3].duty_cycle_percent or 0.0, 37.5)
            self.assertEqual(iw_custom_snap.devices[2].hbm_used_bytes, 30 * 1024**3)
            self.assertEqual(iw_custom_snap.devices[3].hbm_used_bytes, 40 * 1024**3)

            # Even at the minimum clamped 50ms scrape budget (`tpu_info_timeout_s=0.05`
            # or `0.01`), a configured custom CLI (first backend) MUST still be invoked
            # rather than skipped after setup consumes a fraction of a millisecond!
            min_budget_calls: List[float] = []

            def _fast_custom_cli(*, tpu_info_bin, timeout_s):
                min_budget_calls.append(timeout_s)
                rows = _te.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)       | Duty cycle |\n"
                    "|------|-----------------------|------------|\n"
                    "| 2    | 30.00 GiB / 96.00 GiB | 12.50%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_fast_custom_cli),
            ):
                min_budget_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin=str(custom_iw_wrapper),
                    tpu_info_timeout_s=0.05,
                    trust_tpu_info_cli_duty=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(len(min_budget_calls), 1)
            self.assertGreater(min_budget_calls[0], 0.0)
            self.assertTrue(min_budget_snap.tpu_info_available)
            self.assertAlmostEqual(min_budget_snap.devices[2].duty_cycle_percent or 0.0, 12.5)

            # 4-device v6e host where direct gRPC returns complete HBM + duty rows for
            # ONLY 2 devices (`0, 1`) and omits devices `2, 3`: `_has_complete_utilization`
            # MUST see missing expected runtime IDs `{2, 3}` and invoke fallback to fill them!
            v6e4_root = root / "v6e4_partial_grpc_rows"
            v6e4_sysfs, v6e4_dev, v6e4_proc = _make_mock_pci_tree(
                v6e4_root,
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )

            class _V6eTwoOfFourStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 4 * 1024**3) for c in (0, 1)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=32 * 1024**3) for c in (0, 1)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=20.0 + c * 10.0) for c in (0, 1)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            def _v6e4_fallback_cli(*args, **kwargs):
                rows = _te.parse_tpu_info_output(
                    "TPU Runtime Utilization\n"
                    "| Chip | HBM Usage (GiB)       | Duty cycle |\n"
                    "|------|-----------------------|------------|\n"
                    "| 0    | 4.00 GiB / 32.00 GiB  | 20.00%     |\n"
                    "| 1    | 8.00 GiB / 32.00 GiB  | 30.00%     |\n"
                    "| 2    | 12.00 GiB / 32.00 GiB | 40.00%     |\n"
                    "| 3    | 16.00 GiB / 32.00 GiB | 50.00%     |\n"
                )
                return True, None, rows

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_V6eTwoOfFourStub
                        ),
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_v6e4_fallback_cli),
            ):
                v6e4_snap = _te.collect_snapshot(
                    sysfs_root=v6e4_sysfs,
                    dev_root=v6e4_dev,
                    proc_root=v6e4_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=v6e4_root / "no-shm",
                )
            self.assertEqual(
                [d.duty_cycle_percent for d in v6e4_snap.devices],
                [20.0, 30.0, 40.0, 50.0],
            )
            self.assertEqual(
                [d.telemetry_source for d in v6e4_snap.devices],
                ["libtpu-grpc", "libtpu-grpc", "tpu-info", "tpu-info"],
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_IronwoodDutyOnlyNoHbmStub
                        ),
                    },
                ),
                mock.patch.object(_te, "_run_tpu_info", side_effect=_full_8row_cli),
            ):
                iw_full_fb_snap = _te.collect_snapshot(
                    sysfs_root=iw_sysfs,
                    dev_root=iw_dev,
                    proc_root=iw_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_root / "no-shm",
                )
            self.assertEqual(iw_full_fb_snap.runtime_unjoined_duty_cycle, {})

            # Malformed gRPC device IDs (Unicode superscripts like "²", huge decimal
            # strings >4300 digits, negative integers, non-numeric strings) MUST be
            # skipped safely at decode time without raising ValueError or aborting scrapes.
            for bad_id in ("²", "9" * 5000, "-1", "chip-bad", 70000, -5, True):
                self.assertIsNone(_te._parse_runtime_device_id(bad_id))

            class _MalformedIdStub:
                def __init__(self, channel):
                    self.channel = channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [
                            _make_item("²", as_int=1024),
                            _make_item("9" * 5000, as_int=2048),
                            _make_item(0, as_int=16 * 1024**3),
                        ]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [
                            _make_item("²", as_int=4096),
                            _make_item(0, as_int=32 * 1024**3),
                        ]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [
                            _make_item("²", as_double=99.0),
                            _make_item("9" * 5000, as_double=88.0),
                            _make_item(0, as_double=44.5),
                        ]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_MalformedIdStub
                        ),
                    },
                ),
            ):
                malformed_snap = _te.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertTrue(malformed_snap.tpu_info_available)
            self.assertEqual([rt.runtime_chip for rt in malformed_snap.runtime_utilization], ["0"])
            self.assertEqual(malformed_snap.devices[0].hbm_used_bytes, 16 * 1024**3)
            self.assertAlmostEqual(malformed_snap.devices[0].duty_cycle_percent or 0.0, 44.5)
            self._assert_valid_prometheus_text(_te.format_prometheus_metrics(malformed_snap))

            self.assertEqual(iw_snap.devices[0].device_id, "0x0076")
            self.assertEqual(iw_snap.devices[7].device_id, "0x0075")
            self.assertEqual(iw_snap.devices[7].generation, "tpu7x")
            self.assertEqual(iw_snap.devices[7].hbm_nominal_bytes, 96 * 1024**3)

            # Ironwood host where sibling PCI functions share a physical sysfs `chip_id`
            # (`0, 0, 1, 1, 2, 2, 3, 3`): without `--chip-id-map`, shared IDs stay
            # safely ambiguous/unmapped; WITH explicit per-BDF `--chip-id-map` core IDs
            # (`0..7`), explicit mappings override the shared sysfs ID before duplicate
            # detection so every core's HBM and duty cycle attaches cleanly!
            iw_shared_root = root / "ironwood_shared_sysfs_chip_id"
            iw_shared_sysfs, iw_shared_dev, iw_shared_proc = _make_mock_pci_tree(
                iw_shared_root,
                devices=[
                    {
                        "bdf": f"0000:00:{4 + (i // 2):02x}.{i % 2}",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i // 2),  # shared physical chip_id per sibling pair!
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )
            iw_explicit_map = {
                f"0000:00:{4 + (i // 2):02x}.{i % 2}": str(i) for i in range(8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": iw_percore_pb2_grpc,
                    },
                ),
            ):
                iw_shared_unmapped = _te.collect_snapshot(
                    sysfs_root=iw_shared_sysfs,
                    dev_root=iw_shared_dev,
                    proc_root=iw_shared_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_shared_root / "no-shm",
                )
                iw_shared_mapped = _te.collect_snapshot(
                    sysfs_root=iw_shared_sysfs,
                    dev_root=iw_shared_dev,
                    proc_root=iw_shared_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=iw_explicit_map,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_shared_root / "no-shm",
                )
                # Partial `--chip-id-map` covering ONLY one function of physical chip 1
                # (`0000:00:05.0 -> "2"`) MUST NOT let unmapped sibling `0000:00:05.1`
                # inherit physical sysfs `chip_id="1"` as logical core `"1"`.
                iw_shared_partial = _te.collect_snapshot(
                    sysfs_root=iw_shared_sysfs,
                    dev_root=iw_shared_dev,
                    proc_root=iw_shared_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map={"0000:00:05.0": "2"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=iw_shared_root / "no-shm",
                )
            # Without --chip-id-map, shared sysfs chip_id stays safely unmapped.
            self.assertTrue(all(d.hbm_used_bytes is None for d in iw_shared_unmapped.devices))
            self.assertTrue(all(d.runtime_chip_id is None for d in iw_shared_unmapped.devices))
            # With explicit per-BDF --chip-id-map, all 8 cores attach to their exact PCI BDFs!
            self.assertEqual(
                [d.runtime_chip_id for d in iw_shared_mapped.devices],
                [str(i) for i in range(8)],
            )
            self.assertEqual(
                [d.hbm_used_bytes for d in iw_shared_mapped.devices],
                [(i + 1) * 8 * 1024**3 for i in range(8)],
            )
            self.assertEqual(
                [d.duty_cycle_percent for d in iw_shared_mapped.devices],
                [11.0 * (i + 1) for i in range(8)],
            )
            partial_by_bdf = {d.pci_bdf: d for d in iw_shared_partial.devices}
            self.assertEqual(partial_by_bdf["0000:00:05.0"].runtime_chip_id, "2")
            self.assertEqual(partial_by_bdf["0000:00:05.0"].hbm_used_bytes, 3 * 8 * 1024**3)
            self.assertEqual(partial_by_bdf["0000:00:05.0"].duty_cycle_percent, 33.0)
            for bdf, dev in partial_by_bdf.items():
                if bdf != "0000:00:05.0":
                    self.assertIsNone(dev.runtime_chip_id, f"{bdf} must not inherit physical chip_id")
                    self.assertIsNone(dev.hbm_used_bytes, f"{bdf} must not join HBM without core ID")
                    self.assertIsNone(dev.duty_cycle_percent, f"{bdf} must not join duty without core ID")
            partial_rt_by_id = {u.runtime_chip: u for u in iw_shared_partial.runtime_utilization}
            self.assertEqual(partial_rt_by_id["2"].mapped_pci_bdf, "0000:00:05.0")
            self.assertIsNone(partial_rt_by_id["1"].mapped_pci_bdf)

            # Custom `--tpu-info-bin` specified by bare name (without `/`) MUST invoke
            # that configured executable via PATH instead of taking the default gRPC shortcut.
            custom_rows = _te.parse_tpu_info_output(
                "TPU Runtime Utilization\n"
                "| Chip | HBM Usage (GiB)      | Duty cycle |\n"
                "|------|----------------------|------------|\n"
                "| 0    | 5.00 GiB / 32.00 GiB | 33.00%     |\n"
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_pb2_grpc,
                    },
                ),
                mock.patch.object(
                    _te, "_run_tpu_info", return_value=(True, None, custom_rows)
                ) as mock_custom_cli,
            ):
                custom_snap = _te.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="my-tpu-info-wrapper",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(mock_custom_cli.call_count, 1)
            self.assertEqual(mock_custom_cli.call_args.kwargs["tpu_info_bin"], "my-tpu-info-wrapper")
            self.assertEqual(custom_snap.devices[0].hbm_used_bytes, 5 * 1024**3)
            self.assertAlmostEqual(custom_snap.devices[0].duty_cycle_percent or 0.0, 33.0)

            # Ironwood 4-chip VM (8 exposed PCI functions across 0x0076/0x0075) without
            # runtime totals MUST report 96 GiB per chiplet PCI row = 768 GiB aggregate
            # (not 8 * 192 GiB = 1,536 GiB).
            iw_inv_root = root / "ironwood_inventory"
            iw_inv_sysfs, iw_inv_dev, iw_inv_proc = _make_mock_pci_tree(
                iw_inv_root,
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076" if i < 6 else "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )
            with _mock_vfio_char_lstat():
                iw_inv_snap = _te.collect_snapshot(
                    sysfs_root=iw_inv_sysfs,
                    dev_root=iw_inv_dev,
                    proc_root=iw_inv_proc,
                    tpu_info_bin=None,
                    shm_root=iw_inv_root / "no-shm",
                )
            self.assertEqual(len(iw_inv_snap.devices), 8)
            self.assertEqual(
                [d.hbm_total_bytes for d in iw_inv_snap.devices],
                [96 * 1024**3] * 8,
            )
            self.assertEqual(
                sum(d.hbm_total_bytes or 0 for d in iw_inv_snap.devices),
                768 * 1024**3,
            )

            # Multi-chip host WITHOUT sysfs `chip_id` or `--chip-id-map`:
            # 1) Direct gRPC MUST NOT spawn a redundant `tpu-info` CLI subprocess solely
            #    to guess VFIO mappings, and MUST keep runtime ordinals unmapped.
            # 2) Even when `tpu-info` CLI runs and prints a `TPU Process Monitor` table
            #    with guessed `/dev/vfio/<runtime_id>` paths, runtime metrics MUST stay
            #    unmapped (`pci_bdf="unmapped"`) unless sysfs `chip_id` or `--chip-id-map`
            #    authoritatively establishes PCI identity!
            nomap_root = root / "authoritative_mapping_only"
            nomap_sysfs, nomap_dev, nomap_proc = _make_mock_pci_tree(
                nomap_root,
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                    },
                ],
                create_vfio_nodes=["0", "2"],
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(_te._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_pb2_grpc,
                    },
                ),
                mock.patch.object(
                    _te,
                    "_run_tpu_info",
                    side_effect=AssertionError("must not spawn CLI when direct gRPC succeeded"),
                ),
            ):
                unmapped_grpc_snap = _te.collect_snapshot(
                    sysfs_root=nomap_sysfs,
                    dev_root=nomap_dev,
                    proc_root=nomap_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=nomap_root / "no-shm",
                )
            self.assertTrue(unmapped_grpc_snap.tpu_info_available)
            self.assertTrue(all(d.hbm_used_bytes is None for d in unmapped_grpc_snap.devices))
            self.assertTrue(all(d.duty_cycle_percent is None for d in unmapped_grpc_snap.devices))
            self.assertEqual(len(unmapped_grpc_snap.runtime_utilization), 3)
            self.assertTrue(all(rt.mapped_pci_bdf is None for rt in unmapped_grpc_snap.runtime_utilization))

            # Even when `tpu-info` CLI Process Monitor prints guessed `/dev/vfio/0` and
            # `/dev/vfio/2` alongside Device IDs 0 and 1, do NOT attach runtime metrics
            # to PCI devices without authoritative sysfs `chip_id` or `--chip-id-map`.
            cli_pm_script = nomap_root / "mock-tpu-info-pm.sh"
            cli_pm_script.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 15.00 GiB / 32.00 GiB     | [|||||.....] 46.9% | [||........] 20.0% | [|||||||...] 70.0%    |\n"
                "| 1         | 20.00 GiB / 32.00 GiB     | [||||||....] 62.5% | [||||......] 40.0% | [||||||||..] 80.0%    |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "\n"
                "TPU Process Monitor\n"
                "+-----------+-------------------------+------+--------------+-------------------+\n"
                "| Device ID | Device Path / VFIO Path | PID  | Process Name | Memory Allocation |\n"
                "+-----------+-------------------------+------+--------------+-------------------+\n"
                "| 0         | /dev/vfio/0             | 4242 | python3      | 15.00 GiB         |\n"
                "| 1         | /dev/vfio/2             | 4242 | python3      | 20.00 GiB         |\n"
                "+-----------+-------------------------+------+--------------+-------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            cli_pm_script.chmod(0o755)
            with _mock_vfio_char_lstat():
                pm_unmapped_snap = _te.collect_snapshot(
                    sysfs_root=nomap_sysfs,
                    dev_root=nomap_dev,
                    proc_root=nomap_proc,
                    tpu_info_bin=str(cli_pm_script),
                    shm_root=nomap_root / "no-shm",
                )
            self.assertTrue(pm_unmapped_snap.tpu_info_available)
            self.assertTrue(all(d.hbm_used_bytes is None for d in pm_unmapped_snap.devices))
            self.assertTrue(all(d.duty_cycle_percent is None for d in pm_unmapped_snap.devices))
            self.assertEqual(len(pm_unmapped_snap.runtime_utilization), 2)
            self.assertTrue(all(rt.mapped_pci_bdf is None for rt in pm_unmapped_snap.runtime_utilization))

    def test_shm_seqlock_mmap_reader_including_torn_read_retry(self) -> None:
        import struct
        import time

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shm_root = root / "shm"
            shm_root.mkdir(parents=True, exist_ok=True)
            os.chmod(shm_root, 0o750)
            self.assertEqual(tpu_exporter.DEFAULT_SHM_ROOT, Path("/run/freetpu-metrics"))
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:0b.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "3",
                    }
                ],
                create_vfio_nodes=["3"],
            )

            now_ns = time.time_ns()
            self.assertEqual(struct.pack("<I", tpu_exporter.FREETPU_SHM_MAGIC), b"FTPU")
            shm_header = (EXPORTER_DIR / "freetpu_metrics_shm.h").read_text(encoding="utf-8")
            self.assertIn("0x55505446u", shm_header)
            self.assertIn("mode 0600", shm_header)
            self.assertIn("mode 0640", shm_header)
            shm_file = shm_root / "freetpu_metrics_0000:00:0b.0"
            payload = struct.pack(
                "<IIQQQQQQ",
                tpu_exporter.FREETPU_SHM_MAGIC,
                tpu_exporter.FREETPU_SHM_VERSION,
                4,  # even seq
                32 * 1024**3,  # hbm_allocated_bytes
                18 * 1024**3,  # hbm_used_bytes
                987654321,  # mxu_active_cycles
                104857600,  # dma_bytes_transferred
                now_ns,  # fresh publisher heartbeat timestamp_ns
            )
            shm_file.write_bytes(payload)
            os.chmod(shm_file, 0o600)

            with _mock_vfio_char_lstat():
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                    shm_root=shm_root,
                )
            d = snap.devices[0]
            self.assertEqual(d.telemetry_source, "libopentpu-shm")
            self.assertEqual(d.hbm_used_bytes, 18 * 1024**3)
            self.assertEqual(d.hbm_total_bytes, 32 * 1024**3)
            self.assertEqual(d.mxu_active_cycles, 987654321)
            self.assertEqual(d.dma_bytes_transferred, 104857600)
            prom = tpu_exporter.format_prometheus_metrics(snap)
            self._assert_valid_prometheus_text(prom)
            self.assertIn("freetpu_tpu_shm_hbm_allocated_bytes{", prom)
            # Monotonic SHM counters MUST use stable PCI labels (no scan-order `chip`
            # label) so losing a lower-index TPU never resets surviving counter series.
            self.assertIn(
                'freetpu_tpu_mxu_active_cycles_total{pci_bdf="0000:00:0b.0",device_id="0x006f",generation="v6e"} 987654321',
                prom,
            )
            self.assertIn(
                'freetpu_tpu_dma_bytes_transferred_total{pci_bdf="0000:00:0b.0",device_id="0x006f",generation="v6e"} 104857600',
                prom,
            )
            for ln in prom.splitlines():
                if ln.startswith(
                    ("freetpu_tpu_mxu_active_cycles_total", "freetpu_tpu_dma_bytes_transferred_total")
                ):
                    self.assertNotIn('chip="', ln)

            # When an inventory-only `tpu-info` row or duty-cycle-only runtime sample omits
            # HBM usage on a device with known HBM capacity (32 GiB nominal v6e), SHM supplies
            # `hbm_used_bytes` (29 GiB) while PRESERVING known device `hbm_total_bytes` (32 GiB)
            # and exposing the 30 GiB pool capacity via `freetpu_tpu_shm_hbm_allocated_bytes`.
            shm_file.write_bytes(
                struct.pack(
                    "<IIQQQQQQ",
                    tpu_exporter.FREETPU_SHM_MAGIC,
                    tpu_exporter.FREETPU_SHM_VERSION,
                    6,
                    30 * 1024**3,  # hbm_allocated_bytes (30 GiB pool)
                    29 * 1024**3,  # hbm_used_bytes (29 GiB -> 90.625% of 32 GiB device)
                    987654321,
                    104857600,
                    now_ns,
                )
            )
            inv_cli = root / "mock-inventory-only-tpu-info.sh"
            inv_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Chips\n"
                "| Chip        | Type         | Devices | PID  |\n"
                "|-------------|--------------|---------|------|\n"
                "| /dev/vfio/3 | TPU v6e chip | 1       | None |\n"
                "TPU Runtime Utilization\n"
                "| Chip | HBM Usage (GiB) | Duty cycle |\n"
                "|------|-----------------|------------|\n"
                "| 0    | N/A             | 45.00%     |\n"
                "EOF\n",
                encoding="utf-8",
            )
            inv_cli.chmod(0o755)
            with _mock_vfio_char_lstat():
                inv_shm_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=str(inv_cli),
                    chip_id_map={"0000:00:0b.0": "0"},
                    shm_root=shm_root,
                )
            d_inv = inv_shm_snap.devices[0]
            self.assertEqual(d_inv.telemetry_source, "tpu-info")
            self.assertAlmostEqual(d_inv.duty_cycle_percent or 0.0, 45.0)
            self.assertEqual(d_inv.hbm_used_bytes, 29 * 1024**3)
            self.assertEqual(d_inv.hbm_total_bytes, 32 * 1024**3)
            self.assertEqual(d_inv.shm_hbm_allocated_bytes, 30 * 1024**3)

            # When runtime supplies a 32 GiB device HBM total WITHOUT HBM usage,
            # SHM usage (29 GiB from a smaller 30 GiB pool) MUST preserve the
            # known 32 GiB device total (ratio 90.6% < 95%, avoiding false OOM
            # alerts) and expose the 30 GiB pool via `shm_hbm_allocated_bytes`.
            total_only_row = tpu_exporter._TpuInfoRow(
                chip_key="0",
                hbm_used_bytes=None,
                hbm_total_bytes=32 * 1024**3,
                duty_cycle_percent=50.0,
                in_util_table=True,
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, {"0": total_only_row}),
                ),
            ):
                total_only_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    chip_id_map={"0000:00:0b.0": "0"},
                    shm_root=shm_root,
                )
            d_tot = total_only_snap.devices[0]
            self.assertEqual(d_tot.hbm_used_bytes, 29 * 1024**3)
            self.assertEqual(d_tot.hbm_total_bytes, 32 * 1024**3)
            self.assertEqual(d_tot.shm_hbm_allocated_bytes, 30 * 1024**3)
            self.assertLess(d_tot.hbm_used_bytes / d_tot.hbm_total_bytes, 0.95)

            # When device capacity is genuinely unknown (`hbm_total_bytes is None`),
            # SHM pool capacity fills `hbm_total_bytes` cleanly.
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter.TPU_PCI_DEVICES, {"0x006f": ("v6e", "TPU v6e", 0)}),
            ):
                unk_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                    shm_root=shm_root,
                )
            self.assertEqual(unk_snap.devices[0].hbm_used_bytes, 29 * 1024**3)
            self.assertEqual(unk_snap.devices[0].hbm_total_bytes, 30 * 1024**3)
            self.assertEqual(unk_snap.devices[0].shm_hbm_allocated_bytes, 30 * 1024**3)

            # Restore original payload for subsequent SHM security/torn-read tests.
            shm_file.write_bytes(payload)
            os.chmod(shm_file, 0o600)

            # Security checks: reject untrusted owner UID, group/world-writable modes,
            # symlinks, and world-writable directories without sticky bit.
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics(
                    "0000:00:0b.0",
                    shm_root=shm_root,
                    trusted_uids=[os.geteuid() + 1],
                )
            )
            os.chmod(shm_file, 0o660)
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=shm_root)
            )
            os.chmod(shm_file, 0o666)
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=shm_root)
            )
            os.chmod(shm_file, 0o600)

            sym_shm = shm_root / "freetpu_metrics_0000:00:0c.0"
            os.symlink(shm_file, sym_shm)
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics("0000:00:0c.0", shm_root=shm_root)
            )

            # Any group-writable or world-writable directory (including sticky 0o1777 like
            # shared `/dev/shm`), symlinked SHM directory, or untrusted-UID directory MUST
            # be rejected so unrelated local users cannot squat on predictable filenames.
            unsafe_dir = root / "unsafe_shm_dir"
            unsafe_dir.mkdir(parents=True, exist_ok=True)
            (unsafe_dir / "freetpu_metrics_0000:00:0b.0").write_bytes(payload)
            os.chmod(unsafe_dir / "freetpu_metrics_0000:00:0b.0", 0o600)
            try:
                for bad_mode in (0o777, 0o1777, 0o770):
                    os.chmod(unsafe_dir, bad_mode)
                    self.assertIsNone(
                        tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=unsafe_dir),
                        f"Expected mode {oct(bad_mode)} SHM dir to be rejected",
                    )
            finally:
                os.chmod(unsafe_dir, 0o700)

            sym_dir = root / "shm_dir_symlink"
            os.symlink(shm_root, sym_dir)
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=sym_dir)
            )
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics(
                    "0000:00:0b.0",
                    shm_root=shm_root,
                    trusted_uids=[os.geteuid() + 1],
                )
            )

            # Concurrent truncation during pread fails closed cleanly (no SIGBUS).
            orig_pread = os.pread
            pread_calls = {"n": 0}

            def _truncating_pread(fd: int, n: int, offset: int) -> bytes:
                pread_calls["n"] += 1
                if pread_calls["n"] == 2:
                    return b""  # simulated truncation between header and payload
                return orig_pread(fd, n, offset)

            with mock.patch.object(os, "pread", side_effect=_truncating_pread):
                self.assertIsNone(
                    tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=shm_root)
                )

            # Torn read on attempt 1 (seq1=4, seq2=6) must retry and succeed on attempt 2 (seq=6).
            seq_reads = iter([(6,), (4,)])
            orig_seq_struct = tpu_exporter._SHM_SEQ_STRUCT

            class _SeqProxy:
                size = orig_seq_struct.size

                def unpack_from(self, buf, offset=0):
                    try:
                        return next(seq_reads)
                    except StopIteration:
                        return orig_seq_struct.unpack_from(buf, offset)

            with mock.patch.object(tpu_exporter, "_SHM_SEQ_STRUCT", _SeqProxy()):
                res_torn = tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=shm_root)
            self.assertIsNotNone(res_torn)
            assert res_torn is not None
            self.assertEqual(res_torn.hbm_used_bytes, 18 * 1024**3)

            # Freshness/expiry checks: stale sample after publisher exit MUST be omitted
            # so crashed workloads cannot pin HBM OOM alerts indefinitely.
            stale_ts = now_ns - 60 * 1_000_000_000
            shm_file.write_bytes(
                struct.pack(
                    "<IIQQQQQQ",
                    tpu_exporter.FREETPU_SHM_MAGIC,
                    tpu_exporter.FREETPU_SHM_VERSION,
                    8,
                    32 * 1024**3,
                    31 * 1024**3,  # high HBM that would trigger OOM if not expired
                    987654321,
                    104857600,
                    stale_ts,
                )
            )
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics(
                    "0000:00:0b.0", shm_root=shm_root, max_age_s=30.0, now_ns=now_ns
                )
            )
            with _mock_vfio_char_lstat():
                stale_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                    shm_root=shm_root,
                    shm_max_age_s=30.0,
                )
            self.assertIsNone(stale_snap.devices[0].hbm_used_bytes)
            self.assertEqual(stale_snap.devices[0].telemetry_source, "sysfs-fallback")

            # Custom max_age_s=120 accepts 60s-old sample while rejecting 180s-old sample.
            res_ttl = tpu_exporter.read_shm_seqlock_metrics(
                "0000:00:0b.0", shm_root=shm_root, max_age_s=120.0, now_ns=now_ns
            )
            self.assertIsNotNone(res_ttl)
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics(
                    "0000:00:0b.0",
                    shm_root=shm_root,
                    max_age_s=120.0,
                    now_ns=now_ns + 121 * 1_000_000_000,
                )
            )

            # Verify the C/C++ SHM header documents crash-safe GCC/Clang-compatible atomic
            # operations against the plain `uint64_t seq` ABI field (never blind +1 increments
            # or C11 `atomic_fetch_add(&s->seq, 1)`).
            shm_hdr_path = Path(__file__).resolve().parent / "freetpu_metrics_shm.h"
            shm_hdr_text = shm_hdr_path.read_text(encoding="utf-8")
            self.assertIsNone(re.search(r"(?<!_)atomic_fetch_add\(", shm_hdr_text))
            self.assertNotIn("__atomic_fetch_add(&s->seq", shm_hdr_text)
            self.assertIn("__atomic_load_n(&s->seq", shm_hdr_text)
            self.assertIn("(cur + 1u) | 1u", shm_hdr_text)
            self.assertIn("__atomic_store_n(&s->seq, dirty + 1u, __ATOMIC_RELEASE)", shm_hdr_text)
            self.assertIn("freetpu_shm_metrics_v1_publish", shm_hdr_text)
            self.assertIn('FREETPU_METRICS_SHM_DEFAULT_DIR', shm_hdr_text)
            self.assertIn('"/run/freetpu-metrics"', shm_hdr_text)

            # Missing heartbeat (timestamp_ns=0) and far-future timestamps fail closed.
            for bad_ts in (0, now_ns + 3600 * 1_000_000_000):
                shm_file.write_bytes(
                    struct.pack(
                        "<IIQQQQQQ",
                        tpu_exporter.FREETPU_SHM_MAGIC,
                        tpu_exporter.FREETPU_SHM_VERSION,
                        10,
                        32 * 1024**3,
                        18 * 1024**3,
                        1,
                        2,
                        bad_ts,
                    )
                )
                self.assertIsNone(
                    tpu_exporter.read_shm_seqlock_metrics(
                        "0000:00:0b.0", shm_root=shm_root, now_ns=now_ns
                    )
                )

            # Persistent odd seq (crashed writer) must fail closed within max_retries.
            shm_file.write_bytes(
                struct.pack(
                    "<IIQQQQQQ",
                    tpu_exporter.FREETPU_SHM_MAGIC,
                    tpu_exporter.FREETPU_SHM_VERSION,
                    5,  # odd = write in progress
                    32 * 1024**3,
                    18 * 1024**3,
                    1,
                    2,
                    now_ns,
                )
            )
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics(
                    "0000:00:0b.0", shm_root=shm_root, max_retries=4
                )
            )

            # Bad magic must fail closed.
            shm_file.write_bytes(
                struct.pack("<IIQQQQQQ", 0xDEADBEEF, 1, 2, 0, 0, 0, 0, now_ns)
            )
            self.assertIsNone(
                tpu_exporter.read_shm_seqlock_metrics("0000:00:0b.0", shm_root=shm_root)
            )

    def test_sysfs_pcie_aer_counters_gcp_preemption_and_alerts_yaml(self) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": "0000:00:0b.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "3",
                    },
                    {
                        "bdf": "0000:80:00.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "5",
                    },
                ],
                create_vfio_nodes=["3", "5"],
            )
            # Linux sysfs key-value format with TOTAL_ERR_* on chip 0, plain integer on chip 1.
            pci0 = sysfs_root / "bus" / "pci" / "devices" / "0000:00:0b.0"
            (pci0 / "aer_dev_correctable").write_text(
                "RxErr 2\nBadTLP 1\nTOTAL_ERR_COR 3\n", encoding="utf-8"
            )
            (pci0 / "aer_dev_fatal").write_text(
                "DLP 0\nTLP 1\nTOTAL_ERR_FATAL 1\n", encoding="utf-8"
            )
            pci1 = sysfs_root / "bus" / "pci" / "devices" / "0000:80:00.0"
            (pci1 / "aer_dev_correctable").write_text("0\n", encoding="utf-8")
            (pci1 / "aer_dev_fatal").write_text("0\n", encoding="utf-8")

            # Local mock GCP metadata server checking `Metadata-Flavor: Google`.
            preempt_state = {"val": "TRUE"}

            class _MetaHandler(BaseHTTPRequestHandler):
                def log_message(self, format, *args):  # noqa: A002
                    pass

                def do_GET(self):  # noqa: N802
                    if self.headers.get("Metadata-Flavor") != "Google":
                        self.send_response(403)
                        self.end_headers()
                        return
                    body = preempt_state["val"].encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            meta_srv = ThreadingHTTPServer(("127.0.0.1", 0), _MetaHandler)
            meta_t = threading.Thread(target=meta_srv.serve_forever, daemon=True)
            meta_t.start()
            try:
                meta_url = f"http://127.0.0.1:{meta_srv.server_address[1]}/computeMetadata/v1/instance/preempted"
                with _mock_vfio_char_lstat():
                    snap = tpu_exporter.collect_snapshot(
                        sysfs_root=sysfs_root,
                        dev_root=dev_root,
                        proc_root=proc_root,
                        tpu_info_bin=None,
                        shm_root=root / "no-shm",
                        gcp_metadata_preemption=True,
                        gcp_metadata_url=meta_url,
                        gcp_metadata_timeout_s=1.0,
                    )
                self.assertEqual(snap.devices[0].aer_correctable_total, 3)
                self.assertEqual(snap.devices[0].aer_fatal_total, 1)
                self.assertEqual(snap.devices[1].aer_correctable_total, 0)
                self.assertEqual(snap.devices[1].aer_fatal_total, 0)
                self.assertEqual(snap.gcp_preempted_status, 1)

                prom = tpu_exporter.format_prometheus_metrics(snap)
                self._assert_valid_prometheus_text(prom)
                # AER counters MUST use stable hardware PCI labels (no scan-order `chip`
                # label) so losing a lower-index TPU never resets surviving series identity.
                self.assertIn(
                    'freetpu_pcie_aer_correctable_total{pci_bdf="0000:00:0b.0",device_id="0x006f",generation="v6e"} 3',
                    prom,
                )
                self.assertIn(
                    'freetpu_pcie_aer_fatal_total{pci_bdf="0000:00:0b.0",device_id="0x006f",generation="v6e"} 1',
                    prom,
                )
                self.assertIn(
                    'freetpu_pcie_aer_fatal_total{pci_bdf="0000:80:00.0",device_id="0x006f",generation="v6e"} 0',
                    prom,
                )
                for ln in prom.splitlines():
                    if ln.startswith("freetpu_pcie_aer_"):
                        self.assertNotIn('chip="', ln)
                self.assertIn("gcp_metadata_preempted_status 1", prom)

                # Simulate lower-index TPU `0000:00:0b.0` disappearing and `0000:80:00.0`
                # recording a fatal AER fault: `0000:80:00.0` shifts from chip_index 1->0,
                # yet its `freetpu_pcie_aer_fatal_total` label set MUST remain identical!
                shifted_root = root / "aer_shifted"
                sh_sysfs, sh_dev, sh_proc = _make_mock_pci_tree(
                    shifted_root,
                    devices=[
                        {
                            "bdf": "0000:80:00.0",
                            "vendor": "0x1ae0",
                            "device": "0x006f",
                            "driver": "vfio-pci",
                            "iommu_group": "5",
                        }
                    ],
                    create_vfio_nodes=["5"],
                )
                (sh_sysfs / "bus/pci/devices/0000:80:00.0/aer_dev_fatal").write_text(
                    "DLP 1\nTOTAL_ERR_FATAL 1\n", encoding="utf-8"
                )
                with _mock_vfio_char_lstat():
                    sh_snap = tpu_exporter.collect_snapshot(
                        sysfs_root=sh_sysfs,
                        dev_root=sh_dev,
                        proc_root=sh_proc,
                        tpu_info_bin=None,
                        shm_root=root / "no-shm",
                    )
                self.assertEqual(sh_snap.devices[0].chip_index, 0)
                sh_prom = tpu_exporter.format_prometheus_metrics(sh_snap)
                self._assert_valid_prometheus_text(sh_prom)
                self.assertIn(
                    'freetpu_pcie_aer_fatal_total{pci_bdf="0000:80:00.0",device_id="0x006f",generation="v6e"} 1',
                    sh_prom,
                )
            finally:
                meta_srv.shutdown()
                meta_srv.server_close()
                meta_t.join(timeout=2.0)

            # Scheme-less / malformed --gcp-metadata-url must degrade gracefully to None
            # without aborting snapshot collection or dropping PCI/VFIO metrics.
            with _mock_vfio_char_lstat():
                bad_url_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin=None,
                    shm_root=root / "no-shm",
                    gcp_metadata_preemption=True,
                    gcp_metadata_url="metadata.google.internal/computeMetadata/v1/instance/preempted",
                    gcp_metadata_timeout_s=0.5,
                )
            self.assertIsNone(bad_url_snap.gcp_preempted_status)
            self.assertEqual(len(bad_url_snap.devices), 2)
            self.assertEqual(bad_url_snap.devices[0].aer_correctable_total, 3)

            # Built-in GCP metadata endpoints (`metadata.google.internal` and
            # `169.254.169.254`) MUST bypass HTTP proxies via ProxyHandler({}).
            for direct_url in (
                tpu_exporter.DEFAULT_GCP_METADATA_PREEMPTED_URL,
                "http://169.254.169.254/computeMetadata/v1/instance/preempted",
            ):
                captured_handlers = []

                class _FakeResp:
                    def __enter__(self):
                        return self

                    def __exit__(self, *exc):
                        return False

                    def read(self, n=-1):
                        del n
                        return b"TRUE"

                class _FakeOpener:
                    def open(self, req, timeout=None):
                        del timeout
                        self.req = req
                        return _FakeResp()

                def _fake_build_opener(*handlers):
                    captured_handlers.extend(handlers)
                    return _FakeOpener()

                with (
                    mock.patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9"}),
                    mock.patch.object(urllib.request, "build_opener", side_effect=_fake_build_opener),
                    mock.patch.object(
                        urllib.request,
                        "urlopen",
                        side_effect=AssertionError("must bypass proxy via ProxyHandler({}) for built-in metadata host"),
                    ),
                ):
                    status = tpu_exporter.query_gcp_preemption_status(direct_url, timeout_s=0.5)
                self.assertEqual(status, 1)
                self.assertEqual(len(captured_handlers), 1)
                self.assertIsInstance(captured_handlers[0], urllib.request.ProxyHandler)
                self.assertEqual(captured_handlers[0].proxies, {})

            # HTTP protocol errors (e.g. BadStatusLine / IncompleteRead from a malformed
            # metadata reply) MUST return None for the preemption gauge and never abort
            # the rest of the TPU scrape!
            import http.client

            for proto_exc in (
                http.client.BadStatusLine("HTTP/1.1"),
                http.client.IncompleteRead(b"tru"),
            ):
                with mock.patch.object(urllib.request, "urlopen", side_effect=proto_exc):
                    self.assertIsNone(
                        tpu_exporter.query_gcp_preemption_status(
                            "http://127.0.0.1:1/preempted", timeout_s=0.5
                        )
                    )
                with (
                    _mock_vfio_char_lstat(),
                    mock.patch.object(urllib.request, "urlopen", side_effect=proto_exc),
                ):
                    proto_snap = tpu_exporter.collect_snapshot(
                        sysfs_root=sysfs_root,
                        dev_root=dev_root,
                        proc_root=proc_root,
                        tpu_info_bin=None,
                        shm_root=root / "no-shm",
                        gcp_metadata_preemption=True,
                        gcp_metadata_url="http://127.0.0.1:1/preempted",
                    )
                self.assertIsNone(proto_snap.gcp_preempted_status)
                self.assertEqual(len(proto_snap.devices), 2)

            alerts_path = EXPORTER_DIR / "prometheus-alerts.yml"
            self.assertTrue(alerts_path.is_file())
            alerts_text = alerts_path.read_text(encoding="utf-8")
            for rule_name in (
                "TpuHbmOOMWarning",
                "TpuMxuDutyCycleCollapse",
                "TpuUnjoinedDutyCycleLow",
                "TpuPcieAerFault",
                "GcpSpotPreemption",
            ):
                self.assertIn(rule_name, alerts_text)
            # Runtime fallback branches must restrict to unmapped chips to avoid duplicate alerts.
            self.assertIn('freetpu_tpu_runtime_hbm_used_bytes{pci_bdf="unmapped"}', alerts_text)
            self.assertIn(
                'freetpu_tpu_runtime_duty_cycle_percent{pci_bdf="unmapped",expected_tpu_activity="sustained"}',
                alerts_text,
            )
            # Duty cycle collapse (critical) stays strictly on verified joined series;
            # unjoined direct-gRPC telemetry uses a separate target-level advisory warning.
            self.assertIn('expected_tpu_activity="sustained"', alerts_text)
            self.assertIn('freetpu_tpu_duty_cycle_percent{expected_tpu_activity="sustained"} >= 0', alerts_text)
            self.assertIn(
                'freetpu_tpu_runtime_duty_cycle_percent{pci_bdf="unmapped",expected_tpu_activity="sustained"} >= 0',
                alerts_text,
            )
            self.assertIn("max by (job, instance, node) (", alerts_text)
            self.assertIn(
                'avg_over_time(freetpu_tpu_runtime_unjoined_duty_cycle_percent{expected_tpu_activity="sustained"}[5m])',
                alerts_text,
            )
            self.assertIn(
                'freetpu_tpu_runtime_unjoined_duty_cycle_percent{expected_tpu_activity="sustained"} >= 0',
                alerts_text,
            )
            self.assertNotIn("freetpu_tpu_runtime_unjoined_duty_cycle_complete", alerts_text)
            self.assertIn("and on(job, instance)", alerts_text)
            self.assertIn("unless on(job, instance)", alerts_text)
            self.assertIn('freetpu_tpu_hbm_used_bytes{expected_tpu_activity="sustained"} > 0', alerts_text)
            self.assertIn("inference replicas", alerts_text)
            # PCIe AER alert must use a multi-scrape window ([5m], not [1m]).
            self.assertIn("increase(freetpu_pcie_aer_fatal_total[5m]) > 0", alerts_text)
            self.assertNotIn("freetpu_pcie_aer_fatal_total[1m]", alerts_text)
            # Spot preemption alert must clarify monitoring-only scope, workload-local checkpointing,
            # and retain observed TRUE notices via max_over_time past VM shutdown and Alertmanager's
            # default 5m group_interval ([6m]).
            self.assertIn("max_over_time(gcp_metadata_preempted_status[6m]) == 1", alerts_text)
            self.assertIn("group_interval", alerts_text)
            self.assertIn("Monitoring alert only", alerts_text)
            self.assertIn("workload-local metadata watcher or SIGTERM", alerts_text)
            self.assertIn("scrape_interval <= 10s", alerts_text)
            self.assertIn("Cloud Logging", alerts_text)
            scrape_text = (EXPORTER_DIR / "prometheus-scrape.yml").read_text(encoding="utf-8")
            self.assertIn("scrape_interval: 10s", scrape_text)
            self.assertIn("evaluation_interval: 10s", scrape_text)

            # Long (>260-byte) inline JSON `--chip-id-map` MUST parse cleanly without
            # probing the filesystem (no ENAMETOOLONG on 255-byte NAME_MAX filesystems).
            long_inline_map = json.dumps(
                {f"0000:00:{4 + i:02x}.0": str(i) for i in range(12)}, indent=4
            )
            self.assertGreater(len(long_inline_map), 260)
            loaded_inline = tpu_exporter._load_chip_id_map(long_inline_map)
            self.assertEqual(len(loaded_inline or {}), 12)
            self.assertEqual((loaded_inline or {})["0000:00:0f.0"], "11")

            # Duplicate raw, whitespace-padded, or case-colliding keys MUST fail closed.
            for bad_map_json in (
                '{"0000:00:06.0": "0", "0000:00:06.0": "1"}',
                '{"0000:00:06.0": "0", " 0000:00:06.0 ": "1"}',
                '{"0000:00:0a.0": "0", "0000:00:0A.0": "1"}',
            ):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    tpu_exporter._load_chip_id_map(bad_map_json)
            # Mixed-case PCI BDF keys MUST normalize to lowercase; VFIO paths stay trimmed.
            self.assertEqual(
                tpu_exporter._load_chip_id_map('{" 0000:00:0A.0 ": "3", " /dev/vfio/1 ": "4"}'),
                {"0000:00:0a.0": "3", "/dev/vfio/1": "4"},
            )

    def test_filtered_ironwood_pci_view_requires_per_core_evidence_or_chip_map(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Filtered PCI view exposing only ONE function per physical Ironwood chip:
            # raw sysfs `chip_id`s 0..3 appear unique, but cannot prove logical core IDs.
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root,
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            grpc_rows = {
                str(c): tpu_exporter._TpuInfoRow(
                    chip_key=str(c),
                    hbm_used_bytes=(c + 1) * 10 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    duty_cycle_percent=10.0 * (c + 1),
                    in_util_table=True,
                )
                for c in range(8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, grpc_rows),
                ),
            ):
                snap_nomap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
                snap_mapped = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="tpu-info",
                    chip_id_map={"0000:00:05.0": "2"},
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )

            # Without explicit chip_id_map, filtered Ironwood functions MUST stay unmapped.
            self.assertEqual(len(snap_nomap.runtime_utilization), 8)
            self.assertTrue(all(d.runtime_chip_id is None for d in snap_nomap.devices))
            self.assertTrue(all(d.hbm_used_bytes is None for d in snap_nomap.devices))
            self.assertTrue(all(rt.mapped_pci_bdf is None for rt in snap_nomap.runtime_utilization))

            # Explicit chip_id_map attaches only the mapped BDF to its exact logical core.
            mapped_by_bdf = {d.pci_bdf: d for d in snap_mapped.devices}
            self.assertEqual(mapped_by_bdf["0000:00:05.0"].runtime_chip_id, "2")
            self.assertEqual(mapped_by_bdf["0000:00:05.0"].hbm_used_bytes, 30 * 1024**3)
            self.assertIsNone(mapped_by_bdf["0000:00:04.0"].hbm_used_bytes)
            rt_by_id = {rt.runtime_chip: rt for rt in snap_mapped.runtime_utilization}
            self.assertEqual(rt_by_id["2"].mapped_pci_bdf, "0000:00:05.0")
            self.assertIsNone(rt_by_id["1"].mapped_pci_bdf)

    def test_fallback_merges_verified_bdf_and_runtime_aliases_and_preserves_legacy_v3_duty(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Custom CLI reports HBM under PCI BDF; Python fallback supplies missing
            #    duty cycle under verified runtime ID "0" -> merged into ONE canonical row.
            sysfs_root, dev_root, proc_root = _make_mock_pci_tree(
                root / "alias_merge",
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            cli_rows = {
                "0000:00:06.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:00:06.0",
                    hbm_used_bytes=10 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=None,
                    in_util_table=True,
                )
            }
            py_rows = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=12 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=47.5,
                    in_util_table=True,
                )
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_run_tpu_info", return_value=(True, None, cli_rows)),
                mock.patch.object(
                    tpu_exporter, "_query_tpu_info_python_metrics", return_value=(True, None, py_rows)
                ),
            ):
                snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sysfs_root,
                    dev_root=dev_root,
                    proc_root=proc_root,
                    tpu_info_bin="custom-tpu-wrapper",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(snap.devices[0].hbm_used_bytes, 10 * 1024**3)
            self.assertEqual(snap.devices[0].duty_cycle_percent, 47.5)
            self.assertEqual(snap.devices[0].telemetry_source, "tpu-info+tpu-info-python")
            self.assertEqual(len(snap.runtime_utilization), 1)
            self.assertEqual(snap.runtime_utilization[0].runtime_chip, "0")
            self.assertEqual(snap.runtime_utilization[0].mapped_pci_bdf, "0000:00:06.0")
            self.assertEqual(snap.runtime_utilization[0].duty_cycle_percent, 47.5)

            # 2. Legacy v3 (0x0027) with partial PCI visibility (only 2 chips visible)
            #    and direct gRPC unavailable MUST preserve fallback duty-cycle readings.
            v3_sys, v3_dev, v3_proc = _make_mock_pci_tree(
                root / "v3_partial_pci",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(2)
                ],
                create_vfio_nodes=["0", "1"],
            )
            v3_py_rows = {
                str(c): tpu_exporter._TpuInfoRow(
                    chip_key=str(c),
                    hbm_used_bytes=(c + 1) * 1024**3,
                    hbm_total_bytes=16 * 1024**3,
                    duty_cycle_percent=25.0 + c,
                    in_util_table=True,
                )
                for c in range(8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.object(
                    tpu_exporter, "_run_tpu_info", return_value=(False, "cli unavailable", {})
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(True, None, v3_py_rows),
                ),
            ):
                v3_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v3_sys,
                    dev_root=v3_dev,
                    proc_root=v3_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(v3_snap.runtime_utilization), 8)
            self.assertEqual(
                [rt.duty_cycle_percent for rt in v3_snap.runtime_utilization],
                [25.0 + c for c in range(8)],
            )

    def test_separate_slot_ironwood_per_core_duty_and_filtered_per_chip_fallback(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Full 8-function Ironwood VM with separate PCI slots and NO sysfs chip_id:
            #    `_verified_dual_function_chip_count()` is None, yet 8 distinct duty IDs
            #    (> 4 physical Ironwood chips per VM) MUST join as per-core in `auto` mode.
            sep_bdfs = [f"0000:00:{4 + i:02x}.0" for i in range(4)] + [
                f"0000:80:{4 + i:02x}.0" for i in range(4)
            ]
            sep_sys, sep_dev, sep_proc = _make_mock_pci_tree(
                root / "iw_sep_slots",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i, bdf in enumerate(sep_bdfs)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )

            class _FakeReq:
                def __init__(self, metric_name: str) -> None:
                    self.metric_name = metric_name

            class _FakeGrpc:
                class LocalConnectionType:
                    LOCAL_TCP = "LOCAL_TCP"

                @staticmethod
                def local_channel_credentials(conn_type):
                    return ("local_creds", conn_type)

                @staticmethod
                def secure_channel(addr, creds, options=None):
                    del addr, creds, options
                    return SimpleNamespace(close=lambda: None)

            def _make_item(dev_id: int, *, as_int=None, as_double=None):
                gauge = SimpleNamespace(
                    as_int=int(as_int or 0),
                    as_double=float(as_double or 0.0),
                    WhichOneof=lambda _f: "as_int"
                    if as_int is not None
                    else ("as_double" if as_double is not None else None),
                )
                attr_val = SimpleNamespace(
                    int_attr=dev_id,
                    WhichOneof=lambda _f: "int_attr",
                )
                return SimpleNamespace(
                    attribute=SimpleNamespace(key="device_id", value=attr_val),
                    gauge=gauge,
                )

            class _SepSlotPerCoreStub:
                def __init__(self, channel):
                    del channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 6 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=96 * 1024**3) for c in range(8)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=12.0 + c) for c in range(8)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            sep_map = {bdf: str(i) for i, bdf in enumerate(sep_bdfs)}
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": SimpleNamespace(
                            MetricRequest=_FakeReq
                        ),
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_SepSlotPerCoreStub
                        ),
                    },
                ),
            ):
                sep_nomap = tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sys,
                    dev_root=sep_dev,
                    proc_root=sep_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
                sep_mapped = tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sys,
                    dev_root=sep_dev,
                    proc_root=sep_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=sep_map,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertIsNone(tpu_exporter._verified_dual_function_chip_count(sep_nomap.devices, 2))
            self.assertEqual(sep_nomap.runtime_unjoined_duty_cycle, {})
            self.assertEqual(
                [rt.duty_cycle_percent for rt in sep_nomap.runtime_utilization],
                [12.0 + c for c in range(8)],
            )
            self.assertEqual(
                [d.duty_cycle_percent for d in sep_mapped.devices],
                [12.0 + c for c in range(8)],
            )

            # 2. Filtered Ironwood sidecar (`--no-pid-scan`, only 2 visible PCI functions)
            #    with `--grpc-duty-layout=per-chip` when direct gRPC fails MUST preserve
            #    expanded per-core duty from `tpu_info.metrics.get_chip_usage()`, while
            #    still blocking fallback from filling any core marked unset by gRPC.
            filt_sys, filt_dev, filt_proc = _make_mock_pci_tree(
                root / "iw_filtered_sidecar",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                ],
                create_vfio_nodes=[],
            )
            filt_map = {"0000:00:04.0": "0", "0000:00:05.0": "2"}
            fake_usage_rows = [
                SimpleNamespace(
                    device_id=c,
                    memory_usage=(c + 1) * 10 * 1024**3,
                    total_memory=96 * 1024**3,
                    duty_cycle_pct=40.0 + (c // 2) * 15.0,
                )
                for c in range(8)
            ]
            fake_metrics_mod = SimpleNamespace(
                get_chip_usage=lambda chip_type, addr=None: fake_usage_rows,
                get_chip_usage_new=lambda chip_type, addr=None: (_ for _ in ()).throw(
                    AssertionError("per-chip must invoke get_chip_usage, not get_chip_usage_new")
                ),
            )
            fake_device_mod = SimpleNamespace(TpuChip=SimpleNamespace(V7X="v7x"))
            with (
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info.metrics": fake_metrics_mod,
                        "tpu_info.device": fake_device_mod,
                    },
                ),
            ):
                sidecar_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=filt_sys,
                    dev_root=filt_dev,
                    proc_root=filt_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=filt_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    grpc_duty_layout="per-chip",
                    shm_root=root / "no-shm",
                )
            sc_by_bdf = {d.pci_bdf: d for d in sidecar_snap.devices}
            self.assertEqual(sc_by_bdf["0000:00:04.0"].hbm_used_bytes, 10 * 1024**3)
            self.assertEqual(sc_by_bdf["0000:00:04.0"].duty_cycle_percent, 40.0)
            self.assertEqual(sc_by_bdf["0000:00:05.0"].hbm_used_bytes, 30 * 1024**3)
            self.assertEqual(sc_by_bdf["0000:00:05.0"].duty_cycle_percent, 55.0)

            # Verify gRPC-marked unset duty on core "2" is still blocked in per-chip fallback.
            unset_grpc_rows = {
                "2": tpu_exporter._TpuInfoRow(
                    chip_key="2", in_util_table=True, duty_unset_in_grpc=True
                )
            }
            with (
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "no live metrics", unset_grpc_rows),
                ),
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info.metrics": fake_metrics_mod,
                        "tpu_info.device": fake_device_mod,
                    },
                ),
            ):
                sidecar_unset = tpu_exporter.collect_snapshot(
                    sysfs_root=filt_sys,
                    dev_root=filt_dev,
                    proc_root=filt_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=filt_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    grpc_duty_layout="per-chip",
                    shm_root=root / "no-shm",
                )
            sc_unset_by_bdf = {d.pci_bdf: d for d in sidecar_unset.devices}
            self.assertEqual(sc_unset_by_bdf["0000:00:04.0"].duty_cycle_percent, 40.0)
            self.assertIsNone(sc_unset_by_bdf["0000:00:05.0"].duty_cycle_percent)

            # 3. Partial `get_chip_usage()` reply (HBM cores `{0, 1}` positionally zipped
            #    against physical chip `1`'s duty `88.0`) MUST NOT publish chip 1's duty on
            #    cores `0, 1` — both without `get_metric_data` AND when `get_metric_data`
            #    exposes raw duty chip `{1}`! Verified raw duty chip `{0}` IS accepted.
            partial_bad_usage = [
                SimpleNamespace(
                    device_id=c,
                    memory_usage=10 * 1024**3,
                    total_memory=96 * 1024**3,
                    duty_cycle_pct=88.0,
                )
                for c in (0, 1)
            ]
            partial_no_raw_mod = SimpleNamespace(
                get_chip_usage=lambda chip_type, addr=None: partial_bad_usage,
            )
            partial_mismatch_raw_mod = SimpleNamespace(
                get_chip_usage=lambda chip_type, addr=None: partial_bad_usage,
                get_metric_data=lambda addr, name: SimpleNamespace(
                    metric=SimpleNamespace(metrics=[_make_item(1, as_double=88.0)])
                ),
            )
            partial_verified_raw_mod = SimpleNamespace(
                get_chip_usage=lambda chip_type, addr=None: [
                    SimpleNamespace(
                        device_id=c,
                        memory_usage=10 * 1024**3,
                        total_memory=96 * 1024**3,
                        duty_cycle_pct=42.0,
                    )
                    for c in (0, 1)
                ],
                get_metric_data=lambda addr, name: SimpleNamespace(
                    metric=SimpleNamespace(metrics=[_make_item(0, as_double=42.0)])
                ),
            )
            for mod_bad in (partial_no_raw_mod, partial_mismatch_raw_mod):
                with (
                    mock.patch.object(
                        tpu_exporter,
                        "_query_grpc_runtime_metrics",
                        return_value=(False, "grpc unavailable", {}),
                    ),
                    mock.patch.dict(
                        sys.modules,
                        {"tpu_info.metrics": mod_bad, "tpu_info.device": fake_device_mod},
                    ),
                ):
                    bad_sc = tpu_exporter.collect_snapshot(
                        sysfs_root=filt_sys,
                        dev_root=filt_dev,
                        proc_root=filt_proc,
                        tpu_info_bin="tpu-info",
                        chip_id_map=filt_map,
                        skip_pid_scan=True,
                        runtime_metrics_addr="127.0.0.1:8431",
                        grpc_duty_layout="per-chip",
                        shm_root=root / "no-shm",
                    )
                self.assertEqual(bad_sc.devices[0].hbm_used_bytes, 10 * 1024**3)
                self.assertIsNone(bad_sc.devices[0].duty_cycle_percent)
                self.assertTrue(all(rt.duty_cycle_percent is None for rt in bad_sc.runtime_utilization))

            with (
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.dict(
                    sys.modules,
                    {"tpu_info.metrics": partial_verified_raw_mod, "tpu_info.device": fake_device_mod},
                ),
            ):
                ok_sc = tpu_exporter.collect_snapshot(
                    sysfs_root=filt_sys,
                    dev_root=filt_dev,
                    proc_root=filt_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=filt_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    grpc_duty_layout="per-chip",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(ok_sc.devices[0].duty_cycle_percent, 42.0)

            # 4. Filtered 4-visible-chip slice of an 8-chip TPU v3 host receiving 8 physical-chip
            #    duty IDs `{0..7}` and 16 HBM cores `{0..15}` MUST NOT infer `per-core` and
            #    misattribute physical chip 1 to runtime core 1!
            v3_4_sys, v3_4_dev, v3_4_proc = _make_mock_pci_tree(
                root / "v3_filtered_4_of_8",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )

            class _V3EightChipStub:
                def __init__(self, channel):
                    del channel

                def GetRuntimeMetric(self, req, timeout=None):
                    del timeout
                    if req.metric_name == "tpu.runtime.hbm.memory.usage.bytes":
                        items = [_make_item(c, as_int=(c + 1) * 1024**3) for c in range(16)]
                    elif req.metric_name == "tpu.runtime.hbm.memory.total.bytes":
                        items = [_make_item(c, as_int=16 * 1024**3) for c in range(16)]
                    elif req.metric_name == "tpu.runtime.tensorcore.dutycycle.percent":
                        items = [_make_item(c, as_double=10.0 * (c + 1)) for c in range(8)]
                    else:
                        items = []
                    return SimpleNamespace(metric=SimpleNamespace(metrics=items))

            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(tpu_exporter._GRPC_CHANNELS, {}, clear=True),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": _FakeGrpc,
                        "tpu_info": SimpleNamespace(),
                        "tpu_info.proto": SimpleNamespace(),
                        "tpu_info.proto.tpu_metric_service_pb2": SimpleNamespace(
                            MetricRequest=_FakeReq
                        ),
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": SimpleNamespace(
                            RuntimeMetricServiceStub=_V3EightChipStub
                        ),
                    },
                ),
            ):
                v3_filt_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v3_4_sys,
                    dev_root=v3_4_dev,
                    proc_root=v3_4_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(v3_filt_snap.runtime_utilization), 16)
            self.assertTrue(
                all(rt.duty_cycle_percent is None for rt in v3_filt_snap.runtime_utilization),
                "Must NOT treat 8 v3 physical-chip duty IDs as per-core on a 4-visible-chip slice",
            )
            self.assertEqual(
                v3_filt_snap.runtime_unjoined_duty_cycle,
                {str(c): 10.0 * (c + 1) for c in range(8)},
            )

            # 5. Ironwood 8-row stock fallback (`get_chip_usage_new()`) when direct gRPC is
            #    unavailable MUST NOT publish unverified `0.0%` duty (e.g. unset protobuf
            #    default `as_double == 0.0`), while accepting verified populated `0.0%`.
            eight_rows_zero_core7 = [
                SimpleNamespace(
                    device_id=c,
                    memory_usage=(c + 1) * 8 * 1024**3,
                    total_memory=96 * 1024**3,
                    duty_cycle_pct=(15.0 + c if c < 7 else 0.0),
                )
                for c in range(8)
            ]
            # (a) No raw `get_metric_data`: unverified `0.0` on core 7 cleared to None; 0..6 kept.
            mod_no_raw_zero = SimpleNamespace(
                get_chip_usage_new=lambda chip_type, addr=None: eight_rows_zero_core7,
            )
            # (b) Raw `get_metric_data` shows core 7 gauge is UNSET: core 7 stays None.
            mod_unset_raw_zero = SimpleNamespace(
                get_chip_usage_new=lambda chip_type, addr=None: eight_rows_zero_core7,
                get_metric_data=lambda addr, name: SimpleNamespace(
                    metric=SimpleNamespace(
                        metrics=[_make_item(c, as_double=15.0 + c) for c in range(7)]
                        + [_make_item(7)]  # unset gauge!
                    )
                ),
            )
            # (c) Raw `get_metric_data` proves core 7 gauge IS populated at 0.0: 0.0 published.
            mod_populated_zero = SimpleNamespace(
                get_chip_usage_new=lambda chip_type, addr=None: eight_rows_zero_core7,
                get_metric_data=lambda addr, name: SimpleNamespace(
                    metric=SimpleNamespace(
                        metrics=[_make_item(c, as_double=(15.0 + c if c < 7 else 0.0)) for c in range(8)]
                    )
                ),
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.dict(
                    sys.modules,
                    {"tpu_info.metrics": mod_no_raw_zero, "tpu_info.device": fake_device_mod},
                ),
            ):
                snap_no_raw_z = tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sys,
                    dev_root=sep_dev,
                    proc_root=sep_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=sep_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(snap_no_raw_z.devices[7].hbm_used_bytes, 64 * 1024**3)
            self.assertIsNone(snap_no_raw_z.devices[7].duty_cycle_percent)
            self.assertEqual(snap_no_raw_z.devices[0].duty_cycle_percent, 15.0)

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.dict(
                    sys.modules,
                    {"tpu_info.metrics": mod_unset_raw_zero, "tpu_info.device": fake_device_mod},
                ),
            ):
                snap_unset_z = tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sys,
                    dev_root=sep_dev,
                    proc_root=sep_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=sep_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(snap_unset_z.devices[7].hbm_used_bytes, 64 * 1024**3)
            self.assertIsNone(snap_unset_z.devices[7].duty_cycle_percent)

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
                mock.patch.dict(
                    sys.modules,
                    {"tpu_info.metrics": mod_populated_zero, "tpu_info.device": fake_device_mod},
                ),
            ):
                snap_pop_z = tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sys,
                    dev_root=sep_dev,
                    proc_root=sep_proc,
                    tpu_info_bin="tpu-info",
                    chip_id_map=sep_map,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(snap_pop_z.devices[7].duty_cycle_percent, 0.0)

            # 6. Collapsed legacy 0x0027 chip whose representative group 0 is exclusive
            #    but whose sibling group 1 ALSO contains a non-TPU PCI device MUST be marked
            #    non-exclusive and MUST NOT attribute sibling group 1's PIDs to the TPU chip!
            sib_sys, sib_dev, sib_proc = _make_mock_pci_tree(
                root / "legacy_shared_sibling_group",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                    {
                        "bdf": "0000:00:09.0",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "vfio-pci",
                        "iommu_group": "1",  # non-TPU sharing sibling group 1!
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            p_fd_dir = sib_proc / "9001" / "fd"
            p_fd_dir.mkdir(parents=True)
            os.symlink(str(sib_dev / "vfio" / "1"), p_fd_dir / "3")
            p_fdinfo = sib_proc / "9001" / "fdinfo"
            p_fdinfo.mkdir(parents=True)
            (p_fdinfo / "3").write_text("pos:\t0\nflags:\t02\n", encoding="utf-8")
            with _mock_vfio_char_lstat():
                sib_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sib_sys,
                    dev_root=sib_dev,
                    proc_root=sib_proc,
                    tpu_info_bin=None,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(sib_snap.devices), 1)
            self.assertFalse(sib_snap.devices[0].vfio_group_exclusive)
            self.assertFalse(sib_snap.devices[0].pid_telemetry_available)
            self.assertFalse(sib_snap.pid_telemetry_available)
            self.assertEqual(sib_snap.devices[0].active_pids, [])
            self.assertNotIn(
                "freetpu_tpu_active_pids{",
                tpu_exporter.format_prometheus_metrics(sib_snap),
            )

            # 7. CLI `TPU Device Status` parser MUST preserve `HBM Bandwidth Util`
            #    (ignoring `N/A` / `-`) and export it via Prometheus.
            cli_bw_text = (
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 10.00 GiB / 16.00 GiB     | [||||||....] 62.5% | [|||.......] 30.0% | [||||||||..] 75.0%    |\n"
                "| 1         | 4.00 GiB / 16.00 GiB      | [||........] 25.0% | N/A                | [||........] 20.0%    |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
            )
            bw_rows = tpu_exporter.parse_tpu_info_output(cli_bw_text)
            self.assertAlmostEqual(bw_rows["0"].hbm_bw_util_percent or 0.0, 30.0)
            self.assertIsNone(bw_rows["1"].hbm_bw_util_percent)
            bw_sys, bw_dev, bw_proc = _make_mock_pci_tree(
                root / "cli_bw_export",
                devices=[
                    {
                        "bdf": "0000:00:06.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            bw_cli = root / "mock-bw-cli.sh"
            bw_cli.write_text(f"#!/bin/sh\ncat <<'EOF'\n{cli_bw_text}EOF\n", encoding="utf-8")
            bw_cli.chmod(0o755)
            with _mock_vfio_char_lstat():
                bw_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=bw_sys,
                    dev_root=bw_dev,
                    proc_root=bw_proc,
                    tpu_info_bin=str(bw_cli),
                    runtime_metrics_addr=None,
                    shm_root=root / "no-shm",
                )
            self.assertAlmostEqual(bw_snap.devices[0].hbm_bandwidth_utilization_percent or 0.0, 30.0)
            bw_prom = tpu_exporter.format_prometheus_metrics(bw_snap)
            self.assertIn('freetpu_tpu_hbm_bandwidth_utilization_percent{chip="0",pci_bdf="0000:00:06.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/0"} 30', bw_prom)
            self.assertIn('freetpu_tpu_runtime_hbm_bandwidth_utilization_percent{runtime_chip="0",pci_bdf="0000:00:06.0"} 30', bw_prom)

    def test_ironwood_filtered_sidecar_separate_slots_and_min_grpc_budget(self) -> None:
        import types

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Filtered 2-PCI-function Ironwood sidecar (`auto` layout) with explicit
            #    `--chip-id-map` receiving a complete 8-row stock `get_chip_usage_new()`
            #    fallback (without `get_metric_data`): non-zero duty MUST be preserved
            #    while unverified `0.0` duty MUST still be suppressed.
            f_sys, f_dev, f_proc = _make_mock_pci_tree(
                root / "iw_filtered_2fn",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            fake_dev_mod = types.ModuleType("tpu_info.device")

            class _FakeChipEnum:
                V7X = "V7X"

            fake_dev_mod.TpuChip = _FakeChipEnum  # type: ignore[attr-defined]
            fake_metrics_mod = types.ModuleType("tpu_info.metrics")

            class _FakeUsage:
                def __init__(self, device_id: int, mem_used: int, mem_total: int, duty: float) -> None:
                    self.device_id = device_id
                    self.memory_usage = mem_used
                    self.total_memory = mem_total
                    self.duty_cycle_pct = duty

            def _stock_get_chip_usage_new(_chip: object, addr: str = "") -> list[_FakeUsage]:
                # Complete 8-row Ironwood reply (`0..7`); core 0 active (62.5%), core 7 is 0.0%.
                return [
                    _FakeUsage(
                        i,
                        16 * 1024**3,
                        192 * 1024**3,
                        0.0 if i == 7 else 62.5,
                    )
                    for i in range(8)
                ]

            fake_metrics_mod.get_chip_usage_new = _stock_get_chip_usage_new  # type: ignore[attr-defined]
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_mod,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc unavailable", {}),
                ),
            ):
                f_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=f_sys,
                    dev_root=f_dev,
                    proc_root=f_proc,
                    skip_pid_scan=True,
                    chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "7"},
                    shm_root=root / "no-shm",
                )
            f_by_bdf = {d.pci_bdf: d for d in f_snap.devices}
            self.assertAlmostEqual(f_by_bdf["0000:00:04.0"].duty_cycle_percent or 0.0, 62.5)
            self.assertIsNone(f_by_bdf["0000:00:05.0"].duty_cycle_percent)

            # 2. All 8 separate-slot Ironwood PCI functions exposing distinct sysfs
            #    `chip_id` values `0..7` WITHOUT `--chip-id-map` MUST be accepted as
            #    per-core IDs (8 distinct integer IDs > 4 physical-chip Ironwood ceiling).
            sep8_sys, sep8_dev, sep8_proc = _make_mock_pci_tree(
                root / "iw_sep8_sysfs",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )
            grpc_rows_8 = {
                str(i): tpu_exporter._TpuInfoRow(
                    chip_key=str(i),
                    hbm_used_bytes=(i + 1) * 1024**3,
                    hbm_total_bytes=192 * 1024**3,
                    duty_cycle_percent=10.0 + i,
                    in_util_table=True,
                    duty_ids_verified=True,
                )
                for i in range(8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, grpc_rows_8),
                ),
            ):
                sep8_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sep8_sys,
                    dev_root=sep8_dev,
                    proc_root=sep8_proc,
                    skip_pid_scan=True,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(sep8_snap.devices), 8)
            for i, dev in enumerate(sep8_snap.devices):
                self.assertEqual(dev.hbm_used_bytes, (i + 1) * 1024**3)
                self.assertAlmostEqual(dev.duty_cycle_percent or 0.0, 10.0 + i)

            # 3. At the minimum 50 ms runtime budget (`tpu_info_timeout_s=0.05`), direct
            #    gRPC MUST honor its 32.5 ms sub-budget (`<= 0.035s`, NOT clamped back up
            #    to `0.05s`) so fallback still runs inside the remaining budget.
            b_sys, b_dev, b_proc = _make_mock_pci_tree(
                root / "min_budget_grpc",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            observed_rpc_timeouts: list[float] = []
            fallback_timeouts: list[float] = []

            class _FakeMetricReq:
                def __init__(self, metric_name: str) -> None:
                    self.metric_name = metric_name

            class _FakeStub:
                def __init__(self, _chan: object) -> None:
                    pass

                def GetRuntimeMetric(self, _req: object, timeout: float = 0.0) -> object:
                    observed_rpc_timeouts.append(timeout)
                    raise RuntimeError("simulated fast rpc error")

            fake_grpc = types.SimpleNamespace(
                LocalConnectionType=types.SimpleNamespace(LOCAL_TCP="LOCAL_TCP"),
                local_channel_credentials=lambda _kind: object(),
                secure_channel=lambda _addr, _creds, options=None: object(),
            )
            fake_pb2 = types.SimpleNamespace(MetricRequest=_FakeMetricReq)
            fake_pb2_grpc = types.SimpleNamespace(RuntimeMetricServiceStub=_FakeStub)

            def _fake_py_fallback(_devs: object, *, addr: object, timeout_s: float, grpc_duty_layout: str = "auto") -> tuple[bool, None, dict[str, tpu_exporter._TpuInfoRow]]:
                fallback_timeouts.append(timeout_s)
                return (
                    True,
                    None,
                    {
                        "0": tpu_exporter._TpuInfoRow(
                            chip_key="0",
                            hbm_used_bytes=2 * 1024**3,
                            hbm_total_bytes=32 * 1024**3,
                            duty_cycle_percent=40.0,
                            in_util_table=True,
                            duty_ids_verified=True,
                        )
                    },
                )

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    side_effect=_fake_py_fallback,
                ),
            ):
                b_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=b_sys,
                    dev_root=b_dev,
                    proc_root=b_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59431",
                    tpu_info_timeout_s=0.05,
                    shm_root=root / "no-shm",
                )
            self.assertTrue(observed_rpc_timeouts)
            self.assertTrue(
                all(0.0 < t <= 0.035 for t in observed_rpc_timeouts),
                f"Expected direct gRPC per-RPC timeouts <= 0.035s at 50ms budget, got {observed_rpc_timeouts}",
            )
            self.assertEqual(len(fallback_timeouts), 1)
            self.assertGreater(fallback_timeouts[0], 0.0)
            self.assertAlmostEqual(b_snap.devices[0].duty_cycle_percent or 0.0, 40.0)

            # 4. On a 4-device v6e host with NO sysfs `chip_id` and NO `--chip-id-map`,
            #    direct gRPC returning only 2 complete rows MUST be treated as incomplete
            #    coverage (`2 < 4 visible PCI devices`) so fallback runs and fills rows 2..3.
            v4_sys, v4_dev, v4_proc = _make_mock_pci_tree(
                root / "v6e4_no_chip_id",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            partial_grpc_2 = {
                str(i): tpu_exporter._TpuInfoRow(
                    chip_key=str(i),
                    hbm_used_bytes=4 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=50.0,
                    in_util_table=True,
                    duty_ids_verified=True,
                )
                for i in range(2)
            }
            full_fallback_4 = {
                str(i): tpu_exporter._TpuInfoRow(
                    chip_key=str(i),
                    hbm_used_bytes=(i + 1) * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=20.0 + i,
                    in_util_table=True,
                    duty_ids_verified=True,
                )
                for i in range(4)
            }
            fallback_ran = []

            def _fb_4(_devs: object, *, addr: object, timeout_s: float, grpc_duty_layout: str = "auto") -> tuple[bool, None, dict[str, tpu_exporter._TpuInfoRow]]:
                fallback_ran.append(timeout_s)
                return True, None, full_fallback_4

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, partial_grpc_2),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    side_effect=_fb_4,
                ),
            ):
                v4_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v4_sys,
                    dev_root=v4_dev,
                    proc_root=v4_proc,
                    skip_pid_scan=True,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(fallback_ran), 1)
            rt_keys = {r.runtime_chip for r in v4_snap.runtime_utilization}
            self.assertEqual(rt_keys, {"0", "1", "2", "3"})

            # 5. Ironwood Python fallback MUST verify raw duty gauge presence through
            #    upstream `RuntimeMetricServiceStub.GetRuntimeMetric` (even when
            #    `tpu_info.metrics.get_metric_data` does NOT exist): genuinely populated
            #    `0.0%` on core 0 is preserved, while unset gauge on core 7 is stripped!
            compile(
                tpu_exporter._PY_METRICS_SUBPROCESS_HELPER,
                "<py-metrics-subprocess-helper>",
                "exec",
            )
            rpc_sys, rpc_dev, rpc_proc = _make_mock_pci_tree(
                root / "iw_upstream_rpc_verify",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        "chip_id": str(i),
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )

            class _AttrVal:
                def __init__(self, cid: int) -> None:
                    self.int_attr = cid

                def WhichOneof(self, _name: str) -> str:
                    return "int_attr"

            class _Attr:
                def __init__(self, cid: int) -> None:
                    self.value = _AttrVal(cid)

            class _Gauge:
                def __init__(self, val: Optional[float]) -> None:
                    self._val = val
                    self.as_double = 0.0 if val is None else val

                def WhichOneof(self, _name: str) -> Optional[str]:
                    return None if self._val is None else "as_double"

                def HasField(self, field_name: str) -> bool:
                    return field_name == "as_double" and self._val is not None

            class _MetricPoint:
                def __init__(self, cid: int, val: Optional[float]) -> None:
                    self.attribute = _Attr(cid)
                    self.gauge = _Gauge(val)

            class _RpcDutyStub:
                def __init__(self, _chan: object) -> None:
                    pass

                def GetRuntimeMetric(self, req: object, timeout: float = 0.0) -> object:
                    assert getattr(req, "metric_name") == "tpu.runtime.tensorcore.dutycycle.percent"
                    pts = [
                        _MetricPoint(
                            i,
                            0.0 if i == 0 else (None if i == 7 else 55.0),
                        )
                        for i in range(8)
                    ]
                    return types.SimpleNamespace(metric=types.SimpleNamespace(metrics=pts))

            fake_proto_pb2 = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2")
            fake_proto_pb2.MetricRequest = _FakeMetricReq  # type: ignore[attr-defined]
            fake_proto_grpc = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2_grpc")
            fake_proto_grpc.RuntimeMetricServiceStub = _RpcDutyStub  # type: ignore[attr-defined]
            fake_grpc_mod = types.ModuleType("grpc")
            fake_grpc_mod.insecure_channel = lambda _addr, options=None: object()  # type: ignore[attr-defined]

            fake_metrics_no_gmd = types.ModuleType("tpu_info.metrics")

            def _iw_usage_8(_chip: object, addr: str = "") -> list[_FakeUsage]:
                return [
                    _FakeUsage(
                        i,
                        16 * 1024**3,
                        192 * 1024**3,
                        0.0 if i in (0, 7) else 55.0,
                    )
                    for i in range(8)
                ]

            fake_metrics_no_gmd.get_chip_usage_new = _iw_usage_8  # type: ignore[attr-defined]
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": fake_grpc_mod,
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_no_gmd,
                        "tpu_info.proto": types.ModuleType("tpu_info.proto"),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_proto_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_proto_grpc,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc failed", {}),
                ),
            ):
                rpc_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=rpc_sys,
                    dev_root=rpc_dev,
                    proc_root=rpc_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59432",
                    shm_root=root / "no-shm",
                )
            rpc_by_bdf = {d.pci_bdf: d for d in rpc_snap.devices}
            # Core 0: genuinely populated 0.0% MUST be preserved!
            self.assertEqual(rpc_by_bdf["0000:00:04.0"].duty_cycle_percent, 0.0)
            # Core 1: populated 55.0% MUST be preserved!
            self.assertAlmostEqual(rpc_by_bdf["0000:00:05.0"].duty_cycle_percent or 0.0, 55.0)
            # Core 7: unset gauge MUST be stripped to None!
            self.assertIsNone(rpc_by_bdf["0000:00:0b.0"].duty_cycle_percent)

            # 6. Ambiguous Ironwood `auto` Python fallback returning HBM `{0,1,2,3}`
            #    and raw duty `{0,1,2,3}` (`len <= 4`) MUST NOT be treated as proved
            #    per-core; duty MUST stay stripped/unjoined instead of misattributing
            #    physical chip duty to logical cores 0..3!
            class _RpcDuty4Stub:
                def __init__(self, _chan: object) -> None:
                    pass

                def GetRuntimeMetric(self, req: object, timeout: float = 0.0) -> object:
                    pts = [_MetricPoint(i, 42.0 + i) for i in range(4)]
                    return types.SimpleNamespace(metric=types.SimpleNamespace(metrics=pts))

            fake_proto_grpc_4 = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2_grpc")
            fake_proto_grpc_4.RuntimeMetricServiceStub = _RpcDuty4Stub  # type: ignore[attr-defined]
            fake_metrics_4 = types.ModuleType("tpu_info.metrics")

            def _iw_usage_4(_chip: object, addr: str = "") -> list[_FakeUsage]:
                return [
                    _FakeUsage(i, 16 * 1024**3, 192 * 1024**3, 42.0 + i)
                    for i in range(4)
                ]

            fake_metrics_4.get_chip_usage_new = _iw_usage_4  # type: ignore[attr-defined]
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": fake_grpc_mod,
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_4,
                        "tpu_info.proto": types.ModuleType("tpu_info.proto"),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_proto_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_proto_grpc_4,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc failed", {}),
                ),
            ):
                amb_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=rpc_sys,
                    dev_root=rpc_dev,
                    proc_root=rpc_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59433",
                    grpc_duty_layout="auto",
                    shm_root=root / "no-shm",
                )
            for dev in amb_snap.devices:
                self.assertIsNone(
                    dev.duty_cycle_percent,
                    f"Ambiguous 4-entry Ironwood auto fallback must not join duty onto {dev.pci_bdf}",
                )
            # Raw decoded Ironwood duty gauges MUST still populate the unjoined series
            # so advisory `TpuUnjoinedDutyCycleLow` can evaluate them!
            self.assertEqual(
                amb_snap.runtime_unjoined_duty_cycle,
                {"0": 42.0, "1": 43.0, "2": 44.0, "3": 45.0},
            )
            amb_prom = tpu_exporter.format_prometheus_metrics(amb_snap)
            self.assertIn('freetpu_tpu_runtime_unjoined_duty_cycle_percent{runtime_device_id="0"} 42', amb_prom)
            self.assertIn('freetpu_tpu_runtime_unjoined_duty_cycle_percent{runtime_device_id="3"} 45', amb_prom)

            # 7a. 4-device v6e host with ONLY device 0 mapped (`chip_id="0"`) + direct gRPC
            #     returning 1 row for device 0 MUST STILL trigger fallback because 1 < 4!
            v4_one_sys, v4_one_dev, v4_one_proc = _make_mock_pci_tree(
                root / "v6e4_one_mapped",
                devices=[
                    {
                        "bdf": f"0000:00:{4 + i:02x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                        **({"chip_id": "0"} if i == 0 else {}),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            partial_grpc_1 = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=4 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=50.0,
                    in_util_table=True,
                    duty_ids_verified=True,
                )
            }
            fb_one_calls: list[float] = []

            def _fb_one(_devs: object, *, addr: object, timeout_s: float, grpc_duty_layout: str = "auto") -> tuple[bool, None, dict[str, tpu_exporter._TpuInfoRow]]:
                fb_one_calls.append(timeout_s)
                return True, None, full_fallback_4

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, partial_grpc_1),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    side_effect=_fb_one,
                ),
            ):
                v4_one_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v4_one_sys,
                    dev_root=v4_one_dev,
                    proc_root=v4_one_proc,
                    skip_pid_scan=True,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(fb_one_calls), 1)
            self.assertEqual(
                {r.runtime_chip for r in v4_one_snap.runtime_utilization},
                {"0", "1", "2", "3"},
            )

            # 7b. 4-device v6e host where CLI fallback returns only 2 rows MUST STILL
            #     trigger Python fallback because 2 < 4 visible PCI devices!
            py_after_cli_calls: list[float] = []

            def _fb_after_cli(_devs: object, *, addr: object, timeout_s: float, grpc_duty_layout: str = "auto") -> tuple[bool, None, dict[str, tpu_exporter._TpuInfoRow]]:
                py_after_cli_calls.append(timeout_s)
                return True, None, full_fallback_4

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "grpc down", {}),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_run_tpu_info",
                    return_value=(True, None, partial_grpc_2),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    side_effect=_fb_after_cli,
                ),
            ):
                cli_partial_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v4_one_sys,
                    dev_root=v4_one_dev,
                    proc_root=v4_one_proc,
                    tpu_info_bin="tpu-info",
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(py_after_cli_calls), 1)
            self.assertEqual(
                {r.runtime_chip for r in cli_partial_snap.runtime_utilization},
                {"0", "1", "2", "3"},
            )

            # 8. Execution order and duty-cycle trust are cleanly orthogonal:
            #    (a) Explicit `/usr/local/bin/tpu-info` (without `--trust-tpu-info-cli-duty`)
            #        invokes the configured CLI FIRST and applies stock Ironwood duty sanitization.
            #    (b) Explicit `/opt/telemetry/tpu-info` (without `--trust-tpu-info-cli-duty`)
            #        invokes `/opt/telemetry/tpu-info` FIRST (even when direct gRPC is healthy!),
            #        keeps HBM from the wrapper, and applies stock Ironwood duty sanitization.
            #    (c) Explicit `/opt/telemetry/tpu-info` WITH `--trust-tpu-info-cli-duty`
            #        invokes the wrapper FIRST and trusts its duty readings!
            stock_abs_dir = root / "usr" / "local" / "bin"
            stock_abs_dir.mkdir(parents=True)
            stock_abs_bin = stock_abs_dir / "tpu-info"
            stock_cli_body = (
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+-----------------------+\n"
                "| 0         | 16.00 GiB / 192.00 GiB    | [|.........] 8.3%  | [||||||||..] 75.0%    |\n"
                "| 1         | 8.00 GiB / 192.00 GiB     | [..........] 4.2%  | [|||.......] 25.0%    |\n"
                "+-----------+---------------------------+--------------------+-----------------------+\n"
                "EOF\n"
            )
            stock_abs_bin.write_text(stock_cli_body, encoding="utf-8")
            stock_abs_bin.chmod(0o755)
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    side_effect=AssertionError("explicit CLI path must run CLI first, not direct gRPC"),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(False, "py fallback unavailable", {}),
                ),
            ):
                abs_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=f_sys,
                    dev_root=f_dev,
                    proc_root=f_proc,
                    tpu_info_bin=str(stock_abs_bin),
                    chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "1"},
                    shm_root=root / "no-shm",
                )
            abs_by_bdf = {d.pci_bdf: d for d in abs_snap.devices}
            self.assertEqual(abs_by_bdf["0000:00:04.0"].hbm_used_bytes, 16 * 1024**3)
            self.assertIsNone(abs_by_bdf["0000:00:04.0"].duty_cycle_percent)
            self.assertIsNone(abs_by_bdf["0000:00:05.0"].duty_cycle_percent)

            custom_dir = root / "opt" / "telemetry"
            custom_dir.mkdir(parents=True)
            custom_wrapper = custom_dir / "tpu-info"
            custom_wrapper.write_text(stock_cli_body, encoding="utf-8")
            custom_wrapper.chmod(0o755)
            # Without --trust-tpu-info-cli-duty: runs /opt/telemetry/tpu-info FIRST, sanitizes duty.
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    side_effect=AssertionError("explicit wrapper named tpu-info must run first"),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(False, "py fallback unavailable", {}),
                ),
            ):
                cw_untrusted = tpu_exporter.collect_snapshot(
                    sysfs_root=f_sys,
                    dev_root=f_dev,
                    proc_root=f_proc,
                    tpu_info_bin=str(custom_wrapper),
                    chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "1"},
                    shm_root=root / "no-shm",
                )
            cwu_by_bdf = {d.pci_bdf: d for d in cw_untrusted.devices}
            self.assertEqual(cwu_by_bdf["0000:00:04.0"].hbm_used_bytes, 16 * 1024**3)
            self.assertIsNone(cwu_by_bdf["0000:00:04.0"].duty_cycle_percent)

            # With --trust-tpu-info-cli-duty: runs /opt/telemetry/tpu-info FIRST and preserves duty!
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    side_effect=AssertionError("must not call direct gRPC for explicit wrapper"),
                ),
            ):
                cw_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=f_sys,
                    dev_root=f_dev,
                    proc_root=f_proc,
                    tpu_info_bin=str(custom_wrapper),
                    chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "1"},
                    trust_tpu_info_cli_duty=True,
                    shm_root=root / "no-shm",
                )
            cw_by_bdf = {d.pci_bdf: d for d in cw_snap.devices}
            self.assertAlmostEqual(cw_by_bdf["0000:00:04.0"].duty_cycle_percent or 0.0, 75.0)
            self.assertAlmostEqual(cw_by_bdf["0000:00:05.0"].duty_cycle_percent or 0.0, 25.0)

            # 8b. Non-loopback `--runtime-metrics-addr` MUST be rejected up front BEFORE
            #     calling either direct gRPC OR the Python fallback!
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    side_effect=AssertionError("must not call direct gRPC on non-loopback addr"),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    side_effect=AssertionError("must not call Python fallback on non-loopback addr"),
                ),
            ):
                nl_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=f_sys,
                    dev_root=f_dev,
                    proc_root=f_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="10.0.0.5:8431",
                    shm_root=root / "no-shm",
                )
            self.assertFalse(nl_snap.tpu_info_available)
            self.assertIn("non-local", nl_snap.tpu_info_error or "")

            # 8c. Positional `chip_id_map` (6th positional arg) MUST remain compatible, and
            #     malformed PCI BDF keys in `_load_chip_id_map` MUST raise ValueError.
            with _mock_vfio_char_lstat():
                pos_snap = tpu_exporter.collect_snapshot(
                    f_sys,
                    f_dev,
                    f_proc,
                    None,
                    1.0,
                    {"0000:00:04.0": "0", "0000:00:05.0": "1"},
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(pos_snap.devices), 2)
            with self.assertRaisesRegex(ValueError, "PCI BDF"):
                tpu_exporter._load_chip_id_map('{"0000:00:08": "0"}')

            # 9. `auto`-mode Ironwood where `get_chip_usage_new()` raises AssertionError
            #    on 4 physical-chip duty gauges vs 8 HBM rows: fallback recovers HBM via
            #    `get_chip_usage()` AND still exports all 4 raw duty readings in
            #    `freetpu_tpu_runtime_unjoined_duty_cycle_percent`!
            fake_metrics_raise = types.ModuleType("tpu_info.metrics")

            def _raise_usage_new(_chip: object, addr: str = "") -> list[_FakeUsage]:
                raise AssertionError("len(duty)=4 != len(hbm)=8")

            def _recover_usage_8(_chip: object, addr: str = "") -> list[_FakeUsage]:
                return [
                    _FakeUsage(i, (i + 1) * 1024**3, 192 * 1024**3, 0.0)
                    for i in range(8)
                ]

            fake_metrics_raise.get_chip_usage_new = _raise_usage_new  # type: ignore[attr-defined]
            fake_metrics_raise.get_chip_usage = _recover_usage_8  # type: ignore[attr-defined]
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": fake_grpc_mod,
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_raise,
                        "tpu_info.proto": types.ModuleType("tpu_info.proto"),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_proto_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_proto_grpc_4,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc down", {}),
                ),
            ):
                rec_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=rpc_sys,
                    dev_root=rpc_dev,
                    proc_root=rpc_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59434",
                    grpc_duty_layout="auto",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(rec_snap.devices), 8)
            for i, dev in enumerate(rec_snap.devices):
                self.assertEqual(dev.hbm_used_bytes, (i + 1) * 1024**3)
                self.assertIsNone(dev.duty_cycle_percent)
            self.assertEqual(
                rec_snap.runtime_unjoined_duty_cycle,
                {"0": 42.0, "1": 43.0, "2": 44.0, "3": 45.0},
            )

            # 10. Raw protobuf duty gauge populated via `as_int = 55` while stock
            #     `get_chip_usage_new()` reports `0.0` (reading only `as_double`):
            #     exporter MUST publish the decoded raw value `55.0`!
            class _IntGauge:
                def __init__(self, as_int_val: int) -> None:
                    self.as_int = as_int_val
                    self.as_double = 0.0

                def WhichOneof(self, _name: str) -> str:
                    return "as_int"

                def HasField(self, field_name: str) -> bool:
                    return field_name == "as_int"

            class _IntDutyStub:
                def __init__(self, _chan: object) -> None:
                    pass

                def GetRuntimeMetric(self, _req: object, timeout: float = 0.0) -> object:
                    pts = [
                        types.SimpleNamespace(
                            attribute=_Attr(i),
                            gauge=_IntGauge(55) if i == 0 else _Gauge(60.0),
                        )
                        for i in range(8)
                    ]
                    return types.SimpleNamespace(metric=types.SimpleNamespace(metrics=pts))

            fake_proto_grpc_int = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2_grpc")
            fake_proto_grpc_int.RuntimeMetricServiceStub = _IntDutyStub  # type: ignore[attr-defined]
            fake_metrics_int = types.ModuleType("tpu_info.metrics")
            fake_metrics_int.get_chip_usage_new = lambda _chip, addr="": [  # type: ignore[attr-defined]
                _FakeUsage(i, 16 * 1024**3, 192 * 1024**3, 0.0 if i == 0 else 60.0)
                for i in range(8)
            ]
            with (
                _mock_vfio_char_lstat(),
                mock.patch.dict(
                    sys.modules,
                    {
                        "grpc": fake_grpc_mod,
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_int,
                        "tpu_info.proto": types.ModuleType("tpu_info.proto"),
                        "tpu_info.proto.tpu_metric_service_pb2": fake_proto_pb2,
                        "tpu_info.proto.tpu_metric_service_pb2_grpc": fake_proto_grpc_int,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc down", {}),
                ),
            ):
                int_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=rpc_sys,
                    dev_root=rpc_dev,
                    proc_root=rpc_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59435",
                    shm_root=root / "no-shm",
                )
            int_by_bdf = {d.pci_bdf: d for d in int_snap.devices}
            self.assertAlmostEqual(int_by_bdf["0000:00:04.0"].duty_cycle_percent or 0.0, 55.0)
            self.assertAlmostEqual(int_by_bdf["0000:00:05.0"].duty_cycle_percent or 0.0, 60.0)

    def test_non_ironwood_zero_duty_verification_same_group_v2_pid_withhold_and_helper_hbm_budget(self) -> None:
        from types import SimpleNamespace
        import types
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Non-Ironwood (`v6e`) fallback zero duty verification:
            #    When direct gRPC is unavailable, stock Python `get_chip_usage()` or
            #    stock CLI returning `0.0%` MUST NOT publish unverified `0.0%`, while
            #    genuinely populated `0.0%` verified via `RuntimeMetricServiceStub` IS preserved.
            v6e_sys, v6e_dev, v6e_proc = _make_mock_pci_tree(
                root / "v6e_zero_duty",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "chip_id": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )

            class _FakeAttr:
                def __init__(self, cid: int) -> None:
                    self.int_attr = cid

                def WhichOneof(self, name: str) -> Optional[str]:
                    return "int_attr" if name == "attr" else None

            class _FakeGauge:
                def __init__(self, val: Optional[float]) -> None:
                    self._val = val
                    self.as_double = 0.0 if val is None else float(val)

                def WhichOneof(self, name: str) -> Optional[str]:
                    if name == "value" and self._val is not None:
                        return "as_double"
                    return None

                def HasField(self, field: str) -> bool:
                    return field == "as_double" and self._val is not None

            fake_dev_mod = types.ModuleType("tpu_info.device")
            fake_dev_mod.TpuChip = SimpleNamespace(V6E="V6E")
            fake_metrics_mod = types.ModuleType("tpu_info.metrics")
            fake_metrics_mod.get_chip_usage = lambda chip, addr=None: [
                SimpleNamespace(
                    device_id=0,
                    memory_usage=4 * 1024**3,
                    total_memory=32 * 1024**3,
                    duty_cycle_pct=0.0,
                ),
                SimpleNamespace(
                    device_id=1,
                    memory_usage=8 * 1024**3,
                    total_memory=32 * 1024**3,
                    duty_cycle_pct=0.0,
                ),
            ]

            # (1a) No raw gRPC verification stub -> BOTH unverified `0.0%` rows stripped!
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_mod,
                        "grpc": None,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc unavailable", {}),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=None,
                ),
            ):
                snap_unver = tpu_exporter.collect_snapshot(
                    sysfs_root=v6e_sys,
                    dev_root=v6e_dev,
                    proc_root=v6e_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59441",
                    shm_root=root / "no-shm",
                )
            unver_by_bdf = {d.pci_bdf: d for d in snap_unver.devices}
            self.assertEqual(unver_by_bdf["0000:00:04.0"].hbm_used_bytes, 4 * 1024**3)
            self.assertIsNone(unver_by_bdf["0000:00:04.0"].duty_cycle_percent)
            self.assertIsNone(unver_by_bdf["0000:00:05.0"].duty_cycle_percent)

            # (1b) Raw `RuntimeMetricServiceStub` proves chip 0 gauge is UNSET while
            #      chip 1 gauge IS populated at `0.0%` -> chip 0 stripped, chip 1 preserved!
            fake_grpc = types.ModuleType("grpc")
            fake_grpc.insecure_channel = lambda addr, options=None: SimpleNamespace(close=lambda: None)
            fake_pb2 = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2")
            fake_pb2.MetricRequest = lambda metric_name="": SimpleNamespace(metric_name=metric_name)

            class _FakeStubV6e:
                def __init__(self, _ch: Any) -> None:
                    pass

                def GetRuntimeMetric(self, _req: Any, timeout: float = 1.0) -> Any:
                    return SimpleNamespace(
                        metric=SimpleNamespace(
                            metrics=[
                                SimpleNamespace(
                                    attribute=SimpleNamespace(value=_FakeAttr(0)),
                                    gauge=_FakeGauge(None),  # UNSET default 0.0
                                ),
                                SimpleNamespace(
                                    attribute=SimpleNamespace(value=_FakeAttr(1)),
                                    gauge=_FakeGauge(0.0),  # POPULATED genuine 0.0
                                ),
                            ]
                        )
                    )

            fake_pb2_grpc = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2_grpc")
            fake_pb2_grpc.RuntimeMetricServiceStub = _FakeStubV6e
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_mod,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc unavailable", {}),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
            ):
                snap_ver = tpu_exporter.collect_snapshot(
                    sysfs_root=v6e_sys,
                    dev_root=v6e_dev,
                    proc_root=v6e_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59442",
                    shm_root=root / "no-shm",
                )
            ver_by_bdf = {d.pci_bdf: d for d in snap_ver.devices}
            self.assertIsNone(ver_by_bdf["0000:00:04.0"].duty_cycle_percent)
            self.assertEqual(ver_by_bdf["0000:00:05.0"].duty_cycle_percent, 0.0)

            # 2. Collapsed v2/v3 chip sharing a SINGLE IOMMU group with an unrelated
            #    non-TPU PCI device MUST mark PID telemetry unavailable and omit
            #    `freetpu_tpu_active_pids`!
            same_grp_sys, same_grp_dev, same_grp_proc = _make_mock_pci_tree(
                root / "v2_same_group_non_tpu",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "5",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "5",
                    },
                    {
                        "bdf": "0000:00:09.0",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "vfio-pci",
                        "iommu_group": "5",  # non-TPU sharing same group 5!
                    },
                ],
                create_vfio_nodes=["5"],
            )
            fd_dir = same_grp_proc / "9002" / "fd"
            fd_dir.mkdir(parents=True)
            os.symlink(str(same_grp_dev / "vfio" / "5"), fd_dir / "3")
            fdinfo_dir = same_grp_proc / "9002" / "fdinfo"
            fdinfo_dir.mkdir(parents=True)
            (fdinfo_dir / "3").write_text("pos:\t0\nflags:\t02\n", encoding="utf-8")
            with _mock_vfio_char_lstat():
                sg_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=same_grp_sys,
                    dev_root=same_grp_dev,
                    proc_root=same_grp_proc,
                    tpu_info_bin=None,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(sg_snap.devices), 1)
            self.assertFalse(sg_snap.devices[0].vfio_group_exclusive)
            self.assertFalse(sg_snap.devices[0].pid_telemetry_available)
            self.assertFalse(sg_snap.pid_telemetry_available)
            self.assertEqual(sg_snap.devices[0].active_pids, [])
            self.assertNotIn(
                "freetpu_tpu_active_pids{",
                tpu_exporter.format_prometheus_metrics(sg_snap),
            )

            # 3. Subprocess helper MUST reserve stdout-serialization budget before
            #    running the optional raw duty RPC so a stalled duty RPC still
            #    returns collected HBM rows cleanly before the parent kills it!
            fake_pkg_root = root / "fake_site"
            (fake_pkg_root / "tpu_info" / "proto").mkdir(parents=True)
            (fake_pkg_root / "tpu_info" / "__init__.py").write_text("", encoding="utf-8")
            (fake_pkg_root / "tpu_info" / "device.py").write_text(
                "class TpuChip:\n    V6E = 'V6E'\n", encoding="utf-8"
            )
            (fake_pkg_root / "tpu_info" / "metrics.py").write_text(
                "from types import SimpleNamespace\n"
                "def get_chip_usage(chip, addr=None, timeout=None):\n"
                "    return [SimpleNamespace(device_id=0, memory_usage=5*1024**3, total_memory=32*1024**3, duty_cycle_pct=42.5)]\n",
                encoding="utf-8",
            )
            (fake_pkg_root / "tpu_info" / "proto" / "__init__.py").write_text("", encoding="utf-8")
            (fake_pkg_root / "tpu_info" / "proto" / "tpu_metric_service_pb2.py").write_text(
                "class MetricRequest:\n    def __init__(self, metric_name=''):\n        self.metric_name = metric_name\n",
                encoding="utf-8",
            )
            recorded_timeout_file = root / "recorded_rpc_timeout.txt"
            (fake_pkg_root / "tpu_info" / "proto" / "tpu_metric_service_pb2_grpc.py").write_text(
                "import time\n"
                "class RuntimeMetricServiceStub:\n"
                "    def __init__(self, chan):\n        pass\n"
                "    def GetRuntimeMetric(self, req, timeout=None):\n"
                f"        open({str(recorded_timeout_file)!r}, 'w', encoding='utf-8').write(str(timeout))\n"
                "        time.sleep(min(timeout or 0.5, 0.5))\n"
                "        raise TimeoutError('duty rpc deadline exceeded')\n",
                encoding="utf-8",
            )
            (fake_pkg_root / "grpc.py").write_text(
                "class _Ch:\n    def close(self):\n        pass\n"
                "def insecure_channel(addr, options=None):\n    return _Ch()\n",
                encoding="utf-8",
            )
            sub_env = dict(os.environ)
            sub_env["PYTHONPATH"] = str(fake_pkg_root) + (
                os.pathsep + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else ""
            )
            helper_timeout_s = 0.35
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    tpu_exporter._PY_METRICS_SUBPROCESS_HELPER,
                    "V6E",
                    "127.0.0.1:59443",
                    str(helper_timeout_s),
                    "auto",
                    "1",
                ],
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=helper_timeout_s + 0.5,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            helper_rows = json.loads(proc.stdout)
            self.assertEqual(len(helper_rows), 1)
            self.assertEqual(helper_rows[0]["device_id"], 0)
            self.assertEqual(helper_rows[0]["memory_usage"], 5 * 1024**3)
            self.assertEqual(helper_rows[0]["total_memory"], 32 * 1024**3)
            self.assertTrue(recorded_timeout_file.exists())
            seen_rpc_timeout = float(recorded_timeout_file.read_text(encoding="utf-8").strip())
            self.assertLess(
                seen_rpc_timeout,
                helper_timeout_s,
                f"Optional duty RPC must leave serialization reserve (< {helper_timeout_s}s), got {seen_rpc_timeout}",
            )

    def test_prometheus_rule_files_v6e_mismatched_duty_ids_v2_rep_group_pid_and_parent_deadline(self) -> None:
        from types import SimpleNamespace
        import types
        from unittest import mock

        # 1. Companion Prometheus scrape config MUST load `prometheus-alerts.yml` via `rule_files`.
        exporter_dir = Path(__file__).resolve().parent
        scrape_yml = (exporter_dir / "prometheus-scrape.yml").read_text(encoding="utf-8")
        self.assertRegex(scrape_yml, r"(?m)^rule_files:\s*$")
        self.assertIn('"prometheus-alerts.yml"', scrape_yml)
        self.assertTrue((exporter_dir / "prometheus-alerts.yml").exists())

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 2. v6e sidecar where `get_chip_usage()` returns HBM rows `{0, 1}` zipped
            #    with misassigned nonzero duties `(35.0, 88.0)` while raw protobuf duty
            #    carries IDs `{1: 35.0, 2: 88.0}`:
            #    - device 0 MUST have `duty_cycle_percent is None` (NOT 35.0!)
            #    - device 1 MUST have `duty_cycle_percent == 35.0` (ID 1, NOT ID 2's 88.0!)
            #    - ID 2's 88.0 MUST NOT attach to any joined device and appears only in unjoined duty.
            v6e_sys, v6e_dev, v6e_proc = _make_mock_pci_tree(
                root / "v6e_mismatched_duty",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "chip_id": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "chip_id": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )

            class _AttrInt:
                def __init__(self, cid: int) -> None:
                    self.int_attr = cid

                def WhichOneof(self, name: str) -> Optional[str]:
                    return "int_attr" if name == "attr" else None

            class _GaugeDbl:
                def __init__(self, val: float) -> None:
                    self.as_double = float(val)

                def WhichOneof(self, name: str) -> Optional[str]:
                    return "as_double" if name == "value" else None

                def HasField(self, field: str) -> bool:
                    return field == "as_double"

            fake_dev_mod = types.ModuleType("tpu_info.device")
            fake_dev_mod.TpuChip = SimpleNamespace(V6E="V6E")
            fake_metrics_mod = types.ModuleType("tpu_info.metrics")
            fake_metrics_mod.get_chip_usage = lambda chip, addr=None: [
                SimpleNamespace(
                    device_id=0,
                    memory_usage=4 * 1024**3,
                    total_memory=32 * 1024**3,
                    duty_cycle_pct=35.0,  # misassigned from raw ID 1!
                ),
                SimpleNamespace(
                    device_id=1,
                    memory_usage=8 * 1024**3,
                    total_memory=32 * 1024**3,
                    duty_cycle_pct=88.0,  # misassigned from raw ID 2!
                ),
            ]
            fake_grpc = types.ModuleType("grpc")
            fake_grpc.insecure_channel = lambda addr, options=None: SimpleNamespace(close=lambda: None)
            fake_pb2 = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2")
            fake_pb2.MetricRequest = lambda metric_name="": SimpleNamespace(metric_name=metric_name)

            class _MismatchStub:
                def __init__(self, _ch: Any) -> None:
                    pass

                def GetRuntimeMetric(self, _req: Any, timeout: float = 1.0) -> Any:
                    return SimpleNamespace(
                        metric=SimpleNamespace(
                            metrics=[
                                SimpleNamespace(
                                    attribute=SimpleNamespace(value=_AttrInt(1)),
                                    gauge=_GaugeDbl(35.0),
                                ),
                                SimpleNamespace(
                                    attribute=SimpleNamespace(value=_AttrInt(2)),
                                    gauge=_GaugeDbl(88.0),
                                ),
                            ]
                        )
                    )

            fake_pb2_grpc = types.ModuleType("tpu_info.proto.tpu_metric_service_pb2_grpc")
            fake_pb2_grpc.RuntimeMetricServiceStub = _MismatchStub
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "tpu_info": types.ModuleType("tpu_info"),
                        "tpu_info.device": fake_dev_mod,
                        "tpu_info.metrics": fake_metrics_mod,
                    },
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(False, "direct grpc down", {}),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_load_grpc_runtime_modules",
                    return_value=(fake_grpc, fake_pb2, fake_pb2_grpc),
                ),
            ):
                mm_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v6e_sys,
                    dev_root=v6e_dev,
                    proc_root=v6e_proc,
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:59451",
                    shm_root=root / "no-shm",
                )
            mm_by_bdf = {d.pci_bdf: d for d in mm_snap.devices}
            self.assertEqual(mm_by_bdf["0000:00:04.0"].hbm_used_bytes, 4 * 1024**3)
            self.assertIsNone(mm_by_bdf["0000:00:04.0"].duty_cycle_percent)
            self.assertEqual(mm_by_bdf["0000:00:05.0"].hbm_used_bytes, 8 * 1024**3)
            self.assertAlmostEqual(mm_by_bdf["0000:00:05.0"].duty_cycle_percent or 0.0, 35.0)
            mm_prom = tpu_exporter.format_prometheus_metrics(mm_snap)
            self.assertNotIn('pci_bdf="0000:00:04.0",device_id="0x006f",generation="v6e",vfio_device="/dev/vfio/0"} 35', mm_prom)
            joined_duty_lines = [
                line
                for line in mm_prom.splitlines()
                if line.startswith(("freetpu_tpu_duty_cycle_percent{", "freetpu_tpu_runtime_duty_cycle_percent{"))
            ]
            self.assertTrue(joined_duty_lines)
            for line in joined_duty_lines:
                self.assertNotIn("88", line)
            self.assertIn('runtime_device_id="2"} 88', mm_prom)

            # 3. Collapsed v2/v3 chip spanning 2 IOMMU groups where the REPRESENTATIVE
            #    function's VFIO group shares an unrelated non-TPU PCI device while the
            #    sibling function has an exclusive group -> PID telemetry MUST be withheld!
            rep_sys, rep_dev, rep_proc = _make_mock_pci_tree(
                root / "v2_rep_shared_sib_excl",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "5",
                    },
                    {
                        "bdf": "0000:00:09.0",
                        "vendor": "0x1af4",
                        "device": "0x1041",
                        "driver": "vfio-pci",
                        "iommu_group": "5",  # non-TPU sharing representative group 5!
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "subsystem_device": "0x004e",
                        "driver": "vfio-pci",
                        "iommu_group": "6",  # exclusive sibling group!
                    },
                ],
                create_vfio_nodes=["5", "6"],
            )
            fd_dir = rep_proc / "9003" / "fd"
            fd_dir.mkdir(parents=True)
            os.symlink(str(rep_dev / "vfio" / "5"), fd_dir / "3")
            os.symlink(str(rep_dev / "vfio" / "6"), fd_dir / "4")
            fdinfo_dir = rep_proc / "9003" / "fdinfo"
            fdinfo_dir.mkdir(parents=True)
            (fdinfo_dir / "3").write_text("pos:\t0\nflags:\t02\n", encoding="utf-8")
            (fdinfo_dir / "4").write_text("pos:\t0\nflags:\t02\n", encoding="utf-8")
            with _mock_vfio_char_lstat():
                rep_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=rep_sys,
                    dev_root=rep_dev,
                    proc_root=rep_proc,
                    tpu_info_bin=None,
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(rep_snap.devices), 1)
            self.assertFalse(rep_snap.devices[0].vfio_group_exclusive)
            self.assertFalse(rep_snap.devices[0].pid_telemetry_available)
            self.assertFalse(rep_snap.pid_telemetry_available)
            self.assertEqual(rep_snap.devices[0].active_pids, [])
            self.assertNotIn(
                "freetpu_tpu_active_pids{",
                tpu_exporter.format_prometheus_metrics(rep_snap),
            )

            # 4. Parent shared monotonic deadline accounts for slow Python startup /
            #    `tpu_info` import so optional duty verification skips/aborts in time
            #    and returns collected HBM rows BEFORE the parent kills the subprocess!
            slow_pkg = root / "slow_site"
            (slow_pkg / "tpu_info" / "proto").mkdir(parents=True)
            (slow_pkg / "tpu_info" / "__init__.py").write_text("", encoding="utf-8")
            (slow_pkg / "tpu_info" / "device.py").write_text(
                "class TpuChip:\n    V6E = 'V6E'\n", encoding="utf-8"
            )
            # Slow import consumes 0.25s of a 0.45s parent subprocess budget!
            (slow_pkg / "tpu_info" / "metrics.py").write_text(
                "import time\n"
                "from types import SimpleNamespace\n"
                "time.sleep(0.25)\n"
                "def get_chip_usage(chip, addr=None, timeout=None):\n"
                "    return [SimpleNamespace(device_id=0, memory_usage=6*1024**3, total_memory=32*1024**3, duty_cycle_pct=55.0)]\n",
                encoding="utf-8",
            )
            (slow_pkg / "tpu_info" / "proto" / "__init__.py").write_text("", encoding="utf-8")
            (slow_pkg / "tpu_info" / "proto" / "tpu_metric_service_pb2.py").write_text(
                "class MetricRequest:\n    def __init__(self, metric_name=''):\n        self.metric_name = metric_name\n",
                encoding="utf-8",
            )
            rpc_timeout_log = root / "slow_rpc_timeout.txt"
            (slow_pkg / "tpu_info" / "proto" / "tpu_metric_service_pb2_grpc.py").write_text(
                "import time\n"
                "class RuntimeMetricServiceStub:\n"
                "    def __init__(self, chan):\n        pass\n"
                "    def GetRuntimeMetric(self, req, timeout=None):\n"
                f"        open({str(rpc_timeout_log)!r}, 'w', encoding='utf-8').write(str(timeout))\n"
                "        time.sleep(timeout if timeout is not None else 1.0)\n"
                "        raise TimeoutError('stalled duty rpc')\n",
                encoding="utf-8",
            )
            (slow_pkg / "grpc.py").write_text(
                "class _Ch:\n    def close(self):\n        pass\n"
                "def insecure_channel(addr, options=None):\n    return _Ch()\n",
                encoding="utf-8",
            )
            orig_pypath = os.environ.get("PYTHONPATH")
            new_pypath = str(slow_pkg) + (os.pathsep + orig_pypath if orig_pypath else "")
            parent_timeout_s = 0.55
            orig_run_sub = tpu_exporter._run_subprocess_bounded

            def _run_with_pypath(cmd: list[str], *, timeout_s: float) -> subprocess.CompletedProcess[str]:
                env_copy = dict(os.environ)
                env_copy["PYTHONPATH"] = new_pypath
                return subprocess.run(
                    cmd,
                    env=env_copy,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )

            with (
                mock.patch.object(tpu_exporter.importlib.util, "find_spec", return_value=object()),
                mock.patch.object(tpu_exporter, "_run_subprocess_bounded", side_effect=_run_with_pypath),
            ):
                py_ok, py_err, py_rows = tpu_exporter._query_tpu_info_python_metrics(
                    tpu_exporter.discover_tpu_devices(sysfs_root=v6e_sys, dev_root=v6e_dev),
                    addr="127.0.0.1:59452",
                    timeout_s=parent_timeout_s,
                )
            self.assertTrue(py_ok, f"Slow import + stalled duty RPC must still return HBM rows: {py_err}")
            self.assertIn("0", py_rows)
            self.assertEqual(py_rows["0"].hbm_used_bytes, 6 * 1024**3)
            self.assertEqual(py_rows["0"].hbm_total_bytes, 32 * 1024**3)
            if rpc_timeout_log.exists():
                seen_t = float(rpc_timeout_log.read_text(encoding="utf-8").strip())
                # Parent budget minus >= 0.25s import minus >= 0.11s reserve -> strictly < 0.25s!
                self.assertLess(
                    seen_t,
                    parent_timeout_s - 0.25,
                    f"Duty RPC timeout must subtract startup+import time from parent deadline: {seen_t}",
                )

    def test_tpu7x_dual_chiplet_topology_metadata(self) -> None:
        # Issue #21: tpu7x Ironwood exposes 8 logical devices (2 chiplets per
        # 192 GiB package) x 96 GiB HBM3e each. 0x1ae0:0x0075 is provisional
        # pending Day-1 `lspci -nn` capture.
        self.assertEqual(tpu_exporter.TPU_PCI_DEVICES["0x0075"][0], "tpu7x")
        self.assertEqual(tpu_exporter.TPU_PCI_DEVICES["0x0076"][0], "tpu7x")
        self.assertEqual(tpu_exporter.TPU_PCI_DEVICES["0x0075"][2], 96 * 1024**3)
        self.assertEqual(tpu_exporter.TPU_PCI_DEVICES["0x0076"][2], 96 * 1024**3)
        self.assertEqual(tpu_exporter.TPU_CHIPLETS_PER_PKG["tpu7x"], 2)
        self.assertEqual(tpu_exporter.TPU_HBM_GIB_PER_LOGICAL_DEVICE["tpu7x"], 96)
        self.assertEqual(tpu_exporter.TPU_CHIPLETS_PER_PKG["v6e"], 1)
        self.assertEqual(tpu_exporter.TPU_HBM_GIB_PER_LOGICAL_DEVICE["v6e"], 32)

        def _sum_hbm_total_prom_bytes(prom_text: str) -> Tuple[int, List[int]]:
            vals: List[int] = []
            for ln in prom_text.splitlines():
                if ln.startswith("freetpu_tpu_hbm_total_bytes{"):
                    vals.append(int(ln.rsplit(" ", 1)[1]))
            return sum(vals), vals

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. 4-function (4 x 1-fn dual-chiplet) 0x0075 host: each PCI function
            #    represents a 192 GiB package (2 chiplets x 96 GiB) -> 768 GiB total
            #    in both snapshot fields and rendered Prometheus output.
            pf4_sysfs, pf4_dev, pf4_proc = _make_mock_pci_tree(
                root / "pf4",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(idx),
                        "chip_id": str(idx),
                    }
                    for idx, bdf in enumerate(
                        (
                            "0000:00:04.0",
                            "0000:00:05.0",
                            "0000:80:00.0",
                            "0000:80:01.0",
                        )
                    )
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            with _mock_vfio_char_lstat():
                pf4_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(pf4_snap.devices), 4)
            self.assertEqual(
                [d.hbm_nominal_bytes for d in pf4_snap.devices],
                [192 * 1024**3] * 4,
            )
            self.assertEqual(
                [d.hbm_total_bytes for d in pf4_snap.devices],
                [192 * 1024**3] * 4,
            )
            self.assertEqual(
                sum(d.hbm_total_bytes or 0 for d in pf4_snap.devices),
                768 * 1024**3,
            )
            pf4_prom = tpu_exporter.format_prometheus_metrics(pf4_snap)
            self._assert_valid_prometheus_text(pf4_prom)
            self.assertIn("freetpu_tpu_devices_discovered 4", pf4_prom)
            pf4_sum, pf4_vals = _sum_hbm_total_prom_bytes(pf4_prom)
            self.assertEqual(pf4_vals, [192 * 1024**3] * 4)
            self.assertEqual(pf4_sum, 768 * 1024**3)

            # 2. 8-function (4 x 2-fn) 0x0075 multifunction host: each PCI function
            #    exposes 1 logical chiplet (96 GiB) -> 8 x 96 GiB = 768 GiB total.
            pf8_sysfs, pf8_dev, pf8_proc = _make_mock_pci_tree(
                root / "pf8",
                devices=[
                    {
                        "bdf": f"0000:00:0{4 + (i // 2):x}.{i % 2}",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(8)
                ],
                create_vfio_nodes=[str(i) for i in range(8)],
            )
            with _mock_vfio_char_lstat():
                pf8_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf8_sysfs,
                    dev_root=pf8_dev,
                    proc_root=pf8_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(len(pf8_snap.devices), 8)
            self.assertEqual(
                [d.hbm_nominal_bytes for d in pf8_snap.devices],
                [96 * 1024**3] * 8,
            )
            pf8_prom = tpu_exporter.format_prometheus_metrics(pf8_snap)
            self._assert_valid_prometheus_text(pf8_prom)
            self.assertIn("freetpu_tpu_devices_discovered 8", pf8_prom)
            pf8_sum, pf8_vals = _sum_hbm_total_prom_bytes(pf8_prom)
            self.assertEqual(pf8_vals, [96 * 1024**3] * 8)
            self.assertEqual(pf8_sum, 768 * 1024**3)

            # 3. 4 x 1-fn 0x0075 with mapped 8-chiplet runtime telemetry keeps
            #    package hbm_total_bytes at 192 GiB (4 x 192 = 768 GiB, never clobbered
            #    to single-chiplet 96 GiB).
            pf4_cli = root / "mock-pf4-8chip-tpu-info.sh"
            pf4_rows = "\n".join(
                f"| {i:<9} | 12.0 GiB / 96.0 GiB       | [##........] 12.5% | 10.0%              | 25.0%                 |"
                for i in range(8)
            )
            pf4_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                f"{pf4_rows}\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            pf4_cli.chmod(0o755)
            pf4_map = {
                "0000:00:04.0": "0",
                "0000:00:05.0": "2",
                "0000:80:00.0": "4",
                "0000:80:01.0": "6",
            }
            with _mock_vfio_char_lstat():
                pf4_rt_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=str(pf4_cli),
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                    chip_id_map=pf4_map,
                )
            self.assertEqual(
                [d.hbm_total_bytes for d in pf4_rt_snap.devices],
                [192 * 1024**3] * 4,
            )
            self.assertEqual(
                sum(d.hbm_total_bytes or 0 for d in pf4_rt_snap.devices),
                768 * 1024**3,
            )

            # 4. Partial 4-row runtime output for 4 x 1-fn 0x0075 (expects 8 logical
            #    devices): both sidecar (4-row gRPC -> Python fallback) and host mode
            #    (4-row CLI -> Python/gRPC fallback) keep trying until 8 rows arrive,
            #    while package `hbm_total_bytes` stays 192 GiB per PCI function.
            eight_rows = {
                str(i): tpu_exporter._TpuInfoRow(
                    chip_key=str(i),
                    hbm_used_bytes=4 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    hbm_bw_util_percent=5.0,
                    duty_cycle_percent=10.0,
                    in_util_table=True,
                )
                for i in range(8)
            }
            four_rows = {str(i): eight_rows[str(i)] for i in range(4)}

            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, four_rows),
                ) as spy_grpc,
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(True, None, eight_rows),
                ) as spy_py,
            ):
                pf4_fb_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=str(pf4_cli),
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                    chip_id_map=pf4_map,
                )
            self.assertEqual(spy_grpc.call_count, 1)
            self.assertEqual(spy_py.call_count, 1)
            self.assertEqual(len(pf4_fb_snap.runtime_utilization), 8)
            self.assertEqual(
                [d.hbm_total_bytes for d in pf4_fb_snap.devices],
                [192 * 1024**3] * 4,
            )

            pf4_partial_cli = root / "mock-pf4-partial4-tpu-info.sh"
            pf4_partial_rows = "\n".join(
                f"| {i:<9} | 12.0 GiB / 96.0 GiB       | [##........] 12.5% | 10.0%              | 25.0%                 |"
                for i in range(4)
            )
            pf4_partial_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                f"{pf4_partial_rows}\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            pf4_partial_cli.chmod(0o755)
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(True, None, eight_rows),
                ) as spy_host_py,
            ):
                pf4_host_fb_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=str(pf4_partial_cli),
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                    chip_id_map=pf4_map,
                )
            self.assertEqual(spy_host_py.call_count, 1)
            self.assertEqual(len(pf4_host_fb_snap.runtime_utilization), 8)
            self.assertEqual(
                [d.hbm_total_bytes for d in pf4_host_fb_snap.devices],
                [192 * 1024**3] * 4,
            )

            # 5. `.1`-only 0x0075 orphans fall back to single-chiplet (96 GiB/fn);
            #    sentinel "-1" sysfs chip_id and canonical "00" vs "0" still resolve
            #    dual-chiplet (192 GiB/fn) cleanly.
            dot1_sysfs, dot1_dev, dot1_proc = _make_mock_pci_tree(
                root / "dot1",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(idx),
                        "chip_id": str(idx),
                    }
                    for idx, bdf in enumerate(
                        (
                            "0000:00:04.1",
                            "0000:00:05.1",
                            "0000:80:00.1",
                            "0000:80:01.1",
                        )
                    )
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            with _mock_vfio_char_lstat():
                dot1_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=dot1_sysfs,
                    dev_root=dot1_dev,
                    proc_root=dot1_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in dot1_snap.devices],
                [96 * 1024**3] * 4,
            )

            sent_sysfs, sent_dev, sent_proc = _make_mock_pci_tree(
                root / "sentinel",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(idx),
                        "chip_id": cid,
                    }
                    for idx, (bdf, cid) in enumerate(
                        (
                            ("0000:00:04.0", "-1"),
                            ("0000:00:05.0", "-1"),
                            ("0000:80:00.0", "00"),
                            ("0000:80:01.0", "01"),
                        )
                    )
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            with _mock_vfio_char_lstat():
                sent_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sent_sysfs,
                    dev_root=sent_dev,
                    proc_root=sent_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in sent_snap.devices],
                [192 * 1024**3] * 4,
            )

            # 6. Two PCIe roots sharing NUMA node 0 keep distinct root domains (768 GiB);
            #    two downstream buses under one root link cleanly to 2-fn (384 GiB).
            roots_sys, roots_dev, roots_proc = _make_mock_pci_tree(
                root / "two_roots_numa0",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(idx),
                        "numa_node": "0",
                        "chip_id": str(idx % 2),
                    }
                    for idx, bdf in enumerate(
                        (
                            "0000:00:04.0",
                            "0000:00:05.0",
                            "0000:80:00.0",
                            "0000:80:01.0",
                        )
                    )
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            with _mock_vfio_char_lstat():
                roots_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=roots_sys,
                    dev_root=roots_dev,
                    proc_root=roots_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in roots_snap.devices],
                [192 * 1024**3] * 4,
            )

            # Two downstream switch buses under single PCIe root pci0000:00 (`numa_node=-1`).
            br_root = root / "bridged_root"
            br_sys = br_root / "sys"
            br_dev = br_root / "dev"
            br_proc = br_root / "proc"
            (br_sys / "bus" / "pci" / "devices").mkdir(parents=True, exist_ok=True)
            (br_sys / "kernel" / "iommu_groups").mkdir(parents=True, exist_ok=True)
            (br_dev / "vfio").mkdir(parents=True, exist_ok=True)
            br_proc.mkdir(parents=True, exist_ok=True)
            for idx, (bdf, sub_bus, cid) in enumerate(
                [
                    ("0000:01:00.0", "0000:00:01.0", "0"),
                    ("0000:02:00.0", "0000:00:02.0", "0"),
                    ("0000:03:00.0", "0000:00:03.0", "1"),
                    ("0000:04:00.0", "0000:00:04.0", "1"),
                ]
            ):
                ep = br_sys / "devices" / "pci0000:00" / sub_bus / bdf
                ep.mkdir(parents=True, exist_ok=True)
                (ep / "vendor").write_text("0x1ae0\n", encoding="utf-8")
                (ep / "device").write_text("0x0075\n", encoding="utf-8")
                (ep / "subsystem_device").write_text("0x0000\n", encoding="utf-8")
                (ep / "numa_node").write_text("-1\n", encoding="utf-8")
                (ep / "chip_id").write_text(f"{cid}\n", encoding="utf-8")
                drv = br_sys / "bus" / "pci" / "drivers" / "vfio-pci"
                drv.mkdir(parents=True, exist_ok=True)
                (ep / "driver").symlink_to(drv)
                grp_dir = br_sys / "kernel" / "iommu_groups" / str(idx)
                (grp_dir / "devices").mkdir(parents=True, exist_ok=True)
                (grp_dir / "devices" / bdf).symlink_to(ep)
                (ep / "iommu_group").symlink_to(grp_dir)
                (br_dev / "vfio" / str(idx)).write_text("", encoding="utf-8")
                (br_sys / "bus" / "pci" / "devices" / bdf).symlink_to(ep)
            (br_dev / "vfio" / "vfio").write_text("", encoding="utf-8")
            with _mock_vfio_char_lstat():
                br_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=br_sys,
                    dev_root=br_dev,
                    proc_root=br_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in br_snap.devices],
                [96 * 1024**3] * 4,
            )

            # 7. Canonicalized `0,00` and `1,01` sysfs IDs collapse to shared pairs,
            #    physical_chip_map / tpu7x_pci_layout="2fn" matches CDI 384 GiB, and
            #    `0,2,4,6` mapped packages missing device 7 trigger fallback!
            pad_sys, pad_dev, pad_proc = _make_mock_pci_tree(
                root / "pad_ids",
                devices=[
                    {
                        "bdf": bdf,
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(idx),
                        "chip_id": cid,
                    }
                    for idx, (bdf, cid) in enumerate(
                        [
                            ("0000:00:04.0", "0"),
                            ("0000:00:05.0", "00"),
                            ("0000:00:06.0", "1"),
                            ("0000:00:07.0", "01"),
                        ]
                    )
                ],
                create_vfio_nodes=["0", "1", "2", "3"],
            )
            with _mock_vfio_char_lstat():
                pad_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pad_sys,
                    dev_root=pad_dev,
                    proc_root=pad_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertTrue(all(d.runtime_chip_id is None for d in pad_snap.devices))
            self.assertEqual(
                [d.hbm_nominal_bytes for d in pad_snap.devices],
                [96 * 1024**3] * 4,
            )

            nosid_sys, nosid_dev, nosid_proc = _make_mock_pci_tree(
                root / "nosid_4fn",
                devices=[
                    {
                        "bdf": f"0000:00:0{4 + i:x}.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": str(i),
                    }
                    for i in range(4)
                ],
                create_vfio_nodes=["0", "1", "2", "3"],
            )
            with _mock_vfio_char_lstat():
                pmap_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=nosid_sys,
                    dev_root=nosid_dev,
                    proc_root=nosid_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                    physical_chip_map={
                        "0000:00:04.0": 0,
                        "0000:00:05.0": 0,
                        "0000:00:06.0": 1,
                        "0000:00:07.0": 1,
                    },
                )
                l2_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=nosid_sys,
                    dev_root=nosid_dev,
                    proc_root=nosid_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                    tpu7x_pci_layout="2fn",
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in pmap_snap.devices],
                [96 * 1024**3] * 4,
            )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in l2_snap.devices],
                [96 * 1024**3] * 4,
            )

            base_even_map = {
                "0000:00:04.0": "0",
                "0000:00:05.0": "2",
                "0000:80:00.0": "4",
                "0000:80:01.0": "6",
            }
            missing7_rows = {
                str(cid): tpu_exporter._TpuInfoRow(
                    chip_key=str(cid),
                    hbm_used_bytes=4 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    hbm_bw_util_percent=5.0,
                    duty_cycle_percent=10.0,
                    in_util_table=True,
                )
                for cid in (0, 1, 2, 3, 4, 5, 6, 8)
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, missing7_rows),
                ) as spy_even_grpc,
                mock.patch.object(
                    tpu_exporter,
                    "_query_tpu_info_python_metrics",
                    return_value=(True, None, eight_rows),
                ) as spy_even_py,
            ):
                miss7_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=str(pf4_cli),
                    skip_pid_scan=True,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                    chip_id_map=base_even_map,
                )
            self.assertEqual(spy_even_grpc.call_count, 1)
            self.assertEqual(spy_even_py.call_count, 1)
            self.assertTrue(
                {str(i) for i in range(8)}.issubset(
                    {r.runtime_chip for r in miss7_snap.runtime_utilization}
                )
            )

            # 8. Reject negative `-1` and conflicting D2D-pair logical IDs (`0` & `1`),
            #    physical_chip_map deterministically attributes all 8 chiplets (0..7)
            #    to 4 packages, single entry `3` expects `(2,3)`, CLI `"00"` canonicalizes
            #    to `"0"`, and unrelated absent BDF does not flip 4x1-fn layout.
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    pf4_rt_snap.devices, {"0000:00:04.0": "-1"}
                )
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    pf4_rt_snap.devices,
                    {"0000:00:04.0": "0", "0000:00:05.0": "1"},
                )

            phys_map = {
                "0000:00:04.0": 0,
                "0000:00:05.0": 1,
                "0000:80:00.0": 2,
                "0000:80:01.0": 3,
            }
            with _mock_vfio_char_lstat():
                phys_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=str(pf4_cli),
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                    physical_chip_map=phys_map,
                )
            rt_bdf_map = {
                r.runtime_chip: r.mapped_pci_bdf for r in phys_snap.runtime_utilization
            }
            self.assertEqual(rt_bdf_map["0"], "0000:00:04.0")
            self.assertEqual(rt_bdf_map["1"], "0000:00:04.0")
            self.assertEqual(rt_bdf_map["6"], "0000:80:01.0")
            self.assertEqual(rt_bdf_map["7"], "0000:80:01.0")
            self.assertEqual(
                [d.hbm_used_bytes for d in phys_snap.devices],
                [24 * 1024**3] * 4,
            )

            single_3_expected = tpu_exporter._expected_runtime_ids_for_devices(
                pf4_rt_snap.devices,
                set(),
                {"0000:80:01.0": "3"},
                dual_chiplet_pkg_bdfs={d.pci_bdf for d in pf4_rt_snap.devices},
            )
            self.assertEqual(single_3_expected, {"2", "3"})

            dup_zero_cli = root / "mock-dup00-tpu-info.sh"
            dup_zero_rows = "\n".join(
                f"| {cid:<9} | 12.0 GiB / 96.0 GiB       | [##........] 12.5% | 10.0%              | 25.0%                 |"
                for cid in ("00", "0", "1", "2", "3", "4", "5", "6")
            )
            dup_zero_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                f"{dup_zero_rows}\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            dup_zero_cli.chmod(0o755)
            parsed_dup = tpu_exporter.parse_tpu_info_output(
                dup_zero_cli.read_text(encoding="utf-8").split("<<'EOF'\n", 1)[1].rsplit("\nEOF", 1)[0]
            )
            self.assertEqual(len(parsed_dup), 7)
            self.assertFalse(
                tpu_exporter._has_complete_utilization(
                    parsed_dup, expected_runtime_ids=None, min_expected_rows=8
                )
            )

            with _mock_vfio_char_lstat():
                unrel_abs_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin=None,
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                    physical_chip_map={"0000:c0:00.0": 9},
                )
            self.assertEqual(
                [d.hbm_nominal_bytes for d in unrel_abs_snap.devices],
                [192 * 1024**3] * 4,
            )

            # Round-4 regressions:
            # (a) CLI startup passes --physical-chip-map and --tpu7x-pci-layout to validate_chip_id_map.
            pf4_bdfs = [d.pci_bdf for d in pf4_snap.devices]
            cli4_map = json.dumps({bdf: i for i, bdf in enumerate(pf4_bdfs)})
            cli4_phys = json.dumps({bdf: i // 2 for i, bdf in enumerate(pf4_bdfs)})
            with _mock_vfio_char_lstat(), mock.patch.object(sys, "stdout", new_callable=io.StringIO):
                rc_2fn = tpu_exporter.main(
                    [
                        "--sysfs-root",
                        str(pf4_sysfs),
                        "--dev-root",
                        str(pf4_dev),
                        "--proc-root",
                        str(pf4_proc),
                        "--tpu-info-bin",
                        "",
                        "--runtime-metrics-addr",
                        "",
                        "--shm-root",
                        str(root / "no-shm"),
                        "--chip-id-map",
                        cli4_map,
                        "--tpu7x-pci-layout",
                        "2fn",
                        "--once",
                    ]
                )
                rc_phys = tpu_exporter.main(
                    [
                        "--sysfs-root",
                        str(pf4_sysfs),
                        "--dev-root",
                        str(pf4_dev),
                        "--proc-root",
                        str(pf4_proc),
                        "--tpu-info-bin",
                        "",
                        "--runtime-metrics-addr",
                        "",
                        "--shm-root",
                        str(root / "no-shm"),
                        "--chip-id-map",
                        cli4_map,
                        "--physical-chip-map",
                        cli4_phys,
                        "--once",
                    ]
                )
            self.assertEqual(rc_2fn, 0)
            self.assertEqual(rc_phys, 0)

            # (b) Same-bus and bridged absent mapped partners drop 1-fn dual-chiplet 192->96 GiB.
            sb_sysfs, sb_dev, sb_proc = _make_mock_pci_tree(
                root / "sb_abs_env",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            sb_devs = tpu_exporter.discover_tpu_devices(
                sysfs_root=sb_sysfs,
                dev_root=sb_dev,
                physical_chip_map={"0000:00:04.0": 0, "0000:00:05.0": 0},
            )
            self.assertEqual([d.hbm_nominal_bytes for d in sb_devs], [96 * 1024**3])
            br_sysfs, br_dev, br_proc = _make_mock_pci_tree(
                root / "br_abs_env",
                devices=[
                    {
                        "bdf": "0000:04:00.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                    }
                ],
                create_vfio_nodes=["0"],
            )
            br_rp = br_sysfs / "devices" / "pci0000:00" / "0000:00:01.0"
            br_rp.mkdir(parents=True, exist_ok=True)
            (br_rp / "secondary_bus_number").write_text("0x04\n", encoding="utf-8")
            (br_rp / "subordinate_bus_number").write_text("0x04\n", encoding="utf-8")
            src_ep = br_sysfs / "bus" / "pci" / "devices" / "0000:04:00.0"
            dst_ep = br_rp / "0000:04:00.0"
            shutil.move(str(src_ep), str(dst_ep))
            src_ep.symlink_to(dst_ep)
            igrp_ep = br_sysfs / "kernel" / "iommu_groups" / "0" / "devices" / "0000:04:00.0"
            igrp_ep.unlink()
            igrp_ep.symlink_to(dst_ep)
            (br_sysfs / "bus" / "pci" / "devices" / "0000:00:01.0").symlink_to(br_rp)
            br_dev_node = br_sysfs / "devices" / "pci0000:00" / "0000:00:02.0"
            br_dev_node.mkdir(parents=True, exist_ok=True)
            (br_dev_node / "secondary_bus_number").write_text("0x05\n", encoding="utf-8")
            (br_dev_node / "subordinate_bus_number").write_text("0x05\n", encoding="utf-8")
            (br_sysfs / "bus" / "pci" / "devices" / "0000:00:02.0").symlink_to(br_dev_node)
            br_devs = tpu_exporter.discover_tpu_devices(
                sysfs_root=br_sysfs,
                dev_root=br_dev,
                physical_chip_map={"0000:04:00.0": 0, "0000:05:00.0": 0},
            )
            self.assertEqual(br_devs[0].pcie_root, "0000:00")
            self.assertEqual([d.hbm_nominal_bytes for d in br_devs], [96 * 1024**3])

            # (c) Physical ID 32768 exceeds bounded logical runtime IDs (<= 65535), omitted from expected IDs.
            self.assertEqual(
                tpu_exporter._expected_runtime_ids_for_devices(
                    pf4_rt_snap.devices,
                    set(),
                    None,
                    dual_chiplet_pkg_bdfs={d.pci_bdf for d in pf4_rt_snap.devices},
                    physical_chip_map={
                        pf4_rt_snap.devices[0].pci_bdf: 32765,
                        pf4_rt_snap.devices[3].pci_bdf: 32768,
                    },
                ),
                {"65530", "65531"},
            )

            # (d) Malformed utilization keys ('000000', '-1', '²', '65536') excluded from coverage.
            for bad_k in ("000000", "-1", "²", "65536"):
                bad_rows_txt = "\n".join(
                    f"| {cid:<9} | 12.0 GiB / 96.0 GiB       | [##........] 12.5% | 10.0%              | 25.0%                 |"
                    for cid in ("0", "1", "2", "3", "4", "5", "6", bad_k)
                )
                parsed_bad = tpu_exporter.parse_tpu_info_output(
                    "TPU Device Status\n"
                    "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                    "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                    "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                    f"{bad_rows_txt}\n"
                    "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                )
                self.assertFalse(
                    tpu_exporter._has_complete_utilization(parsed_bad, min_expected_rows=8)
                )

            # (e) Expanded D2D pair vs single-device runtime ID collision checked in one ownership table.
            mix_sysfs, mix_dev, mix_proc = _make_mock_pci_tree(
                root / "mix_d2d_v5e_env",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                    },
                    {
                        "bdf": "0000:80:00.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "numa_node": "1",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            mix_devs = tpu_exporter.discover_tpu_devices(sysfs_root=mix_sysfs, dev_root=mix_dev)
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    mix_devs, {"0000:00:04.0": "0", "0000:80:00.0": "1"}
                )
            col_cli = root / "mock-collision-tpu-info.sh"
            col_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 10.0 GiB / 96.0 GiB       | [##........] 10.4% | 10.0%              | 25.0%                 |\n"
                "| 1         | 12.0 GiB / 96.0 GiB       | [##........] 12.5% | 10.0%              | 25.0%                 |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            col_cli.chmod(0o755)
            with _mock_vfio_char_lstat():
                with self.assertRaises(ValueError):
                    tpu_exporter.collect_snapshot(
                        sysfs_root=mix_sysfs,
                        dev_root=mix_dev,
                        proc_root=mix_proc,
                        tpu_info_bin=str(col_cli),
                        runtime_metrics_addr="",
                        shm_root=root / "no-shm",
                        physical_chip_map={"0000:00:04.0": 0},
                        chip_id_map={"0000:80:00.0": "1"},
                    )
                with mock.patch.object(tpu_exporter, "validate_chip_id_map"):
                    col_snap = tpu_exporter.collect_snapshot(
                        sysfs_root=mix_sysfs,
                        dev_root=mix_dev,
                        proc_root=mix_proc,
                        tpu_info_bin=str(col_cli),
                        runtime_metrics_addr="",
                        shm_root=root / "no-shm",
                        physical_chip_map={"0000:00:04.0": 0},
                        chip_id_map={"0000:80:00.0": "1"},
                    )
            # Neither device steals colliding row '1' and runtime row '1' stays unmapped.
            self.assertIsNone(col_snap.devices[0].hbm_used_bytes)
            self.assertIsNone(col_snap.devices[1].hbm_used_bytes)
            self.assertIsNone(
                next(r for r in col_snap.runtime_utilization if r.runtime_chip == "1").mapped_pci_bdf
            )

            # (f) Direct BDF / exclusive VFIO utilization row on 1-fn Ironwood retains attribution.
            bdf_row_cli = root / "mock-direct-bdf-tpu-info.sh"
            bdf_row_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+--------------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID    | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+--------------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0000:00:04.0 | 48.0 GiB / 192.0 GiB      | [###.......] 25.0% | 15.0%              | 50.0%                 |\n"
                "+--------------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            bdf_row_cli.chmod(0o755)
            with _mock_vfio_char_lstat():
                bdf_row_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sb_sysfs,
                    dev_root=sb_dev,
                    proc_root=sb_proc,
                    tpu_info_bin=str(bdf_row_cli),
                    runtime_metrics_addr="",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(bdf_row_snap.devices[0].hbm_used_bytes, 48 * 1024**3)
            self.assertEqual(
                next(
                    r
                    for r in bdf_row_snap.runtime_utilization
                    if r.runtime_chip == "0000:00:04.0"
                ).mapped_pci_bdf,
                "0000:00:04.0",
            )

            # Round 5 exporter regressions:
            # (g) End-to-end bridged collect_snapshot resolves PCIe root before validate_chip_id_map & HBM accounting.
            with _mock_vfio_char_lstat():
                br_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=br_sysfs,
                    dev_root=br_dev,
                    proc_root=br_proc,
                    tpu_info_bin="",
                    shm_root=root / "no-shm",
                    physical_chip_map={"0000:04:00.0": 0, "0000:05:00.0": 0},
                )
            self.assertEqual([d.hbm_nominal_bytes for d in br_snap.devices], [96 * 1024**3])
            self.assertEqual([d.pcie_root for d in br_snap.devices], ["0000:00"])

            # (h) Folded legacy 0x0027 sibling_pci_bdfs excluded when inferring 1-fn Ironwood pairs alongside 0x0075.
            leg_sysfs, leg_dev, _leg_proc = _make_mock_pci_tree(
                root / "leg_sibling_bdf",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0027",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "numa_node": "0",
                    },
                    {
                        "bdf": "0000:00:05.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                        "numa_node": "0",
                    },
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            leg_devs = tpu_exporter.discover_tpu_devices(
                sysfs_root=leg_sysfs,
                dev_root=leg_dev,
                physical_chip_map={
                    "0000:00:04.0": 0,
                    "0000:00:04.1": 0,
                    "0000:00:05.0": 0,
                },
            )
            self.assertEqual(
                leg_devs[0].sibling_pci_bdfs,
                ["0000:00:04.0", "0000:00:04.1"],
            )
            self.assertEqual(leg_devs[1].pci_bdf, "0000:00:05.0")
            self.assertEqual(leg_devs[1].hbm_nominal_bytes, 192 * 1024**3)
            self.assertEqual(
                tpu_exporter._tpu7x_dual_chiplet_pkg_bdfs(
                    leg_devs,
                    physical_chip_map={
                        "0000:00:04.0": 0,
                        "0000:00:04.1": 0,
                        "0000:00:05.0": 0,
                    },
                ),
                {"0000:00:05.0"},
            )

            # (i) Incomplete gRPC (7 chiplet rows 0..6 + package BDF row) falls back to full 0..7 CLI rows;
            #     and dual BDF + exclusive VFIO rows merge onto one package BDF on 1-fn Ironwood.
            grpc_partial_with_pkg_bdf = {
                str(cid): tpu_exporter._TpuInfoRow(
                    chip_key=str(cid),
                    hbm_used_bytes=12 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    duty_cycle_percent=25.0,
                    in_util_table=True,
                )
                for cid in range(7)
            }
            grpc_partial_with_pkg_bdf["0000:00:07.0"] = tpu_exporter._TpuInfoRow(
                chip_key="0000:00:07.0",
                hbm_used_bytes=24 * 1024**3,
                hbm_total_bytes=192 * 1024**3,
                duty_cycle_percent=25.0,
                in_util_table=True,
            )
            cli_full_8 = (
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                + "\n".join(
                    f"| {cid:<9} | 20.0 GiB / 96.0 GiB       | [##........] 20.8% | 10.0%              | 40.0%                 |"
                    for cid in range(8)
                )
                + "\n+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, grpc_partial_with_pkg_bdf),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_run_tpu_info",
                    return_value=(
                        True,
                        None,
                        tpu_exporter.parse_tpu_info_output(cli_full_8),
                    ),
                ) as mock_cli_fall,
            ):
                fb_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=pf4_sysfs,
                    dev_root=pf4_dev,
                    proc_root=pf4_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                    chip_id_map=pf4_map,
                )
            self.assertEqual(mock_cli_fall.call_count, 1)
            self.assertEqual(
                [d.hbm_used_bytes for d in fb_snap.devices],
                [24 * 1024**3, 24 * 1024**3, 24 * 1024**3, 32 * 1024**3],
            )

            grpc_bdf_duty = {
                "0000:00:04.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:00:04.0",
                    duty_cycle_percent=66.0,
                    in_util_table=True,
                )
            }
            cli_vfio_hbm = (
                "TPU Device Status\n"
                "+------------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID  | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+------------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| /dev/vfio/0| 50.0 GiB / 192.0 GiB      | [###.......] 26.0% | N/A                | N/A                   |\n"
                "+------------+---------------------------+--------------------+--------------------+-----------------------+\n"
            )
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, grpc_bdf_duty),
                ),
                mock.patch.object(
                    tpu_exporter,
                    "_run_tpu_info",
                    return_value=(
                        True,
                        None,
                        tpu_exporter.parse_tpu_info_output(cli_vfio_hbm),
                    ),
                ),
            ):
                alias_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sb_sysfs,
                    dev_root=sb_dev,
                    proc_root=sb_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertEqual(alias_snap.devices[0].hbm_used_bytes, 50 * 1024**3)
            self.assertEqual(alias_snap.devices[0].duty_cycle_percent, 66.0)
            self.assertEqual(len(alias_snap.runtime_utilization), 1)
            self.assertEqual(alias_snap.runtime_utilization[0].mapped_pci_bdf, "0000:00:04.0")

            # (j) Non-exclusive IOMMU group (shared with non-TPU PCI device) rejected for /dev/vfio/<g> mapping & attribution.
            ne_sysfs, ne_dev, ne_proc = _make_mock_pci_tree(
                root / "non_excl_vfio",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "7",
                        "numa_node": "0",
                    }
                ],
                create_vfio_nodes=["7"],
            )
            extra_dev = ne_sysfs / "devices" / "0000:00:05.0"
            extra_dev.mkdir(parents=True, exist_ok=True)
            (ne_sysfs / "kernel" / "iommu_groups" / "7" / "devices" / "0000:00:05.0").symlink_to(
                extra_dev
            )
            ne_devs = tpu_exporter.discover_tpu_devices(sysfs_root=ne_sysfs, dev_root=ne_dev)
            self.assertFalse(ne_devs[0].vfio_group_exclusive)
            with self.assertRaisesRegex(ValueError, "non-exclusive VFIO group"):
                tpu_exporter.validate_chip_id_map(ne_devs, {"/dev/vfio/7": "0"})
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(
                        True,
                        None,
                        {
                            "/dev/vfio/7": tpu_exporter._TpuInfoRow(
                                chip_key="/dev/vfio/7",
                                hbm_used_bytes=10 * 1024**3,
                                hbm_total_bytes=192 * 1024**3,
                                duty_cycle_percent=10.0,
                                in_util_table=True,
                            )
                        },
                    ),
                ),
            ):
                ne_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=ne_sysfs,
                    dev_root=ne_dev,
                    proc_root=ne_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertIsNone(ne_snap.devices[0].hbm_used_bytes)
            self.assertIsNone(ne_snap.runtime_utilization[0].mapped_pci_bdf)

            # (k) Unified ownership collision on chiplet 2 ALSO marks D2D sibling 3 ambiguous,
            #     and `_verified_row_alias_map` retains explicit BDF rows on colliding v5e.
            r6_col_sysfs, r6_col_dev, r6_col_proc = _make_mock_pci_tree(
                root / "r6_col_sib",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                        "chip_id": "2",
                    },
                    {
                        "bdf": "0000:80:00.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "numa_node": "1",
                        "chip_id": "2",
                    },
                    {
                        "bdf": "0000:80:01.0",
                        "vendor": "0x1ae0",
                        "device": "0x0063",
                        "driver": "vfio-pci",
                        "iommu_group": "2",
                        "numa_node": "1",
                        "chip_id": "3",
                    },
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            r6_col_grpc = {
                "3": tpu_exporter._TpuInfoRow(
                    chip_key="3",
                    hbm_used_bytes=10 * 1024**3,
                    hbm_total_bytes=16 * 1024**3,
                    duty_cycle_percent=50.0,
                    in_util_table=True,
                ),
                "0000:80:01.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:80:01.0",
                    hbm_used_bytes=11 * 1024**3,
                    hbm_total_bytes=16 * 1024**3,
                    duty_cycle_percent=77.0,
                    in_util_table=True,
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, r6_col_grpc),
                ),
                mock.patch.object(
                    tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})
                ),
            ):
                for map_kwargs in (
                    {"physical_chip_map": {"0000:00:04.0": 1}},
                    {"chip_id_map": {"0000:00:04.0": "2"}},
                ):
                    r6_col_snap = tpu_exporter.collect_snapshot(
                        sysfs_root=r6_col_sysfs,
                        dev_root=r6_col_dev,
                        proc_root=r6_col_proc,
                        tpu_info_bin="tpu-info",
                        tpu_info_timeout_s=2.0,
                        runtime_metrics_addr="127.0.0.1:8431",
                        shm_root=root / "no-shm",
                        **map_kwargs,
                    )
                    self.assertIsNone(r6_col_snap.devices[0].hbm_used_bytes)
                    self.assertIsNone(r6_col_snap.devices[1].hbm_used_bytes)
                    self.assertEqual(r6_col_snap.devices[2].duty_cycle_percent, 77.0)
                    self.assertEqual(r6_col_snap.devices[2].hbm_used_bytes, 11 * 1024**3)
                    self.assertIsNone(
                        next(
                            r for r in r6_col_snap.runtime_utilization if r.runtime_chip == "3"
                        ).mapped_pci_bdf
                    )

            # (l) `_has_complete_utilization`: ignores unknown /dev/vfio/999 AND counts verified unmapped BDF on mixed host.
            self.assertFalse(
                tpu_exporter._has_complete_utilization(
                    {
                        "/dev/vfio/999": tpu_exporter._TpuInfoRow(
                            chip_key="/dev/vfio/999",
                            hbm_used_bytes=1024,
                            hbm_total_bytes=1024,
                            duty_cycle_percent=1.0,
                            in_util_table=True,
                        )
                    },
                    min_expected_rows=1,
                    verified_row_aliases={"0000:00:04.0": "0000:00:04.0"},
                )
            )
            self.assertTrue(
                tpu_exporter._has_complete_utilization(
                    {
                        "0": tpu_exporter._TpuInfoRow(
                            chip_key="0",
                            hbm_used_bytes=1024,
                            hbm_total_bytes=1024,
                            duty_cycle_percent=1.0,
                            in_util_table=True,
                        ),
                        "0000:00:05.0": tpu_exporter._TpuInfoRow(
                            chip_key="0000:00:05.0",
                            hbm_used_bytes=1024,
                            hbm_total_bytes=1024,
                            duty_cycle_percent=2.0,
                            in_util_table=True,
                        ),
                    },
                    expected_runtime_ids={"0"},
                    min_expected_rows=2,
                    verified_row_aliases={
                        "0000:00:04.0": "0",
                        "0": "0",
                        "0000:00:05.0": "0000:00:05.0",
                    },
                )
            )

            # (m) Empty /sys/kernel/iommu_groups/<g>/devices dir fails exclusivity cleanly.
            empty_grp_sys, empty_grp_dev, _ = _make_mock_pci_tree(
                root / "empty_iommu_grp_devs",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "8",
                        "numa_node": "0",
                    }
                ],
                create_vfio_nodes=["8"],
            )
            shutil.rmtree(empty_grp_sys / "kernel" / "iommu_groups" / "8" / "devices")
            (empty_grp_sys / "kernel" / "iommu_groups" / "8" / "devices").mkdir(parents=True)
            eg_devs = tpu_exporter.discover_tpu_devices(
                sysfs_root=empty_grp_sys, dev_root=empty_grp_dev
            )
            self.assertFalse(eg_devs[0].vfio_group_exclusive)

            # (n) Summed chiplet HBM + package BDF duty/bandwidth readings combine without dropping package duty/bw.
            combo_grpc = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0",
                    hbm_used_bytes=10 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    in_util_table=True,
                ),
                "1": tpu_exporter._TpuInfoRow(
                    chip_key="1",
                    hbm_used_bytes=20 * 1024**3,
                    hbm_total_bytes=96 * 1024**3,
                    in_util_table=True,
                ),
                "0000:00:04.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:00:04.0",
                    hbm_total_bytes=192 * 1024**3,
                    duty_cycle_percent=65.0,
                    hbm_bw_util_percent=42.0,
                    in_util_table=True,
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, combo_grpc),
                ),
            ):
                combo_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sb_sysfs,
                    dev_root=sb_dev,
                    proc_root=sb_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                    physical_chip_map={"0000:00:04.0": 0},
                )
            self.assertEqual(combo_snap.devices[0].hbm_used_bytes, 30 * 1024**3)
            self.assertEqual(combo_snap.devices[0].duty_cycle_percent, 65.0)
            self.assertEqual(combo_snap.devices[0].hbm_bandwidth_utilization_percent, 42.0)

            # (o) Orphaned 0x0076 reporting chip_id="1" reserves plausible logical IDs {0,1,2,3}
            #     so colocated unmapped v6e reporting chip_id="2" does not steal runtime row "2".
            orp_sysfs, orp_dev, orp_proc = _make_mock_pci_tree(
                root / "r7_orphan_76",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                        "chip_id": "1",
                    },
                    {
                        "bdf": "0000:80:00.0",
                        "vendor": "0x1ae0",
                        "device": "0x006f",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "numa_node": "1",
                        "chip_id": "2",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            orp_grpc = {
                "2": tpu_exporter._TpuInfoRow(
                    chip_key="2",
                    hbm_used_bytes=22 * 1024**3,
                    hbm_total_bytes=32 * 1024**3,
                    duty_cycle_percent=55.0,
                    in_util_table=True,
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(
                    tpu_exporter,
                    "_query_grpc_runtime_metrics",
                    return_value=(True, None, orp_grpc),
                ),
                mock.patch.object(
                    tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})
                ),
            ):
                orp_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=orp_sysfs,
                    dev_root=orp_dev,
                    proc_root=orp_proc,
                    tpu_info_bin="tpu-info",
                    tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431",
                    shm_root=root / "no-shm",
                )
            self.assertIsNone(orp_snap.devices[1].runtime_chip_id)
            self.assertIsNone(orp_snap.devices[1].hbm_used_bytes)
            self.assertIsNone(
                next(r for r in orp_snap.runtime_utilization if r.runtime_chip == "2").mapped_pci_bdf
            )

            # (p) Contradictory physical_chip_map and chip_id_map rejected on 2-fn 0x0076 pair.
            _make_mock_pci_tree(
                root / "r7_phys_contra",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "0",
                        "numa_node": "0",
                    },
                    {
                        "bdf": "0000:00:04.1",
                        "vendor": "0x1ae0",
                        "device": "0x0076",
                        "driver": "vfio-pci",
                        "iommu_group": "1",
                        "numa_node": "0",
                    },
                ],
                create_vfio_nodes=["0", "1"],
            )
            c_sysfs = root / "r7_phys_contra" / "sys"
            c_dev = root / "r7_phys_contra" / "dev"
            c_devs = tpu_exporter.discover_tpu_devices(sysfs_root=c_sysfs, dev_root=c_dev)
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    c_devs,
                    {"0000:00:04.0": "0", "0000:00:04.1": "1"},
                    physical_chip_map={"0000:00:04.0": 4, "0000:00:04.1": 4},
                )
            _c_res, c_amb, _c_pairs, _c_amb_p = tpu_exporter._collect_unified_logical_ownership(
                c_devs,
                set(),
                {"0000:00:04.0": "0", "0000:00:04.1": "1"},
                set(),
                physical_chip_map={"0000:00:04.0": 4, "0000:00:04.1": 4},
            )
            self.assertTrue({"0", "1", "8", "9"}.issubset(c_amb))

            # (q) _has_complete_utilization preserves verified BDF coverage when extra numeric row "7" is added.
            r7_rows = {
                "0": tpu_exporter._TpuInfoRow(
                    chip_key="0", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True
                ),
                "0000:00:05.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:00:05.0", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True
                ),
                "0000:00:06.0": tpu_exporter._TpuInfoRow(
                    chip_key="0000:00:06.0", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True
                ),
            }
            r7_aliases = {"0": "0", "0000:00:05.0": "0000:00:05.0", "0000:00:06.0": "0000:00:06.0"}
            self.assertTrue(
                tpu_exporter._has_complete_utilization(
                    r7_rows,
                    expected_runtime_ids={"0"},
                    min_expected_rows=3,
                    verified_row_aliases=r7_aliases,
                )
            )
            r7_rows_extra = dict(r7_rows)
            r7_rows_extra["7"] = tpu_exporter._TpuInfoRow(
                chip_key="7", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True
            )
            self.assertTrue(
                tpu_exporter._has_complete_utilization(
                    r7_rows_extra,
                    expected_runtime_ids={"0"},
                    min_expected_rows=3,
                    verified_row_aliases=r7_aliases,
                )
            )

            # (r) Incomplete kernel IOMMU group listing only a bridge yields healthy=False and non-exclusive.
            br_only_sys, br_only_dev, _ = _make_mock_pci_tree(
                root / "r7_iommu_bridge_only",
                devices=[
                    {
                        "bdf": "0000:00:04.0",
                        "vendor": "0x1ae0",
                        "device": "0x0075",
                        "driver": "vfio-pci",
                        "iommu_group": "9",
                        "numa_node": "0",
                    }
                ],
                create_vfio_nodes=["9"],
            )
            iommu_devs_dir = br_only_sys / "kernel" / "iommu_groups" / "9" / "devices"
            for item in list(iommu_devs_dir.iterdir()):
                item.unlink()
            bridge_node = br_only_sys / "bus" / "pci" / "devices" / "0000:00:01.0"
            bridge_node.mkdir(parents=True)
            (bridge_node / "class").write_text("0x060400\n", encoding="utf-8")
            (bridge_node / "driver").symlink_to("pcieport")
            (iommu_devs_dir / "0000:00:01.0").symlink_to(bridge_node)
            with _mock_vfio_char_lstat():
                br_only_devs = tpu_exporter.discover_tpu_devices(
                    sysfs_root=br_only_sys, dev_root=br_only_dev
                )
            self.assertFalse(br_only_devs[0].healthy)
            self.assertFalse(br_only_devs[0].vfio_group_exclusive)

            # (s) Proved per-core 0x0076 slot (2,3) + orphaned slot (0) reserves sibling "1" against v6e sysfs "1".
            osib_sys, osib_dev, osib_proc = _make_mock_pci_tree(
                root / "r8_orphan_sib",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "2"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "3"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2", "chip_id": "0"},
                    {"bdf": "0000:80:00.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "3", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1", "2", "3"],
            )
            osib_grpc = {
                "1": tpu_exporter._TpuInfoRow(
                    chip_key="1", hbm_used_bytes=9 * 1024**3, hbm_total_bytes=32 * 1024**3, duty_cycle_percent=40.0, in_util_table=True
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", return_value=(True, None, osib_grpc)),
                mock.patch.object(tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})),
            ):
                osib_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=osib_sys, dev_root=osib_dev, proc_root=osib_proc,
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )
            self.assertIsNone(osib_snap.devices[3].runtime_chip_id)
            self.assertIsNone(osib_snap.devices[3].hbm_used_bytes)

            # (t) Slot-level physical_chip_map vs sibling chip_id_map + conflicting sysfs physical ID (1,1 vs phys 4).
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    c_devs,
                    {"0000:00:04.1": "1"},
                    physical_chip_map={"0000:00:04.0": 4},
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=c_sysfs, dev_root=c_dev, proc_root=root / "no-proc",
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:04.1": "1"},
                    physical_chip_map={"0000:00:04.0": 4},
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )
            _s_res, s_amb, _s_p, _s_ap = tpu_exporter._collect_unified_logical_ownership(
                c_devs, set(), {"0000:00:04.1": "1"}, set(),
                physical_chip_map={"0000:00:04.0": 4},
            )
            self.assertTrue({"0", "1", "8", "9"}.issubset(s_amb))
            conf_sys, conf_dev, conf_proc = _make_mock_pci_tree(
                root / "r8_sysfs_vs_phys",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "1"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "1"},
                    {"bdf": "0000:80:00.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "2", "chip_id": "2"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            conf_grpc = {
                "2": tpu_exporter._TpuInfoRow(
                    chip_key="2", hbm_used_bytes=12 * 1024**3, hbm_total_bytes=32 * 1024**3, duty_cycle_percent=50.0, in_util_table=True
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", return_value=(True, None, conf_grpc)),
                mock.patch.object(tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})),
            ):
                conf_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=conf_sys, dev_root=conf_dev, proc_root=conf_proc,
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    physical_chip_map={"0000:00:04.0": 4, "0000:00:04.1": 4},
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )
            self.assertIsNone(conf_snap.devices[2].runtime_chip_id)
            self.assertIsNone(conf_snap.devices[2].hbm_used_bytes)

            # (u) `_has_complete_utilization(..., verified_row_aliases=None)` stays monotonic with extra numeric row.
            r8_noalias_rows = {
                "0000:00:04.0": tpu_exporter._TpuInfoRow(chip_key="0000:00:04.0", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True),
                "0000:00:05.0": tpu_exporter._TpuInfoRow(chip_key="0000:00:05.0", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True),
            }
            self.assertTrue(tpu_exporter._has_complete_utilization(r8_noalias_rows, min_expected_rows=2))
            r8_noalias_rows["7"] = tpu_exporter._TpuInfoRow(chip_key="7", hbm_used_bytes=1, hbm_total_bytes=2, duty_cycle_percent=10.0, in_util_table=True)
            self.assertTrue(tpu_exporter._has_complete_utilization(r8_noalias_rows, min_expected_rows=2))

            # (v) Conflicting sysfs physical ID (1,1) + explicit physical=4 & logical=8,9 retains {2,3} reservation against v6e "2".
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", return_value=(True, None, conf_grpc)),
                mock.patch.object(tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})),
            ):
                conf_both_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=conf_sys, dev_root=conf_dev, proc_root=conf_proc,
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    physical_chip_map={"0000:00:04.0": 4, "0000:00:04.1": 4},
                    chip_id_map={"0000:00:04.0": "8", "0000:00:04.1": "9"},
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )
            self.assertEqual(conf_both_snap.devices[0].runtime_chip_id, "8")
            self.assertEqual(conf_both_snap.devices[1].runtime_chip_id, "9")
            self.assertIsNone(conf_both_snap.devices[2].runtime_chip_id)
            self.assertIsNone(conf_both_snap.devices[2].hbm_used_bytes)

            # (w) Slot physical mapping still constrains 04.1 when sibling 04.0 is absent from PCI sysfs.
            abs0_sys, abs0_dev, abs0_proc = _make_mock_pci_tree(
                root / "r9_abs_sib0",
                devices=[
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["1"],
            )
            abs0_devs = tpu_exporter.discover_tpu_devices(sysfs_root=abs0_sys, dev_root=abs0_dev)
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    abs0_devs, {"0000:00:04.1": "1"}, physical_chip_map={"0000:00:04.0": 4}
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=abs0_sys, dev_root=abs0_dev, proc_root=abs0_proc,
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    chip_id_map={"0000:00:04.1": "1"},
                    physical_chip_map={"0000:00:04.0": 4},
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )

            # (x) Cross-package chip_id_map on proved 0x0076 sibling slot rejected even without physical_chip_map.
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    c_devs, {"0000:00:04.0": "0", "0000:00:04.1": "2"}
                )
            _x_res, x_amb, _x_p, _x_ap = tpu_exporter._collect_unified_logical_ownership(
                c_devs, set(), {"0000:00:04.0": "0", "0000:00:04.1": "2"}, set()
            )
            self.assertTrue({"0", "1", "2", "3"}.issubset(x_amb))

            # Round-10 regressions:
            # (y) Proved 2-fn slot 04 mapped to 0 reserves sibling row 1 against outside slot 05->1,
            # and separate-slot 0x0075 functions sharing sysfs chip_id=1 reject cross-package maps 0,4.
            y_sys, y_dev, y_proc = _make_mock_pci_tree(
                root / "r10_slot_reserve",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            y_devs = tpu_exporter.discover_tpu_devices(sysfs_root=y_sys, dev_root=y_dev)
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    y_devs, {"0000:00:04.0": "0", "0000:00:05.0": "1"}
                )
            _y_res, y_amb, _y_p, _y_ap = tpu_exporter._collect_unified_logical_ownership(
                y_devs, set(), {"0000:00:04.0": "0", "0000:00:05.0": "1"}, set()
            )
            self.assertIn("1", y_amb)

            sep_sib_sys, sep_sib_dev, sep_sib_proc = _make_mock_pci_tree(
                root / "r10_sep_slot_siblings",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            sep_sib_devs = tpu_exporter.discover_tpu_devices(sysfs_root=sep_sib_sys, dev_root=sep_sib_dev)
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    sep_sib_devs, {"0000:00:04.0": "0", "0000:00:05.0": "4"}
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sib_sys, dev_root=sep_sib_dev, proc_root=sep_sib_proc,
                    tpu_info_bin=None, chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "4"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (z) 1-fn Ironwood reporting sysfs chip_id=1 retains claim on {2,3} against v6e sysfs chip_id=2.
            mix_1fn_sys, mix_1fn_dev, mix_1fn_proc = _make_mock_pci_tree(
                root / "r10_1fn_vs_v6e",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "2"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            mix_1fn_grpc = {
                "2": tpu_exporter._TpuInfoRow(
                    chip_key="2", hbm_used_bytes=3 * 1024**3, hbm_total_bytes=32 * 1024**3, duty_cycle_percent=20.0, in_util_table=True
                ),
            }
            with (
                _mock_vfio_char_lstat(),
                mock.patch.object(tpu_exporter, "_query_grpc_runtime_metrics", return_value=(True, None, mix_1fn_grpc)),
                mock.patch.object(tpu_exporter, "_run_tpu_info", return_value=(False, "disabled", {})),
            ):
                mix_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=mix_1fn_sys, dev_root=mix_1fn_dev, proc_root=mix_1fn_proc,
                    tpu_info_bin="tpu-info", tpu_info_timeout_s=2.0,
                    runtime_metrics_addr="127.0.0.1:8431", shm_root=root / "no-shm",
                )
            self.assertIsNone(mix_snap.devices[1].runtime_chip_id)
            self.assertIsNone(mix_snap.devices[1].hbm_used_bytes)

            # (aa) Hot-unplugged 04.0 still catches conflicting 04.0->0, 04.1->2 in chip_id_map on 0x0076 04.1.
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    abs0_devs, {"0000:00:04.0": "0", "0000:00:04.1": "2"}
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=abs0_sys, dev_root=abs0_dev, proc_root=abs0_proc,
                    tpu_info_bin=None, chip_id_map={"0000:00:04.0": "0", "0000:00:04.1": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (ab) Physical map alone (slot conflict or >2 functions on one package) rejected at startup and snapshot.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=y_sys, dev_root=y_dev, proc_root=y_proc,
                    tpu_info_bin=None, physical_chip_map={"0000:00:04.0": 0, "0000:00:04.1": 4},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=y_sys, dev_root=y_dev, proc_root=y_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"0000:00:04.0": 4, "0000:00:04.1": 4, "0000:00:05.0": 4},
                    chip_id_map={"0000:00:05.0": "8"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with _mock_vfio_char_lstat():
                self.assertEqual(
                    tpu_exporter.main(
                        [
                            "--sysfs-root", str(y_sys),
                            "--dev-root", str(y_dev),
                            "--proc-root", str(y_proc),
                            "--physical-chip-map", '{"0000:00:04.0":0,"0000:00:04.1":4}',
                        ]
                    ),
                    1,
                )

            # (ac) Contradictory BDF + VFIO alias keys targeting one exclusive device rejected.
            with self.assertRaises(ValueError):
                tpu_exporter.validate_chip_id_map(
                    y_devs,
                    {
                        "0000:00:04.0": "0",
                        "/dev/vfio/0": "2",
                        "0000:00:04.1": "1",
                    },
                )

            # Round-11 regressions:
            # (ad) Complete 2-fn slot 04.{0,1} excludes members from cross-slot sysfs pairing (7,8,7).
            ad_sys, ad_dev, ad_proc = _make_mock_pci_tree(
                root / "r11_slot_before_cross",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "7"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "8"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2", "chip_id": "7"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=ad_sys, dev_root=ad_dev, proc_root=ad_proc,
                    tpu_info_bin=None, chip_id_map={"0000:00:04.0": "0", "0000:00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            _ad_r, ad_amb, _ad_p, _ad_ap = tpu_exporter._collect_unified_logical_ownership(
                tpu_exporter.discover_tpu_devices(sysfs_root=ad_sys, dev_root=ad_dev),
                set(),
                {"0000:00:04.0": "0", "0000:00:05.0": "1"},
                set(),
            )
            self.assertIn("1", ad_amb)

            # (ae) Hot-unplugged 04.0 mapped to 0 with 04.1 & 05.0 visible reserves {0,1} for slot 04.
            ae_sys, ae_dev, ae_proc = _make_mock_pci_tree(
                root / "r11_absent_sib_reserve",
                devices=[
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2"},
                ],
                create_vfio_nodes=["1", "2"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=ae_sys, dev_root=ae_dev, proc_root=ae_proc,
                    tpu_info_bin=None, chip_id_map={"00:04.0": "0", "00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            _ae_r, ae_amb, _ae_p, _ae_ap = tpu_exporter._collect_unified_logical_ownership(
                tpu_exporter.discover_tpu_devices(sysfs_root=ae_sys, dev_root=ae_dev),
                set(),
                {"00:04.0": "0", "00:05.0": "1"},
                set(),
            )
            self.assertIn("1", ae_amb)

            # (af) Unmapped 1-fn Ironwood with chip_id=1 reserves {2,3} even against explicit v6e->2 map.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=mix_1fn_sys, dev_root=mix_1fn_dev, proc_root=mix_1fn_proc,
                    tpu_info_bin=None, chip_id_map={"0000:00:05.0": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            _af_r, af_amb, _af_p, _af_ap = tpu_exporter._collect_unified_logical_ownership(
                tpu_exporter.discover_tpu_devices(sysfs_root=mix_1fn_sys, dev_root=mix_1fn_dev),
                set(),
                {"0000:00:05.0": "2"},
                {"0000:00:04.0"},
            )
            self.assertIn("2", af_amb)

            # (ag) Separate-slot siblings proved by shared chip_id=7 propagate --physical-chip-map and reject conflict.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sib_sys, dev_root=sep_sib_dev, proc_root=sep_sib_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 4},
                    chip_id_map={"00:05.0": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sib_sys, dev_root=sep_sib_dev, proc_root=sep_sib_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 1, "00:05.0": 2},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (ah) --tpu7x-pci-layout=1fn contradicts 0x0076 / multifunction slot and is rejected.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=y_sys, dev_root=y_dev, proc_root=y_proc,
                    tpu_info_bin=None,
                    chip_id_map={"0000:00:04.0": "0", "0000:00:04.1": "2"},
                    tpu7x_pci_layout="1fn",
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (ai) Physical package spanning two distinct NUMA domains is rejected.
            cross_dom_sys, cross_dom_dev, cross_dom_proc = _make_mock_pci_tree(
                root / "r11_cross_dom_phys",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "numa_node": "0"},
                    {"bdf": "0000:80:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "numa_node": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=cross_dom_sys, dev_root=cross_dom_dev, proc_root=cross_dom_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"0000:00:04.0": 4, "0000:80:05.0": 4},
                    chip_id_map={"0000:00:04.0": "8", "0000:80:05.0": "9"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (aj) Legacy v2/v3 0x0027 sibling pair accepts identical physical IDs and rejects mismatch.
            v2_sys, v2_dev, v2_proc = _make_mock_pci_tree(
                root / "r11_v2_phys",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0027", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0027", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with _mock_vfio_char_lstat():
                v2_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=v2_sys, dev_root=v2_dev, proc_root=v2_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0, "00:04.1": 0},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            self.assertEqual(len(v2_snap.devices), 1)
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=v2_sys, dev_root=v2_dev, proc_root=v2_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0, "00:04.1": 1},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (ak) Direct collect_snapshot rejects short-BDF physical-chip-map slot conflicts.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=y_sys, dev_root=y_dev, proc_root=y_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0, "00:04.1": 4},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (al) R12-1: `--tpu7x-pci-layout=1fn` rejects 0x0075 separate slots proved 2-fn by shared chip_id.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sep_sib_sys, dev_root=sep_sib_dev, proc_root=sep_sib_proc,
                    tpu_info_bin=None,
                    chip_id_map={"00:04.0": "0", "00:05.0": "2"},
                    tpu7x_pci_layout="1fn",
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (am) R12-2: Absent mapped sibling `04.1->0` marks live `0x0075` `04.0` as 2-fn & blocks v6e->1.
            mix_absent_sys, mix_absent_dev, mix_absent_proc = _make_mock_pci_tree(
                root / "r12_mix_0075_absent_sib",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=mix_absent_sys, dev_root=mix_absent_dev, proc_root=mix_absent_proc,
                    tpu_info_bin=None,
                    chip_id_map={"00:04.1": "0", "00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            _am_devs = tpu_exporter.discover_tpu_devices(
                sysfs_root=mix_absent_sys, dev_root=mix_absent_dev,
                chip_id_map={"00:04.1": "0", "00:05.0": "1"},
            )
            self.assertEqual(_am_devs[0].hbm_nominal_bytes, 96 * (1024**3))
            _am_r, am_amb, _am_p, _am_ap = tpu_exporter._collect_unified_logical_ownership(
                _am_devs, set(), {"00:04.1": "0", "00:05.0": "1"}, set(),
            )
            self.assertIn("1", am_amb)

            # (an) R12-3: Physical map on `04.0->0` reserves `{0,1}` against unrelated `05.0->1` in collect_snapshot.
            sep2_sys, sep2_dev, sep2_proc = _make_mock_pci_tree(
                root / "r12_sep_phys_res",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            an_cli_sh = root / "mock-an-tpu-info.sh"
            an_cli_sh.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 2.0 GiB / 96.0 GiB        | [##........] 2.1%  | 5.0%               | 10.0%                 |\n"
                "| 1         | 3.0 GiB / 96.0 GiB        | [##........] 3.1%  | 6.0%               | 20.0%                 |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            an_cli_sh.chmod(0o755)
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=sep2_sys, dev_root=sep2_dev, proc_root=sep2_proc,
                    tpu_info_bin=str(an_cli_sh),
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with _mock_vfio_char_lstat(), mock.patch.object(tpu_exporter, "validate_chip_id_map"):
                an_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=sep2_sys, dev_root=sep2_dev, proc_root=sep2_proc,
                    tpu_info_bin=str(an_cli_sh),
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            self.assertTrue(all(d.hbm_used_bytes is None for d in an_snap.devices))
            self.assertIsNone(
                next(rt for rt in an_snap.runtime_utilization if rt.runtime_chip == "1").mapped_pci_bdf
            )
            _an_r, an_amb, _an_p, _an_ap = tpu_exporter._collect_unified_logical_ownership(
                tpu_exporter.discover_tpu_devices(sysfs_root=sep2_sys, dev_root=sep2_dev),
                set(), {"00:05.0": "1"}, set(), physical_chip_map={"00:04.0": 0},
            )
            self.assertIn("1", an_amb)

            # (ao) R12-4: Proved `0x0076` siblings sharing `chip_id=1` reserve `{2,3}` against explicit v6e->2.
            mix_slot_sys, mix_slot_dev, mix_slot_proc = _make_mock_pci_tree(
                root / "r12_proved_0076_res",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "1"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "2"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=mix_slot_sys, dev_root=mix_slot_dev, proc_root=mix_slot_proc,
                    tpu_info_bin=None, chip_id_map={"00:05.0": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            _ao_r, ao_amb, _ao_p, _ao_ap = tpu_exporter._collect_unified_logical_ownership(
                tpu_exporter.discover_tpu_devices(sysfs_root=mix_slot_sys, dev_root=mix_slot_dev),
                set(), {"00:05.0": "2"}, set(),
            )
            self.assertIn("2", ao_amb)

            # (ap) R12-5: Oversized 3-function slot excluded from pairing and runtime joins.
            ov3_sys, ov3_dev, ov3_proc = _make_mock_pci_tree(
                root / "r12_oversized3",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1"},
                    {"bdf": "0000:00:04.2", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            ov3_cli_sh = root / "mock-ov3-tpu-info.sh"
            ov3_cli_sh.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 2.0 GiB / 96.0 GiB        | [##........] 2.1%  | 5.0%               | 10.0%                 |\n"
                "| 1         | 3.0 GiB / 96.0 GiB        | [##........] 3.1%  | 6.0%               | 20.0%                 |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            ov3_cli_sh.chmod(0o755)
            with _mock_vfio_char_lstat():
                ov3_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=ov3_sys, dev_root=ov3_dev, proc_root=ov3_proc,
                    tpu_info_bin=str(ov3_cli_sh),
                    chip_id_map={"00:04.0": "0", "00:04.2": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            self.assertEqual(len(ov3_snap.runtime_utilization), 2)
            self.assertTrue(all(d.runtime_chip_id is None and d.hbm_used_bytes is None for d in ov3_snap.devices))
            self.assertTrue(all(rt.mapped_pci_bdf is None for rt in ov3_snap.runtime_utilization))

            # (aq) R12-6/7/12/13: NUMA-split D2D logical map rejected; 0x0027 sibling physical conflict rejected;
            # malformed UTF-8/0xff sysfs chip_id ignored; separate `.1` siblings NOT paired.
            numa_split_sys, numa_split_dev, numa_split_proc = _make_mock_pci_tree(
                root / "r12_numa_split_map",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "numa_node": "0"},
                    {"bdf": "0000:80:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "numa_node": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=numa_split_sys, dev_root=numa_split_dev, proc_root=numa_split_proc,
                    tpu_info_bin=None, chip_id_map={"0000:00:04.0": "0", "0000:80:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=v2_sys, dev_root=v2_dev, proc_root=v2_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.1": 0},
                    chip_id_map={"00:04.0": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            (sep2_sys / "bus" / "pci" / "devices" / "0000:00:04.0" / "chip_id").write_bytes(b"\xc2\xa01\xc2\xa0")
            (sep2_sys / "bus" / "pci" / "devices" / "0000:00:05.0" / "chip_id").write_bytes(b"\xff")
            mal_devs = tpu_exporter.discover_tpu_devices(sysfs_root=sep2_sys, dev_root=sep2_dev)
            self.assertIsNone(mal_devs[0].runtime_chip_id)
            self.assertIsNone(mal_devs[1].runtime_chip_id)
            fn1_sys, fn1_dev, _fn1_proc = _make_mock_pci_tree(
                root / "r12_sep_fn1",
                devices=[
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "1"},
                    {"bdf": "0000:00:05.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            fn1_devs = tpu_exporter.discover_tpu_devices(sysfs_root=fn1_sys, dev_root=fn1_dev)
            _f1, _f2, fn1_ptok, *_rest = tpu_exporter._resolve_tpu7x_slot_and_pkg_maps(fn1_devs, set(), None)
            self.assertEqual(fn1_ptok, {})

            # (ar) R13-2: Explicit physical_chip_map=0 on 0x0076 04.0 reserves row 1 even when 04.0->0 mapped.
            r13_2_sys, r13_2_dev, r13_2_proc = _make_mock_pci_tree(
                root / "r13_2_phys_res",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r13_2_sys, dev_root=r13_2_dev, proc_root=r13_2_proc,
                    tpu_info_bin=str(an_cli_sh),
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:04.0": "0", "00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            with _mock_vfio_char_lstat(), mock.patch.object(tpu_exporter, "validate_chip_id_map"):
                r13_2_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=r13_2_sys, dev_root=r13_2_dev, proc_root=r13_2_proc,
                    tpu_info_bin=str(an_cli_sh),
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:04.0": "0", "00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            self.assertIsNone(r13_2_snap.devices[1].hbm_used_bytes)
            self.assertIsNone(
                next(rt for rt in r13_2_snap.runtime_utilization if rt.runtime_chip == "1").mapped_pci_bdf
            )

            # (as) R13-3: Invalid slot IDs `4,6` do NOT prove per-core numbering for `05.0` (`chip_id=1`).
            r13_3_sys, r13_3_dev, r13_3_proc = _make_mock_pci_tree(
                root / "r13_3_bad_slot_ids",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "4"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "6"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            r13_3_devs = tpu_exporter.discover_tpu_devices(sysfs_root=r13_3_sys, dev_root=r13_3_dev)
            r13_3_rt, _ = tpu_exporter._resolve_raw_device_runtime_ids(r13_3_devs, set(), None)
            self.assertIsNone(r13_3_rt.get("0000:00:05.0"))

            # (at) R13-4: Logical map pairing separate nonzero functions `04.1->0`, `05.1->1` rejected.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=fn1_sys, dev_root=fn1_dev, proc_root=r13_3_proc,
                    tpu_info_bin=None, chip_id_map={"00:04.1": "0", "00:05.1": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (au) R13-5: Absent third function `04.2->1` on live `04.0/.1` rejected as oversized slot.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=y_sys, dev_root=y_dev, proc_root=y_proc,
                    tpu_info_bin=None, chip_id_map={"00:04.0": "0", "00:04.2": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (av) R13-6: Collapsed 0x0027 sibling logical key `04.1->2` collides with v6e `05.0->2`.
            v2_mix_sys, v2_mix_dev, v2_mix_proc = _make_mock_pci_tree(
                root / "r13_6_v2_mix",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0027", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0027", "driver": "vfio-pci", "iommu_group": "1"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "2"},
                ],
                create_vfio_nodes=["0", "1", "2"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=v2_mix_sys, dev_root=v2_mix_dev, proc_root=v2_mix_proc,
                    tpu_info_bin=None, chip_id_map={"00:04.1": "2", "00:05.0": "2"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (aw) R13-19: Explicit `--tpu7x-pci-layout 1fn` fails closed at startup without maps.
            self.assertEqual(
                tpu_exporter.main(
                    [
                        "--sysfs-root", str(y_sys),
                        "--dev-root", str(y_dev),
                        "--tpu7x-pci-layout", "1fn",
                    ]
                ),
                1,
            )

            # (ax) R14-7: Oversized 3-fn slot (`04.0/.1/.2` with `4, 5, missing`) must NOT establish
            # per-core numbering for separate `05.0` (`chip_id=1`) either directly or in full snapshot.
            r14_7_sys, r14_7_dev, r14_7_proc = _make_mock_pci_tree(
                root / "r14_7_oversized_missing",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "4"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "5"},
                    {"bdf": "0000:00:04.2", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "2"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "3", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1", "2", "3"],
            )
            r14_7_devs = tpu_exporter.discover_tpu_devices(sysfs_root=r14_7_sys, dev_root=r14_7_dev)
            r14_7_rt, _ = tpu_exporter._resolve_raw_device_runtime_ids(r14_7_devs, set(), None)
            self.assertIsNone(r14_7_rt.get("0000:00:05.0"))
            with _mock_vfio_char_lstat():
                r14_7_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=r14_7_sys, dev_root=r14_7_dev, proc_root=r14_7_proc,
                    tpu_info_bin=str(ov3_cli_sh), runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            d5_14 = next(d for d in r14_7_snap.devices if d.pci_bdf == "0000:00:05.0")
            self.assertIsNone(d5_14.hbm_used_bytes)
            self.assertIsNone(
                next(rt for rt in r14_7_snap.runtime_utilization if rt.runtime_chip == "1").mapped_pci_bdf
            )
            self.assertIn("pending live hardware confirmation", d5_14.model_name)

            # (ay) R14-9: `--physical-chip-map` accepts 4x 1-fn `0x0075` `.0` mapped to 0..3 -> pairs (0,1)..(6,7).
            r14_9_sys, r14_9_dev, r14_9_proc = _make_mock_pci_tree(
                root / "r14_9_1fn_phys_map",
                devices=[
                    {"bdf": f"0000:00:{4 + i:02x}.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": str(i)}
                    for i in range(4)
                ],
                create_vfio_nodes=[str(i) for i in range(4)],
            )
            r14_9_cli_sh = root / "mock-r14-9-tpu-info.sh"
            r14_9_cli_sh.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                + "".join(
                    f"| {idx}         | 1.0 GiB / 96.0 GiB        | [#.........] 1.0%  | 5.0%               | 10.0%                 |\n"
                    for idx in range(8)
                )
                + "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            r14_9_cli_sh.chmod(0o755)
            with _mock_vfio_char_lstat():
                r14_9_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=r14_9_sys, dev_root=r14_9_dev, proc_root=r14_9_proc,
                    tpu_info_bin=str(r14_9_cli_sh),
                    physical_chip_map={"00:04.0": 0, "00:05.0": 1, "00:06.0": 2, "00:07.0": 3},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            self.assertEqual(len(r14_9_snap.runtime_utilization), 8)
            self.assertTrue(all(rt.mapped_pci_bdf is not None for rt in r14_9_snap.runtime_utilization))

            # (az) R15-7 & R16-6: Conflicting `--physical-chip-map {"04.0": 0}` vs `--chip-id-map {"05.0": "1"}`
            # AND mixed-gen v6e `08.0->1` rejected cleanly at startup validation (`ValueError`).
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r14_9_sys, dev_root=r14_9_dev, proc_root=r14_9_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            r16_6_sys, r16_6_dev, r16_6_proc = _make_mock_pci_tree(
                root / "r16_6_mixed_gen_conflict",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:08.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r16_6_sys, dev_root=r16_6_dev, proc_root=r16_6_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:08.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

            # (ba) R17-3: Consistent `--physical-chip-map` on `0x0076` with sysfs logical IDs
            # `04.0->0, 04.1->1` preserves both telemetry-to-BDF joins without ambiguity.
            r17_3_sys, r17_3_dev, r17_3_proc = _make_mock_pci_tree(
                root / "r17_3_sysfs_phys_consistent",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0", "chip_id": "0"},
                    {"bdf": "0000:00:04.1", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "1", "chip_id": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            r17_3_cli = root / "mock-r17-3-tpu-info.sh"
            r17_3_cli.write_text(
                "#!/bin/sh\n"
                "cat <<'EOF'\n"
                "TPU Device Status\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| Device ID | Memory Usage (Used/Total) | Memory Bar Gauge   | HBM Bandwidth Util | TensorCore Duty Cycle |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "| 0         | 1.0 GiB / 96.0 GiB        | [#.........] 1.0%  | 5.0%               | 10.0%                 |\n"
                "| 1         | 2.0 GiB / 96.0 GiB        | [#.........] 2.0%  | 6.0%               | 12.0%                 |\n"
                "+-----------+---------------------------+--------------------+--------------------+-----------------------+\n"
                "EOF\n",
                encoding="utf-8",
            )
            r17_3_cli.chmod(0o755)
            with _mock_vfio_char_lstat():
                r17_3_snap = tpu_exporter.collect_snapshot(
                    sysfs_root=r17_3_sys, dev_root=r17_3_dev, proc_root=r17_3_proc,
                    tpu_info_bin=str(r17_3_cli),
                    physical_chip_map={"00:04.0": 0},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            by_dev_r17 = {rt.runtime_chip: rt.mapped_pci_bdf for rt in r17_3_snap.runtime_utilization}
            self.assertEqual(by_dev_r17, {"0": "0000:00:04.0", "1": "0000:00:04.1"})
            self.assertEqual([d.hbm_used_bytes for d in r17_3_snap.devices], [1 * 1024**3, 2 * 1024**3])

            # (bb) R17-4: Mixed-gen physical-vs-logical map collisions fail validation symmetrically
            # for v6e physical + 1-fn Ironwood logical AND lone 2-fn Ironwood physical + v6e logical.
            r17_4a_sys, r17_4a_dev, r17_4a_proc = _make_mock_pci_tree(
                root / "r17_4a_v6e_phys_tpu7x_1fn_map",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x0075", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r17_4a_sys, dev_root=r17_4a_dev, proc_root=r17_4a_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:05.0": "0"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            r17_4b_sys, r17_4b_dev, r17_4b_proc = _make_mock_pci_tree(
                root / "r17_4b_lone_2fn_phys_v6e_map",
                devices=[
                    {"bdf": "0000:00:04.0", "vendor": "0x1ae0", "device": "0x0076", "driver": "vfio-pci", "iommu_group": "0"},
                    {"bdf": "0000:00:05.0", "vendor": "0x1ae0", "device": "0x006f", "driver": "vfio-pci", "iommu_group": "1"},
                ],
                create_vfio_nodes=["0", "1"],
            )
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r17_4b_sys, dev_root=r17_4b_dev, proc_root=r17_4b_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:05.0": "0"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )
            # R18-2: Consistent logical map on lone 0x0076 `04.0->0` + physical `04.0->0` still reserves `1`.
            with self.assertRaises(ValueError):
                tpu_exporter.collect_snapshot(
                    sysfs_root=r17_4b_sys, dev_root=r17_4b_dev, proc_root=r17_4b_proc,
                    tpu_info_bin=None,
                    physical_chip_map={"00:04.0": 0},
                    chip_id_map={"00:04.0": "0", "00:05.0": "1"},
                    runtime_metrics_addr="", shm_root=root / "no-shm",
                )

    def _assert_valid_prometheus_text(self, text: str) -> None:
        lines = [ln for ln in text.splitlines() if ln.strip()]
        self.assertGreater(len(lines), 0)
        sample_re = re.compile(
            r"^[a-zA-Z_:][a-zA-Z0-9_:]*(\{[^}]*\})?\s+[-+]?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$"
        )
        seen_samples: set[str] = set()
        for ln in lines:
            if ln.startswith("# HELP ") or ln.startswith("# TYPE "):
                continue
            self.assertRegex(ln, sample_re, f"Invalid Prometheus metric line: {ln}")
            metric_key = ln.rsplit(" ", 1)[0]
            self.assertNotIn(metric_key, seen_samples, f"Duplicate metric sample: {metric_key}")
            seen_samples.add(metric_key)


if __name__ == "__main__":
    unittest.main()
