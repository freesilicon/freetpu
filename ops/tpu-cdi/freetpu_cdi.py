#!/usr/bin/env python3
"""FreeTPU Open CNCF CDI Spec Generator & Container Passthrough Toolkit.

Scans /sys/bus/pci/devices/* (vendor 0x1ae0) and VFIO / iommufd device nodes
on VFIO-backed Cloud TPU hosts (v5e, v5p, v6e Trillium, and tpu7x Ironwood)
to generate a boot-scoped CNCF Container Device Interface (CDI) specification
(default: CDI v0.6.0 for broad containerd 2.0/2.1+ compatibility, with opt-in
`--cdi-version 1.1.0`, output default: /var/run/cdi/freetpu.json) exposing:
  - `freetpu.dev/tpu=pci-<bdf>` (and `group-pci-...` for shared IOMMU groups)
  - NUMA / PCIe-root-complex-aware capacity-pinned sub-host presets
    (`numa0-pcie-0000-00-4`, `numa1-pcie-0000-80-4`, `pcie-0000-00-4` when NUMA
    is unavailable, plus verified range aliases `0-3`, `4-7`) on multi-root hosts (e.g. Cloud
    TPU v6e-8 `0000:00` vs `0000:80`)
  - `freetpu.dev/tpu=all`

Also supports:
  - Legacy VFIO (`/dev/vfio/vfio` + `/dev/vfio/<iommu_group>`) preserved as
    default when usable, plus explicit `--vfio-mode iommufd` (or `cdev`) opt-in
    and pure-iommufd fallback (`/dev/iommu` + verified `<pci>/vfio-dev/vfioN`)
  - Opt-in single-host isolated container networking via `--single-host-env`
    (or `--network-mode isolated`), injecting `MEGASCALE_COORDINATOR_ADDRESS=127.0.0.1:8353`,
    `TPU_HOST_BOUNDS=1,1,1`, `TPU_WORKER_HOSTNAMES=localhost`, `TPU_WORKER_ID=0`,
    `TPU_SKIP_MDS_QUERY=true` (plus physical `TPU_VISIBLE_CHIPS`, logical
    `TPU_VISIBLE_DEVICES`, and physical-chip-derived `TPU_CHIPS_PER_HOST_BOUNDS`
    on full-allocation selectors `numa*`/`pcie*`/`0-3`/`all` only). By default
    (`--network-mode host`, without `--single-host-env`), no `libtpu` environment
    overrides are injected so existing multi-host workloads retain their
    configured peer discovery, visibility, and bounds.
  - `validate`: strict CNCF CDI structural & live host VFIO/iommufd validator
  - `sync`: boot-scoped generator/reconciler that invalidates stale specs on drift
  - `docker-args`: prints Docker / Podman CLI flags (memlock default; optional IPC_LOCK)

Note: Legacy `/dev/accel*` Cloud TPU hosts (e.g. Cloud TPU v4 using Google's
`accel` driver) are not supported by VFIO CDI passthrough.

Zero third-party dependencies: uses Python standard library only.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Default to CDI v0.6.0 — the minimum spec version needed for all generated
# fields (annotations, deviceNodes.hostPath, env) and compatible with supported
# containerd releases (unaffected 2.0.x, patched 2.1.x >= 2.1.9, 2.2.x >= 2.2.5,
# 2.3.x >= 2.3.2, >= 2.4.0; see GHSA-33vj-92qq-66hc). Operators may opt into
# newer CDI versions (e.g. "1.1.0") via --cdi-version.
DEFAULT_CDI_VERSION = "0.6.0"
CDI_VERSION = DEFAULT_CDI_VERSION
SUPPORTED_CDI_VERSIONS: Tuple[str, ...] = ("0.6.0", "0.7.0", "0.8.0", "1.0.0", "1.1.0")
CDI_KIND = "freetpu.dev/tpu"
GOOGLE_PCI_VENDOR_ID = "0x1ae0"
# Boot-scoped CNCF CDI dynamic spec directory (/var/run is tmpfs on Linux so
# stale IOMMU group assignments never persist across reboots).
DEFAULT_OUTPUT_PATH = Path("/var/run/cdi/freetpu.json")
NETWORK_MODES = frozenset({"isolated", "host"})
VFIO_MODES = frozenset({"auto", "legacy", "iommufd", "cdev"})

# Known Google Cloud TPU PCI device IDs under vendor 0x1ae0.
TPU_PCI_DEVICES: Dict[str, Tuple[str, str]] = {
    "0x0027": ("v2-v3", "TPU v2/v3"),
    "0x0056": ("v4lite", "TPU v4lite"),
    "0x005e": ("v4", "TPU v4"),
    "0x0062": ("v5p", "TPU v5p"),
    "0x0063": ("v5e", "TPU v5e"),
    "0x006e": ("v6e-pf", "TPU v6e (PF)"),
    "0x006f": ("v6e", "TPU v6e (Trillium)"),
    "0x0075": ("tpu7x", "TPU tpu7x (Ironwood, pending live hardware confirmation #21)"),
    "0x0076": ("tpu7x", "TPU tpu7x (Ironwood, pending live hardware confirmation #21)"),
}

# CNCF CDI parser grammar (ValidateVendorName / ValidateClassName):
# vendor and class must each start with an ASCII letter, contain only
# [A-Za-z0-9_.-], end with an ASCII letter or digit, and have length >= 2
# (CDI v0.8.0+ / containerd 2.0.0 panics on 1-character components).
_CDI_KIND_RE = re.compile(
    r"^[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9]/[A-Za-z][A-Za-z0-9_.-]*[A-Za-z0-9]\Z"
)
# CNCF CDI device names must start and end with an ASCII alphanumeric char.
_CDI_DEVICE_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z")
_CDI_CONTAINER_EDITS_KEYS_V06 = frozenset({"env", "deviceNodes", "hooks", "mounts"})
_CDI_CONTAINER_EDITS_KEYS_V07 = _CDI_CONTAINER_EDITS_KEYS_V06 | frozenset(
    {"intelRdt", "additionalGids"}
)
_CDI_CONTAINER_EDITS_KEYS_V11 = _CDI_CONTAINER_EDITS_KEYS_V07 | frozenset({"netDevices"})
# Exact CNCF CDI specs-go/config.go IntelRdt JSON keys:
# v0.7.0 - v1.0.0: closID (string), l3CacheSchema (string), memBwSchema (string),
#                  enableCMT (bool), enableMBM (bool)
# v1.1.0:          closID (string), l3CacheSchema (string), memBwSchema (string),
#                  schemata ([]string), enableMonitoring (bool)
#                  (enableCMT and enableMBM were removed in v1.1.0)
_ALLOWED_INTEL_RDT_KEYS_V07 = frozenset(
    {"closID", "l3CacheSchema", "memBwSchema", "enableCMT", "enableMBM"}
)
_ALLOWED_INTEL_RDT_KEYS_V11 = frozenset(
    {"closID", "l3CacheSchema", "memBwSchema", "schemata", "enableMonitoring"}
)
_ALLOWED_NET_DEVICE_KEYS = frozenset({"hostInterfaceName", "name"})
# Default PCI functions exposed per physical TPU chip when no per-host
# `0x0075` 1-fn-per-package vs 2-fn-per-package inventory distinction applies.
# Ironwood (`tpu7x`) supports both 2-fn (`0x0076` or paired `0x0075`) and
# 1-fn (`4 x 1-fn` dual-chiplet `0x0075`) layouts via `_resolve_pci_functions_per_chip`.
_PCI_FUNCTIONS_PER_PHYSICAL_CHIP: Dict[str, int] = {
    "v2-v3": 2,
    "tpu7x": 2,
}

# Dual-chiplet topology metadata per generation (Issue #21, Ironwood Day-1):
# `chiplets_per_pkg` = logical TensorCore chiplets per physical package (2 on
# tpu7x Ironwood, 1 otherwise); `hbm_gib_per_logical_device` = HBM3e GiB per
# logical device (96 GiB on tpu7x: 192 GiB/package / 2 chiplets).
# `0x1ae0:0x0075` is provisional pending Day-1 `lspci -nn` capture.
TPU_CHIPLETS_PER_PKG: Dict[str, int] = {
    "tpu7x": 2,
}
TPU_HBM_GIB_PER_LOGICAL_DEVICE: Dict[str, int] = {
    "tpu7x": 96,
    "v5e": 16,
    "v6e": 32,
    "v6e-pf": 32,
    "v5p": 95,
    "v4": 32,
    "v4lite": 8,
}


def tpu_topology_metadata(generation: object) -> Dict[str, Optional[int]]:
    """Return `{'chiplets_per_pkg': int, 'hbm_gib_per_logical_device': int|None}`."""
    # Fail-closed: any non-str or unhashable generation defaults to 1/None.
    if not isinstance(generation, str):
        return {"chiplets_per_pkg": 1, "hbm_gib_per_logical_device": None}
    gen = generation
    try:
        chiplets = TPU_CHIPLETS_PER_PKG.get(gen, 1)
        hbm = TPU_HBM_GIB_PER_LOGICAL_DEVICE.get(gen)
    except TypeError:
        return {"chiplets_per_pkg": 1, "hbm_gib_per_logical_device": None}
    return {
        "chiplets_per_pkg": chiplets,
        "hbm_gib_per_logical_device": hbm,
    }


_SYSFS_PCI_ROOT_RE = re.compile(r"^pci([0-9a-fA-F]{4,}:[0-9a-fA-F]{2})\Z")
_ALLOWED_HOOK_NAMES = frozenset(
    {
        "prestart",
        "createRuntime",
        "createContainer",
        "startContainer",
        "poststart",
        "poststop",
    }
)
_ALLOWED_DEVICE_TYPES = frozenset({"c", "b", "p", "u"})
_ALLOWED_PERMISSIONS_CHARS = frozenset({"r", "w", "m"})
_VFIO_CDEV_NAME_RE = re.compile(r"^vfio[0-9]+\Z")


def _is_valid_iommufd_cdev_path(path: str) -> bool:
    """Return True iff `path` is a direct `/dev/vfio/devices/vfio<N>` cdev node path."""
    prefix = "/dev/vfio/devices/"
    if not path.startswith(prefix):
        return False
    basename = path[len(prefix):]
    return "/" not in basename and bool(_VFIO_CDEV_NAME_RE.match(basename))


@dataclass(frozen=True)
class DiscoveredChip:
    index: int
    pci_bdf: str
    vendor_id: str
    device_id: str
    generation: str
    model_name: str
    driver: str
    iommu_group: str
    vfio_host_path: Path
    vfio_container_path: str
    non_tpu_group_members: Tuple[str, ...] = ()
    numa_node: Optional[int] = None
    pcie_root: str = ""
    vfio_mode: str = "vfio-group"
    iommufd_cdev: Optional[str] = None
    runtime_chip_id: Optional[int] = None


def _normalize_hex_id(raw: str) -> str:
    val = raw.strip().lower()
    if not val:
        return ""
    if not val.startswith("0x"):
        val = "0x" + val
    return val


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_symlink_name(path: Path) -> Optional[str]:
    try:
        if path.is_symlink():
            return os.path.basename(os.readlink(path))
    except OSError:
        return None
    if path.is_file():
        return _read_text(path)
    return None


def _make_device_node(
    container_path: str,
    host_path: Path,
    *,
    permissions: str = "rw",
) -> Dict[str, Any]:
    # Omit static major/minor from deviceNodes (Linux allocates VFIO group minor
    # numbers dynamically and independently of IOMMU group IDs), while recording
    # live char device numbers in `freetpu.dev/vfio-devnums` annotations.
    # Note: CDI v0.8.0 (containerd 2.0) resolves omitted major/minor on first
    # injection and caches them in memory until the spec file changes or is
    # removed, and refreshing a spec does not revoke device nodes already
    # injected into running containers. Before any PCI/VFIO unbind or rebind,
    # operators MUST: (1) stop/drain affected container consumers, (2) stop or
    # pause `freetpu_cdi.py sync` so it cannot recreate the spec during
    # maintenance, (3) remove `/var/run/cdi/freetpu.json` and confirm the
    # runtime has withdrawn the CDI selectors, (4) perform the rebind, and
    # (5) regenerate or resume `freetpu_cdi.py sync`.
    return {
        "path": container_path,
        "hostPath": os.path.abspath(host_path),
        "type": "c",
        "permissions": permissions,
    }


def _collect_iommu_group_members(
    sysfs_root: Path,
    pci_entries: Sequence[Path],
) -> Tuple[Dict[str, set[str]], Dict[str, set[str]]]:
    """Map every IOMMU group ID to PCI BDFs seen in sysfs and verified kernel group listings.

    Returns `(all_members, kernel_members)` where `kernel_members[group]` is populated
    ONLY when `<sysfs_root>/kernel/iommu_groups/<group>/devices` exists and is readable.
    Callers MUST require a verified `kernel_members` entry containing the candidate TPU
    before publishing a VFIO group so a filtered or partially mounted `--sysfs-root`
    cannot hide sibling devices in the same IOMMU group.
    """
    members: Dict[str, set[str]] = {}
    kernel_members: Dict[str, set[str]] = {}
    for entry in pci_entries:
        grp = _read_symlink_name(entry / "iommu_group") or ""
        if grp:
            members.setdefault(grp, set()).add(entry.name)

    iommu_root = sysfs_root / "kernel" / "iommu_groups"
    if iommu_root.is_dir():
        try:
            grp_dirs = list(iommu_root.iterdir())
        except OSError:
            grp_dirs = []
        for grp_dir in grp_dirs:
            dev_dir = grp_dir / "devices"
            if not dev_dir.is_dir():
                continue
            try:
                listed = {member.name for member in dev_dir.iterdir()}
            except OSError:
                continue
            kernel_members[grp_dir.name] = listed
            members.setdefault(grp_dir.name, set()).update(listed)
    return members, kernel_members


_DEVNUM_RE = re.compile(r"^[0-9]+:[0-9]+$")


def _read_kernel_vfio_devnum(sysfs_root: Path, *, group: Optional[str] = None) -> Optional[str]:
    """Read kernel-exported `<major>:<minor>` from sysfs for `/dev/vfio/<group>` or `/dev/vfio/vfio`.

    Checks `/sys/class/...` first and falls back to the identical canonical
    `/sys/devices/virtual/...` path (used inside minimal container mounts that
    mount `/sys/devices` read-only without mounting `/sys/class`).
    """
    if group is None:
        candidates = (
            sysfs_root / "class" / "misc" / "vfio" / "dev",
            sysfs_root / "devices" / "virtual" / "misc" / "vfio" / "dev",
        )
    else:
        candidates = (
            sysfs_root / "class" / "vfio" / group / "dev",
            sysfs_root / "devices" / "virtual" / "vfio" / group / "dev",
        )
    for path in candidates:
        raw = _read_text(path)
        if raw and _DEVNUM_RE.fullmatch(raw):
            return raw
    return None


def _read_kernel_iommu_devnum(sysfs_root: Path) -> Optional[str]:
    """Read kernel-exported `<major>:<minor>` from sysfs for `/dev/iommu` when exported."""
    candidates = (
        sysfs_root / "class" / "misc" / "iommu" / "dev",
        sysfs_root / "devices" / "virtual" / "misc" / "iommu" / "dev",
    )
    for path in candidates:
        raw = _read_text(path)
        if raw and _DEVNUM_RE.fullmatch(raw):
            return raw
    return None


def _normalize_vfio_mode(vfio_mode: str) -> str:
    if vfio_mode not in VFIO_MODES:
        raise ValueError(
            f"Invalid vfio_mode {vfio_mode!r}: expected one of {sorted(VFIO_MODES)}"
        )
    return "iommufd" if vfio_mode == "cdev" else vfio_mode


def _resolve_iommufd_cdev(
    pci_entry: Path,
    sysfs_root: Path,
) -> Tuple[str, Optional[str]]:
    """Resolve the verified Linux 6.8+ iommufd cdev (`vfioN`) bound directly to `pci_entry`.

    Requires an explicit `<pci_entry>/vfio-dev/vfio<N>` sysfs association tying
    the character device directly to this PCI function. Never guesses `vfioN`
    from TPU enumeration order.
    """
    vfio_dev_dir = pci_entry / "vfio-dev"
    if not vfio_dev_dir.is_dir():
        raise RuntimeError(
            f"Cannot resolve verified iommufd VFIO cdev for PCI device {pci_entry.name}: "
            f"missing sysfs association directory {vfio_dev_dir}"
        )
    try:
        cdevs = sorted(
            (p for p in vfio_dev_dir.iterdir() if _VFIO_CDEV_NAME_RE.match(p.name)),
            key=lambda p: p.name,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Unable to read sysfs iommufd VFIO association directory {vfio_dev_dir}: {exc}"
        ) from exc

    if not cdevs:
        raise RuntimeError(
            f"Cannot resolve verified iommufd VFIO cdev for PCI device {pci_entry.name}: "
            f"no vfio<N> entry under {vfio_dev_dir}"
        )
    if len(cdevs) > 1:
        names = ", ".join(p.name for p in cdevs)
        raise RuntimeError(
            f"Ambiguous iommufd VFIO cdev entries under {vfio_dev_dir} for {pci_entry.name}: {names}"
        )

    cdev_dir = cdevs[0]
    devnum = _read_text(cdev_dir / "dev")
    if devnum and not _DEVNUM_RE.fullmatch(devnum):
        devnum = None
    if devnum is None:
        for fallback_dev in (
            sysfs_root / "class" / "vfio-dev" / cdev_dir.name / "dev",
            sysfs_root / "devices" / "virtual" / "vfio-dev" / cdev_dir.name / "dev",
        ):
            class_devnum = _read_text(fallback_dev)
            if class_devnum and _DEVNUM_RE.fullmatch(class_devnum):
                devnum = class_devnum
                break
    return cdev_dir.name, devnum


def _parse_pci_domain_bus(pci_bdf: str) -> Optional[Tuple[str, int]]:
    parts = pci_bdf.strip().lower().split(":")
    if len(parts) < 2:
        return None
    try:
        return parts[0], int(parts[1], 16)
    except ValueError:
        return None


def _scan_pcie_bridge_roots(sysfs_root: Path) -> Dict[Tuple[str, int], set[str]]:
    """Map `(pci_domain_hex, bus_num)` -> set of PCIe root complexes via sysfs PCIe bridges."""
    pci_devices_dir = sysfs_root / "bus" / "pci" / "devices"
    bus_to_roots: Dict[Tuple[str, int], set[str]] = {}
    if not pci_devices_dir.is_dir():
        return bus_to_roots
    try:
        entries = list(pci_devices_dir.iterdir())
    except OSError:
        return bus_to_roots
    for entry in entries:
        sec_txt = _read_text(entry / "secondary_bus_number")
        sub_txt = _read_text(entry / "subordinate_bus_number")
        if not sec_txt or not sub_txt:
            continue
        parsed = _parse_pci_domain_bus(entry.name)
        if parsed is None:
            continue
        dom_hex, _bridge_bus = parsed
        try:
            sec_bus = int(sec_txt, 0)
            sub_bus = int(sub_txt, 0)
        except ValueError:
            continue
        if not (0 <= sec_bus <= sub_bus <= 255):
            continue
        root = _resolve_pcie_root_complex(entry)
        for bus_num in range(sec_bus, sub_bus + 1):
            bus_to_roots.setdefault((dom_hex, bus_num), set()).add(root)
    return bus_to_roots


def _pcie_root_complex(pci_bdf: str) -> str:
    """Return `<domain>:<bus>` prefix from a PCI BDF (fallback when sysfs root bridge is absent)."""
    parts = pci_bdf.strip().split(":")
    if len(parts) >= 2:
        return f"{parts[0]}:{parts[1]}"
    return pci_bdf.strip()


def _resolve_pcie_root_complex(pci_entry: Path) -> str:
    """Derive the PCIe root complex (`<domain>:<root_bus>`) from resolved sysfs ancestry.

    On Linux, `/sys/bus/pci/devices/<bdf>` symlinks into
    `/sys/devices/pci<domain>:<root_bus>/<bridges...>/<bdf>`. Walking the
    resolved path finds the host bridge (`pciXXXX:XX`) so chips behind PCIe
    switches on different downstream bus numbers stay in the same topology
    domain. Falls back to `_pcie_root_complex(pci_entry.name)` for flat
    synthetic fixtures without a `pciXXXX:XX` ancestor directory.
    """
    try:
        resolved = Path(os.path.realpath(pci_entry))
    except OSError:
        resolved = pci_entry
    for part in resolved.parts:
        m = _SYSFS_PCI_ROOT_RE.match(part)
        if m:
            return m.group(1).lower()
    return _pcie_root_complex(pci_entry.name)


def _parse_numa_node(pci_entry: Path) -> Optional[int]:
    raw = _read_text(pci_entry / "numa_node")
    if raw is None:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val >= 0 else None


def _parse_bounded_ascii_uint(raw_val: Any) -> Optional[int]:
    """Parse an ASCII non-negative decimal ordinal in `[0, 65535]` without raising."""
    if (
        not isinstance(raw_val, str)
        or not raw_val
        or len(raw_val) > 5
        or not raw_val.isascii()
        or not raw_val.isdigit()
    ):
        return None
    val = int(raw_val, 10)
    return val if 0 <= val <= 65535 else None


def _parse_runtime_chip_id(pci_entry: Path) -> Optional[int]:
    """Read optional sysfs `chip_id` integer in `[0, 65535]` when exported by the kernel driver."""
    try:
        raw = (pci_entry / "chip_id").read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    return _parse_bounded_ascii_uint(text.strip(" \t\r\n"))


_PCI_BDF_CANON_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
_PCI_BDF_SHORT_RE = re.compile(r"^[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def _normalize_pci_bdf_key(raw_key: str) -> str:
    """Validate and canonicalize a PCI BDF string (`DDDD:BB:DD.F`, accepting short `BB:DD.F`)."""
    norm = raw_key.strip().lower()
    if _PCI_BDF_SHORT_RE.match(norm):
        norm = f"0000:{norm}"
    if not _PCI_BDF_CANON_RE.match(norm):
        raise ValueError(
            f"Invalid --chip-id-map PCI BDF key {raw_key!r}: expected canonical DDDD:BB:DD.F "
            "(e.g. '0000:00:08.0')"
        )
    return norm


def _load_chip_id_map(raw: Optional[str]) -> Optional[Dict[str, int]]:
    """Parse `--chip-id-map` JSON object or file path mapping PCI BDF -> non-negative runtime int ID."""
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    # Parse inline JSON before probing the filesystem so valid inline maps
    # exceeding NAME_MAX (255 bytes) never fail with ENAMETOOLONG in is_file().
    if not text.startswith(("{", "[")):
        path = Path(text)
        try:
            is_file = path.is_file()
        except OSError:
            is_file = False
        if is_file:
            text = path.read_text(encoding="utf-8")
    data = _load_json_strict_keys(text)
    if not isinstance(data, dict):
        raise ValueError("--chip-id-map must be a JSON object mapping PCI BDF strings to integer IDs")
    result: Dict[str, int] = {}
    seen_norm: Dict[str, str] = {}
    for k, v in data.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"Invalid --chip-id-map key {k!r}: must be a non-empty PCI BDF string")
        norm_cmp = _normalize_pci_bdf_key(k)
        if norm_cmp in seen_norm:
            raise ValueError(
                f"Duplicate --chip-id-map key {k!r} (conflicts with {seen_norm[norm_cmp]!r})"
            )
        seen_norm[norm_cmp] = k
        if isinstance(v, bool):
            raise ValueError(f"Invalid --chip-id-map value for {k!r}: boolean is not a chip ID")
        if isinstance(v, str):
            parsed_iv = _parse_bounded_ascii_uint(v.strip())
            if parsed_iv is None:
                raise ValueError(
                    f"Invalid --chip-id-map value {v!r} for {k!r}: "
                    "expected ASCII integer in [0, 65535]"
                )
            iv = parsed_iv
        elif isinstance(v, int) and 0 <= v <= 65535:
            iv = v
        else:
            raise ValueError(
                f"Invalid --chip-id-map value {v!r} for {k!r}: "
                "must be an integer in [0, 65535]"
            )
        result[norm_cmp] = iv
    return result


def _legacy_vfio_control_usable(
    legacy_control: Path,
    effective_iommu: Path,
    sysfs_root: Path,
    *,
    legacy_is_iommu_compat: bool,
    allow_missing_vfio: bool,
) -> bool:
    """Return True iff the legacy VFIO control node exists and matches kernel sysfs."""
    control_node = (
        effective_iommu
        if (legacy_is_iommu_compat and legacy_control.is_symlink())
        else legacy_control
    )
    if not control_node.exists():
        return False
    if allow_missing_vfio:
        return True
    actual_dn = _stat_char_devnum(control_node)
    if actual_dn is None:
        return False
    kernel_dn = (
        _read_kernel_iommu_devnum(sysfs_root)
        if legacy_is_iommu_compat
        else _read_kernel_vfio_devnum(sysfs_root, group=None)
    )
    return kernel_dn is not None and actual_dn == kernel_dn


def _iommufd_control_usable(
    effective_iommu: Path,
    sysfs_root: Path,
    *,
    allow_missing_vfio: bool,
) -> bool:
    """Return True iff `/dev/iommu` exists and matches kernel sysfs `misc/iommu/dev`."""
    if not effective_iommu.exists():
        return False
    if allow_missing_vfio:
        return True
    actual_dn = _stat_char_devnum(effective_iommu)
    if actual_dn is None:
        return False
    kernel_dn = _read_kernel_iommu_devnum(sysfs_root)
    return kernel_dn is not None and actual_dn == kernel_dn


def _iommufd_cdev_usable(
    tpu_candidates: Sequence[Tuple[Path, str, str, str]],
    sysfs_root: Path,
    dev_root: Path,
    *,
    allow_missing_vfio: bool,
    require_all: bool = True,
) -> bool:
    """Return True iff all (or when `require_all=False`, at least one full IOMMU
    group of) discovered TPUs expose verified iommufd VFIO cdevs."""
    if not tpu_candidates:
        return False
    group_ok: Dict[str, bool] = {}
    for entry, _device_id, _gen, _model_name in tpu_candidates:
        iommu_group = _read_symlink_name(entry / "iommu_group") or ""
        entry_ok = True
        try:
            cdev_name, kernel_cdev_dn = _resolve_iommufd_cdev(entry, sysfs_root)
        except RuntimeError:
            entry_ok = False
            cdev_name, kernel_cdev_dn = "", None
        if entry_ok and not allow_missing_vfio:
            cdev_path = dev_root / "vfio" / "devices" / cdev_name
            if not cdev_path.exists():
                entry_ok = False
            else:
                actual_cdev_dn = _stat_char_devnum(cdev_path)
                if (
                    actual_cdev_dn is None
                    or kernel_cdev_dn is None
                    or actual_cdev_dn != kernel_cdev_dn
                ):
                    entry_ok = False
        if not entry_ok and require_all:
            return False
        if iommu_group:
            group_ok[iommu_group] = group_ok.get(iommu_group, True) and entry_ok
    return True if require_all else any(group_ok.values())


def _legacy_vfio_groups_usable(
    tpu_candidates: Sequence[Tuple[Path, str, str, str]],
    sysfs_root: Path,
    dev_root: Path,
    *,
    allow_missing_vfio: bool,
    require_all: bool = True,
) -> bool:
    """Return True iff all (or when `require_all=False`, at least one)
    discovered TPU IOMMU groups expose verified legacy `/dev/vfio/<group>` nodes."""
    if not tpu_candidates:
        return False
    group_ok: Dict[str, bool] = {}
    for entry, _device_id, _gen, _model_name in tpu_candidates:
        iommu_group = _read_symlink_name(entry / "iommu_group") or ""
        entry_ok = bool(iommu_group)
        if entry_ok and not allow_missing_vfio:
            group_path = dev_root / "vfio" / iommu_group
            if not group_path.exists():
                entry_ok = False
            else:
                actual_group_dn = _stat_char_devnum(group_path)
                kernel_group_dn = _read_kernel_vfio_devnum(sysfs_root, group=iommu_group)
                if (
                    actual_group_dn is None
                    or kernel_group_dn is None
                    or actual_group_dn != kernel_group_dn
                ):
                    entry_ok = False
        if not entry_ok and require_all:
            return False
        if iommu_group:
            group_ok[iommu_group] = group_ok.get(iommu_group, True) and entry_ok
    return True if require_all else any(group_ok.values())


def _discover_tpu_chips_with_inventory(
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
    *,
    allow_missing_vfio: bool = False,
    iommu_dev_path: Optional[Path] = None,
    vfio_mode: str = "auto",
) -> Tuple[List[DiscoveredChip], Path, List[DiscoveredChip]]:
    """Scan sysfs for VFIO/iommufd-backed Google 0x1ae0 TPU PCI devices and return
    `(allocatable_chips, control_node, full_pci_inventory)`.

    `full_pci_inventory` retains every TPU PCI function visible in sysfs —
    including functions whose per-group VFIO/iommufd device node is currently
    unavailable — so chip-ID uniqueness checks never hide a cross-slice sysfs
    `chip_id` collision when another slice loses its VFIO node.
    """
    norm_mode = _normalize_vfio_mode(vfio_mode)
    sysfs_root = Path(os.path.abspath(sysfs_root))
    dev_root = Path(os.path.abspath(dev_root))
    pci_dir = sysfs_root / "bus" / "pci" / "devices"
    if not pci_dir.is_dir():
        raise FileNotFoundError(f"PCI sysfs directory not found: {pci_dir}")

    pci_entries = sorted(pci_dir.iterdir(), key=lambda p: p.name)
    group_members, kernel_group_members = _collect_iommu_group_members(sysfs_root, pci_entries)

    tpu_candidates: List[Tuple[Path, str, str, str]] = []
    tpu_bdfs: set[str] = set()
    for entry in pci_entries:
        vendor_raw = _read_text(entry / "vendor")
        if not vendor_raw or _normalize_hex_id(vendor_raw) != GOOGLE_PCI_VENDOR_ID:
            continue

        device_id = _normalize_hex_id(_read_text(entry / "device") or "0x0000")
        if device_id not in TPU_PCI_DEVICES:
            # Skip non-TPU Google PCI functions under vendor 0x1ae0 (e.g. gVNIC 0x0042).
            continue
        gen, model_name = TPU_PCI_DEVICES[device_id]
        tpu_candidates.append((entry, device_id, gen, model_name))
        tpu_bdfs.add(entry.name)

    legacy_control = dev_root / "vfio" / "vfio"
    effective_iommu = (
        Path(os.path.abspath(iommu_dev_path))
        if iommu_dev_path is not None
        else (dev_root / "iommu")
    )
    has_legacy_control = legacy_control.exists() or legacy_control.is_symlink()
    has_iommu_control = effective_iommu.exists() or effective_iommu.is_symlink()

    legacy_is_iommu_compat = False
    if has_legacy_control and has_iommu_control:
        if legacy_control.is_symlink():
            try:
                legacy_is_iommu_compat = os.path.realpath(legacy_control) == os.path.realpath(
                    effective_iommu
                )
            except OSError:
                legacy_is_iommu_compat = False
        elif _read_kernel_vfio_devnum(sysfs_root) is None:
            kernel_iommu_dn = _read_kernel_iommu_devnum(sysfs_root)
            if (
                kernel_iommu_dn is not None
                and _stat_char_devnum(legacy_control) == kernel_iommu_dn
            ):
                legacy_is_iommu_compat = True

    if norm_mode == "iommufd":
        use_iommufd = True
    elif norm_mode == "legacy":
        use_iommufd = False
    else:
        # auto: prefer legacy VFIO whenever BOTH its control node and all
        # `/dev/vfio/<iommu_group>` nodes are verified and usable. On Linux 6.8+
        # (`CONFIG_IOMMUFD_VFIO_CONTAINER`), `/dev/vfio/vfio` may be exposed as
        # either a compatibility symlink or a real misc char device even when
        # legacy `/dev/vfio/<group>` nodes are omitted; in that case fall back
        # to iommufd cdev whenever `/dev/iommu` and every TPU's `vfio-dev/vfioN`
        # cdev are verified and usable. Never fall back past an unrecognized
        # symlink at `/dev/vfio/vfio`.
        if not has_legacy_control:
            use_iommufd = has_iommu_control
        elif has_iommu_control and not (
            legacy_control.is_symlink() and not legacy_is_iommu_compat
        ):
            legacy_ctrl_usable = _legacy_vfio_control_usable(
                legacy_control,
                effective_iommu,
                sysfs_root,
                legacy_is_iommu_compat=legacy_is_iommu_compat,
                allow_missing_vfio=allow_missing_vfio,
            )
            # Preserve legacy VFIO whenever its control node and AT LEAST ONE
            # verified `/dev/vfio/<group>` node remain usable so losing a single
            # group node on a dual-interface host never flips healthy legacy
            # selectors over to iommufd cdev automatically. Switch to iommufd
            # cdev in `auto` mode only when zero legacy group nodes are usable.
            any_legacy_groups_usable = _legacy_vfio_groups_usable(
                tpu_candidates,
                sysfs_root,
                dev_root,
                allow_missing_vfio=allow_missing_vfio,
                require_all=False,
            )
            if legacy_ctrl_usable and any_legacy_groups_usable:
                use_iommufd = False
            else:
                iommu_ctrl_usable = _iommufd_control_usable(
                    effective_iommu,
                    sysfs_root,
                    allow_missing_vfio=allow_missing_vfio,
                )
                use_iommufd = iommu_ctrl_usable and _iommufd_cdev_usable(
                    tpu_candidates,
                    sysfs_root,
                    dev_root,
                    allow_missing_vfio=allow_missing_vfio,
                    require_all=False,
                )
        else:
            use_iommufd = False

    if use_iommufd:
        control_node = effective_iommu
        if not allow_missing_vfio:
            if not has_iommu_control:
                raise FileNotFoundError(
                    f"iommufd control device not found: {effective_iommu}"
                )
            actual_iommu_dn = _stat_char_devnum(effective_iommu)
            if actual_iommu_dn is None:
                raise RuntimeError(
                    f"iommufd control node is not a character device: {effective_iommu}"
                )
            kernel_iommu_dn = _read_kernel_iommu_devnum(sysfs_root)
            if kernel_iommu_dn is None:
                raise RuntimeError(
                    f"Unable to verify kernel device number for iommufd control node {effective_iommu} "
                    f"(missing {sysfs_root}/class/misc/iommu/dev and {sysfs_root}/devices/virtual/misc/iommu/dev)"
                )
            if actual_iommu_dn != kernel_iommu_dn:
                raise RuntimeError(
                    f"iommufd control node {effective_iommu} device number {actual_iommu_dn!r} "
                    f"does not match kernel sysfs misc/iommu/dev {kernel_iommu_dn!r}"
                )
    else:
        control_node = (
            effective_iommu
            if (legacy_is_iommu_compat and legacy_control.is_symlink())
            else legacy_control
        )
        if not allow_missing_vfio:
            if not control_node.exists():
                raise FileNotFoundError(
                    f"VFIO control device not found: {control_node} "
                    "(freetpu-cdi requires VFIO-backed Cloud TPUs using vfio-pci; "
                    "/dev/accel* hosts such as Cloud TPU v4 are not supported)"
                )
            actual_container_dn = _stat_char_devnum(control_node)
            if actual_container_dn is None:
                raise RuntimeError(
                    f"VFIO control node is not a character device: {control_node}"
                )
            if legacy_is_iommu_compat:
                kernel_container_dn = _read_kernel_iommu_devnum(sysfs_root)
                kernel_label = "misc/iommu/dev"
            else:
                kernel_container_dn = _read_kernel_vfio_devnum(sysfs_root, group=None)
                kernel_label = "misc/vfio/dev"
            if kernel_container_dn is None:
                raise RuntimeError(
                    f"Unable to verify kernel device number for VFIO control node {control_node} "
                    f"(missing {sysfs_root}/class/{kernel_label} and {sysfs_root}/devices/virtual/{kernel_label})"
                )
            if actual_container_dn != kernel_container_dn:
                raise RuntimeError(
                    f"VFIO control node {control_node} device number {actual_container_dn!r} "
                    f"does not match kernel sysfs {kernel_label} {kernel_container_dn!r}"
                )

    candidate_chips: List[DiscoveredChip] = []
    full_pci_inventory: List[DiscoveredChip] = []
    failed_vfio_groups: set[str] = set()
    first_vfio_node_error: Optional[Exception] = None
    for entry, device_id, gen, model_name in tpu_candidates:
        driver = _read_symlink_name(entry / "driver") or "unbound"
        if driver != "vfio-pci" and not allow_missing_vfio:
            raise RuntimeError(
                f"TPU PCI device {entry.name} is bound to driver {driver!r}, not 'vfio-pci' "
                "(freetpu-cdi supports VFIO-backed Cloud TPUs only; /dev/accel* hosts are not supported)"
            )

        iommu_group = _read_symlink_name(entry / "iommu_group") or ""
        if not iommu_group:
            if allow_missing_vfio:
                continue
            raise RuntimeError(
                f"TPU PCI device {entry.name} has no iommu_group in {entry}"
            )

        verified_kernel_members = kernel_group_members.get(iommu_group)
        if verified_kernel_members is None:
            raise RuntimeError(
                f"Refusing VFIO group {iommu_group} for TPU {entry.name}: "
                f"cannot verify full IOMMU group membership because "
                f"{sysfs_root}/kernel/iommu_groups/{iommu_group}/devices is missing or unreadable"
            )
        if entry.name not in verified_kernel_members:
            raise RuntimeError(
                f"Refusing VFIO group {iommu_group} for TPU {entry.name}: "
                f"kernel IOMMU group membership list "
                f"({sysfs_root}/kernel/iommu_groups/{iommu_group}/devices) does not contain {entry.name}"
            )

        all_in_group = group_members.get(iommu_group, set()) | verified_kernel_members
        non_tpu_members = tuple(sorted(all_in_group - tpu_bdfs))
        if non_tpu_members:
            raise RuntimeError(
                f"Refusing VFIO group {iommu_group} for TPU {entry.name}: "
                f"IOMMU group also exposes non-TPU PCI device(s): {', '.join(non_tpu_members)}"
            )

        numa_node = _parse_numa_node(entry)
        pcie_root = _resolve_pcie_root_complex(entry)
        runtime_chip_id = _parse_runtime_chip_id(entry)

        # Always retain this PCI function in `full_pci_inventory` for host-wide
        # chip-ID uniqueness checks even if its VFIO/iommufd node is missing or
        # unverified below.
        inv_entry = DiscoveredChip(
            index=len(full_pci_inventory),
            pci_bdf=entry.name,
            vendor_id=GOOGLE_PCI_VENDOR_ID,
            device_id=device_id,
            generation=gen,
            model_name=model_name,
            driver=driver,
            iommu_group=iommu_group,
            vfio_host_path=dev_root / "vfio" / iommu_group,
            vfio_container_path=f"/dev/vfio/{iommu_group}",
            non_tpu_group_members=non_tpu_members,
            numa_node=numa_node,
            pcie_root=pcie_root,
            vfio_mode="iommufd" if use_iommufd else "vfio-group",
            iommufd_cdev=None,
            runtime_chip_id=runtime_chip_id,
        )
        full_pci_inventory.append(inv_entry)

        # If a single IOMMU group loses its `/dev/vfio/<group>` or iommufd cdev
        # node (or fails per-group char/devnum verification) while its PCI entry
        # remains in sysfs, withdraw that entire IOMMU group and any selectors
        # depending on it rather than aborting discovery for independently
        # verified healthy groups on other NUMA slices. Fail closed with the
        # captured error if zero verified groups remain.
        if use_iommufd:
            try:
                cdev_name, kernel_cdev_dn = _resolve_iommufd_cdev(entry, sysfs_root)
            except RuntimeError as exc:
                if allow_missing_vfio:
                    raise
                failed_vfio_groups.add(iommu_group)
                if first_vfio_node_error is None:
                    first_vfio_node_error = exc
                continue
            vfio_host_path = dev_root / "vfio" / "devices" / cdev_name
            vfio_container_path = f"/dev/vfio/devices/{cdev_name}"
            chip_vfio_mode = "iommufd"
            iommufd_cdev = cdev_name
            if not allow_missing_vfio:
                node_exc: Optional[Exception] = None
                if not vfio_host_path.exists():
                    node_exc = FileNotFoundError(
                        f"iommufd VFIO cdev not found for {entry.name}: {vfio_host_path}"
                    )
                else:
                    actual_cdev_dn = _stat_char_devnum(vfio_host_path)
                    if actual_cdev_dn is None:
                        node_exc = RuntimeError(
                            f"iommufd VFIO cdev for {entry.name} is not a character device: {vfio_host_path}"
                        )
                    elif kernel_cdev_dn is None:
                        node_exc = RuntimeError(
                            f"Unable to verify kernel device number for iommufd VFIO cdev {cdev_name} ({entry.name}): "
                            f"missing {entry}/vfio-dev/{cdev_name}/dev"
                        )
                    elif actual_cdev_dn != kernel_cdev_dn:
                        node_exc = RuntimeError(
                            f"iommufd VFIO cdev {vfio_host_path} for {entry.name} has device number "
                            f"{actual_cdev_dn!r}, which does not match kernel sysfs {cdev_name}/dev {kernel_cdev_dn!r}"
                        )
                if node_exc is not None:
                    failed_vfio_groups.add(iommu_group)
                    if first_vfio_node_error is None:
                        first_vfio_node_error = node_exc
                    continue
        else:
            vfio_host_path = dev_root / "vfio" / iommu_group
            vfio_container_path = f"/dev/vfio/{iommu_group}"
            chip_vfio_mode = "vfio-group"
            iommufd_cdev = None
            if not allow_missing_vfio:
                node_exc = None
                if not vfio_host_path.exists():
                    node_exc = FileNotFoundError(
                        f"VFIO group node not found for {entry.name}: {vfio_host_path}"
                    )
                else:
                    actual_group_dn = _stat_char_devnum(vfio_host_path)
                    if actual_group_dn is None:
                        node_exc = RuntimeError(
                            f"VFIO group node for {entry.name} is not a character device: {vfio_host_path}"
                        )
                    else:
                        kernel_group_dn = _read_kernel_vfio_devnum(sysfs_root, group=iommu_group)
                        if kernel_group_dn is None:
                            node_exc = RuntimeError(
                                f"Unable to verify kernel device number for VFIO group {iommu_group} ({entry.name}): "
                                f"missing {sysfs_root}/class/vfio/{iommu_group}/dev and "
                                f"{sysfs_root}/devices/virtual/vfio/{iommu_group}/dev"
                            )
                        elif actual_group_dn != kernel_group_dn:
                            node_exc = RuntimeError(
                                f"VFIO group node {vfio_host_path} for {entry.name} has device number "
                                f"{actual_group_dn!r}, which does not match kernel sysfs group {iommu_group} "
                                f"device number {kernel_group_dn!r}"
                            )
                if node_exc is not None:
                    failed_vfio_groups.add(iommu_group)
                    if first_vfio_node_error is None:
                        first_vfio_node_error = node_exc
                    continue

        candidate_chips.append(
            DiscoveredChip(
                index=len(candidate_chips),
                pci_bdf=entry.name,
                vendor_id=GOOGLE_PCI_VENDOR_ID,
                device_id=device_id,
                generation=gen,
                model_name=model_name,
                driver=driver,
                iommu_group=iommu_group,
                vfio_host_path=vfio_host_path,
                vfio_container_path=vfio_container_path,
                non_tpu_group_members=non_tpu_members,
                numa_node=numa_node,
                pcie_root=pcie_root,
                vfio_mode=chip_vfio_mode,
                iommufd_cdev=iommufd_cdev,
                runtime_chip_id=runtime_chip_id,
            )
        )

    # Drop every sibling belonging to any failed IOMMU group so shared groups
    # (e.g. in iommufd cdev mode) are never partially exposed, then re-index.
    chips: List[DiscoveredChip] = []
    for cand in candidate_chips:
        if cand.iommu_group in failed_vfio_groups:
            continue
        chips.append(
            DiscoveredChip(
                index=len(chips),
                pci_bdf=cand.pci_bdf,
                vendor_id=cand.vendor_id,
                device_id=cand.device_id,
                generation=cand.generation,
                model_name=cand.model_name,
                driver=cand.driver,
                iommu_group=cand.iommu_group,
                vfio_host_path=cand.vfio_host_path,
                vfio_container_path=cand.vfio_container_path,
                non_tpu_group_members=cand.non_tpu_group_members,
                numa_node=cand.numa_node,
                pcie_root=cand.pcie_root,
                vfio_mode=cand.vfio_mode,
                iommufd_cdev=cand.iommufd_cdev,
                runtime_chip_id=cand.runtime_chip_id,
            )
        )

    if not chips:
        if first_vfio_node_error is not None:
            raise first_vfio_node_error
        raise RuntimeError(
            f"No known Google TPU PCI devices (vendor={GOOGLE_PCI_VENDOR_ID}) found under {pci_dir}"
        )

    return chips, control_node, full_pci_inventory


class DiscoveredChipList(List[DiscoveredChip]):
    """List of allocatable discovered TPU chips carrying full host PCI inventory and bridge roots."""

    def __init__(
        self,
        chips: Iterable[DiscoveredChip],
        *,
        full_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
        bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    ) -> None:
        super().__init__(chips)
        self.full_pci_inventory: Tuple[DiscoveredChip, ...] = tuple(
            full_pci_inventory if full_pci_inventory is not None else self
        )
        self.bridge_bus_to_roots: Dict[Tuple[str, int], set[str]] = {
            k: set(v) for k, v in (bridge_bus_to_roots or {}).items()
        }


def discover_tpu_chips(
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
    *,
    allow_missing_vfio: bool = False,
    iommu_dev_path: Optional[Path] = None,
    vfio_mode: str = "auto",
) -> Tuple[List[DiscoveredChip], Path]:
    """Scan sysfs for VFIO/iommufd-backed Google 0x1ae0 TPU PCI devices and device nodes.

    In default `vfio_mode="auto"`, legacy VFIO (`/dev/vfio/vfio` + `/dev/vfio/<group>`)
    is preserved whenever `/dev/vfio/vfio` is present so hosts with working legacy VFIO
    never break or withdraw group nodes merely because `/dev/iommu` also exists.
    `iommufd` cdev mode is selected either explicitly via `vfio_mode="iommufd"` (or `"cdev"`)
    or in `"auto"` mode when legacy `/dev/vfio/vfio` is absent and `/dev/iommu` is present.

    Returns a `DiscoveredChipList` (a `list[DiscoveredChip]` subclass) whose
    `.full_pci_inventory` attribute retains any TPU PCI functions whose VFIO
    nodes were unavailable so downstream `build_cdi_spec(chips, ctrl)` callers
    automatically withhold `all` and enforce host-wide chip-ID uniqueness.
    """
    chips, control_node, full_pci_inventory = _discover_tpu_chips_with_inventory(
        sysfs_root=sysfs_root,
        dev_root=dev_root,
        allow_missing_vfio=allow_missing_vfio,
        iommu_dev_path=iommu_dev_path,
        vfio_mode=vfio_mode,
    )
    bridge_roots = _scan_pcie_bridge_roots(sysfs_root)
    return (
        DiscoveredChipList(
            chips,
            full_pci_inventory=full_pci_inventory,
            bridge_bus_to_roots=bridge_roots,
        ),
        control_node,
    )


def _pci_bdf_token(pci_bdf: str) -> str:
    """Convert a PCI BDF (e.g. 0000:00:06.0) into a CDI-safe hardware token."""
    return re.sub(r"[^a-zA-Z0-9]+", "-", pci_bdf.strip()).strip("-")


def _single_chip_selector(pci_bdf: str) -> str:
    return f"pci-{_pci_bdf_token(pci_bdf)}"


def _shared_group_selector(pci_bdfs: Sequence[str]) -> str:
    tokens = [_pci_bdf_token(b) for b in sorted(pci_bdfs)]
    return f"group-pci-{'_'.join(tokens)}"


def _stat_char_devnum(path: Path) -> Optional[str]:
    """Return '<major>:<minor>' if path itself (not a symlink) is a character device, else None."""
    try:
        st = path.lstat()
    except OSError:
        return None
    if stat.S_ISCHR(st.st_mode):
        return f"{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}"
    return None


def _format_vfio_devnums(entries: Sequence[Tuple[str, Optional[str]]]) -> Optional[str]:
    pairs = sorted((container_path, dn) for container_path, dn in entries if dn)
    if not pairs:
        return None
    return ",".join(f"{cp}={dn}" for cp, dn in pairs)


def _resolve_tpu7x_pci_functions_per_chip(
    chips: Sequence[DiscoveredChip],
    *,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_bdf_generations: Optional[Dict[str, str]] = None,
    spec_generations: Optional[Sequence[str]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> int:
    """Return expected PCI functions per physical package for Ironwood (`tpu7x`).

    Returns `2` for 2-function-per-package layouts (provisional `0x0076`
    2-fn candidate pending Day-1 `lspci -nn` capture, non-`.0` PCI functions,
    >4 `tpu7x` PCI functions, multifunction slot siblings, same-domain shared
    sibling `chip_id`/`--chip-id-map` pairs, or same-boot persisted 2-fn
    history) and `1` for pure provisional `0x0075` 1-function dual-chiplet
    hosts (`4 x 1-fn`).
    """
    inv = host_pci_inventory if host_pci_inventory is not None else chips
    tpu7x_inv = [c for c in inv if c.generation == "tpu7x"]
    if not tpu7x_inv:
        return _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get("tpu7x", 2)
    if (observed_tpu7x_two_fn or getattr(observed_domain_bdfs, "tpu7x_two_fn", False)) and (
        spec_generations is None or "tpu7x" in spec_generations
    ):
        return 2
    if any(c.device_id == "0x0076" for c in tpu7x_inv):
        return 2
    if any(not c.pci_bdf.endswith(".0") for c in tpu7x_inv):
        return 2
    if len(tpu7x_inv) > 4:
        return 2

    slot_counts: Dict[str, int] = {}
    sysfs_rid_counts: Dict[Tuple[Tuple[str, Optional[int], str], int], int] = {}
    map_rid_counts: Dict[Tuple[Tuple[str, Optional[int], str], int], int] = {}
    inv_by_bdf = {c.pci_bdf: c for c in tpu7x_inv}
    non_tpu7x_bdfs: set[str] = {c.pci_bdf for c in inv if c.generation != "tpu7x"}
    if observed_bdf_generations:
        non_tpu7x_bdfs.update(
            bdf for bdf, gen in observed_bdf_generations.items() if gen and gen != "tpu7x"
        )
    tpu7x_domains = {_topology_domain_key(c) for c in tpu7x_inv}
    tpu7x_roots = {c.pcie_root or _pcie_root_complex(c.pci_bdf) for c in tpu7x_inv}
    live_slot_doms: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
    live_bus_roots: Dict[Tuple[str, int], set[str]] = {}
    live_bus_doms: Dict[Tuple[str, int], set[Tuple[str, Optional[int], str]]] = {}
    live_root_doms: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
    for c in tpu7x_inv:
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        slot_counts[base_slot] = slot_counts.get(base_slot, 0) + 1
        dkey = _topology_domain_key(c)
        c_root = dkey[2]
        live_slot_doms.setdefault(base_slot, set()).add(dkey)
        live_root_doms.setdefault(c_root, set()).add(dkey)
        parsed_cb = _parse_pci_domain_bus(c.pci_bdf)
        if parsed_cb is not None:
            live_bus_roots.setdefault(parsed_cb, set()).add(c_root)
            live_bus_doms.setdefault(parsed_cb, set()).add(dkey)
        if c.runtime_chip_id is not None:
            rid = int(c.runtime_chip_id)
            sysfs_rid_counts[(dkey, rid)] = sysfs_rid_counts.get((dkey, rid), 0) + 1
        if chip_id_map and c.pci_bdf in chip_id_map:
            mid = int(chip_id_map[c.pci_bdf])
            map_rid_counts[(dkey, mid)] = map_rid_counts.get((dkey, mid), 0) + 1

    if (
        any(cnt >= 2 for cnt in slot_counts.values())
        or any(cnt >= 2 for cnt in sysfs_rid_counts.values())
        or any(cnt >= 2 for cnt in map_rid_counts.values())
    ):
        return 2

    if chip_id_map:
        tpu7x_map_bdfs = {b for b in chip_id_map if b not in non_tpu7x_bdfs}
        obs_bdf_domains: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
        if observed_domain_bdfs:
            for d_k, b_s in observed_domain_bdfs.items():
                for b_item in b_s:
                    obs_bdf_domains.setdefault(b_item, set()).add(d_k)

        def _place_absent_map_bdf(
            bdf: str,
        ) -> Optional[Tuple[Tuple[str, Optional[int], str], ...]]:
            slot = bdf.rsplit(".", 1)[0]
            if slot in live_slot_doms:
                return tuple(sorted(live_slot_doms[slot]))
            doms = obs_bdf_domains.get(bdf, set())
            matched_obs_doms = doms & tpu7x_domains
            if matched_obs_doms:
                return tuple(sorted(matched_obs_doms))
            obs_matching_roots = sorted({d[2] for d in doms if d[2] in tpu7x_roots})
            if len(obs_matching_roots) == 1:
                placed_root: Optional[str] = obs_matching_roots[0]
            else:
                parsed_cb = _parse_pci_domain_bus(bdf)
                placed_root = None
                b_bridge_roots = (
                    bridge_bus_to_roots.get(parsed_cb, set())
                    if bridge_bus_to_roots and parsed_cb is not None
                    else set()
                )
                if b_bridge_roots:
                    if len(b_bridge_roots) == 1:
                        cand = next(iter(b_bridge_roots))
                        if cand in tpu7x_roots:
                            placed_root = cand
                else:
                    if (
                        parsed_cb is not None
                        and len(live_bus_roots.get(parsed_cb, set())) == 1
                    ):
                        cand = next(iter(live_bus_roots[parsed_cb]))
                        if cand in tpu7x_roots:
                            placed_root = cand
                    elif not bdf.endswith(".0"):
                        cand = _pcie_root_complex(bdf)
                        if cand in tpu7x_roots:
                            placed_root = cand
                if placed_root is None:
                    return None
                if (
                    parsed_cb is not None
                    and len(live_bus_doms.get(parsed_cb, set())) == 1
                ):
                    return (next(iter(live_bus_doms[parsed_cb])),)
            if len(live_root_doms.get(placed_root, set())) == 1:
                return (next(iter(live_root_doms[placed_root])),)
            return (("pcie", None, placed_root),)

        placed_absent: Dict[str, Tuple[Tuple[str, Optional[int], str], ...]] = {}
        relevant_map_bdfs: set[str] = set()
        for b in tpu7x_map_bdfs:
            if b in inv_by_bdf:
                relevant_map_bdfs.add(b)
                continue
            doms = _place_absent_map_bdf(b)
            if doms:
                placed_absent[b] = doms
                relevant_map_bdfs.add(b)
        map_and_inv_bdfs = {c.pci_bdf for c in tpu7x_inv} | relevant_map_bdfs
        if len(map_and_inv_bdfs) > 4 or any(not b.endswith(".0") for b in map_and_inv_bdfs):
            return 2
        map_slots: Dict[str, int] = {}
        dom_mid_counts: Dict[Tuple[Tuple[str, Optional[int], str], int], int] = {}
        for bdf in map_and_inv_bdfs:
            slot = bdf.rsplit(".", 1)[0]
            map_slots[slot] = map_slots.get(slot, 0) + 1
            if bdf in chip_id_map and bdf not in non_tpu7x_bdfs:
                mid = int(chip_id_map[bdf])
                chip_obj = inv_by_bdf.get(bdf)
                if chip_obj is not None:
                    dkey = _topology_domain_key(chip_obj)
                    dom_mid_counts[(dkey, mid)] = dom_mid_counts.get((dkey, mid), 0) + 1
                else:
                    for dkey in placed_absent.get(bdf, ()):
                        dom_mid_counts[(dkey, mid)] = dom_mid_counts.get((dkey, mid), 0) + 1
        if any(cnt >= 2 for cnt in map_slots.values()) or any(
            cnt >= 2 for cnt in dom_mid_counts.values()
        ):
            return 2

    if observed_domain_bdfs and (spec_generations is None or "tpu7x" in spec_generations):
        all_bdfs = {c.pci_bdf for c in tpu7x_inv}
        live_tpu7x_slots = {c.pci_bdf.rsplit(".", 1)[0] for c in tpu7x_inv}
        live_gens_set = {c.generation for c in inv}
        spec_gens_all = {g for g in (spec_generations or []) if g}
        pure_tpu7x_host = live_gens_set == {"tpu7x"} and (
            not spec_gens_all or spec_gens_all == {"tpu7x"}
        )
        for obs_dkey, obs_bdfs in observed_domain_bdfs.items():
            # Scope unannotated historical BDFs to domains/roots belonging to
            # live tpu7x chips (plus unplaced legacy entries) and ignore known
            # or potentially non-tpu7x endpoints from mixed-generation specs so
            # departed v5e/v6e devices never taint tpu7x.
            if (
                obs_dkey != _UNPLACED_OBSERVED_DOMAIN_KEY
                and obs_dkey not in tpu7x_domains
                and obs_dkey[2] not in tpu7x_roots
            ):
                continue
            for b in obs_bdfs:
                if b in non_tpu7x_bdfs:
                    continue
                obs_b_gen = observed_bdf_generations.get(b) if observed_bdf_generations else None
                if (
                    obs_b_gen == "tpu7x"
                    or b in inv_by_bdf
                    or b.rsplit(".", 1)[0] in live_tpu7x_slots
                    or pure_tpu7x_host
                ):
                    all_bdfs.add(b)
        if len(all_bdfs) > 4 or any(not b.endswith(".0") for b in all_bdfs):
            return 2
        obs_slots: Dict[str, int] = {}
        for bdf in all_bdfs:
            slot = bdf.rsplit(".", 1)[0]
            obs_slots[slot] = obs_slots.get(slot, 0) + 1
        if any(cnt >= 2 for cnt in obs_slots.values()):
            return 2

    return 1


def _resolve_pci_functions_per_chip(
    chips: Sequence[DiscoveredChip],
    *,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_bdf_generations: Optional[Dict[str, str]] = None,
    spec_generations: Optional[Sequence[str]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> Dict[str, int]:
    """Return expected PCI functions per physical package keyed by `pci_bdf`."""
    tpu7x_per_chip = _resolve_tpu7x_pci_functions_per_chip(
        chips,
        chip_id_map=chip_id_map,
        host_pci_inventory=host_pci_inventory,
        observed_domain_bdfs=observed_domain_bdfs,
        observed_bdf_generations=observed_bdf_generations,
        spec_generations=spec_generations,
        bridge_bus_to_roots=bridge_bus_to_roots,
        observed_tpu7x_two_fn=observed_tpu7x_two_fn,
    )
    inv = host_pci_inventory if host_pci_inventory is not None else chips
    out: Dict[str, int] = {}
    for c in list(inv) + list(chips):
        if c.generation == "tpu7x":
            out[c.pci_bdf] = tpu7x_per_chip
        else:
            out[c.pci_bdf] = _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
    return out


class _PhysicalChipMap(Dict[str, int]):
    """Dictionary mapping `pci_bdf -> physical_chip_ordinal` carrying resolved expected function counts."""

    def __init__(
        self,
        *args: Any,
        expected_fns_by_bdf: Optional[Dict[str, int]] = None,
        bdf_to_generation: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.expected_fns_by_bdf: Dict[str, int] = dict(expected_fns_by_bdf or {})
        self.bdf_to_generation: Dict[str, str] = dict(bdf_to_generation or {})


def _map_physical_chip_indices(
    chips: Sequence[DiscoveredChip],
    *,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> Dict[str, int]:
    """Map each discovered PCI BDF to its physical TPU chip ordinal (`0..N-1`).

    Generations with 1 PCI function per physical chip (`v5e`, `v5p`, `v6e`, and
    `4 x 1-fn` dual-chiplet `0x0075` Ironwood) map 1:1. Dual-function generations
    (`0x0076` / paired `0x0075` Ironwood and legacy `v2-v3`) pair two PCI
    functions into one physical chip ONLY when an explicit verified sibling
    relationship exists:
    - multifunction siblings sharing the exact same PCI slot `DDDD:BB:DD`
      (`slot_count == per_chip`), OR
    - multiple functions explicitly mapped to the SAME physical chip ID from
      sysfs `chip_id` or `--chip-id-map` within the same topology domain
      (`rid_count == per_chip` across the full host PCI inventory).

    Distinct unique IDs are NEVER paired by integer division (since one surviving
    function per chip across 4 chips can expose unique physical IDs `0,1,2,3`),
    and unmatched functions are left as incomplete singletons so degraded chips
    cannot form bogus multi-chip slices.
    """
    inv = host_pci_inventory if host_pci_inventory is not None else chips
    per_chip_by_bdf = (
        expected_fns_by_bdf
        if expected_fns_by_bdf is not None
        else _resolve_pci_functions_per_chip(
            chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=inv,
            observed_domain_bdfs=observed_domain_bdfs,
            bridge_bus_to_roots=bridge_bus_to_roots,
            observed_tpu7x_two_fn=observed_tpu7x_two_fn,
        )
    )
    bdf_gens = {c.pci_bdf: c.generation for c in list(inv) + list(chips)}
    bdf_to_phys = _PhysicalChipMap(
        expected_fns_by_bdf=per_chip_by_bdf,
        bdf_to_generation=bdf_gens,
    )
    slot_counts: Dict[Tuple[str, str], int] = {}
    for c in chips:
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        key = (c.generation, base_slot)
        slot_counts[key] = slot_counts.get(key, 0) + 1

    inv_slot_counts: Dict[Tuple[str, str], int] = {}
    for c in inv:
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        key = (c.generation, base_slot)
        inv_slot_counts[key] = inv_slot_counts.get(key, 0) + 1

    # Identify functions explicitly sharing the SAME physical chip ID within one
    # topology domain across the full host PCI inventory (never pairing when an
    # ID claim collides across sysfs chip_id and explicit --chip-id-map, has
    # >per_chip claimants, or has any non-.0 claimant in that domain).
    full_slot_rids: Dict[Tuple[str, Tuple[str, Optional[int], str], str], List[int]] = {}
    for c in inv:
        per_chip = per_chip_by_bdf.get(
            c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
        )
        if per_chip <= 1:
            continue
        dom = _topology_domain_key(c)
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        if inv_slot_counts.get((c.generation, base_slot), 0) >= per_chip and c.runtime_chip_id is not None:
            full_slot_rids.setdefault((c.generation, dom, base_slot), []).append(int(c.runtime_chip_id))

    all_sysfs_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    all_map_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    shared_sysfs_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    shared_sysfs_dot0: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    sysfs_rkey_per_chip: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    for c in inv:
        per_chip = per_chip_by_bdf.get(
            c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
        )
        if per_chip <= 1:
            continue
        dom = _topology_domain_key(c)
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        slot_len = inv_slot_counts.get((c.generation, base_slot), 0)
        if c.runtime_chip_id is not None:
            sys_claim_id = int(c.runtime_chip_id)
            if slot_len >= per_chip:
                srids = full_slot_rids.get((c.generation, dom, base_slot), [])
                if len(srids) == slot_len and len(set(srids)) == slot_len and len({r // per_chip for r in srids}) == 1:
                    # Distinct consecutive logical chiplet IDs on a full slot (e.g. 0,1 on 04.0/04.1)
                    # belong to physical package (r // per_chip), not separate package r.
                    sys_claim_id = srids[0] // per_chip
            rkey = (c.generation, dom, sys_claim_id)
            all_sysfs_total[rkey] = all_sysfs_total.get(rkey, 0) + 1
        if chip_id_map and c.pci_bdf in chip_id_map:
            mkey = (c.generation, dom, int(chip_id_map[c.pci_bdf]))
            all_map_total[mkey] = all_map_total.get(mkey, 0) + 1
        if slot_len >= per_chip:
            continue
        if c.runtime_chip_id is not None:
            rkey = (c.generation, dom, int(c.runtime_chip_id))
            shared_sysfs_total[rkey] = shared_sysfs_total.get(rkey, 0) + 1
            if c.pci_bdf.endswith(".0"):
                shared_sysfs_dot0[rkey] = shared_sysfs_dot0.get(rkey, 0) + 1
            sysfs_rkey_per_chip[rkey] = per_chip

    map_external_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    unmapped_sysfs_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
    for c in inv:
        per_chip = per_chip_by_bdf.get(
            c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
        )
        if per_chip <= 1:
            continue
        dom = _topology_domain_key(c)
        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        full_slot = inv_slot_counts.get((c.generation, base_slot), 0) >= per_chip
        has_sysfs_pair = (
            not full_slot
            and c.pci_bdf.endswith(".0")
            and c.runtime_chip_id is not None
            and shared_sysfs_total.get((c.generation, dom, int(c.runtime_chip_id)), 0) == per_chip
            and all_sysfs_total.get((c.generation, dom, int(c.runtime_chip_id)), 0) == per_chip
            and shared_sysfs_dot0.get((c.generation, dom, int(c.runtime_chip_id)), 0) == per_chip
        )
        if chip_id_map and c.pci_bdf in chip_id_map:
            mid = int(chip_id_map[c.pci_bdf])
            mkey = (c.generation, dom, mid)
            differs = (c.runtime_chip_id is None) or (int(c.runtime_chip_id) != mid) or full_slot
            already_phys_paired = full_slot or has_sysfs_pair
            if differs and (not already_phys_paired or all_map_total.get(mkey, 0) >= 2):
                map_external_total[mkey] = map_external_total.get(mkey, 0) + 1
        if c.runtime_chip_id is not None:
            rkey = (c.generation, dom, int(c.runtime_chip_id))
            if full_slot or not (chip_id_map and c.pci_bdf in chip_id_map):
                unmapped_sysfs_total[rkey] = unmapped_sysfs_total.get(rkey, 0) + 1

    valid_sysfs_rkeys = {
        rkey
        for rkey, cnt in shared_sysfs_total.items()
        if cnt == sysfs_rkey_per_chip[rkey]
        and all_sysfs_total.get(rkey, 0) == sysfs_rkey_per_chip[rkey]
        and map_external_total.get(rkey, 0) == 0
        and shared_sysfs_dot0.get(rkey, 0) == sysfs_rkey_per_chip[rkey]
    }

    slot_to_phys: Dict[Tuple[str, str], int] = {}
    shared_rid_to_phys: Dict[Tuple[str, str, Tuple[str, Optional[int], str], int], int] = {}
    next_phys = 0
    unresolved_multi: List[DiscoveredChip] = []

    for c in chips:
        per_chip = per_chip_by_bdf.get(
            c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
        )
        if per_chip <= 1:
            bdf_to_phys[c.pci_bdf] = next_phys
            next_phys += 1
            continue

        base_slot = c.pci_bdf.rsplit(".", 1)[0]
        slot_key = (c.generation, base_slot)
        if slot_counts.get(slot_key, 0) == per_chip and inv_slot_counts.get(slot_key, 0) == per_chip:
            if slot_key not in slot_to_phys:
                slot_to_phys[slot_key] = next_phys
                next_phys += 1
            bdf_to_phys[c.pci_bdf] = slot_to_phys[slot_key]
            continue

        if (
            c.pci_bdf.endswith(".0")
            and c.runtime_chip_id is not None
            and inv_slot_counts.get(slot_key, 0) < per_chip
        ):
            dom = _topology_domain_key(c)
            rkey = (c.generation, dom, int(c.runtime_chip_id))
            if rkey in valid_sysfs_rkeys:
                vkey = ("sysfs", c.generation, dom, int(c.runtime_chip_id))
                if vkey not in shared_rid_to_phys:
                    shared_rid_to_phys[vkey] = next_phys
                    next_phys += 1
                bdf_to_phys[c.pci_bdf] = shared_rid_to_phys[vkey]
                continue

        unresolved_multi.append(c)

    if unresolved_multi:
        shared_map_total: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
        shared_map_dot0: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
        map_mkey_per_chip: Dict[Tuple[str, Tuple[str, Optional[int], str], int], int] = {}
        if chip_id_map:
            unresolved_inv = [
                c
                for c in inv
                if per_chip_by_bdf.get(
                    c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
                )
                > 1
                and inv_slot_counts.get(
                    (c.generation, c.pci_bdf.rsplit(".", 1)[0]), 0
                )
                < per_chip_by_bdf.get(
                    c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
                )
                and not (
                    c.runtime_chip_id is not None
                    and (c.generation, _topology_domain_key(c), int(c.runtime_chip_id))
                    in valid_sysfs_rkeys
                )
            ]
            for c in unresolved_inv:
                if c.pci_bdf in chip_id_map:
                    per_chip = per_chip_by_bdf.get(
                        c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
                    )
                    mkey = (c.generation, _topology_domain_key(c), int(chip_id_map[c.pci_bdf]))
                    shared_map_total[mkey] = shared_map_total.get(mkey, 0) + 1
                    if c.pci_bdf.endswith(".0"):
                        shared_map_dot0[mkey] = shared_map_dot0.get(mkey, 0) + 1
                    map_mkey_per_chip[mkey] = per_chip

        valid_map_mkeys = {
            mkey
            for mkey, cnt in shared_map_total.items()
            if cnt == map_mkey_per_chip[mkey]
            and all_map_total.get(mkey, 0) == map_mkey_per_chip[mkey]
            and unmapped_sysfs_total.get(mkey, 0) == 0
            and shared_map_dot0.get(mkey, 0) == map_mkey_per_chip[mkey]
        }

        for c in unresolved_multi:
            per_chip = per_chip_by_bdf.get(
                c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
            )
            slot_key = (c.generation, c.pci_bdf.rsplit(".", 1)[0])
            if (
                c.pci_bdf.endswith(".0")
                and chip_id_map
                and c.pci_bdf in chip_id_map
                and inv_slot_counts.get(slot_key, 0) < per_chip
            ):
                dom = _topology_domain_key(c)
                mkey = (c.generation, dom, int(chip_id_map[c.pci_bdf]))
                if mkey in valid_map_mkeys:
                    vkey = ("map", c.generation, dom, int(chip_id_map[c.pci_bdf]))
                    if vkey not in shared_rid_to_phys:
                        shared_rid_to_phys[vkey] = next_phys
                        next_phys += 1
                    bdf_to_phys[c.pci_bdf] = shared_rid_to_phys[vkey]
                    continue

            # Unmatched or single-function chiplet: assign its own singleton physical
            # ID so `_has_complete_chip_functions` marks it incomplete.
            bdf_to_phys[c.pci_bdf] = next_phys
            next_phys += 1

    return bdf_to_phys


def _distinct_physical_indices(
    subset: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
) -> List[int]:
    seen: set[int] = set()
    ordered: List[int] = []
    for c in subset:
        idx = bdf_to_phys[c.pci_bdf]
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


# Supported single-host Cloud TPU physical chip topologies per generation.
# Per Google Cloud TPU docs (`tpu-machines#tpu_topology`):
# - `v6e` and `v5e` single-VM hosts support `{1, 4, 8}` physical chips (NOT 2,
#   because PCIe/NUMA locality alone cannot verify that two surviving chips form
#   a contiguous `1,2,1` ICI mesh rather than a 2x2 diagonal).
# - `v5p`, `v4`, and `tpu7x` (Ironwood) VMs are strictly 4-chip-per-VM hosts
#   (`v5p-8`, `v4-8`, `tpu7x-8`), so degraded 1-, 2-, or 3-chip inventory can
#   still be published without injecting unsupported `tpu7x-2`/`v5p-2` or
#   `1,1,1` isolated runtime overrides.
# Sub-host slice selectors (`numa*`, `pcie-*`, range aliases) are emitted ONLY
# when a domain's live physical chip count is supported for its generation and
# every chip has its full PCI function set.
_SUPPORTED_SINGLE_HOST_CHIP_COUNTS_BY_GEN: Dict[str, frozenset[int]] = {
    "v6e": frozenset({1, 4, 8}),
    "v6e-pf": frozenset({1, 4, 8}),
    "v5e": frozenset({1, 4, 8}),
    "v5p": frozenset({4}),
    "v4": frozenset({4}),
    "tpu7x": frozenset({4}),
}
_DEFAULT_SUPPORTED_SINGLE_HOST_CHIP_COUNTS: frozenset[int] = frozenset()


def _is_supported_single_host_chip_count(
    physical_chip_count: int,
    generations: Sequence[str],
    *,
    subhost_slice: bool = False,
) -> bool:
    """Return True iff `physical_chip_count` is a supported single-host topology for `generations`."""
    if subhost_slice and physical_chip_count < 2:
        return False
    norm_gens = {"v6e" if g == "v6e-pf" else g for g in generations if g}
    if len(norm_gens) != 1:
        return False
    gen = next(iter(norm_gens))
    allowed = _SUPPORTED_SINGLE_HOST_CHIP_COUNTS_BY_GEN.get(
        gen, _DEFAULT_SUPPORTED_SINGLE_HOST_CHIP_COUNTS
    )
    return physical_chip_count in allowed


def _is_supported_all_domain_counts(
    n_chips: int,
    domain_phys_counts: List[int],
    generations: Sequence[str],
) -> bool:
    """Return True iff sorted per-domain complete chip counts satisfy single-host rules."""
    if not _is_supported_single_host_chip_count(n_chips, generations):
        return False
    norm_gens = {"v6e" if g == "v6e-pf" else g for g in generations if g}
    if len(norm_gens) != 1:
        return False
    gen = next(iter(norm_gens))
    counts = sorted(c for c in domain_phys_counts if c > 0)
    if sum(counts) != n_chips:
        return False
    if n_chips == 1:
        return counts == [1]
    if n_chips == 2:
        return counts == [2]
    if n_chips == 4:
        if gen in ("tpu7x", "v5p"):
            return counts in ([4], [2, 2])
        return counts == [4]
    if n_chips == 8:
        return counts in ([8], [4, 4])
    return False


def _is_supported_all_topology(
    chips: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
    generations: Sequence[str],
    *,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
) -> bool:
    """Return True iff the live `all` chip set forms a verified single-host topology.

    Prevents injecting single-host bounds/accelerator-type overrides (such as
    `TPU_CHIPS_PER_HOST_BOUNDS=2,2,1` / `TPU_ACCELERATOR_TYPE=v6e-4`) onto a
    degraded cross-root set (e.g. a v6e-8 degraded to 3+1 or 2+2 chips across
    its two NUMA roots, where a supported v6e-4 2x2 slice must sit within one
    NUMA/PCIe root domain).
    """
    if not chips or not _has_complete_chip_functions(
        chips, bdf_to_phys, expected_fns_by_bdf=expected_fns_by_bdf
    ):
        return False
    n_chips = len(_distinct_physical_indices(chips, bdf_to_phys))
    if not _is_supported_single_host_chip_count(n_chips, generations):
        return False

    domains: Dict[Tuple[str, Optional[int], str], List[DiscoveredChip]] = {}
    for c in chips:
        domains.setdefault(_topology_domain_key(c), []).append(c)
    domain_phys_counts = sorted(
        len(_distinct_physical_indices(d_chips, bdf_to_phys))
        for d_chips in domains.values()
    )
    return _is_supported_all_domain_counts(n_chips, domain_phys_counts, generations)


def _count_complete_chips(
    subset: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
    *,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
) -> Tuple[int, int]:
    """Return `(complete_chip_count, incomplete_pci_function_count)` for `subset`.

    Only physical chips exposing their full expected PCI function set (e.g.
    2 functions on 2-fn `tpu7x` / legacy `v2-v3`, or 1 function on 1-fn
    dual-chiplet `0x0075` `tpu7x` and single-fn generations) are counted in
    `complete_chip_count`. Unpaired/orphaned functions are excluded from chip
    capacity and tallied in `incomplete_pci_function_count`.
    """
    if expected_fns_by_bdf is not None:
        per_chip_by_bdf = expected_fns_by_bdf
    elif isinstance(bdf_to_phys, _PhysicalChipMap) and bdf_to_phys.expected_fns_by_bdf:
        per_chip_by_bdf = bdf_to_phys.expected_fns_by_bdf
    else:
        per_chip_by_bdf = _resolve_pci_functions_per_chip(
            subset,
            chip_id_map=chip_id_map,
            host_pci_inventory=host_pci_inventory,
            observed_domain_bdfs=observed_domain_bdfs,
        )
    groups_by_phys: Dict[int, List[DiscoveredChip]] = {}
    for c in subset:
        phys = bdf_to_phys[c.pci_bdf]
        groups_by_phys.setdefault(phys, []).append(c)

    phys_total_members: Dict[int, int] = {}
    for phys in bdf_to_phys.values():
        phys_total_members[phys] = phys_total_members.get(phys, 0) + 1

    tpu7x_paired_in_map = False
    if expected_fns_by_bdf is None:
        if isinstance(bdf_to_phys, _PhysicalChipMap) and bdf_to_phys.bdf_to_generation:
            tpu7x_paired_in_map = any(
                bdf_to_phys.bdf_to_generation.get(b) == "tpu7x"
                and phys_total_members.get(p, 0) >= 2
                for b, p in bdf_to_phys.items()
            )
        elif host_pci_inventory is not None:
            tpu7x_paired_in_map = any(
                c.generation == "tpu7x"
                and phys_total_members.get(bdf_to_phys.get(c.pci_bdf, -1), 0) >= 2
                for c in host_pci_inventory
            )

    complete_chips = 0
    incomplete_fns = 0
    for phys, grp in groups_by_phys.items():
        cnt = len(grp)
        rep = grp[0]
        expected = max(
            per_chip_by_bdf.get(
                rep.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(rep.generation, 1)
            ),
            phys_total_members.get(phys, cnt),
        )
        if tpu7x_paired_in_map and rep.generation == "tpu7x":
            expected = max(expected, 2)
        if cnt == expected:
            complete_chips += 1
        else:
            incomplete_fns += cnt
    return complete_chips, incomplete_fns


def _has_complete_chip_functions(
    subset: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
    *,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
) -> bool:
    """Return True when every physical chip in `subset` exposes its full expected PCI function set."""
    if not subset:
        return False
    complete_chips, incomplete_fns = _count_complete_chips(
        subset,
        bdf_to_phys,
        expected_fns_by_bdf=expected_fns_by_bdf,
        chip_id_map=chip_id_map,
        host_pci_inventory=host_pci_inventory,
        observed_domain_bdfs=observed_domain_bdfs,
    )
    return complete_chips > 0 and incomplete_fns == 0


def _resolve_verified_visibility_ordinals(
    subset: Sequence[DiscoveredChip],
    all_chips: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
    *,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
) -> Optional[Tuple[List[int], List[int]]]:
    """Return `(visible_chip_ordinals, visible_device_ordinals)` ONLY when verified.

    - Requires every physical chip in `subset` to have its complete PCI function set.
    - Requires authoritative runtime ordinals from sysfs `chip_id` or explicit
      `chip_id_map` for EVERY chip in `subset`, checking uniqueness across ALL
      TPU functions present in host PCI sysfs (`host_pci_inventory`, including
      functions whose VFIO nodes are currently unavailable) so conflicting or
      incomplete maps fail closed.
    - Never assumes runtime ordinals are `0..N-1` (even on `all`, since Cloud TPU
      hosts can expose non-contiguous runtime IDs such as `8,9,12,13`). When
      verified ordinals are unavailable, returns `None` so CDI omits
      `TPU_VISIBLE_CHIPS` and `TPU_VISIBLE_DEVICES` and preserves workload-provided
      visibility settings.
    """
    inventory_chips: Sequence[DiscoveredChip] = (
        host_pci_inventory if host_pci_inventory is not None else all_chips
    )
    per_chip_by_bdf = (
        expected_fns_by_bdf
        if expected_fns_by_bdf is not None
        else _resolve_pci_functions_per_chip(
            all_chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=inventory_chips,
            observed_domain_bdfs=observed_domain_bdfs,
        )
    )
    if not subset or not _has_complete_chip_functions(
        subset,
        bdf_to_phys,
        expected_fns_by_bdf=per_chip_by_bdf,
    ):
        return None

    def _bounded_vis(
        chips_vis: List[int], devs_vis: List[int]
    ) -> Optional[Tuple[List[int], List[int]]]:
        if any(v < 0 or v > 65535 for v in chips_vis) or any(
            v < 0 or v > 65535 for v in devs_vis
        ):
            return None
        return chips_vis, devs_vis

    def _raw_id(chip: DiscoveredChip) -> Optional[int]:
        if chip_id_map and chip.pci_bdf in chip_id_map:
            return chip_id_map[chip.pci_bdf]
        return chip.runtime_chip_id

    inv_bdf_to_phys_full = (
        _map_physical_chip_indices(
            inventory_chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=inventory_chips,
            expected_fns_by_bdf=per_chip_by_bdf,
        )
        if host_pci_inventory is not None or len(inventory_chips) != len(bdf_to_phys)
        else bdf_to_phys
    )
    inv_phys_chips: Dict[int, List[DiscoveredChip]] = {}
    for c in inventory_chips:
        inv_phys_chips.setdefault(inv_bdf_to_phys_full[c.pci_bdf], []).append(c)

    logical_id_claimants: Dict[int, set[int]] = {}
    for phys_idx, p_chips in inv_phys_chips.items():
        p_rep = p_chips[0]
        p_per = per_chip_by_bdf.get(
            p_rep.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(p_rep.generation, 1)
        )
        p_chiplets = TPU_CHIPLETS_PER_PKG.get(p_rep.generation, 1)
        p_rids = [_raw_id(pc) for pc in p_chips]
        if p_per == 1:
            for pr in p_rids:
                if pr is not None:
                    for off in range(p_chiplets):
                        logical_id_claimants.setdefault(int(pr) * p_chiplets + off, set()).add(
                            phys_idx
                        )
        else:
            non_none = [int(pr) for pr in p_rids if pr is not None]
            if not non_none:
                continue
            if len(p_chips) == p_per and len(non_none) == p_per and len(set(non_none)) == 1:
                only_p = non_none[0]
                for off in range(p_per):
                    logical_id_claimants.setdefault(only_p * p_per + off, set()).add(phys_idx)
            elif len(p_chips) == p_per and len(non_none) == p_per and len(set(non_none)) == len(non_none):
                for lid in non_none:
                    logical_id_claimants.setdefault(lid, set()).add(phys_idx)
            else:
                for pr in non_none:
                    base_pair = (pr // p_per) * p_per
                    for off in range(p_per):
                        logical_id_claimants.setdefault(base_pair + off, set()).add(phys_idx)
                        logical_id_claimants.setdefault(pr * p_per + off, set()).add(phys_idx)

    tainted_phys = {
        p
        for owners in logical_id_claimants.values()
        if len(owners) > 1
        for p in owners
    }
    if any(inv_bdf_to_phys_full[c.pci_bdf] in tainted_phys for c in subset):
        return None

    subset_raw: List[Optional[int]] = [_raw_id(c) for c in subset]
    if all(rid is not None for rid in subset_raw):
        per_chip_set = {
            per_chip_by_bdf.get(
                c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
            )
            for c in subset
        }
        if len(per_chip_set) == 1:
            per_chip = next(iter(per_chip_set))
            all_raw_by_bdf: Dict[str, int] = {}
            for c in inventory_chips:
                rid = _raw_id(c)
                if rid is not None:
                    all_raw_by_bdf[c.pci_bdf] = rid

            if per_chip == 1:
                # Every claimed runtime ID across the full host PCI inventory must be unique.
                if len(set(all_raw_by_bdf.values())) == len(all_raw_by_bdf):
                    ords = sorted(int(rid) for rid in subset_raw if rid is not None)
                    chiplets_set = {
                        TPU_CHIPLETS_PER_PKG.get(c.generation, 1) for c in subset
                    }
                    if len(chiplets_set) == 1:
                        chiplets = next(iter(chiplets_set))
                        if chiplets > 1:
                            logical = [
                                p * chiplets + off
                                for p in ords
                                for off in range(chiplets)
                            ]
                            return _bounded_vis(ords, logical)
                    return _bounded_vis(ords, list(ords))
                return None

            # Dual-function/chiplet generations (e.g. Ironwood per_chip=2):
            # Case A: distinct logical device IDs per PCI function (e.g. 4,5,6,7 -> chips 2,3).
            sub_ids = [int(rid) for rid in subset_raw if rid is not None]
            if len(set(sub_ids)) == len(sub_ids) and len(set(all_raw_by_bdf.values())) == len(
                all_raw_by_bdf
            ):
                inv_bdf_to_phys_a = inv_bdf_to_phys_full
                phys_to_logical_ids: Dict[int, List[int]] = {}
                for c, rid in zip(subset, sub_ids):
                    phys_to_logical_ids.setdefault(inv_bdf_to_phys_a[c.pci_bdf], []).append(rid)
                phys_set = sorted({oid // per_chip for oid in sub_ids})
                expected_logical = [
                    p * per_chip + off for p in phys_set for off in range(per_chip)
                ]
                pair_consistent = (
                    len(phys_to_logical_ids) == len(phys_set)
                    and all(
                        len(grp_ids) == per_chip
                        and len({oid // per_chip for oid in grp_ids}) == 1
                        and sorted(grp_ids)
                        == [
                            (grp_ids[0] // per_chip) * per_chip + off
                            for off in range(per_chip)
                        ]
                        for grp_ids in phys_to_logical_ids.values()
                    )
                )
                if pair_consistent and sorted(sub_ids) == expected_logical:
                    return _bounded_vis(phys_set, expected_logical)
                return None

            # Case B: physical chip ID shared by both PCI functions of each chip.
            inv_bdf_to_phys = inv_bdf_to_phys_full
            phys_to_rids: Dict[int, set[int]] = {}
            for c in inventory_chips:
                rid = all_raw_by_bdf.get(c.pci_bdf)
                if rid is not None:
                    phys_to_rids.setdefault(inv_bdf_to_phys[c.pci_bdf], set()).add(rid)
            if all(len(rids) == 1 for rids in phys_to_rids.values()):
                claimed_phys_rids = [next(iter(rids)) for rids in phys_to_rids.values()]
                if len(set(claimed_phys_rids)) == len(claimed_phys_rids):
                    sub_phys = sorted(
                        {
                            next(iter(phys_to_rids[inv_bdf_to_phys[c.pci_bdf]]))
                            for c in subset
                        }
                    )
                    logical = [
                        p * per_chip + off for p in sub_phys for off in range(per_chip)
                    ]
                    return _bounded_vis(sub_phys, logical)
            return None

    return None


def _chips_per_host_bounds(chip_count: int, generations: Sequence[str]) -> str:
    """Return `TPU_CHIPS_PER_HOST_BOUNDS` (`X,Y,Z`) matching physical chip count and generation."""
    if chip_count <= 1:
        return "1,1,1"
    if chip_count == 2:
        return "1,2,1"
    if chip_count == 4:
        return "2,2,1"
    if chip_count == 8:
        if any(g in ("v4", "v4lite", "v5p", "tpu7x") for g in generations):
            return "2,2,2"
        return "2,4,1"
    return f"1,{chip_count},1"


def _logical_device_indices(
    subset: Sequence[DiscoveredChip],
    physical_chip_indices: Sequence[int],
) -> List[int]:
    """Return logical runtime device ordinals corresponding to `subset` / `physical_chip_indices`.

    On 1-device-per-chip generations (`v5e`, `v5p`, `v6e`), logical device IDs
    equal physical chip ordinals. On 2-device-per-chip generations (`tpu7x`
    Ironwood, `v2-v3`), physical chip `c` exposes logical devices `2*c` and
    `2*c + 1` (e.g. physical chips `2,3` -> logical devices `4,5,6,7`).
    """
    chiplets_set = {
        TPU_CHIPLETS_PER_PKG.get(
            c.generation, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
        )
        for c in subset
    }
    if len(chiplets_set) == 1:
        chiplets = next(iter(chiplets_set))
        if chiplets > 1:
            return [
                phys_idx * chiplets + offset
                for phys_idx in physical_chip_indices
                for offset in range(chiplets)
            ]
    return [c.index for c in subset]


def _tpu_accelerator_type(
    physical_chip_count: int,
    generations: Sequence[str],
) -> Optional[str]:
    """Return Google Cloud / PyTorch-XLA `TPU_ACCELERATOR_TYPE` for a supported single-host slice.

    Matches PyTorch/XLA `torch_xla/_internal/tpu.py` (`^(?:v|tpu)(\\d)([A-Za-z]?){7}-(\\d+)$`):
    - `v6e` / `v6e-pf` -> `v6e-<chips>` (e.g. `v6e-4`, `v6e-8`)
    - `v5e` -> `v5litepod-<chips>` (e.g. `v5litepod-1`, `v5litepod-4`, `v5litepod-8`)
    - `v5p` -> `v5p-<cores>` (`chips * 2`, e.g. `v5p-8`)
    - `v4` -> `v4-<cores>` (`chips * 2`, e.g. `v4-8`)
    - `tpu7x` (Ironwood) -> `tpu7x-<cores>` (`chips * 2`, e.g. `tpu7x-8`)
    """
    if not _is_supported_single_host_chip_count(physical_chip_count, generations):
        return None
    norm_gens = {"v6e" if g == "v6e-pf" else g for g in generations if g}
    if len(norm_gens) != 1:
        return None
    gen = next(iter(norm_gens))
    if gen == "v6e":
        return f"v6e-{physical_chip_count}"
    if gen == "v5e":
        return f"v5litepod-{physical_chip_count}"
    if gen == "v5p":
        return f"v5p-{physical_chip_count * 2}"
    if gen == "v4":
        return f"v4-{physical_chip_count * 2}"
    if gen == "tpu7x":
        return f"tpu7x-{physical_chip_count * 2}"
    return None


def _build_device_env(
    physical_chip_count: int,
    generations: Sequence[str],
    *,
    single_host_env: bool = False,
    include_bounds_env: bool = True,
    verified_visibility: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
    omit_visible_env: bool = False,
) -> List[str]:
    """Build per-device CDI `containerEdits.env` entries.

    By default (`single_host_env=False`), returns an empty list so CDI never
    overwrites workload-configured multi-host peer discovery, visibility, or
    host bounds. When `single_host_env=True` is explicitly opted in:
    - All selectors receive isolated loopback Megascale / single-host overrides.
    - Full-allocation / slice selectors (`numa*`, `pcie*`, `0-3`/`4-7`, `all`)
      with supported complete chip counts receive `TPU_CHIPS_PER_HOST_BOUNDS`
      and `TPU_ACCELERATOR_TYPE` (required by PyTorch/XLA when metadata
      discovery is disabled via `TPU_SKIP_MDS_QUERY=true`).
    - `TPU_VISIBLE_CHIPS` and `TPU_VISIBLE_DEVICES` are emitted ONLY when
      `verified_visibility` supplies verified runtime ordinals (from sysfs
      `chip_id` or explicit `--chip-id-map`) AND `omit_visible_env` is False.
      Pass `omit_visible_env=True` (`--omit-visible-env`) for multi-process
      launchers such as PyTorch/XLA `xmp.spawn()` that assign per-rank chip
      visibility via `os.environ.setdefault`.
    - Independently composable unit selectors (`pci-*`, `group-pci-*`) omit
      visibility, host bounds, and accelerator type so combining multiple
      selectors never overwrites OCI env settings.
    """
    if not single_host_env:
        return []

    env: List[str] = []
    has_complete_topology = False
    if (
        include_bounds_env
        and _is_supported_single_host_chip_count(physical_chip_count, generations)
    ):
        if verified_visibility is not None and not omit_visible_env:
            vis_chips, vis_devices = verified_visibility
            env.append("TPU_VISIBLE_CHIPS=" + ",".join(str(idx) for idx in vis_chips))
            env.append("TPU_VISIBLE_DEVICES=" + ",".join(str(idx) for idx in vis_devices))
        bounds = _chips_per_host_bounds(physical_chip_count, generations)
        env.append(f"TPU_CHIPS_PER_HOST_BOUNDS={bounds}")
        accel_type = _tpu_accelerator_type(physical_chip_count, generations)
        if accel_type is not None:
            env.append(f"TPU_ACCELERATOR_TYPE={accel_type}")
            has_complete_topology = True
    env.extend(
        [
            "MEGASCALE_COORDINATOR_ADDRESS=127.0.0.1:8353",
            "TPU_HOST_BOUNDS=1,1,1",
            "TPU_WORKER_HOSTNAMES=localhost",
            "TPU_WORKER_ID=0",
        ]
    )
    # Gate `TPU_SKIP_MDS_QUERY=true` strictly on complete topology injection so
    # composable `pci-*`/`group-pci-*` selectors and degraded `all` selectors
    # that omit `TPU_ACCELERATOR_TYPE`/`TPU_CHIPS_PER_HOST_BOUNDS` do not break
    # PyTorch/XLA metadata discovery.
    if has_complete_topology:
        env.append("TPU_SKIP_MDS_QUERY=true")
    return env


@dataclass(frozen=True)
class _TopologySlice:
    chips: Tuple[DiscoveredChip, ...]
    pci_bdfs: Tuple[str, ...]
    physical_indices: Tuple[int, ...]
    logical_indices: Tuple[int, ...]
    generations: Tuple[str, ...]
    numa_node: Optional[int]
    pcie_root: str
    pcie_domain: int
    allocation_unit: str
    aliases: Tuple[str, ...]


def _compute_topology_slices(
    chips: Sequence[DiscoveredChip],
    bdf_to_phys: Dict[str, int],
    *,
    reserved_names: Optional[set[str]] = None,
    chip_id_map: Optional[Dict[str, int]] = None,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    expected_fns_by_bdf: Optional[Dict[str, int]] = None,
) -> List[_TopologySlice]:
    """Compute valid single-domain NUMA / PCIe sub-host slices and their canonical aliases.

    Numeric range aliases (e.g. `0-3`, `4-7`) are emitted ONLY from verified
    stable runtime chip IDs (sysfs `chip_id` or explicit `--chip-id-map`) so
    losing a chip in one NUMA domain never renumbers a healthy sibling slice
    (e.g. turning `4-7` into `3-6`). When verified chip IDs are unavailable,
    only the topology selector (`numa*` or `pcie*`) is emitted.
    """
    domains: Dict[Tuple[str, Optional[int], str], List[DiscoveredChip]] = {}
    for chip in chips:
        domains.setdefault(_topology_domain_key(chip), []).append(chip)

    if not domains:
        return []

    full_inventory = host_pci_inventory if host_pci_inventory is not None else chips
    per_chip_by_bdf = (
        expected_fns_by_bdf
        if expected_fns_by_bdf is not None
        else _resolve_pci_functions_per_chip(
            chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=full_inventory,
            observed_domain_bdfs=observed_domain_bdfs,
        )
    )
    inventory_all_bdfs = {inv_chip.pci_bdf for inv_chip in full_inventory}
    inventory_domain_bdfs: Dict[Tuple[str, Optional[int], str], set[str]] = {}
    for inv_chip in full_inventory:
        inventory_domain_bdfs.setdefault(_topology_domain_key(inv_chip), set()).add(
            inv_chip.pci_bdf
        )

    used_names = set(reserved_names or ())

    # Map every IOMMU group across the full host PCI inventory to the set of
    # domain keys that touch it so we never emit a sub-host slice that splits
    # an IOMMU group across domains (enforced in BOTH legacy VFIO and
    # iommufd/cdev modes).
    group_to_domains: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
    for inv_chip in full_inventory:
        group_to_domains.setdefault(inv_chip.iommu_group, set()).add(
            _topology_domain_key(inv_chip)
        )

    observed_bdf_to_domains: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
    unplaced_observed_bdfs: set[str] = set()
    for obs_dkey, obs_bdfs in (observed_domain_bdfs or {}).items():
        if obs_dkey == _UNPLACED_OBSERVED_DOMAIN_KEY:
            unplaced_observed_bdfs.update(obs_bdfs)
            continue
        for obs_bdf in obs_bdfs:
            observed_bdf_to_domains.setdefault(obs_bdf, set()).add(obs_dkey)
    live_root_set = {d_k[2] for d_k in domains}
    live_bus_to_roots: Dict[Tuple[str, int], set[str]] = {}
    for inv_c in full_inventory:
        parsed_cb = _parse_pci_domain_bus(inv_c.pci_bdf)
        if parsed_cb is not None:
            live_bus_to_roots.setdefault(parsed_cb, set()).add(
                inv_c.pcie_root or _pcie_root_complex(inv_c.pci_bdf)
            )
    candidate_missing_bdfs: set[str] = (
        (set(chip_id_map or ()) | unplaced_observed_bdfs) - inventory_all_bdfs
    )

    slices: List[_TopologySlice] = []
    for dom_ordinal, (d_key, d_chips) in enumerate(domains.items()):
        # Withhold any NUMA/PCIe slice whose domain lost one or more PCI
        # functions (either unavailable VFIO nodes in live PCI sysfs, PCI
        # functions previously observed in this boot's domain inventory,
        # unplaced BDFs upgraded from an older spec lacking domain annotations,
        # or missing `--chip-id-map` BDFs attributed to this domain) so a
        # degraded single-root 8-chip v6e domain losing 4 functions can never be
        # republished as a 4-chip slice with fabricated `2,2,1` topology bounds.
        # Attribution priority for a missing mapped/unplaced-legacy BDF:
        # 1. Exact domain recorded in same-boot `observed_domain_bdfs`.
        # 2. Unambiguous PCIe bridge hierarchy (`bridge_bus_to_roots`) or live
        #    root / shared-bus ancestry.
        # 3. Fail closed: if a missing BDF cannot be unambiguously assigned to
        #    any specific PCIe root/domain (e.g. a disappeared bridged endpoint
        #    on a fresh scan or legacy-spec upgrade), withhold affected slices
        #    rather than ignoring it and publishing a `2,2,1` slice.
        domain_expected_bdfs = set(inventory_domain_bdfs.get(d_key, set()))
        if observed_domain_bdfs:
            domain_expected_bdfs.update(observed_domain_bdfs.get(d_key, set()))
            # If an older spec recorded a root-level `("pcie", None, root)` domain
            # that has since gained NUMA locality on this root, fail closed for any
            # missing BDFs from that root rather than silently dropping them.
            if d_key[0] == "numa":
                pcie_upgrade_key = ("pcie", None, d_key[2])
                if pcie_upgrade_key not in domains and pcie_upgrade_key in observed_domain_bdfs:
                    domain_expected_bdfs.update(
                        b
                        for b in observed_domain_bdfs[pcie_upgrade_key]
                        if b not in inventory_all_bdfs
                    )
        for missing_bdf in candidate_missing_bdfs:
            recorded_domains = observed_bdf_to_domains.get(missing_bdf)
            if recorded_domains:
                if d_key in recorded_domains or (
                    d_key[0] == "numa"
                    and ("pcie", None, d_key[2]) in recorded_domains
                    and ("pcie", None, d_key[2]) not in domains
                ):
                    domain_expected_bdfs.add(missing_bdf)
                continue
            assigned_root: Optional[str] = None
            parsed_mb = _parse_pci_domain_bus(missing_bdf)
            if parsed_mb is not None and bridge_bus_to_roots:
                b_roots = bridge_bus_to_roots.get(parsed_mb)
                if b_roots and len(b_roots) == 1:
                    assigned_root = next(iter(b_roots))
            if assigned_root is None:
                direct_root = _pcie_root_complex(missing_bdf)
                if direct_root in live_root_set:
                    assigned_root = direct_root
            if assigned_root is None and parsed_mb is not None:
                sb_roots = live_bus_to_roots.get(parsed_mb)
                if sb_roots and len(sb_roots) == 1:
                    assigned_root = next(iter(sb_roots))
            if assigned_root is not None:
                if assigned_root == d_key[2]:
                    domain_expected_bdfs.add(missing_bdf)
            else:
                # Unassignable missing endpoint: fail closed on this domain.
                domain_expected_bdfs.add(missing_bdf)
        available_domain_bdfs = {c.pci_bdf for c in d_chips}
        if domain_expected_bdfs and not domain_expected_bdfs.issubset(available_domain_bdfs):
            continue
        if len(d_chips) < 2:
            continue
        if any(
            len(group_to_domains.get(c.iommu_group, set())) > 1 for c in d_chips
        ):
            continue

        slice_bdfs = tuple(sorted(c.pci_bdf for c in d_chips))
        slice_phys_indices = tuple(_distinct_physical_indices(d_chips, bdf_to_phys))
        slice_gens: List[str] = []
        for c in d_chips:
            if c.generation not in slice_gens:
                slice_gens.append(c.generation)
        if (
            not _is_supported_single_host_chip_count(
                len(slice_phys_indices), slice_gens, subhost_slice=True
            )
            or not _has_complete_chip_functions(
                d_chips,
                bdf_to_phys,
                expected_fns_by_bdf=per_chip_by_bdf,
            )
        ):
            continue
        slice_logical_indices = tuple(_logical_device_indices(d_chips, slice_phys_indices))

        discovered_numa = d_key[1]
        pcie_root = d_key[2]
        slice_chip_count = len(slice_phys_indices)
        # Keep every slice selector permanently bound to its exact hardware
        # domain regardless of what other roots or NUMA nodes disappear or
        # return across refreshes:
        # - When sysfs NUMA locality is known, publish ONLY the domain-qualified
        #   `numa<node>-pcie-<root>-<chips>` selector (never scan-dependent
        #   `numa<node>-<chips>` or `pcie-<root>-<chips>` shortcuts that could
        #   rebind to a different NUMA node or PCIe root after an outage).
        # - When NUMA locality is absent (`None`), publish `pcie-<root>-<chips>`.
        pcie_root_token = _pci_bdf_token(pcie_root)
        candidate_names: List[str] = []
        if discovered_numa is not None:
            candidate_names.append(
                f"numa{discovered_numa}-pcie-{pcie_root_token}-{slice_chip_count}"
            )
        else:
            candidate_names.append(f"pcie-{pcie_root_token}-{slice_chip_count}")
        verified_vis = _resolve_verified_visibility_ordinals(
            d_chips,
            chips,
            bdf_to_phys,
            chip_id_map=chip_id_map,
            host_pci_inventory=host_pci_inventory,
            expected_fns_by_bdf=per_chip_by_bdf,
            observed_domain_bdfs=observed_domain_bdfs,
        )
        if verified_vis is not None:
            vis_chips, _vis_devs = verified_vis
            is_contiguous = bool(
                vis_chips and vis_chips == list(range(vis_chips[0], vis_chips[0] + len(vis_chips)))
            )
            # Only bypass the non-contiguous sysfs `chip_id` guard when
            # `--chip-id-map` explicitly maps EVERY PCI BDF in this slice
            # (so empty `{}` or an unrelated-domain map cannot let degraded
            # sysfs IDs like `{0, 2, 5, 7}` publish a 4-chip slice or `2,2,1`).
            slice_fully_mapped = bool(
                chip_id_map and all(c.pci_bdf in chip_id_map for c in d_chips)
            )
            if not slice_fully_mapped and not is_contiguous:
                continue
            if is_contiguous:
                candidate_names.append(f"{vis_chips[0]}-{vis_chips[-1]}")

        aliases: List[str] = []
        for s_name in candidate_names:
            if s_name in used_names or s_name == "all":
                continue
            used_names.add(s_name)
            aliases.append(s_name)

        if aliases:
            slices.append(
                _TopologySlice(
                    chips=tuple(d_chips),
                    pci_bdfs=slice_bdfs,
                    physical_indices=slice_phys_indices,
                    logical_indices=slice_logical_indices,
                    generations=tuple(slice_gens),
                    numa_node=discovered_numa,
                    pcie_root=pcie_root,
                    pcie_domain=dom_ordinal,
                    allocation_unit="numa-slice" if discovered_numa is not None else "pcie-slice",
                    aliases=tuple(aliases),
                )
            )
    return slices


def _dedup_device_nodes(chips: Sequence[DiscoveredChip]) -> Tuple[List[Dict[str, Any]], Dict[str, Optional[str]]]:
    nodes: List[Dict[str, Any]] = []
    seen_paths: set[str] = set()
    devnums: Dict[str, Optional[str]] = {}
    for chip in chips:
        cp = chip.vfio_container_path
        if cp not in seen_paths:
            seen_paths.add(cp)
            nodes.append(_make_device_node(cp, chip.vfio_host_path))
            devnums[cp] = _stat_char_devnum(chip.vfio_host_path)
    return nodes, devnums


def _topology_domain_key(chip: DiscoveredChip) -> Tuple[str, Optional[int], str]:
    """Group chips strictly within matching NUMA node and PCIe root complex boundaries."""
    root = chip.pcie_root or _pcie_root_complex(chip.pci_bdf)
    if chip.numa_node is not None and chip.numa_node >= 0:
        return ("numa", chip.numa_node, root)
    return ("pcie", None, root)


def _format_observed_domain_bdfs(
    domain_bdfs: Dict[Tuple[str, Optional[int], str], set[str]],
) -> str:
    """Serialize per-domain observed PCI BDF sets deterministically for boot-scoped annotations."""
    parts: List[str] = []
    for d_key in sorted(
        domain_bdfs,
        key=lambda k: (k[0], -1 if k[1] is None else k[1], k[2]),
    ):
        bdfs = sorted(b for b in domain_bdfs[d_key] if b)
        if not bdfs:
            continue
        kind_tok, numa_val, root_val = d_key
        numa_tok = "" if numa_val is None else str(numa_val)
        parts.append(f"{kind_tok}|{numa_tok}|{root_val}={','.join(bdfs)}")
    return ";".join(parts)


_UNPLACED_OBSERVED_DOMAIN_KEY: Tuple[str, Optional[int], str] = ("unplaced", None, "")


def _parse_observed_domain_bdfs(
    raw: Any,
) -> Dict[Tuple[str, Optional[int], str], set[str]]:
    out: Dict[Tuple[str, Optional[int], str], set[str]] = {}
    if not isinstance(raw, str) or not raw.strip():
        return out
    for entry in raw.split(";"):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        key_part, bdfs_part = entry.split("=", 1)
        tokens = key_part.split("|")
        if len(tokens) != 3:
            continue
        kind_tok, numa_tok, root_val = tokens
        if kind_tok == "unplaced":
            numa_val = None
            root_val = ""
        else:
            if kind_tok not in ("numa", "pcie") or not root_val:
                continue
            numa_val = None
            if kind_tok == "numa":
                numa_val = _parse_bounded_ascii_uint(numa_tok)
                if numa_val is None:
                    continue
        bdfs = {b.strip().lower() for b in bdfs_part.split(",") if b.strip()}
        if bdfs:
            out.setdefault((kind_tok, numa_val, root_val), set()).update(bdfs)
    return out


def _format_observed_bdf_generations(bdf_generations: Dict[str, str]) -> str:
    """Serialize boot-observed `{pci_bdf: generation}` map deterministically."""
    return ";".join(
        f"{bdf.strip().lower()}={gen.strip()}"
        for bdf, gen in sorted(bdf_generations.items())
        if bdf and bdf.strip() and gen and gen.strip()
    )


def _extract_observed_bdf_generations_from_spec(spec: Any) -> Dict[str, str]:
    """Recover per-BDF generations recorded in root or device annotations of a CDI spec."""
    out: Dict[str, str] = {}
    if not isinstance(spec, dict):
        return out
    root_ann = spec.get("annotations")
    if isinstance(root_ann, dict):
        raw = root_ann.get("freetpu.dev/observed-bdf-generations")
        if isinstance(raw, str) and raw.strip():
            for entry in raw.split(";"):
                entry = entry.strip()
                if "=" in entry:
                    bdf_s, gen_s = entry.split("=", 1)
                    b = bdf_s.strip().lower()
                    g = gen_s.strip()
                    if b and g:
                        out[b] = g
    devices = spec.get("devices")
    if isinstance(devices, list):
        for dev in devices:
            if not isinstance(dev, dict):
                continue
            ann = dev.get("annotations")
            if not isinstance(ann, dict):
                continue
            single_bdf = ann.get("freetpu.dev/pci-bdf")
            single_gen = ann.get("freetpu.dev/generation")
            if isinstance(single_bdf, str) and isinstance(single_gen, str):
                b = single_bdf.strip().lower()
                g = single_gen.strip()
                if b and g:
                    out.setdefault(b, g)
            raw_bdfs = ann.get("freetpu.dev/pci-bdfs")
            raw_gens = ann.get("freetpu.dev/generations")
            if isinstance(raw_bdfs, str) and isinstance(raw_gens, str):
                gens_set = {tok.strip() for tok in raw_gens.split(",") if tok.strip()}
                if len(gens_set) == 1:
                    only_gen = next(iter(gens_set))
                    for b_tok in raw_bdfs.split(","):
                        b = b_tok.strip().lower()
                        if b:
                            out.setdefault(b, only_gen)
    return out


def _extract_observed_generations_from_spec(spec: Any) -> set[str]:
    """Recover observed TPU generations from root and device annotations in a CDI spec."""
    gens: set[str] = set()
    if not isinstance(spec, dict):
        return gens
    root_ann = spec.get("annotations")
    if isinstance(root_ann, dict):
        raw_obs_gens = root_ann.get("freetpu.dev/observed-generations")
        if isinstance(raw_obs_gens, str) and raw_obs_gens.strip():
            for tok in raw_obs_gens.split(","):
                if tok.strip():
                    gens.add(tok.strip())
    for gen_s in _extract_observed_bdf_generations_from_spec(spec).values():
        if gen_s:
            gens.add(gen_s)
    devices = spec.get("devices")
    if isinstance(devices, list):
        for s_dev in devices:
            if not isinstance(s_dev, dict):
                continue
            s_ann = s_dev.get("annotations")
            if not isinstance(s_ann, dict):
                continue
            s_gen = s_ann.get("freetpu.dev/generation")
            if isinstance(s_gen, str) and s_gen.strip():
                gens.add(s_gen.strip())
            s_gens = s_ann.get("freetpu.dev/generations")
            if isinstance(s_gens, str) and s_gens.strip():
                for g_tok in s_gens.split(","):
                    if g_tok.strip():
                        gens.add(g_tok.strip())
    return gens


class _ObservedDomainBdfs(Dict[Tuple[str, Optional[int], str], set[str]]):
    """Domain-to-BDF mapping carrying same-boot `tpu7x` 2-fn history."""

    def __init__(self, *args: Any, tpu7x_two_fn: bool = False, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.tpu7x_two_fn: bool = bool(tpu7x_two_fn)


def _extract_observed_domain_bdfs_from_spec(
    spec: Any,
) -> Dict[Tuple[str, Optional[int], str], set[str]]:
    """Recover boot-observed domain PCI BDFs from an existing CDI spec."""
    two_fn = _extract_observed_tpu7x_two_fn_from_spec(spec)
    out = _ObservedDomainBdfs(tpu7x_two_fn=two_fn)
    if not isinstance(spec, dict):
        return out
    root_ann = spec.get("annotations")
    if isinstance(root_ann, dict):
        out.update(_parse_observed_domain_bdfs(root_ann.get("freetpu.dev/observed-domain-bdfs")))
    if out:
        return out
    # Backward-compatible fallback for specs written without the root annotation.
    # Never fabricate synthetic authoritative PCIe/NUMA domains from endpoint
    # buses when a legacy spec lacks `freetpu.dev/pcie-root`; instead keep such
    # BDFs under `_UNPLACED_OBSERVED_DOMAIN_KEY` so slice generation re-resolves
    # them against live bridge/NUMA topology and fails closed if unplaceable.
    devices = spec.get("devices")
    if not isinstance(devices, list):
        return out
    placed_bdfs: set[str] = set()
    unplaced_bdfs: set[str] = set()
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        ann = dev.get("annotations")
        if not isinstance(ann, dict):
            continue
        bdfs: List[str] = []
        if isinstance(ann.get("freetpu.dev/pci-bdf"), str) and ann["freetpu.dev/pci-bdf"].strip():
            bdfs = [ann["freetpu.dev/pci-bdf"].strip().lower()]
        elif isinstance(ann.get("freetpu.dev/pci-bdfs"), str) and ann["freetpu.dev/pci-bdfs"].strip():
            bdfs = [b.strip().lower() for b in ann["freetpu.dev/pci-bdfs"].split(",") if b.strip()]
        if not bdfs:
            continue
        raw_numa = ann.get("freetpu.dev/numa-node")
        numa_val = _parse_bounded_ascii_uint(raw_numa.strip()) if isinstance(raw_numa, str) else None
        raw_root = ann.get("freetpu.dev/pcie-root")
        if isinstance(raw_root, str) and raw_root.strip():
            root_val = raw_root.strip().lower()
            d_key = ("numa", numa_val, root_val) if numa_val is not None else ("pcie", None, root_val)
            out.setdefault(d_key, set()).update(bdfs)
            placed_bdfs.update(bdfs)
        else:
            unplaced_bdfs.update(bdfs)
    remaining_unplaced = unplaced_bdfs - placed_bdfs
    if remaining_unplaced:
        out.setdefault(_UNPLACED_OBSERVED_DOMAIN_KEY, set()).update(remaining_unplaced)
    return out


def _read_host_boot_id() -> Optional[str]:
    """Read Linux kernel boot_id when available to scope persisted PCI inventory to one boot."""
    try:
        val = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        return val or None
    except OSError:
        return None


def _spec_matches_current_boot(
    spec: Any,
    *,
    require_explicit_when_available: bool = False,
) -> bool:
    """Return True when `spec` belongs to the current kernel boot (when known)."""
    if not isinstance(spec, dict):
        return False
    root_ann = spec.get("annotations")
    if not isinstance(root_ann, dict):
        root_ann = {}
    existing_boot_id = root_ann.get("freetpu.dev/boot-id")
    current_boot_id = _read_host_boot_id()
    if isinstance(existing_boot_id, str) and existing_boot_id.strip():
        if not current_boot_id or existing_boot_id.strip() != current_boot_id:
            return False
        return True
    if require_explicit_when_available and current_boot_id:
        return False
    return True


def _spec_has_boot_scoped_annotations(spec: Any) -> bool:
    """Return True when `spec` carries current-format boot-scoped layout/history annotations."""
    if not isinstance(spec, dict):
        return False
    root_ann = spec.get("annotations")
    if not isinstance(root_ann, dict):
        return False
    return any(
        k in root_ann
        for k in (
            "freetpu.dev/tpu7x-layout-source",
            "freetpu.dev/tpu7x-pci-functions-per-chip",
            "freetpu.dev/observed-domain-bdfs",
            "freetpu.dev/observed-bdf-generations",
            "freetpu.dev/observed-generations",
        )
    )


def _extract_observed_tpu7x_two_fn_from_spec(spec: Any) -> bool:
    """Return True when `spec` records verified hardware/sysfs 2-fn Ironwood (`tpu7x`) history."""
    if not isinstance(spec, dict):
        return False
    root_ann = spec.get("annotations")
    if isinstance(root_ann, dict):
        if root_ann.get("freetpu.dev/tpu7x-layout-source") == "chip-id-map":
            return False
        recorded = root_ann.get("freetpu.dev/tpu7x-pci-functions-per-chip")
        if recorded == "2":
            return True
        if recorded == "1":
            return False
    devices = spec.get("devices")
    if not isinstance(devices, list):
        return False
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        ann = dev.get("annotations")
        if not isinstance(ann, dict):
            continue
        if ann.get("freetpu.dev/chip-id-source") == "chip-id-map":
            continue
        gen = ann.get("freetpu.dev/generation")
        gens = ann.get("freetpu.dev/generations")
        gens_set: set[str] = set()
        if isinstance(gen, str) and gen.strip():
            gens_set.add(gen.strip())
        if isinstance(gens, str):
            for g in gens.split(","):
                if g.strip():
                    gens_set.add(g.strip())
        if gens_set != {"tpu7x"}:
            continue
        # Only objective paired function-count evidence (cc >= 1 with fc == 2*cc)
        # proves 2-fn hardware in legacy specs without root layout metadata;
        # legacy `single-chiplet` / `incomplete-pci-functions` labels were
        # unconditionally written even on healthy 4 x 1-fn hosts.
        cc = _parse_bounded_ascii_uint(ann.get("freetpu.dev/chip-count"))
        fc = _parse_bounded_ascii_uint(ann.get("freetpu.dev/pci-function-count"))
        if cc is not None and fc is not None and cc >= 1 and fc == 2 * cc:
            return True
    return False


def _spec_has_same_boot_hw_tpu7x_two_fn(
    spec: Any,
    live_pci_inventory: Sequence[DiscoveredChip],
    merged_live_observed: Dict[Tuple[str, Optional[int], str], set[str]],
) -> bool:
    """Return True when a standalone `spec` carries same-boot hardware/sysfs 2-fn history.

    Requires explicit `tpu7x-pci-functions-per-chip='2'`,
    `tpu7x-layout-source='hardware'` (never `'chip-id-map'`), strict same-boot
    `boot-id` match (never admitting a mismatched or unreadable host `boot_id`
    when `spec` records `freetpu.dev/boot-id`), and observed Ironwood/host BDF
    records from that same boot (whether endpoints remain present without sysfs
    `chip_id` or some have since disappeared).
    """
    if not isinstance(spec, dict):
        return False
    root_ann = spec.get("annotations")
    if not isinstance(root_ann, dict):
        return False
    if root_ann.get("freetpu.dev/tpu7x-pci-functions-per-chip") != "2":
        return False
    if root_ann.get("freetpu.dev/tpu7x-layout-source") != "hardware":
        return False
    current_boot_id = _read_host_boot_id()
    existing_boot_id = root_ann.get("freetpu.dev/boot-id")
    if (
        not current_boot_id
        or not isinstance(existing_boot_id, str)
        or existing_boot_id.strip() != current_boot_id
    ):
        return False
    obs_bdfs = {b for bset in merged_live_observed.values() for b in bset}
    return bool(obs_bdfs) and any(c.generation == "tpu7x" for c in live_pci_inventory)


def _spec_has_positive_boot_match(spec: Any) -> bool:
    """Return True iff `spec` records a non-empty `boot-id` matching readable host boot_id."""
    if not isinstance(spec, dict):
        return False
    root_ann = spec.get("annotations")
    if not isinstance(root_ann, dict):
        return False
    existing_boot_id = root_ann.get("freetpu.dev/boot-id")
    current_boot_id = _read_host_boot_id()
    return bool(
        current_boot_id
        and isinstance(existing_boot_id, str)
        and existing_boot_id.strip() == current_boot_id
    )


def _load_same_boot_spec_if_matching(
    spec_path: Path,
    *,
    require_positive_boot_match: bool = False,
) -> Optional[Dict[str, Any]]:
    """Read an existing spec file only when its recorded `boot-id` positively matches the live kernel boot."""
    del require_positive_boot_match
    try:
        if not spec_path.exists():
            return None
        existing_spec = _load_json_strict_keys(spec_path.read_text(encoding="utf-8"))
        if not isinstance(existing_spec, dict):
            return None
        if not _spec_has_positive_boot_match(existing_spec):
            return None
        return existing_spec
    except Exception:  # noqa: BLE001
        return None


def _load_same_boot_observed_domains(
    spec_path: Path,
) -> Dict[Tuple[str, Optional[int], str], set[str]]:
    """Load boot-observed per-domain PCI BDFs from an existing spec file if from the same boot."""
    existing_spec = _load_same_boot_spec_if_matching(spec_path)
    return (
        _extract_observed_domain_bdfs_from_spec(existing_spec)
        if existing_spec
        else _ObservedDomainBdfs()
    )


def _load_same_boot_observed_generations(spec_path: Path) -> Dict[str, str]:
    """Load boot-observed `{pci_bdf: generation}` from an existing spec file if same boot."""
    existing_spec = _load_same_boot_spec_if_matching(spec_path)
    return _extract_observed_bdf_generations_from_spec(existing_spec) if existing_spec else {}


def _load_same_boot_observed_gen_names(spec_path: Path) -> set[str]:
    """Load boot-observed generation set (including aggregate legacy annotations) if same boot."""
    existing_spec = _load_same_boot_spec_if_matching(spec_path)
    return _extract_observed_generations_from_spec(existing_spec) if existing_spec else set()


def _load_same_boot_observed_tpu7x_two_fn(spec_path: Path) -> bool:
    """Return True iff an existing spec proves 2-fn Ironwood history with a positive boot-ID match."""
    existing_spec = _load_same_boot_spec_if_matching(
        spec_path, require_positive_boot_match=True
    )
    return _extract_observed_tpu7x_two_fn_from_spec(existing_spec) if existing_spec else False


def _load_disk_same_boot_history(
    spec_path: Path,
) -> Tuple[
    Dict[Tuple[str, Optional[int], str], set[str]],
    Dict[str, str],
    set[str],
    bool,
    bool,
]:
    """Load persisted disk topology/history, gating `tpu7x` layout promotion on a positive boot match."""
    existing_spec = _load_same_boot_spec_if_matching(spec_path)
    if not existing_spec:
        return _ObservedDomainBdfs(), {}, set(), False, False
    pos_boot = _spec_has_positive_boot_match(existing_spec)
    disk_domains = _extract_observed_domain_bdfs_from_spec(existing_spec)
    disk_gens = _extract_observed_bdf_generations_from_spec(existing_spec)
    disk_gen_names = _extract_observed_generations_from_spec(existing_spec)
    disk_two_fn = (
        _extract_observed_tpu7x_two_fn_from_spec(existing_spec) if pos_boot else False
    )
    return disk_domains, disk_gens, disk_gen_names, disk_two_fn, pos_boot


def _filter_disk_history_for_inventory(
    disk_domains: Dict[Tuple[str, Optional[int], str], set[str]],
    disk_gens: Dict[str, str],
    disk_gen_names: set[str],
    disk_two_fn: bool,
    disk_pos_boot: bool,
    live_inventory: Sequence[DiscoveredChip],
    *,
    chip_id_map: Optional[Dict[str, int]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
) -> Tuple[
    Dict[Tuple[str, Optional[int], str], set[str]],
    Dict[str, str],
    set[str],
    bool,
]:
    """Discard unverified persisted disk history if it would alter live `tpu7x` layout without a positive boot match."""
    if disk_pos_boot:
        return disk_domains, disk_gens, disk_gen_names, disk_two_fn
    if not any(c.generation == "tpu7x" for c in live_inventory):
        return disk_domains, disk_gens, disk_gen_names, False
    fresh_doms = _merge_observed_domain_bdfs(None, live_inventory, preserve_tpu7x_two_fn=False)
    fresh_gens = {c.pci_bdf: c.generation for c in live_inventory}
    fresh_names = sorted(set(fresh_gens.values()))
    fresh_layout = _resolve_tpu7x_pci_functions_per_chip(
        live_inventory,
        chip_id_map=chip_id_map,
        host_pci_inventory=live_inventory,
        observed_domain_bdfs=fresh_doms,
        observed_bdf_generations=fresh_gens,
        spec_generations=fresh_names or None,
        bridge_bus_to_roots=bridge_bus_to_roots,
        observed_tpu7x_two_fn=False,
    )
    hist_doms = _merge_observed_domain_bdfs(disk_domains, live_inventory, preserve_tpu7x_two_fn=False)
    hist_gens = dict(disk_gens)
    hist_gens.update(fresh_gens)
    hist_names = sorted(set(disk_gen_names) | set(fresh_names))
    hist_layout = _resolve_tpu7x_pci_functions_per_chip(
        live_inventory,
        chip_id_map=chip_id_map,
        host_pci_inventory=live_inventory,
        observed_domain_bdfs=hist_doms,
        observed_bdf_generations=hist_gens,
        spec_generations=hist_names or None,
        bridge_bus_to_roots=bridge_bus_to_roots,
        observed_tpu7x_two_fn=False,
    )
    if hist_layout != fresh_layout:
        return _ObservedDomainBdfs(), {}, set(), False
    return disk_domains, disk_gens, disk_gen_names, False


def _merge_observed_domain_bdfs(
    existing: Optional[Dict[Tuple[str, Optional[int], str], set[str]]],
    inventory: Sequence[DiscoveredChip],
    *,
    preserve_tpu7x_two_fn: bool = True,
) -> Dict[Tuple[str, Optional[int], str], set[str]]:
    two_fn = bool(preserve_tpu7x_two_fn and getattr(existing, "tpu7x_two_fn", False))
    merged = _ObservedDomainBdfs(
        {k: set(v) for k, v in (existing or {}).items()},
        tpu7x_two_fn=two_fn,
    )
    unplaced = merged.get(_UNPLACED_OBSERVED_DOMAIN_KEY)
    for chip in inventory:
        merged.setdefault(_topology_domain_key(chip), set()).add(chip.pci_bdf)
        if unplaced is not None:
            unplaced.discard(chip.pci_bdf)
    if unplaced is not None and not unplaced:
        merged.pop(_UNPLACED_OBSERVED_DOMAIN_KEY, None)
    return merged


def build_cdi_spec(
    chips: Sequence[DiscoveredChip],
    vfio_container_host_path: Path,
    *,
    kind: str = CDI_KIND,
    network_mode: str = "host",
    single_host_env: bool = False,
    cdi_version: str = DEFAULT_CDI_VERSION,
    chip_id_map: Optional[Dict[str, int]] = None,
    omit_visible_env: bool = False,
    host_pci_inventory: Optional[Sequence[DiscoveredChip]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_bdf_generations: Optional[Dict[str, str]] = None,
    observed_generations: Optional[Sequence[str]] = None,
    bridge_bus_to_roots: Optional[Dict[Tuple[str, int], set[str]]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> Dict[str, Any]:
    """Build a CNCF CDI JSON specification dictionary (default: CDI v0.6.0, host-safe env).

    By default (`network_mode="host"`, `single_host_env=False`), no `libtpu`
    environment overrides are injected so existing multi-host workloads retain
    their configured peer discovery, visibility, and host bounds. Pass
    `single_host_env=True` (or `network_mode="isolated"`) to explicitly opt
    into single-host isolated container environment injection.
    """
    if not isinstance(cdi_version, str) or cdi_version not in SUPPORTED_CDI_VERSIONS:
        raise ValueError(
            f"Unsupported CDI version {cdi_version!r}: expected one of {list(SUPPORTED_CDI_VERSIONS)}"
        )
    if not isinstance(kind, str) or not _CDI_KIND_RE.match(kind):
        raise ValueError(
            f"Invalid CDI kind {kind!r}: vendor and class must each start with an ASCII letter, "
            "contain only [A-Za-z0-9_.-], and end with an ASCII letter or digit"
        )
    if network_mode not in NETWORK_MODES:
        raise ValueError(
            f"Invalid network_mode {network_mode!r}: expected one of {sorted(NETWORK_MODES)}"
        )
    if not chips:
        raise ValueError("Cannot build CDI spec with zero discovered TPU chips")
    if host_pci_inventory is None:
        carried_inv = getattr(chips, "full_pci_inventory", None)
        if carried_inv is not None:
            host_pci_inventory = carried_inv
    if bridge_bus_to_roots is None:
        carried_bridges = getattr(chips, "bridge_bus_to_roots", None)
        if carried_bridges is not None:
            bridge_bus_to_roots = carried_bridges

    for chip in chips:
        if chip.non_tpu_group_members:
            raise ValueError(
                f"Refusing VFIO group {chip.iommu_group} for TPU {chip.pci_bdf}: "
                f"IOMMU group contains non-TPU device(s): {', '.join(chip.non_tpu_group_members)}"
            )

    inject_single_host_env = bool(single_host_env or network_mode == "isolated")
    effective_network_mode = "isolated" if inject_single_host_env else "host"

    is_iommufd = any(c.vfio_mode == "iommufd" for c in chips)
    control_container_path = "/dev/iommu" if is_iommufd else "/dev/vfio/vfio"
    container_devnum = _stat_char_devnum(vfio_container_host_path)
    global_edits: Dict[str, Any] = {
        "deviceNodes": [
            _make_device_node(control_container_path, vfio_container_host_path),
        ],
        "env": [
            f"FREETPU_CDI_VERSION={cdi_version}",
            f"FREETPU_IOMMU_MODE={'iommufd' if is_iommufd else 'vfio-group'}",
            f"FREETPU_NETWORK_MODE={effective_network_mode}",
            f"FREETPU_VFIO_CONTAINER={control_container_path}",
        ],
    }

    merged_observed_domains = _merge_observed_domain_bdfs(
        observed_domain_bdfs,
        host_pci_inventory if host_pci_inventory is not None else chips,
    )
    merged_observed_gens: Dict[str, str] = dict(observed_bdf_generations or {})
    merged_observed_gen_names: set[str] = {
        str(g).strip() for g in (observed_generations or ()) if isinstance(g, str) and str(g).strip()
    }
    merged_observed_gen_names.update(g for g in merged_observed_gens.values() if g)
    inv_for_gens = host_pci_inventory if host_pci_inventory is not None else chips
    for inv_c in inv_for_gens:
        merged_observed_gens[inv_c.pci_bdf] = inv_c.generation
        merged_observed_gen_names.add(inv_c.generation)
    spec_gen_names = sorted(merged_observed_gen_names) if merged_observed_gen_names else None
    per_chip_by_bdf = _resolve_pci_functions_per_chip(
        chips,
        chip_id_map=chip_id_map,
        host_pci_inventory=host_pci_inventory,
        observed_domain_bdfs=merged_observed_domains,
        observed_bdf_generations=merged_observed_gens,
        spec_generations=spec_gen_names,
        bridge_bus_to_roots=bridge_bus_to_roots,
        observed_tpu7x_two_fn=observed_tpu7x_two_fn,
    )
    bdf_to_phys = _map_physical_chip_indices(
        chips,
        chip_id_map=chip_id_map,
        host_pci_inventory=host_pci_inventory,
        observed_domain_bdfs=merged_observed_domains,
        expected_fns_by_bdf=per_chip_by_bdf,
        bridge_bus_to_roots=bridge_bus_to_roots,
        observed_tpu7x_two_fn=observed_tpu7x_two_fn,
    )

    per_chip_by_bdf_nomap = (
        _resolve_pci_functions_per_chip(
            chips,
            chip_id_map=None,
            host_pci_inventory=host_pci_inventory,
            observed_domain_bdfs=merged_observed_domains,
            observed_bdf_generations=merged_observed_gens,
            spec_generations=spec_gen_names,
            bridge_bus_to_roots=bridge_bus_to_roots,
            observed_tpu7x_two_fn=observed_tpu7x_two_fn,
        )
        if chip_id_map
        else per_chip_by_bdf
    )
    bdf_to_phys_nomap = (
        _map_physical_chip_indices(
            chips,
            chip_id_map=None,
            host_pci_inventory=host_pci_inventory,
            observed_domain_bdfs=merged_observed_domains,
            expected_fns_by_bdf=per_chip_by_bdf_nomap,
            bridge_bus_to_roots=bridge_bus_to_roots,
            observed_tpu7x_two_fn=observed_tpu7x_two_fn,
        )
        if chip_id_map
        else bdf_to_phys
    )

    devices: List[Dict[str, Any]] = []
    seen_group_nodes: Dict[str, Dict[str, Any]] = {}
    seen_group_devnums: Dict[str, Optional[str]] = {}
    units: Dict[str, List[DiscoveredChip]] = {}
    all_bdfs: List[str] = []
    all_generations: List[str] = []

    # Group sibling chips sharing an IOMMU group into ONE allocation unit in BOTH
    # legacy VFIO and iommufd/cdev modes (Linux VFIO permits only one DMA owner
    # per IOMMU group regardless of whether group or cdev nodes are used).
    for chip in chips:
        units.setdefault(chip.iommu_group, []).append(chip)
        all_bdfs.append(chip.pci_bdf)
        if chip.generation not in all_generations:
            all_generations.append(chip.generation)

    for _unit_key, unit_chips in units.items():
        rep = unit_chips[0]
        unit_nodes, unit_devnums = _dedup_device_nodes(unit_chips)
        for node in unit_nodes:
            seen_group_nodes.setdefault(node["path"], node)
        for cp, dn in unit_devnums.items():
            seen_group_devnums.setdefault(cp, dn)
        unit_bdfs = sorted(c.pci_bdf for c in unit_chips)
        unit_gens: List[str] = []
        for c in unit_chips:
            if c.generation not in unit_gens:
                unit_gens.append(c.generation)
        unit_phys_indices = _distinct_physical_indices(unit_chips, bdf_to_phys)
        unit_env = _build_device_env(
            len(unit_phys_indices),
            unit_gens,
            single_host_env=inject_single_host_env,
            include_bounds_env=False,
            verified_visibility=None,
        )
        unit_edits: Dict[str, Any] = {"deviceNodes": [dict(n) for n in unit_nodes]}
        if unit_env:
            unit_edits["env"] = unit_env
        pcie_root = rep.pcie_root or _pcie_root_complex(rep.pci_bdf)
        devnums_str = _format_vfio_devnums(list(unit_devnums.items()))

        if len(unit_chips) == 1:
            selector = _single_chip_selector(rep.pci_bdf)
            per_chip = per_chip_by_bdf.get(
                rep.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(rep.generation, 1)
            )
            unit_label = "single-chiplet" if per_chip > 1 else "single-chip"
            ann: Dict[str, str] = {
                "freetpu.dev/allocation-unit": unit_label,
                "freetpu.dev/pci-bdf": rep.pci_bdf,
                "freetpu.dev/vendor-id": rep.vendor_id,
                "freetpu.dev/device-id": rep.device_id,
                "freetpu.dev/generation": rep.generation,
                "freetpu.dev/model": rep.model_name,
                "freetpu.dev/driver": rep.driver,
                "freetpu.dev/iommu-group": rep.iommu_group,
                "freetpu.dev/pcie-root": pcie_root,
                "freetpu.dev/optional-cap-add": "IPC_LOCK",
                "freetpu.dev/required-ulimit-memlock": "-1",
            }
            _tpu_meta = tpu_topology_metadata(rep.generation)
            ann["freetpu.dev/chiplets-per-pkg"] = str(_tpu_meta["chiplets_per_pkg"])
            if _tpu_meta["hbm_gib_per_logical_device"] is not None:
                ann["freetpu.dev/hbm-gib-per-logical-device"] = str(
                    _tpu_meta["hbm_gib_per_logical_device"]
                )
            if rep.numa_node is not None:
                ann["freetpu.dev/numa-node"] = str(rep.numa_node)
            if devnums_str:
                ann["freetpu.dev/vfio-devnums"] = devnums_str
            per_chip_nomap = per_chip_by_bdf_nomap.get(
                rep.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(rep.generation, 1)
            )
            unit_label_nomap = "single-chiplet" if per_chip_nomap > 1 else "single-chip"
            if chip_id_map and (
                rep.pci_bdf in chip_id_map or unit_label != unit_label_nomap
            ):
                ann["freetpu.dev/chip-id-source"] = "chip-id-map"
            devices.append(
                {
                    "name": selector,
                    "annotations": ann,
                    "containerEdits": unit_edits,
                }
            )
        else:
            # Expose shared IOMMU groups strictly as a single hardware-backed
            # allocation unit so callers never assume device-level VFIO isolation
            # between sibling chips and selectors never shift onto different chips.
            # Emit locality annotations (`pcie-root` / `numa-node`) ONLY when every
            # member of the shared group agrees on that domain.
            unit_complete_chips, unit_incomplete_fns = _count_complete_chips(
                unit_chips,
                bdf_to_phys,
                expected_fns_by_bdf=per_chip_by_bdf,
            )
            unit_roots = {c.pcie_root or _pcie_root_complex(c.pci_bdf) for c in unit_chips}
            unit_numas = {c.numa_node for c in unit_chips}
            selector = _shared_group_selector(unit_bdfs)
            ann = {
                "freetpu.dev/allocation-unit": "shared-iommu-group",
                "freetpu.dev/shared-iommu-group": "true",
                "freetpu.dev/chip-count": str(unit_complete_chips),
                "freetpu.dev/pci-bdfs": ",".join(unit_bdfs),
                "freetpu.dev/generations": ",".join(unit_gens),
                "freetpu.dev/iommu-group": rep.iommu_group,
                "freetpu.dev/optional-cap-add": "IPC_LOCK",
                "freetpu.dev/required-ulimit-memlock": "-1",
            }
            if len(unit_roots) == 1:
                ann["freetpu.dev/pcie-root"] = next(iter(unit_roots))
            if len(unit_chips) != unit_complete_chips or unit_incomplete_fns > 0:
                ann["freetpu.dev/pci-function-count"] = str(len(unit_chips))
            if unit_incomplete_fns > 0:
                ann["freetpu.dev/incomplete-pci-functions"] = str(unit_incomplete_fns)
                ann["freetpu.dev/capacity-complete"] = "false"
            if len(unit_numas) == 1:
                only_numa = next(iter(unit_numas))
                if only_numa is not None:
                    ann["freetpu.dev/numa-node"] = str(only_numa)
            # Emit topology metadata for homogeneous shared groups (Ironwood dual-chiplet).
            if len(set(unit_gens)) == 1:
                _shared_meta = tpu_topology_metadata(unit_gens[0])
                ann["freetpu.dev/chiplets-per-pkg"] = str(_shared_meta["chiplets_per_pkg"])
                if _shared_meta["hbm_gib_per_logical_device"] is not None:
                    ann["freetpu.dev/hbm-gib-per-logical-device"] = str(
                        _shared_meta["hbm_gib_per_logical_device"]
                    )
            if devnums_str:
                ann["freetpu.dev/vfio-devnums"] = devnums_str
            if chip_id_map:
                nomap_counts = _count_complete_chips(
                    unit_chips,
                    bdf_to_phys_nomap,
                    expected_fns_by_bdf=per_chip_by_bdf_nomap,
                )
                if (unit_complete_chips, unit_incomplete_fns) != nomap_counts:
                    ann["freetpu.dev/chip-id-source"] = "chip-id-map"
            devices.append(
                {
                    "name": selector,
                    "annotations": ann,
                    "containerEdits": unit_edits,
                }
            )

    # Emit NUMA / PCIe-root-complex-aware capacity-pinned sub-host slice presets
    # (e.g. `numa0-pcie-0000-00-4`, `numa1-pcie-0000-80-4`, `0-3`, `4-7` on `v6e-8`)
    # strictly within matching NUMA / PCIe root complex boundaries.
    used_names = {d["name"] for d in devices}
    for topo_slice in _compute_topology_slices(
        chips,
        bdf_to_phys,
        reserved_names=used_names,
        chip_id_map=chip_id_map,
        host_pci_inventory=host_pci_inventory,
        observed_domain_bdfs=merged_observed_domains,
        bridge_bus_to_roots=bridge_bus_to_roots,
        expected_fns_by_bdf=per_chip_by_bdf,
    ):
        slice_nodes, slice_devnums = _dedup_device_nodes(topo_slice.chips)
        slice_visibility = _resolve_verified_visibility_ordinals(
            topo_slice.chips,
            chips,
            bdf_to_phys,
            chip_id_map=chip_id_map,
            host_pci_inventory=host_pci_inventory,
            expected_fns_by_bdf=per_chip_by_bdf,
            observed_domain_bdfs=merged_observed_domains,
        )
        slice_visibility_nomap = (
            _resolve_verified_visibility_ordinals(
                topo_slice.chips,
                chips,
                bdf_to_phys_nomap,
                chip_id_map=None,
                host_pci_inventory=host_pci_inventory,
                expected_fns_by_bdf=per_chip_by_bdf_nomap,
                observed_domain_bdfs=merged_observed_domains,
            )
            if chip_id_map
            else slice_visibility
        )
        slice_env = _build_device_env(
            len(topo_slice.physical_indices),
            topo_slice.generations,
            single_host_env=inject_single_host_env,
            include_bounds_env=True,
            verified_visibility=slice_visibility,
            omit_visible_env=omit_visible_env,
        )
        slice_ann_base: Dict[str, str] = {
            "freetpu.dev/allocation-unit": topo_slice.allocation_unit,
            "freetpu.dev/chip-count": str(len(topo_slice.physical_indices)),
            "freetpu.dev/pci-bdfs": ",".join(topo_slice.pci_bdfs),
            "freetpu.dev/generations": ",".join(topo_slice.generations),
            "freetpu.dev/pcie-root": topo_slice.pcie_root,
            "freetpu.dev/pcie-domain": str(topo_slice.pcie_domain),
            "freetpu.dev/optional-cap-add": "IPC_LOCK",
            "freetpu.dev/required-ulimit-memlock": "-1",
        }
        if len(set(topo_slice.generations)) == 1:
            _slice_meta = tpu_topology_metadata(topo_slice.generations[0])
            slice_ann_base["freetpu.dev/chiplets-per-pkg"] = str(
                _slice_meta["chiplets_per_pkg"]
            )
            if _slice_meta["hbm_gib_per_logical_device"] is not None:
                slice_ann_base["freetpu.dev/hbm-gib-per-logical-device"] = str(
                    _slice_meta["hbm_gib_per_logical_device"]
                )
        # Record freetpu.dev/numa-node ONLY with the actual sysfs NUMA node;
        # never substitute a PCIe domain ordinal or invent a node when sysfs has none.
        if topo_slice.numa_node is not None:
            slice_ann_base["freetpu.dev/numa-node"] = str(topo_slice.numa_node)
        if len(topo_slice.chips) != len(topo_slice.physical_indices):
            slice_ann_base["freetpu.dev/pci-function-count"] = str(len(topo_slice.chips))
        slice_devnums_str = _format_vfio_devnums(list(slice_devnums.items()))
        if slice_devnums_str:
            slice_ann_base["freetpu.dev/vfio-devnums"] = slice_devnums_str
        # Mark a slice as map-dependent whenever `--chip-id-map` directly covers
        # any BDF in the slice OR resolves a host-wide sysfs conflict that would
        # otherwise make this slice's aliases/visibility unverifiable without the map.
        if chip_id_map and (
            any(c.pci_bdf in chip_id_map for c in topo_slice.chips)
            or slice_visibility != slice_visibility_nomap
        ):
            slice_ann_base["freetpu.dev/chip-id-source"] = "chip-id-map"

        for s_name in topo_slice.aliases:
            slice_edits: Dict[str, Any] = {
                "deviceNodes": [dict(n) for n in slice_nodes],
            }
            if slice_env:
                slice_edits["env"] = list(slice_env)
            devices.append(
                {
                    "name": s_name,
                    "annotations": dict(slice_ann_base),
                    "containerEdits": slice_edits,
                }
            )

    has_unavailable_pci_groups = bool(
        host_pci_inventory is not None
        and any(c.pci_bdf not in all_bdfs for c in host_pci_inventory)
    )
    if not has_unavailable_pci_groups:
        all_complete_chips, all_incomplete_fns = _count_complete_chips(
            chips,
            bdf_to_phys,
            expected_fns_by_bdf=per_chip_by_bdf,
        )
        all_supported_topology = _is_supported_all_topology(
            chips,
            bdf_to_phys,
            all_generations,
            expected_fns_by_bdf=per_chip_by_bdf,
        )
        all_visibility = _resolve_verified_visibility_ordinals(
            chips,
            chips,
            bdf_to_phys,
            chip_id_map=chip_id_map,
            host_pci_inventory=host_pci_inventory,
            expected_fns_by_bdf=per_chip_by_bdf,
            observed_domain_bdfs=merged_observed_domains,
        )
        observed_host_bdfs: set[str] = set()
        for dom_bdfs in merged_observed_domains.values():
            observed_host_bdfs.update(dom_bdfs)
        all_bdfs_set = set(all_bdfs)
        missing_observed_all = bool(
            observed_host_bdfs and not observed_host_bdfs.issubset(all_bdfs_set)
        )
        missing_map_all = bool(
            chip_id_map and any(b not in all_bdfs_set for b in chip_id_map)
        )
        all_fully_mapped = bool(
            chip_id_map and all(c.pci_bdf in chip_id_map for c in chips)
        )
        noncontig_sysfs_all = bool(
            not all_fully_mapped
            and all_visibility is not None
            and len(all_visibility[0]) >= 2
            and all_visibility[0]
            != list(range(all_visibility[0][0], all_visibility[0][0] + len(all_visibility[0])))
        )
        if all_complete_chips >= 2 and (
            missing_observed_all or missing_map_all or noncontig_sysfs_all
        ):
            all_supported_topology = False
        all_visibility_nomap = (
            _resolve_verified_visibility_ordinals(
                chips,
                chips,
                bdf_to_phys_nomap,
                chip_id_map=None,
                host_pci_inventory=host_pci_inventory,
                expected_fns_by_bdf=per_chip_by_bdf_nomap,
                observed_domain_bdfs=merged_observed_domains,
            )
            if chip_id_map
            else all_visibility
        )
        all_nomap_counts = _count_complete_chips(
            chips,
            bdf_to_phys_nomap,
            expected_fns_by_bdf=per_chip_by_bdf_nomap,
        )
        all_ann: Dict[str, str] = {
            "freetpu.dev/allocation-unit": "all-devices",
            "freetpu.dev/chip-count": str(all_complete_chips),
            "freetpu.dev/pci-bdfs": ",".join(sorted(all_bdfs)),
            "freetpu.dev/generations": ",".join(all_generations),
            "freetpu.dev/optional-cap-add": "IPC_LOCK",
            "freetpu.dev/required-ulimit-memlock": "-1",
        }
        if len(all_generations) == 1:
            _all_meta = tpu_topology_metadata(all_generations[0])
            all_ann["freetpu.dev/chiplets-per-pkg"] = str(_all_meta["chiplets_per_pkg"])
            if _all_meta["hbm_gib_per_logical_device"] is not None:
                all_ann["freetpu.dev/hbm-gib-per-logical-device"] = str(
                    _all_meta["hbm_gib_per_logical_device"]
                )
        if len(chips) != all_complete_chips or all_incomplete_fns > 0:
            all_ann["freetpu.dev/pci-function-count"] = str(len(chips))
        if all_incomplete_fns > 0:
            all_ann["freetpu.dev/incomplete-pci-functions"] = str(all_incomplete_fns)
            all_ann["freetpu.dev/capacity-complete"] = "false"
        all_devnums = _format_vfio_devnums(list(seen_group_devnums.items()))
        if all_devnums:
            all_ann["freetpu.dev/vfio-devnums"] = all_devnums
        if chip_id_map and (
            any(c.pci_bdf in chip_id_map for c in chips)
            or (all_complete_chips, all_incomplete_fns) != all_nomap_counts
            or all_visibility != all_visibility_nomap
        ):
            all_ann["freetpu.dev/chip-id-source"] = "chip-id-map"

        all_env = _build_device_env(
            all_complete_chips,
            all_generations,
            single_host_env=inject_single_host_env,
            include_bounds_env=all_supported_topology,
            verified_visibility=all_visibility,
            omit_visible_env=omit_visible_env,
        )
        all_edits: Dict[str, Any] = {"deviceNodes": list(seen_group_nodes.values())}
        if all_env:
            all_edits["env"] = all_env

        devices.append(
            {
                "name": "all",
                "annotations": all_ann,
                "containerEdits": all_edits,
            }
        )

    root_ann: Dict[str, str] = {
        "freetpu.dev/generated-by": "freetpu-cdi",
        "freetpu.dev/iommu-mode": "iommufd" if is_iommufd else "vfio-group",
        "freetpu.dev/network-mode": effective_network_mode,
        "freetpu.dev/optional-cap-add": "IPC_LOCK",
        "freetpu.dev/required-ulimit-memlock": "-1",
    }
    # Record live VFIO/iommufd char major:minor in spec annotations (while keeping
    # deviceNodes free of pinned major/minor) so driver rebinds that change
    # dynamic VFIO minors produce a spec update that invalidates CDI's cache.
    root_devnums = _format_vfio_devnums(
        [(control_container_path, container_devnum), *seen_group_devnums.items()]
    )
    if root_devnums:
        root_ann["freetpu.dev/vfio-devnums"] = root_devnums
    observed_domains_str = _format_observed_domain_bdfs(merged_observed_domains)
    if observed_domains_str:
        root_ann["freetpu.dev/observed-domain-bdfs"] = observed_domains_str
    observed_gens_str = _format_observed_bdf_generations(merged_observed_gens)
    if observed_gens_str:
        root_ann["freetpu.dev/observed-bdf-generations"] = observed_gens_str
    live_gen_names = {c.generation for c in inv_for_gens if c.generation}
    if merged_observed_gen_names - live_gen_names:
        root_ann["freetpu.dev/observed-generations"] = ",".join(
            sorted(merged_observed_gen_names)
        )
    tpu7x_per_chips = {
        per_chip_by_bdf.get(c.pci_bdf, 2)
        for c in list(host_pci_inventory if host_pci_inventory is not None else chips)
        if c.generation == "tpu7x"
    }
    tpu7x_nomap_per_chips = {
        per_chip_by_bdf_nomap.get(c.pci_bdf, 2)
        for c in list(host_pci_inventory if host_pci_inventory is not None else chips)
        if c.generation == "tpu7x"
    }
    if tpu7x_per_chips:
        root_ann["freetpu.dev/tpu7x-pci-functions-per-chip"] = str(max(tpu7x_per_chips))
        map_changed_layout = bool(chip_id_map and max(tpu7x_per_chips) != max(tpu7x_nomap_per_chips))
        root_ann["freetpu.dev/tpu7x-layout-source"] = (
            "chip-id-map" if map_changed_layout else "hardware"
        )
    elif observed_tpu7x_two_fn:
        root_ann["freetpu.dev/tpu7x-pci-functions-per-chip"] = "2"
        root_ann["freetpu.dev/tpu7x-layout-source"] = "hardware"
    boot_id = _read_host_boot_id()
    if boot_id:
        root_ann["freetpu.dev/boot-id"] = boot_id

    return {
        "cdiVersion": cdi_version,
        "kind": kind,
        "annotations": root_ann,
        "containerEdits": global_edits,
        "devices": devices,
    }


_ALLOWED_SPEC_ROOT_KEYS = frozenset(
    {"cdiVersion", "kind", "annotations", "containerEdits", "devices"}
)
_ALLOWED_DEVICE_ENTRY_KEYS = frozenset({"name", "annotations", "containerEdits"})
_ALLOWED_DEVICE_NODE_KEYS = frozenset(
    {"path", "hostPath", "type", "major", "minor", "fileMode", "permissions", "uid", "gid"}
)
_ALLOWED_MOUNT_KEYS = frozenset({"hostPath", "containerPath", "type", "options"})
_ALLOWED_HOOK_KEYS = frozenset({"hookName", "path", "args", "env", "timeout"})
_HOST_VALIDATED_CONTAINER_EDITS_KEYS = frozenset({"env", "deviceNodes"})
_HOST_VALIDATED_DEVICE_NODE_KEYS = frozenset({"path", "hostPath", "type", "permissions"})


def _load_json_strict_keys(raw: str) -> Any:
    """Parse JSON while rejecting duplicate keys (case-insensitively) within any object.

    Containerd 2.0's Go CDI decoder matches JSON fields case-insensitively; rejecting
    duplicate or case-colliding keys prevents smuggling shadow fields (e.g. `Major`).
    """

    def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        seen_lower: Dict[str, str] = {}
        for k, v in pairs:
            kl = k.lower()
            if kl in seen_lower:
                raise ValueError(
                    f"duplicate or case-colliding JSON key {k!r} (conflicts with {seen_lower[kl]!r})"
                )
            seen_lower[kl] = k
            obj[k] = v
        return obj

    return json.loads(raw, object_pairs_hook=_no_duplicate_keys)


def _allowed_container_edits_keys(cdi_version: str) -> frozenset[str]:
    if cdi_version == "0.6.0":
        return _CDI_CONTAINER_EDITS_KEYS_V06
    if cdi_version in ("0.7.0", "0.8.0", "1.0.0"):
        return _CDI_CONTAINER_EDITS_KEYS_V07
    return _CDI_CONTAINER_EDITS_KEYS_V11


def _allowed_intel_rdt_keys(cdi_version: str) -> frozenset[str]:
    if cdi_version == "1.1.0":
        return _ALLOWED_INTEL_RDT_KEYS_V11
    return _ALLOWED_INTEL_RDT_KEYS_V07


def _validate_container_edits(
    edits: Any,
    context: str,
    errors: List[str],
    *,
    cdi_version: str = DEFAULT_CDI_VERSION,
    global_net_by_name: Optional[Dict[str, str]] = None,
    global_net_by_host: Optional[Dict[str, str]] = None,
) -> None:
    if not isinstance(edits, dict):
        errors.append(f"{context}: must be a JSON object")
        return

    allowed_edits_keys = _allowed_container_edits_keys(cdi_version)
    unknown_keys = set(edits.keys()) - allowed_edits_keys
    if unknown_keys:
        errors.append(
            f"{context}: unsupported CDI v{cdi_version} containerEdits keys: {sorted(unknown_keys)}"
        )

    if "env" in edits:
        env = edits["env"]
        if not isinstance(env, list) or not all(
            isinstance(x, str) and "=" in x and bool(x.split("=", 1)[0]) for x in env
        ):
            errors.append(f"{context}.env: must be a list of non-empty KEY=VALUE strings")

    if "additionalGids" in edits and "additionalGids" in allowed_edits_keys:
        gids = edits["additionalGids"]
        if not isinstance(gids, list) or not all(
            isinstance(g, int) and not isinstance(g, bool) and 0 <= g <= 0xFFFFFFFF
            for g in gids
        ):
            errors.append(f"{context}.additionalGids: must be a list of unsigned 32-bit integers")

    if "intelRdt" in edits and "intelRdt" in allowed_edits_keys:
        irdt = edits["intelRdt"]
        if not isinstance(irdt, dict):
            errors.append(f"{context}.intelRdt: must be a JSON object")
        else:
            allowed_irdt_keys = _allowed_intel_rdt_keys(cdi_version)
            unknown_irdt = set(irdt.keys()) - allowed_irdt_keys
            if unknown_irdt:
                errors.append(
                    f"{context}.intelRdt: unsupported CDI v{cdi_version} keys: {sorted(unknown_irdt)}"
                )
            for str_field in ("closID", "l3CacheSchema", "memBwSchema"):
                if str_field in irdt and not isinstance(irdt[str_field], str):
                    errors.append(f"{context}.intelRdt.{str_field}: must be a string")
            if "closID" in irdt and isinstance(irdt["closID"], str):
                clos_id = irdt["closID"]
                # Matches CNCF CDI `IntelRdt.Validate()` (`pkg/cdi/container-edits.go`):
                # `""` (unset) is always permitted; `"/"` (root CLOS) is permitted ONLY
                # in CDI >= 1.1.0 (rejected in 0.7.0, 0.8.0, and 1.0.0); otherwise must
                # be a valid Linux filename (< 4096 bytes, not "." or "..", and no "/",
                # "\n", or "\x00").
                try:
                    cdi_ver_tuple = tuple(int(p) for p in cdi_version.split("."))
                except ValueError:
                    cdi_ver_tuple = (0, 0, 0)
                allow_root_clos = cdi_ver_tuple >= (1, 1, 0)
                if clos_id != "" and not (allow_root_clos and clos_id == "/"):
                    if (
                        len(clos_id.encode("utf-8")) >= 4096
                        or clos_id in (".", "..")
                        or any(ch in clos_id for ch in ("/", "\n", "\x00"))
                    ):
                        root_hint = "'/' for root CLOS or " if allow_root_clos else ""
                        errors.append(
                            f"{context}.intelRdt.closID: invalid closID {clos_id!r} "
                            f"(must be {root_hint}a valid Linux filename without '/', newline, or NUL)"
                        )
            for bool_field in ("enableCMT", "enableMBM", "enableMonitoring"):
                if bool_field in irdt and bool_field in allowed_irdt_keys:
                    if not isinstance(irdt[bool_field], bool):
                        errors.append(f"{context}.intelRdt.{bool_field}: must be a boolean")
            if "schemata" in irdt and "schemata" in allowed_irdt_keys:
                schemata = irdt["schemata"]
                if not isinstance(schemata, list) or not all(
                    isinstance(item, str) for item in schemata
                ):
                    errors.append(f"{context}.intelRdt.schemata: must be a list of strings")

    if "netDevices" in edits and "netDevices" in allowed_edits_keys:
        net_devs = edits["netDevices"]
        if not isinstance(net_devs, list):
            errors.append(f"{context}.netDevices: must be a list")
        else:
            seen_host_ifaces: set[str] = set()
            seen_net_names: set[str] = set()
            valid_net_entries: List[Tuple[str, str, str]] = []
            for idx, nd in enumerate(net_devs):
                ndc = f"{context}.netDevices[{idx}]"
                if not isinstance(nd, dict):
                    errors.append(f"{ndc}: must be an object")
                    continue
                unknown_nd = set(nd.keys()) - _ALLOWED_NET_DEVICE_KEYS
                if unknown_nd:
                    errors.append(
                        f"{ndc}: unsupported CDI v{cdi_version} netDevice keys: {sorted(unknown_nd)}"
                    )
                host_iface = nd.get("hostInterfaceName")
                if not isinstance(host_iface, str) or not host_iface:
                    errors.append(f"{ndc}.hostInterfaceName: must be a non-empty string")
                elif host_iface in seen_host_ifaces:
                    errors.append(f"{ndc}.hostInterfaceName: duplicate hostInterfaceName {host_iface!r}")
                else:
                    seen_host_ifaces.add(host_iface)
                iface_name = nd.get("name")
                if not isinstance(iface_name, str) or not iface_name:
                    errors.append(f"{ndc}.name: must be a non-empty string")
                elif iface_name in seen_net_names:
                    errors.append(f"{ndc}.name: duplicate netDevice name {iface_name!r}")
                else:
                    seen_net_names.add(iface_name)
                if isinstance(host_iface, str) and host_iface and isinstance(iface_name, str) and iface_name:
                    valid_net_entries.append((ndc, host_iface, iface_name))
            # Per CNCF CDI v1.1.0 (`pkg/cdi/container-edits.go`), global and
            # device-level `netDevices` apply into an OCI map keyed by
            # `hostInterfaceName`: a device entry for the same host interface
            # overrides the global mapping rather than conflicting with it.
            # Reject collisions only when two distinct host interfaces end up
            # mapped to the same fixed (non-template) container-side `name`;
            # `%d` templates (e.g. `tpu%d`) allocate unique names dynamically.
            if global_net_by_host and valid_net_entries:
                effective_by_host: Dict[str, str] = dict(global_net_by_host)
                for _ndc, h_if, c_nm in valid_net_entries:
                    effective_by_host[h_if] = c_nm
                for ndc, h_if, c_nm in valid_net_entries:
                    if "%d" in c_nm:
                        continue
                    conflicting_hosts = sorted(
                        other_h
                        for other_h, other_nm in effective_by_host.items()
                        if other_h != h_if and other_nm == c_nm
                    )
                    if conflicting_hosts:
                        errors.append(
                            f"{ndc}.name: container netDevice name {c_nm!r} conflicts with "
                            f"global containerEdits.netDevices entry for host interface {conflicting_hosts[0]!r}"
                        )

    if "deviceNodes" in edits:
        nodes = edits["deviceNodes"]
        if not isinstance(nodes, list):
            errors.append(f"{context}.deviceNodes: must be a list")
        else:
            for idx, node in enumerate(nodes):
                nc = f"{context}.deviceNodes[{idx}]"
                if not isinstance(node, dict):
                    errors.append(f"{nc}: must be an object")
                    continue
                unknown_node_keys = set(node.keys()) - _ALLOWED_DEVICE_NODE_KEYS
                if unknown_node_keys:
                    errors.append(
                        f"{nc}: unsupported CDI v{cdi_version} deviceNode keys: {sorted(unknown_node_keys)}"
                    )
                path = node.get("path")
                if not isinstance(path, str) or not path.startswith("/"):
                    errors.append(f"{nc}.path: must be an absolute path")
                if "hostPath" in node:
                    hp = node["hostPath"]
                    if not isinstance(hp, str) or not hp.startswith("/"):
                        errors.append(f"{nc}.hostPath: must be an absolute path")
                if "type" in node:
                    node_type = node["type"]
                    if not isinstance(node_type, str) or node_type not in _ALLOWED_DEVICE_TYPES:
                        errors.append(f"{nc}.type: invalid device type {node_type!r}")
                if "permissions" in node:
                    perm = node["permissions"]
                    if (
                        not isinstance(perm, str)
                        or not perm
                        or not set(perm) <= _ALLOWED_PERMISSIONS_CHARS
                    ):
                        errors.append(f"{nc}.permissions: invalid permissions {perm!r}")
                for field_name in ("major", "minor"):
                    if field_name in node:
                        val = node[field_name]
                        if (
                            not isinstance(val, int)
                            or isinstance(val, bool)
                            or val < 0
                            or val > 0x7FFFFFFFFFFFFFFF
                        ):
                            errors.append(f"{nc}.{field_name}: must be a non-negative 64-bit integer")
                for field_name in ("uid", "gid", "fileMode"):
                    if field_name in node:
                        val = node[field_name]
                        if (
                            not isinstance(val, int)
                            or isinstance(val, bool)
                            or val < 0
                            or val > 0xFFFFFFFF
                        ):
                            errors.append(f"{nc}.{field_name}: must be an unsigned 32-bit integer")

    if "mounts" in edits:
        mounts = edits["mounts"]
        if not isinstance(mounts, list):
            errors.append(f"{context}.mounts: must be a list")
        else:
            for idx, m in enumerate(mounts):
                mc = f"{context}.mounts[{idx}]"
                if not isinstance(m, dict):
                    errors.append(f"{mc}: must be an object")
                    continue
                unknown_mount_keys = set(m.keys()) - _ALLOWED_MOUNT_KEYS
                if unknown_mount_keys:
                    errors.append(
                        f"{mc}: unsupported CDI v{cdi_version} mount keys: {sorted(unknown_mount_keys)}"
                    )
                if not isinstance(m.get("hostPath"), str) or not m["hostPath"].startswith("/"):
                    errors.append(f"{mc}.hostPath: must be an absolute path")
                if (
                    not isinstance(m.get("containerPath"), str)
                    or not m["containerPath"].startswith("/")
                ):
                    errors.append(f"{mc}.containerPath: must be an absolute path")
                if "type" in m:
                    m_type = m["type"]
                    if not isinstance(m_type, str):
                        errors.append(f"{mc}.type: must be a string")
                if "options" in m:
                    m_opts = m["options"]
                    if not isinstance(m_opts, list) or not all(
                        isinstance(opt, str) for opt in m_opts
                    ):
                        errors.append(f"{mc}.options: must be a list of strings")

    if "hooks" in edits:
        hooks = edits["hooks"]
        if not isinstance(hooks, list):
            errors.append(f"{context}.hooks: must be a list")
        else:
            for idx, h in enumerate(hooks):
                hc = f"{context}.hooks[{idx}]"
                if not isinstance(h, dict):
                    errors.append(f"{hc}: must be an object")
                    continue
                unknown_hook_keys = set(h.keys()) - _ALLOWED_HOOK_KEYS
                if unknown_hook_keys:
                    errors.append(
                        f"{hc}: unsupported CDI v{cdi_version} hook keys: {sorted(unknown_hook_keys)}"
                    )
                hook_name = h.get("hookName")
                if not isinstance(hook_name, str) or hook_name not in _ALLOWED_HOOK_NAMES:
                    errors.append(f"{hc}.hookName: invalid OCI hookName {hook_name!r}")
                if not isinstance(h.get("path"), str) or not h["path"].startswith("/"):
                    errors.append(f"{hc}.path: must be an absolute executable path")
                if "args" in h:
                    h_args = h["args"]
                    if not isinstance(h_args, list) or not all(
                        isinstance(a, str) for a in h_args
                    ):
                        errors.append(f"{hc}.args: must be a list of strings")
                if "env" in h:
                    h_env = h["env"]
                    if not isinstance(h_env, list) or not all(
                        isinstance(x, str) and "=" in x and bool(x.split("=", 1)[0]) for x in h_env
                    ):
                        errors.append(f"{hc}.env: must be a list of non-empty KEY=VALUE strings")
                if "timeout" in h:
                    h_timeout = h["timeout"]
                    if (
                        not isinstance(h_timeout, int)
                        or isinstance(h_timeout, bool)
                        or h_timeout <= 0
                    ):
                        errors.append(f"{hc}.timeout: must be a positive integer")


def validate_cdi_spec(spec: Any) -> List[str]:
    """Validate a parsed CDI JSON object against CNCF CDI rules and FreeTPU VFIO/iommufd rules."""
    errors: List[str] = []
    if not isinstance(spec, dict):
        return ["CDI spec root must be a JSON object"]

    raw_version = spec.get("cdiVersion")
    if not isinstance(raw_version, str) or raw_version not in SUPPORTED_CDI_VERSIONS:
        errors.append(
            f"cdiVersion must be one of {list(SUPPORTED_CDI_VERSIONS)}, got {raw_version!r}"
        )
        effective_version = DEFAULT_CDI_VERSION
    else:
        effective_version = raw_version

    unknown_root = set(spec.keys()) - _ALLOWED_SPEC_ROOT_KEYS
    if unknown_root:
        errors.append(f"unsupported CDI v{effective_version} root keys: {sorted(unknown_root)}")

    kind = spec.get("kind")
    if not isinstance(kind, str) or not _CDI_KIND_RE.match(kind):
        errors.append(f"kind must match CNCF CDI vendor/class syntax, got {kind!r}")

    if "annotations" in spec:
        ann = spec["annotations"]
        if not isinstance(ann, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in ann.items()
        ):
            errors.append("annotations must be a string-to-string map")

    global_paths: set[str] = set()
    global_env: Dict[str, str] = {}
    global_net_by_name: Dict[str, str] = {}
    global_net_by_host: Dict[str, str] = {}
    if "containerEdits" in spec:
        _validate_container_edits(
            spec["containerEdits"],
            "containerEdits",
            errors,
            cdi_version=effective_version,
        )
        if isinstance(spec["containerEdits"], dict):
            g_env_list = spec["containerEdits"].get("env")
            if isinstance(g_env_list, list):
                for entry in g_env_list:
                    if isinstance(entry, str) and "=" in entry:
                        ek, ev = entry.split("=", 1)
                        global_env[ek] = ev
            nodes = spec["containerEdits"].get("deviceNodes")
            if isinstance(nodes, list):
                for n in nodes:
                    if isinstance(n, dict) and isinstance(n.get("path"), str):
                        global_paths.add(n["path"])
            net_devs = spec["containerEdits"].get("netDevices")
            if isinstance(net_devs, list):
                for nd in net_devs:
                    if isinstance(nd, dict):
                        h_if = nd.get("hostInterfaceName")
                        c_nm = nd.get("name")
                        if isinstance(h_if, str) and h_if and isinstance(c_nm, str) and c_nm:
                            global_net_by_name.setdefault(c_nm, h_if)
                            global_net_by_host.setdefault(h_if, c_nm)

    devices = spec.get("devices")
    if not isinstance(devices, list) or not devices:
        errors.append("devices must be a non-empty list")
        return errors

    allowed_edits_keys = _allowed_container_edits_keys(effective_version)
    seen_names: set[str] = set()
    for idx, dev in enumerate(devices):
        dc = f"devices[{idx}]"
        if not isinstance(dev, dict):
            errors.append(f"{dc}: must be a JSON object")
            continue
        unknown_dev = set(dev.keys()) - _ALLOWED_DEVICE_ENTRY_KEYS
        if unknown_dev:
            errors.append(
                f"{dc}: unsupported CDI v{effective_version} device keys: {sorted(unknown_dev)}"
            )
        name = dev.get("name")
        if not isinstance(name, str) or not _CDI_DEVICE_NAME_RE.match(name):
            errors.append(f"{dc}.name: invalid CDI device name {name!r}")
        elif name in seen_names:
            errors.append(f"{dc}.name: duplicate device name {name!r}")
        else:
            seen_names.add(name)

        if "annotations" in dev:
            ann = dev["annotations"]
            if not isinstance(ann, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in ann.items()
            ):
                errors.append(f"{dc}.annotations: must be a string-to-string map")

        dev_paths: set[str] = set()
        if "containerEdits" not in dev:
            errors.append(f"{dc}.containerEdits: required on every CDI device")
        else:
            _validate_container_edits(
                dev["containerEdits"],
                f"{dc}.containerEdits",
                errors,
                cdi_version=effective_version,
                global_net_by_name=global_net_by_name,
                global_net_by_host=global_net_by_host,
            )
            if isinstance(dev["containerEdits"], dict):
                edits_dict = dev["containerEdits"]
                has_any_edit = any(
                    (isinstance(edits_dict.get(k), list) and len(edits_dict[k]) > 0)
                    or (k == "intelRdt" and isinstance(edits_dict.get(k), dict))
                    for k in allowed_edits_keys
                )
                if not has_any_edit:
                    errors.append(
                        f"{dc}.containerEdits: must contain at least one edit "
                        f"(CDI v{effective_version} rejects empty per-device edits)"
                    )
                nodes = edits_dict.get("deviceNodes")
                if isinstance(nodes, list):
                    for n in nodes:
                        if isinstance(n, dict) and isinstance(n.get("path"), str):
                            dev_paths.add(n["path"])

        effective_paths = global_paths | dev_paths
        label = name if isinstance(name, str) else dc
        eff_env = dict(global_env)
        if isinstance(dev.get("containerEdits"), dict):
            d_env_list = dev["containerEdits"].get("env")
            if isinstance(d_env_list, list):
                for entry in d_env_list:
                    if isinstance(entry, str) and "=" in entry:
                        ek, ev = entry.split("=", 1)
                        eff_env[ek] = ev
        if isinstance(name, str) and (name.startswith("pci-") or name.startswith("group-pci-")):
            for ek in (
                "TPU_CHIPS_PER_HOST_BOUNDS",
                "TPU_ACCELERATOR_TYPE",
                "TPU_SKIP_MDS_QUERY",
                "TPU_VISIBLE_CHIPS",
                "TPU_VISIBLE_DEVICES",
            ):
                if ek in eff_env:
                    errors.append(
                        f"{dc} ({label!r}): composable PCI selector must not inject {ek}={eff_env[ek]!r}"
                    )
        if eff_env.get("TPU_SKIP_MDS_QUERY", "").strip() == "true":
            for ck in ("TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE"):
                if not eff_env.get(ck) or not eff_env[ck].strip():
                    errors.append(
                        f"{dc} ({label!r}): TPU_SKIP_MDS_QUERY='true' requires companion {ck}"
                    )
        has_iommufd = "/dev/iommu" in effective_paths
        has_vfio_ctrl = "/dev/vfio/vfio" in effective_paths
        if not has_iommufd and not has_vfio_ctrl:
            errors.append(
                f"{dc} ({label!r}): effective containerEdits must expose /dev/iommu or /dev/vfio/vfio container node"
            )
        elif has_iommufd:
            if not any(_is_valid_iommufd_cdev_path(p) for p in effective_paths):
                errors.append(
                    f"{dc} ({label!r}): effective containerEdits with /dev/iommu must expose at least one /dev/vfio/devices/vfioN device node"
                )
        else:
            if not any(
                p.startswith("/dev/vfio/")
                and p != "/dev/vfio/vfio"
                and not p.startswith("/dev/vfio/devices/")
                for p in effective_paths
            ):
                errors.append(
                    f"{dc} ({label!r}): effective containerEdits must expose at least one /dev/vfio/<iommu_group> device node"
                )

    return errors


def _resolve_effective_host_path(node: Dict[str, Any]) -> Path:
    """Return the host path CDI actually resolves (`hostPath`, falling back to `path`)."""
    raw = node.get("hostPath")
    if isinstance(raw, str) and raw:
        return Path(raw)
    return Path(str(node.get("path", "")))


def _parse_vfio_devnums_annotation(raw: Any) -> Dict[str, str]:
    result: Dict[str, str] = {}
    if not isinstance(raw, str) or not raw.strip():
        return result
    for part in raw.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k and v:
            result[k] = v
    return result


def _check_host_safe_container_edits(edits: Any, context: str, errors: List[str]) -> None:
    """Reject unchecked mounts, OCI hooks, or other non-VFIO edits in host-validated specs."""
    if not isinstance(edits, dict):
        return
    disallowed = sorted(set(edits.keys()) - _HOST_VALIDATED_CONTAINER_EDITS_KEYS)
    if disallowed:
        errors.append(
            f"{context}: disallowed containerEdits in host-validated TPU spec: {disallowed} "
            "(only exact 'env' and 'deviceNodes' keys are permitted in --check-host mode)"
        )


def _check_host_safe_device_node_keys(node: Dict[str, Any], context: str, errors: List[str]) -> None:
    """Enforce exact allowlist of deviceNode keys and character-device type for VFIO host validation."""
    disallowed = sorted(set(node.keys()) - _HOST_VALIDATED_DEVICE_NODE_KEYS)
    if disallowed:
        errors.append(
            f"{context}: disallowed deviceNode keys in host-validated TPU spec: {disallowed} "
            "(explicit major/minor and non-canonical keys are rejected in --check-host mode)"
        )
    node_type = node.get("type")
    if node_type is not None and node_type not in ("", "c"):
        errors.append(
            f"{context}: VFIO deviceNode type must be omitted or 'c' (character device), got {node_type!r}"
        )


_RANGE_SLICE_RE = re.compile(r"^[0-9]+-[0-9]+\Z")


def _detect_spec_vfio_mode(spec: Dict[str, Any]) -> str:
    """Infer whether a CDI spec targets 'iommufd' or 'legacy' VFIO from its deviceNodes."""
    paths: set[str] = set()
    global_edits = spec.get("containerEdits")
    if isinstance(global_edits, dict) and isinstance(global_edits.get("deviceNodes"), list):
        for n in global_edits["deviceNodes"]:
            if isinstance(n, dict) and isinstance(n.get("path"), str):
                paths.add(n["path"])
    devices = spec.get("devices")
    if isinstance(devices, list):
        for dev in devices:
            if isinstance(dev, dict) and isinstance(dev.get("containerEdits"), dict):
                nodes = dev["containerEdits"].get("deviceNodes")
                if isinstance(nodes, list):
                    for n in nodes:
                        if isinstance(n, dict) and isinstance(n.get("path"), str):
                            paths.add(n["path"])
    if "/dev/iommu" in paths and "/dev/vfio/vfio" not in paths:
        return "iommufd"
    if "/dev/vfio/vfio" in paths:
        return "legacy"
    if any(p.startswith("/dev/vfio/devices/vfio") for p in paths):
        return "iommufd"
    if any(p.startswith("/dev/vfio/") and p.removeprefix("/dev/vfio/").isdigit() for p in paths):
        return "legacy"
    root_ann = spec.get("annotations")
    if isinstance(root_ann, dict):
        mode_ann = root_ann.get("freetpu.dev/iommu-mode") or root_ann.get("freetpu.dev/vfio-mode")
        if mode_ann in ("iommufd", "cdev"):
            return "iommufd"
        if mode_ann in ("vfio-group", "legacy"):
            return "legacy"
    return "auto"


def _verify_spec_against_host_detailed(
    spec: Any,
    *,
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
    iommu_dev_path: Optional[Path] = None,
    vfio_mode: str = "auto",
    chip_id_map: Optional[Dict[str, int]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_generations: Optional[Sequence[str]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> Tuple[List[str], List[str]]:
    """Revalidate all effective global and per-device CDI nodes against live host VFIO/iommufd state.

    Returns `(confirmed_errors, unverifiable_errors)`:
    - `confirmed_errors`: confirmed hardware, PCI, VFIO, devnum, or topology
      mismatches that justify invalidating/unlinking a stale CDI spec.
    - `unverifiable_errors`: numeric range aliases (e.g. `0-3`, `4-7`) whose
      underlying VFIO/PCI/NUMA hardware still matches an intact live host slice
      but cannot be verified because neither sysfs `chip_id` nor `--chip-id-map`
      was supplied to validation. `validate --check-host --remove-if-stale`
      preserves live specs when only `unverifiable_errors` occur.
    """
    sysfs_root = Path(os.path.abspath(sysfs_root))
    dev_root = Path(os.path.abspath(dev_root))
    errors: List[str] = []
    unverifiable: List[str] = []
    if not isinstance(spec, dict):
        return ["CDI spec root must be a JSON object"], []

    unknown_root = sorted(set(spec.keys()) - _ALLOWED_SPEC_ROOT_KEYS)
    if unknown_root:
        errors.append(f"disallowed root keys in host-validated TPU spec: {unknown_root}")

    try:
        norm_mode = _normalize_vfio_mode(vfio_mode)
    except ValueError as exc:
        return [str(exc)], []
    effective_mode = _detect_spec_vfio_mode(spec) if norm_mode == "auto" else norm_mode

    try:
        live_chips, vfio_container, live_pci_inventory = _discover_tpu_chips_with_inventory(
            sysfs_root=sysfs_root,
            dev_root=dev_root,
            allow_missing_vfio=False,
            iommu_dev_path=iommu_dev_path,
            vfio_mode=effective_mode,
        )
    except Exception as exc:  # noqa: BLE001
        return [f"live host VFIO discovery failed: {exc}"], []

    is_iommufd = any(c.vfio_mode == "iommufd" for c in live_chips)
    expected_control_container_path = "/dev/iommu" if is_iommufd else "/dev/vfio/vfio"
    live_container_resolved = str(vfio_container.resolve())
    live_by_host_resolved: Dict[str, Tuple[str, List[str], Optional[str]]] = {}
    live_devnums_by_container_path: Dict[str, str] = {}
    container_dn = _stat_char_devnum(vfio_container)
    if container_dn:
        live_devnums_by_container_path[expected_control_container_path] = container_dn

    live_chips_by_bdf = {c.pci_bdf: c for c in live_chips}
    live_units: Dict[str, List[DiscoveredChip]] = {}
    for chip in live_chips:
        live_units.setdefault(chip.iommu_group, []).append(chip)
    live_reserved_names: set[str] = {
        _single_chip_selector(u[0].pci_bdf)
        if len(u) == 1
        else _shared_group_selector(sorted(c.pci_bdf for c in u))
        for u in live_units.values()
    }
    spec_is_current_boot = _spec_matches_current_boot(
        spec,
        require_explicit_when_available=_spec_has_boot_scoped_annotations(spec),
    )
    spec_root_ann = spec.get("annotations")
    rec_boot_id = (
        spec_root_ann.get("freetpu.dev/boot-id").strip()
        if isinstance(spec_root_ann, dict)
        and isinstance(spec_root_ann.get("freetpu.dev/boot-id"), str)
        else ""
    )
    has_positive_boot_match = False
    if rec_boot_id:
        host_boot_id = _read_host_boot_id()
        if host_boot_id and rec_boot_id != host_boot_id:
            errors.append(
                f"stale CDI spec: recorded freetpu.dev/boot-id={rec_boot_id!r} "
                f"does not match host boot_id={host_boot_id!r}"
            )
        elif not host_boot_id:
            unverifiable.append(
                f"CDI spec records freetpu.dev/boot-id={rec_boot_id!r} which cannot be "
                "verified because host boot_id is unreadable"
            )
        else:
            has_positive_boot_match = True
    raw_spec_domains = _extract_observed_domain_bdfs_from_spec(spec)
    raw_spec_gens = _extract_observed_bdf_generations_from_spec(spec)
    raw_spec_gen_names = _extract_observed_generations_from_spec(spec)
    spec_observed_domains = (
        _ObservedDomainBdfs(
            {k: set(v) for k, v in raw_spec_domains.items()},
            tpu7x_two_fn=bool(getattr(raw_spec_domains, "tpu7x_two_fn", False)),
        )
        if has_positive_boot_match
        else _ObservedDomainBdfs()
    )
    if observed_domain_bdfs:
        for d_k, bdfs_s in observed_domain_bdfs.items():
            spec_observed_domains.setdefault(d_k, set()).update(bdfs_s)
    merged_live_observed = _merge_observed_domain_bdfs(
        spec_observed_domains,
        live_pci_inventory,
        preserve_tpu7x_two_fn=bool(getattr(observed_domain_bdfs, "tpu7x_two_fn", False)),
    )
    merged_live_observed_gens = dict(raw_spec_gens) if has_positive_boot_match else {}
    for inv_c in live_pci_inventory:
        merged_live_observed_gens[inv_c.pci_bdf] = inv_c.generation
    spec_gens_set: set[str] = set(raw_spec_gen_names) if has_positive_boot_match else set()
    if observed_generations:
        for g_tok in observed_generations:
            if isinstance(g_tok, str) and g_tok.strip():
                spec_gens_set.add(g_tok.strip())
    spec_generations: Optional[List[str]] = sorted(spec_gens_set) if spec_gens_set else None

    spec_observed_two_fn = bool(
        observed_tpu7x_two_fn
        or _spec_has_same_boot_hw_tpu7x_two_fn(
            spec, live_pci_inventory, merged_live_observed
        )
    )
    live_bridge_roots = _scan_pcie_bridge_roots(sysfs_root)
    if not has_positive_boot_match and any(c.generation == "tpu7x" for c in live_pci_inventory):
        fresh_domains = _merge_observed_domain_bdfs(
            observed_domain_bdfs,
            live_pci_inventory,
            preserve_tpu7x_two_fn=bool(getattr(observed_domain_bdfs, "tpu7x_two_fn", False)),
        )
        fresh_gens = {inv_c.pci_bdf: inv_c.generation for inv_c in live_pci_inventory}
        fresh_spec_gens = sorted({g for g in (observed_generations or ()) if g} | set(fresh_gens.values()))
        fresh_tpu7x = _resolve_tpu7x_pci_functions_per_chip(
            live_chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=live_pci_inventory,
            observed_domain_bdfs=fresh_domains,
            observed_bdf_generations=fresh_gens,
            spec_generations=fresh_spec_gens or None,
            bridge_bus_to_roots=live_bridge_roots,
            observed_tpu7x_two_fn=observed_tpu7x_two_fn,
        )
        raw_hist_domains = _merge_observed_domain_bdfs(
            raw_spec_domains,
            live_pci_inventory,
            preserve_tpu7x_two_fn=bool(getattr(observed_domain_bdfs, "tpu7x_two_fn", False)),
        )
        if observed_domain_bdfs:
            for d_k, bdfs_s in observed_domain_bdfs.items():
                raw_hist_domains.setdefault(d_k, set()).update(bdfs_s)
        raw_hist_gens = dict(raw_spec_gens)
        raw_hist_gens.update(fresh_gens)
        raw_hist_gen_names = sorted(set(raw_spec_gen_names) | set(fresh_spec_gens))
        hist_tpu7x = _resolve_tpu7x_pci_functions_per_chip(
            live_chips,
            chip_id_map=chip_id_map,
            host_pci_inventory=live_pci_inventory,
            observed_domain_bdfs=raw_hist_domains,
            observed_bdf_generations=raw_hist_gens,
            spec_generations=raw_hist_gen_names or None,
            bridge_bus_to_roots=live_bridge_roots,
            observed_tpu7x_two_fn=spec_observed_two_fn,
        )
        # Persisted layout history cannot promote 1-fn Ironwood to 2-fn unless a positive
        # kernel boot-id match confirms the spec was generated on this same boot.
        if hist_tpu7x != fresh_tpu7x:
            unverifiable.append(
                "CDI spec carries persisted Ironwood history changing tpu7x layout "
                "without a verifiable host boot_id"
            )
            merged_live_observed = fresh_domains
            merged_live_observed_gens = fresh_gens
            spec_generations = fresh_spec_gens or None
            spec_observed_two_fn = bool(observed_tpu7x_two_fn)
    live_per_chip_by_bdf = _resolve_pci_functions_per_chip(
        live_chips,
        chip_id_map=chip_id_map,
        host_pci_inventory=live_pci_inventory,
        observed_domain_bdfs=merged_live_observed,
        observed_bdf_generations=merged_live_observed_gens,
        spec_generations=spec_generations,
        bridge_bus_to_roots=live_bridge_roots,
        observed_tpu7x_two_fn=spec_observed_two_fn,
    )
    live_bdf_to_phys = _map_physical_chip_indices(
        live_chips,
        chip_id_map=chip_id_map,
        host_pci_inventory=live_pci_inventory,
        observed_domain_bdfs=merged_live_observed,
        expected_fns_by_bdf=live_per_chip_by_bdf,
        bridge_bus_to_roots=live_bridge_roots,
        observed_tpu7x_two_fn=spec_observed_two_fn,
    )
    inv_slot_counts: Dict[Tuple[str, str], int] = {}
    for c in live_pci_inventory:
        skey = (c.generation, c.pci_bdf.rsplit(".", 1)[0])
        inv_slot_counts[skey] = inv_slot_counts.get(skey, 0) + 1
    has_live_tpu7x = any(c.generation == "tpu7x" for c in live_pci_inventory)
    live_tpu7x_nomap_per_chip = (
        _resolve_tpu7x_pci_functions_per_chip(
            live_chips,
            chip_id_map=None,
            host_pci_inventory=live_pci_inventory,
            observed_domain_bdfs=merged_live_observed,
            observed_bdf_generations=merged_live_observed_gens,
            spec_generations=spec_generations,
            bridge_bus_to_roots=live_bridge_roots,
            observed_tpu7x_two_fn=spec_observed_two_fn,
        )
        if has_live_tpu7x
        else 2
    )
    host_nomap_per_by_bdf = _resolve_pci_functions_per_chip(
        live_pci_inventory,
        chip_id_map=None,
        host_pci_inventory=live_pci_inventory,
        observed_domain_bdfs=merged_live_observed,
        observed_bdf_generations=merged_live_observed_gens,
        spec_generations=spec_generations,
        bridge_bus_to_roots=live_bridge_roots,
        observed_tpu7x_two_fn=spec_observed_two_fn,
    )
    host_nomap_phys_by_bdf = _map_physical_chip_indices(
        live_pci_inventory,
        chip_id_map=None,
        host_pci_inventory=live_pci_inventory,
        observed_domain_bdfs=merged_live_observed,
        expected_fns_by_bdf=host_nomap_per_by_bdf,
        bridge_bus_to_roots=live_bridge_roots,
        observed_tpu7x_two_fn=spec_observed_two_fn,
    )
    inv_forced_packages: Dict[str, frozenset[str]] = {}
    host_forced_orphans: set[str] = set()
    host_forced_tpu7x_pair = False
    host_forced_tpu7x_orphan = False
    inv_nomap_by_phys: Dict[int, List[DiscoveredChip]] = {}
    for inv_c in live_pci_inventory:
        if inv_c.generation not in ("tpu7x", "v2-v3"):
            continue
        base_slot = inv_c.pci_bdf.rsplit(".", 1)[0]
        exp_inv_p = host_nomap_per_by_bdf.get(
            inv_c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(inv_c.generation, 1)
        )
        slot_inv_cnt = inv_slot_counts.get((inv_c.generation, base_slot), 0)
        if slot_inv_cnt > 2 or (exp_inv_p > 1 and slot_inv_cnt < exp_inv_p and not inv_c.pci_bdf.endswith(".0")):
            host_forced_orphans.add(inv_c.pci_bdf)
            if inv_c.generation == "tpu7x":
                host_forced_tpu7x_orphan = True
            continue
        inv_nomap_by_phys.setdefault(host_nomap_phys_by_bdf[inv_c.pci_bdf], []).append(inv_c)
    for inv_grp in inv_nomap_by_phys.values():
        rep_inv = inv_grp[0]
        exp_p = host_nomap_per_by_bdf.get(
            rep_inv.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(rep_inv.generation, 1)
        )
        if exp_p > 1 and len(inv_grp) == exp_p:
            pkg_bdfs = frozenset(x.pci_bdf for x in inv_grp)
            for x in inv_grp:
                inv_forced_packages[x.pci_bdf] = pkg_bdfs
            if rep_inv.generation == "tpu7x":
                host_forced_tpu7x_pair = True

    allowed_tpu7x_modes: set[int] = (
        {
            live_per_chip_by_bdf[c.pci_bdf]
            for c in live_pci_inventory
            if c.generation == "tpu7x"
        }
        if (
            chip_id_map is not None
            or live_tpu7x_nomap_per_chip == 2
            or host_forced_tpu7x_pair
            or host_forced_tpu7x_orphan
        )
        else ({1, 2} if has_live_tpu7x else set())
    )

    # Bucket factorizable free functions by `(generation, topology_domain)` and
    # record per-selector constraints (`scope_constraints`) so overlapping or
    # split-slot selectors cannot rely on contradictory hypothetical maps, even
    # across large multi-bucket hosts exceeding 4,096 naive global states.
    free_buckets: Dict[Tuple[str, Tuple[str, Optional[int], str]], List[str]] = {}
    if chip_id_map is None:
        for c in live_chips:
            if (
                c.generation in ("tpu7x", "v2-v3")
                and c.pci_bdf not in host_forced_orphans
                and c.pci_bdf not in inv_forced_packages
            ):
                free_buckets.setdefault(
                    (c.generation, _topology_domain_key(c)), []
                ).append(c.pci_bdf)

    mode1_allowed = bool(
        has_live_tpu7x
        and live_tpu7x_nomap_per_chip == 1
        and not host_forced_tpu7x_pair
        and not host_forced_tpu7x_orphan
    )
    if has_live_tpu7x and isinstance(spec_root_ann, dict):
        rec_root_src = spec_root_ann.get("freetpu.dev/tpu7x-layout-source")
        if (
            "freetpu.dev/tpu7x-layout-source" in spec_root_ann
            and rec_root_src not in ("hardware", "chip-id-map")
        ):
            errors.append(
                f"invalid root freetpu.dev/tpu7x-layout-source {rec_root_src!r} "
                "(expected 'hardware' or 'chip-id-map')"
            )
        if "freetpu.dev/tpu7x-pci-functions-per-chip" in spec_root_ann:
            rec_root_fns = spec_root_ann.get("freetpu.dev/tpu7x-pci-functions-per-chip")
            if rec_root_fns not in ("1", "2"):
                errors.append(
                    f"invalid root freetpu.dev/tpu7x-pci-functions-per-chip {rec_root_fns!r}"
                )
            else:
                if chip_id_map is None and rec_root_src == "chip-id-map":
                    exp_root_modes = {
                        str(m)
                        for m in allowed_tpu7x_modes
                        if (m != 1 or mode1_allowed)
                    }
                else:
                    exp_root_modes = {
                        str(live_per_chip_by_bdf[c.pci_bdf])
                        for c in live_pci_inventory
                        if c.generation == "tpu7x"
                    }
                if rec_root_fns not in exp_root_modes:
                    errors.append(
                        f"stale root freetpu.dev/tpu7x-pci-functions-per-chip {rec_root_fns!r} "
                        f"(host expects {sorted(exp_root_modes)!r})"
                    )
                else:
                    root_mode_int = int(rec_root_fns)
                    allowed_tpu7x_modes &= {root_mode_int}
                    if (
                        chip_id_map is None
                        and rec_root_src == "chip-id-map"
                        and root_mode_int != live_tpu7x_nomap_per_chip
                    ):
                        unverifiable.append(
                            f"root freetpu.dev/tpu7x-pci-functions-per-chip {rec_root_fns!r} "
                            "was generated with --chip-id-map and cannot be verified without that map"
                        )

    def _eval_scope_layout(
        scope_chips: Sequence[DiscoveredChip],
        layout_mode: Optional[int],
        partner_map: Dict[str, frozenset[str]],
    ) -> Tuple[int, int, Dict[Tuple[str, Optional[int], str], int]]:
        scope_bdfs = {c.pci_bdf for c in scope_chips}
        complete = 0
        incomplete = 0
        seen_pkgs: set[frozenset[str]] = set()
        dom_complete: Dict[Tuple[str, Optional[int], str], int] = {}
        for c in scope_chips:
            dkey = _topology_domain_key(c)
            if c.generation not in ("tpu7x", "v2-v3") or (
                c.generation == "tpu7x" and layout_mode == 1
            ):
                complete += 1
                dom_complete[dkey] = dom_complete.get(dkey, 0) + 1
                continue
            if c.pci_bdf in host_forced_orphans:
                incomplete += 1
                continue
            pkg = inv_forced_packages.get(c.pci_bdf)
            if pkg is None:
                pkg = partner_map.get(c.pci_bdf)
            if pkg is not None and pkg.issubset(scope_bdfs):
                if pkg not in seen_pkgs:
                    seen_pkgs.add(pkg)
                    complete += 1
                    dom_complete[dkey] = dom_complete.get(dkey, 0) + 1
            else:
                incomplete += 1
        return complete, incomplete, dom_complete

    scope_constraints: List[
        Tuple[
            frozenset[str],
            Callable[[Optional[int], Dict[str, frozenset[str]]], bool],
        ]
    ] = []

    def _add_scope_constraint(
        scope_chips: Sequence[DiscoveredChip],
        pred: Callable[[Optional[int], Dict[str, frozenset[str]]], bool],
    ) -> None:
        if chip_id_map is None:
            scope_constraints.append((frozenset(c.pci_bdf for c in scope_chips), pred))

    # Track explicit physical/logical visibility claims (`scope_bdfs`, `chips`, `devs`)
    # across selectors to reject provable ordinal contradictions without `--chip-id-map`.
    vis_claims: List[
        Tuple[
            str,
            frozenset[str],
            Optional[frozenset[int]],
            Optional[frozenset[int]],
        ]
    ] = []
    expected_slices_by_name: Dict[str, _TopologySlice] = {}
    expected_slices_by_bdfs: Dict[Tuple[str, ...], _TopologySlice] = {}
    for topo_slice in _compute_topology_slices(
        live_chips,
        live_bdf_to_phys,
        reserved_names=live_reserved_names,
        chip_id_map=chip_id_map,
        host_pci_inventory=live_pci_inventory,
        observed_domain_bdfs=merged_live_observed,
        bridge_bus_to_roots=live_bridge_roots,
        expected_fns_by_bdf=live_per_chip_by_bdf,
    ):
        expected_slices_by_bdfs[topo_slice.pci_bdfs] = topo_slice
        for alias in topo_slice.aliases:
            expected_slices_by_name[alias] = topo_slice
    groups_bdfs: Dict[str, List[str]] = {}
    groups_host: Dict[str, Path] = {}
    for chip in live_chips:
        groups_bdfs.setdefault(chip.vfio_container_path, []).append(chip.pci_bdf)
        groups_host.setdefault(chip.vfio_container_path, chip.vfio_host_path)

    for container_path, bdfs in groups_bdfs.items():
        bdfs.sort()
        host_p = groups_host[container_path]
        dn = _stat_char_devnum(host_p)
        if dn:
            live_devnums_by_container_path[container_path] = dn
        live_by_host_resolved[str(host_p.resolve())] = (container_path, bdfs, dn)

    # 1. Validate global containerEdits (applied to EVERY selector).
    global_edits = spec.get("containerEdits")
    _check_host_safe_container_edits(global_edits, "containerEdits", errors)
    global_nodes: List[Dict[str, Any]] = []
    if isinstance(global_edits, dict) and isinstance(global_edits.get("deviceNodes"), list):
        for n_idx, node in enumerate(global_edits["deviceNodes"]):
            nc = f"containerEdits.deviceNodes[{n_idx}]"
            if not isinstance(node, dict):
                errors.append(f"{nc}: must be an object")
                continue
            global_nodes.append(node)
            _check_host_safe_device_node_keys(node, nc, errors)
            eff_host = _resolve_effective_host_path(node)
            if not eff_host.exists():
                errors.append(f"{nc}: effective hostPath {eff_host} does not exist on host")
                continue
            if _stat_char_devnum(eff_host) is None:
                errors.append(
                    f"{nc}: effective hostPath {eff_host} is not a non-symlink character device"
                )
                continue
            resolved_host = str(eff_host.resolve())
            if (
                resolved_host != live_container_resolved
                or node.get("path") != expected_control_container_path
            ):
                errors.append(
                    f"{nc}: global deviceNode exposes unauthorized host device {eff_host} "
                    f"(expected only {vfio_container} mapped to {expected_control_container_path})"
                )

    # Check root recorded char devnums whenever host VFIO nodes are char devices.
    root_ann = spec.get("annotations") if isinstance(spec.get("annotations"), dict) else {}
    recorded_root_devnums = _parse_vfio_devnums_annotation(root_ann.get("freetpu.dev/vfio-devnums"))
    for cp, live_dn in live_devnums_by_container_path.items():
        if recorded_root_devnums.get(cp) != live_dn:
            errors.append(
                f"annotations[freetpu.dev/vfio-devnums]: stale or missing device number for {cp} "
                f"(spec recorded {recorded_root_devnums.get(cp)!r}, host has {live_dn!r})"
            )

    devices = spec.get("devices")
    if not isinstance(devices, list) or not devices:
        return errors + ["devices must be a non-empty list"], unverifiable

    # 2. Validate every device's effective containerEdits and deviceNodes (global + per-device).
    for idx, dev in enumerate(devices):
        if not isinstance(dev, dict):
            continue
        name = dev.get("name", f"devices[{idx}]")
        unknown_dev = sorted(set(dev.keys()) - _ALLOWED_DEVICE_ENTRY_KEYS)
        if unknown_dev:
            errors.append(f"device {name!r}: disallowed device keys in host-validated TPU spec: {unknown_dev}")
        edits = dev.get("containerEdits")
        _check_host_safe_container_edits(edits, f"device {name!r} containerEdits", errors)
        dev_nodes = (
            edits.get("deviceNodes")
            if isinstance(edits, dict) and isinstance(edits.get("deviceNodes"), list)
            else []
        )

        matched_group_paths: List[str] = []
        expected_live_bdfs: List[str] = []
        has_container_node = any(
            _stat_char_devnum(_resolve_effective_host_path(gn)) is not None
            and str(_resolve_effective_host_path(gn).resolve()) == live_container_resolved
            and gn.get("path") == expected_control_container_path
            for gn in global_nodes
            if _resolve_effective_host_path(gn).exists()
        )

        for n_idx, node in enumerate(dev_nodes):
            nc = f"device {name!r} deviceNodes[{n_idx}]"
            if not isinstance(node, dict):
                errors.append(f"{nc}: must be an object")
                continue
            _check_host_safe_device_node_keys(node, nc, errors)
            eff_host = _resolve_effective_host_path(node)
            if not eff_host.exists():
                errors.append(f"{nc}: effective hostPath {eff_host} does not exist on host")
                continue
            if _stat_char_devnum(eff_host) is None:
                errors.append(
                    f"{nc}: effective hostPath {eff_host} is not a non-symlink character device"
                )
                continue
            resolved_host = str(eff_host.resolve())
            if resolved_host == live_container_resolved:
                if node.get("path") != expected_control_container_path:
                    errors.append(
                        f"{nc}: VFIO container {eff_host} must map to {expected_control_container_path}, got {node.get('path')!r}"
                    )
                else:
                    has_container_node = True
                continue
            if resolved_host not in live_by_host_resolved:
                errors.append(
                    f"{nc}: effective hostPath {eff_host} is not a verified TPU-only VFIO group on this host"
                )
                continue
            live_cp, live_bdfs, _live_dn = live_by_host_resolved[resolved_host]
            if node.get("path") != live_cp:
                errors.append(
                    f"{nc}: container path {node.get('path')!r} does not match host VFIO node {live_cp!r} for {eff_host}"
                )
            matched_group_paths.append(live_cp)
            expected_live_bdfs.extend(live_bdfs)

        if not has_container_node:
            errors.append(f"device {name!r}: effective deviceNodes missing live VFIO container {vfio_container}")
        if not matched_group_paths:
            errors.append(f"device {name!r}: no verified host VFIO/iommufd deviceNodes to verify")
            continue

        expected_live_bdfs = sorted(set(expected_live_bdfs))
        touched_groups = {
            live_chips_by_bdf[b].iommu_group
            for b in expected_live_bdfs
            if b in live_chips_by_bdf
        }
        required_group_bdfs = sorted(
            c.pci_bdf for c in live_chips if c.iommu_group in touched_groups
        )
        if expected_live_bdfs != required_group_bdfs:
            errors.append(
                f"device {name!r}: partial IOMMU group allocation; exposes {expected_live_bdfs} "
                f"without full IOMMU group membership {required_group_bdfs}"
            )

        ann = dev.get("annotations") if isinstance(dev.get("annotations"), dict) else {}
        recorded_bdfs: List[str] = []
        if isinstance(ann.get("freetpu.dev/pci-bdf"), str) and ann["freetpu.dev/pci-bdf"].strip():
            recorded_bdfs = [ann["freetpu.dev/pci-bdf"].strip()]
        elif isinstance(ann.get("freetpu.dev/pci-bdfs"), str) and ann["freetpu.dev/pci-bdfs"].strip():
            recorded_bdfs = sorted(
                b.strip() for b in ann["freetpu.dev/pci-bdfs"].split(",") if b.strip()
            )
        else:
            errors.append(
                f"device {name!r}: missing freetpu.dev/pci-bdf(s) annotation required to verify VFIO group identity"
            )
            continue

        if recorded_bdfs != expected_live_bdfs:
            errors.append(
                f"device {name!r}: stale VFIO group identity for {','.join(matched_group_paths)} "
                f"(spec expects PCI BDF(s) {recorded_bdfs}, host currently exposes {expected_live_bdfs})"
            )

        def _check_topology_meta_annotations(
            sel_name: str,
            sel_ann: Dict[str, Any],
            sel_bdfs: Sequence[str],
        ) -> None:
            sel_live_chips = [
                live_chips_by_bdf[b]
                for b in sel_bdfs
                if b in live_chips_by_bdf
            ]
            sel_gens = {c.generation for c in sel_live_chips}
            if "freetpu.dev/vendor-id" in sel_ann:
                rec_vid = str(sel_ann.get("freetpu.dev/vendor-id") or "").strip().lower()
                live_vids = {c.vendor_id.lower() for c in sel_live_chips}
                if len(sel_live_chips) != 1 or rec_vid not in live_vids:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/vendor-id "
                        f"{sel_ann.get('freetpu.dev/vendor-id')!r} (host expects {sorted(live_vids)!r})"
                    )
            if "freetpu.dev/device-id" in sel_ann:
                rec_did = str(sel_ann.get("freetpu.dev/device-id") or "").strip().lower()
                live_dids = {c.device_id.lower() for c in sel_live_chips}
                if len(sel_live_chips) != 1 or rec_did not in live_dids:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/device-id "
                        f"{sel_ann.get('freetpu.dev/device-id')!r} (host expects {sorted(live_dids)!r})"
                    )
            if "freetpu.dev/generation" in sel_ann:
                rec_gen = str(sel_ann.get("freetpu.dev/generation") or "").strip()
                if len(sel_live_chips) != 1 or rec_gen != sel_live_chips[0].generation:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/generation "
                        f"{sel_ann.get('freetpu.dev/generation')!r} (host expects {sorted(sel_gens)!r})"
                    )
            if "freetpu.dev/generations" in sel_ann:
                rec_gens_set = {
                    g.strip()
                    for g in str(sel_ann.get("freetpu.dev/generations") or "").split(",")
                    if g.strip()
                }
                if not sel_gens or rec_gens_set != sel_gens:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/generations "
                        f"{sel_ann.get('freetpu.dev/generations')!r} (host expects {','.join(sorted(sel_gens))!r})"
                    )
            if len(sel_bdfs) == 1 and len(sel_live_chips) == 1:
                sc = sel_live_chips[0]
                sc_root = sc.pcie_root or _pcie_root_complex(sc.pci_bdf)
                if "freetpu.dev/iommu-group" in sel_ann and sel_ann.get("freetpu.dev/iommu-group") != sc.iommu_group:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/iommu-group "
                        f"{sel_ann.get('freetpu.dev/iommu-group')!r} (host expects {sc.iommu_group!r})"
                    )
                if "freetpu.dev/pcie-root" in sel_ann and sel_ann.get("freetpu.dev/pcie-root") != sc_root:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/pcie-root "
                        f"{sel_ann.get('freetpu.dev/pcie-root')!r} (host expects {sc_root!r})"
                    )
                if "freetpu.dev/driver" in sel_ann and sel_ann.get("freetpu.dev/driver") != sc.driver:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/driver "
                        f"{sel_ann.get('freetpu.dev/driver')!r} (host expects {sc.driver!r})"
                    )
                if "freetpu.dev/model" in sel_ann and sel_ann.get("freetpu.dev/model") != sc.model_name:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/model "
                        f"{sel_ann.get('freetpu.dev/model')!r} (host expects {sc.model_name!r})"
                    )
                if sc.numa_node is None and "freetpu.dev/numa-node" in sel_ann:
                    errors.append(
                        f"device {sel_name!r}: unexpected freetpu.dev/numa-node "
                        f"{sel_ann.get('freetpu.dev/numa-node')!r} when host sysfs reports no NUMA node"
                    )
                elif (
                    sc.numa_node is not None
                    and "freetpu.dev/numa-node" in sel_ann
                    and sel_ann.get("freetpu.dev/numa-node") != str(sc.numa_node)
                ):
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/numa-node "
                        f"{sel_ann.get('freetpu.dev/numa-node')!r} (host expects {str(sc.numa_node)!r})"
                    )
            if len(sel_gens) != 1:
                for mixed_k in (
                    "freetpu.dev/chiplets-per-pkg",
                    "freetpu.dev/hbm-gib-per-logical-device",
                ):
                    if mixed_k in sel_ann:
                        errors.append(
                            f"device {sel_name!r}: invalid {mixed_k}={sel_ann.get(mixed_k)!r} "
                            f"for mixed/non-uniform generations {sorted(sel_gens)}"
                        )
                return
            meta = tpu_topology_metadata(next(iter(sel_gens)))
            if "freetpu.dev/chiplets-per-pkg" in sel_ann:
                exp_cpp = str(meta["chiplets_per_pkg"])
                if sel_ann.get("freetpu.dev/chiplets-per-pkg") != exp_cpp:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/chiplets-per-pkg "
                        f"{sel_ann.get('freetpu.dev/chiplets-per-pkg')!r} (host expects {exp_cpp!r})"
                    )
            if "freetpu.dev/hbm-gib-per-logical-device" in sel_ann:
                exp_hbm = (
                    str(meta["hbm_gib_per_logical_device"])
                    if meta["hbm_gib_per_logical_device"] is not None
                    else None
                )
                if exp_hbm is None or sel_ann.get("freetpu.dev/hbm-gib-per-logical-device") != exp_hbm:
                    errors.append(
                        f"device {sel_name!r}: stale freetpu.dev/hbm-gib-per-logical-device "
                        f"{sel_ann.get('freetpu.dev/hbm-gib-per-logical-device')!r} "
                        f"(host expects {exp_hbm!r})"
                    )

        _ASCII_UINT_RE = re.compile(r"^[0-9]+$")

        def _parse_ascii_uint(raw_val: Any) -> Optional[int]:
            if (
                not isinstance(raw_val, str)
                or len(raw_val) > 5
                or not _ASCII_UINT_RE.match(raw_val)
            ):
                return None
            val = int(raw_val, 10)
            return val if 0 <= val <= 65535 else None

        def _collect_capacity_mismatches(
            sel_ann: Dict[str, Any],
            complete: int,
            incomplete: int,
            total_fns: int,
            scope_noun: str,
            *,
            require_capacity_complete: bool = True,
        ) -> List[str]:
            mismatches: List[str] = []
            if "freetpu.dev/chip-count" in sel_ann:
                rec_cc = _parse_ascii_uint(sel_ann.get("freetpu.dev/chip-count"))
                if rec_cc != complete:
                    mismatches.append(
                        f"stale freetpu.dev/chip-count {sel_ann.get('freetpu.dev/chip-count')!r} "
                        f"(live {scope_noun} has {complete} complete chip(s))"
                    )
            if "freetpu.dev/capacity-complete" in sel_ann:
                rec_cap = sel_ann.get("freetpu.dev/capacity-complete")
                if rec_cap not in ("true", "false"):
                    mismatches.append(
                        f"invalid freetpu.dev/capacity-complete {rec_cap!r} "
                        "(expected 'true' or 'false')"
                    )
                elif incomplete > 0 and rec_cap != "false":
                    mismatches.append(
                        f"live {scope_noun} has {incomplete} incomplete PCI endpoint(s) "
                        "not reflected in freetpu.dev/capacity-complete"
                    )
                elif incomplete == 0 and rec_cap != "true":
                    mismatches.append(
                        f"stale freetpu.dev/capacity-complete='false' on complete {scope_noun}"
                    )
            elif incomplete > 0 and require_capacity_complete:
                mismatches.append(
                    f"live {scope_noun} has {incomplete} incomplete PCI endpoint(s) "
                    "not reflected in freetpu.dev/capacity-complete"
                )
            if "freetpu.dev/incomplete-pci-functions" in sel_ann:
                rec_inc = _parse_ascii_uint(sel_ann.get("freetpu.dev/incomplete-pci-functions"))
                if rec_inc != incomplete:
                    mismatches.append(
                        f"stale freetpu.dev/incomplete-pci-functions "
                        f"{sel_ann.get('freetpu.dev/incomplete-pci-functions')!r} "
                        f"(live {scope_noun} has {incomplete})"
                    )
            if "freetpu.dev/pci-function-count" in sel_ann:
                rec_fn_cnt = _parse_ascii_uint(sel_ann.get("freetpu.dev/pci-function-count"))
                if rec_fn_cnt != total_fns:
                    mismatches.append(
                        f"stale freetpu.dev/pci-function-count {sel_ann.get('freetpu.dev/pci-function-count')!r} "
                        f"(live {scope_noun} exposes {total_fns} PCI function(s))"
                    )
            return mismatches

        def _feasible_paired_outcomes_with_modes(
            scope_chips: Sequence[DiscoveredChip],
            sel_ann: Optional[Dict[str, Any]],
            *,
            require_capacity_complete: bool = True,
            all_domain_gens: Optional[Sequence[str]] = None,
            missing_obs: bool = False,
        ) -> List[Tuple[int, int, Optional[int]]]:
            if not scope_chips:
                return []
            scope_bdfs = {c.pci_bdf for c in scope_chips}
            all_doms_set = {_topology_domain_key(c) for c in scope_chips}
            fixed_by_dom: Dict[Tuple[str, Optional[int], str], int] = {
                dk: 0 for dk in all_doms_set
            }
            forced_pair_by_dom: Dict[Tuple[str, Optional[int], str], int] = {
                dk: 0 for dk in all_doms_set
            }
            seen_forced_pkgs: set[frozenset[str]] = set()
            forced_orphans = 0
            has_tpu7x_in_scope = False
            forced_tpu7x_pair = False
            tpu7x_forced_orphan = False
            free_tpu7x_by_dom: Dict[Tuple[str, Optional[int], str], int] = {
                dk: 0 for dk in all_doms_set
            }
            free_legacy_by_dom: Dict[Tuple[str, Optional[int], str], int] = {
                dk: 0 for dk in all_doms_set
            }

            for c in scope_chips:
                dkey = _topology_domain_key(c)
                if c.generation == "tpu7x":
                    has_tpu7x_in_scope = True
                if c.generation not in ("tpu7x", "v2-v3"):
                    fixed_by_dom[dkey] += 1
                    continue
                if c.pci_bdf in host_forced_orphans:
                    forced_orphans += 1
                    if c.generation == "tpu7x":
                        tpu7x_forced_orphan = True
                    continue
                forced_pkg = inv_forced_packages.get(c.pci_bdf)
                if forced_pkg is not None:
                    if forced_pkg.issubset(scope_bdfs):
                        if forced_pkg not in seen_forced_pkgs:
                            seen_forced_pkgs.add(forced_pkg)
                            forced_pair_by_dom[dkey] += 1
                            if c.generation == "tpu7x":
                                forced_tpu7x_pair = True
                    else:
                        forced_orphans += 1
                        if c.generation == "tpu7x":
                            tpu7x_forced_orphan = True
                    continue
                if c.generation == "tpu7x":
                    free_tpu7x_by_dom[dkey] += 1
                else:
                    free_legacy_by_dom[dkey] += 1

            tpu7x_one_fn_feasible = bool(
                has_tpu7x_in_scope
                and live_tpu7x_nomap_per_chip == 1
                and not host_forced_tpu7x_pair
                and not host_forced_tpu7x_orphan
                and not forced_tpu7x_pair
                and not tpu7x_forced_orphan
            )

            def _combine_outcomes(tpu7x_mode: Optional[int]) -> set[Tuple[int, int, Optional[int]]]:
                if all_domain_gens is None:
                    dom_states: set[Tuple[int, int]] = {(0, 0)}
                    for dk in sorted(all_doms_set):
                        base_c = fixed_by_dom[dk] + forced_pair_by_dom[dk]
                        f_leg = free_legacy_by_dom[dk]
                        f_t7x = free_tpu7x_by_dom[dk]
                        per_dom_pairs: set[Tuple[int, int]] = set()
                        t7x_opts = (
                            [(f_t7x, 0)]
                            if tpu7x_mode == 1
                            else [
                                (tp, f_t7x - 2 * tp)
                                for tp in range(f_t7x // 2 + 1)
                            ]
                        )
                        for lp in range(f_leg // 2 + 1):
                            li = f_leg - 2 * lp
                            for tc, ti in t7x_opts:
                                per_dom_pairs.add((base_c + tc + lp, ti + li))
                        nxt: set[Tuple[int, int]] = set()
                        for dc, di in per_dom_pairs:
                            for ac, ai in dom_states:
                                nxt.add((ac + dc, ai + di))
                        dom_states = nxt
                    return {(cc, forced_orphans + ci, tpu7x_mode) for cc, ci in dom_states}

                # When `all_domain_gens` is supplied, retain exact sorted per-domain
                # complete chip counts so cross-root split checks apply per layout.
                full_states: set[Tuple[int, int, Tuple[int, ...]]] = {(0, 0, ())}
                for dk in sorted(all_doms_set):
                    base_c = fixed_by_dom[dk] + forced_pair_by_dom[dk]
                    f_leg = free_legacy_by_dom[dk]
                    f_t7x = free_tpu7x_by_dom[dk]
                    per_dom_pairs = set()
                    t7x_opts = (
                        [(f_t7x, 0)]
                        if tpu7x_mode == 1
                        else [(tp, f_t7x - 2 * tp) for tp in range(f_t7x // 2 + 1)]
                    )
                    for lp in range(f_leg // 2 + 1):
                        li = f_leg - 2 * lp
                        for tc, ti in t7x_opts:
                            per_dom_pairs.add((base_c + tc + lp, ti + li))
                    nxt_full: set[Tuple[int, int, Tuple[int, ...]]] = set()
                    for dc, di in per_dom_pairs:
                        for ac, ai, d_tup in full_states:
                            nd = tuple(sorted(d_tup + (dc,))) if dc > 0 else d_tup
                            nxt_full.add((ac + dc, ai + di, nd))
                    full_states = nxt_full
                return {
                    (cc, forced_orphans + ci, tpu7x_mode)
                    for cc, ci, d_tup in full_states
                    if forced_orphans + ci == 0
                    and (cc < 2 or not missing_obs)
                    and _is_supported_all_domain_counts(cc, list(d_tup), all_domain_gens)
                }

            raw_with_modes: set[Tuple[int, int, Optional[int]]] = set()
            if not has_tpu7x_in_scope:
                raw_with_modes |= _combine_outcomes(None)
            else:
                raw_with_modes |= _combine_outcomes(2)
                if tpu7x_one_fn_feasible:
                    raw_with_modes |= _combine_outcomes(1)

            full_outcomes = sorted(raw_with_modes, reverse=True)
            if sel_ann is None:
                return full_outcomes
            return [
                (cc, ci, md)
                for cc, ci, md in full_outcomes
                if not _collect_capacity_mismatches(
                    sel_ann,
                    cc,
                    ci,
                    len(scope_chips),
                    "scope",
                    require_capacity_complete=require_capacity_complete,
                )
            ]

        def _feasible_paired_outcomes(
            scope_chips: Sequence[DiscoveredChip],
            sel_ann: Optional[Dict[str, Any]],
            *,
            require_capacity_complete: bool = True,
        ) -> List[Tuple[int, int]]:
            return sorted(
                {
                    (cc, ci)
                    for cc, ci, _md in _feasible_paired_outcomes_with_modes(
                        scope_chips,
                        sel_ann,
                        require_capacity_complete=require_capacity_complete,
                    )
                },
                reverse=True,
            )

        def _collect_effective_env_keys(keys: Sequence[str]) -> Dict[str, str]:
            out_env: Dict[str, str] = {}
            for env_src in (
                global_edits.get("env") if isinstance(global_edits, dict) else None,
                edits.get("env") if isinstance(edits, dict) else None,
            ):
                if isinstance(env_src, list):
                    for entry in env_src:
                        if isinstance(entry, str) and "=" in entry:
                            ek, ev = entry.split("=", 1)
                            if ek in keys:
                                out_env[ek] = ev
            return out_env

        _topo_env_keys = ("TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE", "TPU_SKIP_MDS_QUERY")
        _composable_forbidden_env_keys = _topo_env_keys + ("TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES")
        _mds_companions = ("TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE")

        def _topo_env_matches(inj: Dict[str, str], exp: Dict[str, str]) -> bool:
            if any(exp.get(ek) is None or ev != exp.get(ek) for ek, ev in inj.items()):
                return False
            if inj.get("TPU_SKIP_MDS_QUERY") == "true":
                if any(
                    ck not in inj or exp.get(ck) is None or inj[ck] != exp[ck]
                    for ck in _mds_companions
                ):
                    return False
            return True

        def _collect_topo_env_mismatches(
            inj: Dict[str, str],
            exp: Dict[str, str],
            exp_label: str,
        ) -> List[str]:
            mismatches: List[str] = []
            for ek, ev in inj.items():
                exp_v = exp.get(ek)
                if exp_v is None or ev != exp_v:
                    mismatches.append(f"stale injected {ek}={ev!r} ({exp_label} {exp_v!r})")
            if inj.get("TPU_SKIP_MDS_QUERY") == "true":
                for ck in _mds_companions:
                    if ck not in inj:
                        mismatches.append(
                            f"injected TPU_SKIP_MDS_QUERY='true' requires companion {ck}={exp.get(ck)!r}"
                        )
            return mismatches

        if isinstance(name, str):
            _check_topology_meta_annotations(name, ann, expected_live_bdfs)
            if name.startswith("pci-"):
                for ek, ev in _collect_effective_env_keys(_composable_forbidden_env_keys).items():
                    errors.append(
                        f"device {name!r}: composable PCI selector must not inject {ek}={ev!r}"
                    )
                if len(expected_live_bdfs) != 1 or name != _single_chip_selector(expected_live_bdfs[0]):
                    expected_sel = (
                        _single_chip_selector(expected_live_bdfs[0])
                        if len(expected_live_bdfs) == 1
                        else _shared_group_selector(expected_live_bdfs)
                    )
                    errors.append(
                        f"device {name!r}: PCI selector name does not match verified VFIO group "
                        f"membership {expected_live_bdfs} (expected selector {expected_sel!r})"
                    )
                elif expected_live_bdfs[0] in live_chips_by_bdf:
                    single_live = live_chips_by_bdf[expected_live_bdfs[0]]
                    exp_per_chip = live_per_chip_by_bdf.get(
                        single_live.pci_bdf,
                        _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(single_live.generation, 1),
                    )
                    exp_unit_label = "single-chiplet" if exp_per_chip > 1 else "single-chip"
                    rec_unit = ann.get("freetpu.dev/allocation-unit")
                    live_tpu7x_count = sum(
                        1 for c in live_pci_inventory if c.generation == "tpu7x"
                    )
                    forced_tpu7x_two_fn = single_live.generation == "tpu7x" and (
                        single_live.device_id == "0x0076"
                        or not single_live.pci_bdf.endswith(".0")
                        or live_tpu7x_count > 4
                        or host_forced_tpu7x_pair
                        or host_forced_tpu7x_orphan
                        or (chip_id_map is None and exp_per_chip == 2)
                    )
                    sgl_complete, sgl_inc = _count_complete_chips(
                        [single_live],
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    baseline_mode: Optional[int] = (
                        (2 if exp_per_chip > 1 else 1)
                        if single_live.generation == "tpu7x"
                        else None
                    )
                    baseline_state = (exp_unit_label, sgl_complete, sgl_inc, baseline_mode)
                    cand_sgl_states = [baseline_state]
                    if (
                        chip_id_map is None
                        and ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                        and single_live.generation == "tpu7x"
                        and not forced_tpu7x_two_fn
                    ):
                        cand_sgl_states = [("single-chip", 1, 0, 1), ("single-chiplet", 0, 1, 2)]

                    matching_sgl_states = [
                        st
                        for st in cand_sgl_states
                        if (rec_unit is None or rec_unit == st[0])
                        and not _collect_capacity_mismatches(
                            ann,
                            st[1],
                            st[2],
                            1,
                            "device",
                            require_capacity_complete=False,
                        )
                    ]
                    if matching_sgl_states:
                        if has_live_tpu7x and single_live.generation == "tpu7x":
                            allowed_tpu7x_modes &= {
                                st[3] for st in matching_sgl_states if st[3] is not None
                            }
                        def _pci_pred(
                            lm: Optional[int],
                            _pm: Dict[str, frozenset[str]],
                            *,
                            _sgl: DiscoveredChip = single_live,
                            _ann: Dict[str, Any] = ann,
                            _rec_unit: Optional[str] = rec_unit,
                            _exp_p: int = exp_per_chip,
                        ) -> bool:
                            if _sgl.generation == "tpu7x":
                                eff_p = lm if lm is not None else 2
                            else:
                                eff_p = _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(
                                    _sgl.generation, 1
                                )
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and eff_p != _exp_p
                            ):
                                return False
                            eff_u = "single-chiplet" if eff_p > 1 else "single-chip"
                            if _rec_unit is not None and _rec_unit != eff_u:
                                return False
                            s_c, s_i = (0, 1) if eff_p > 1 else (1, 0)
                            return not _collect_capacity_mismatches(
                                _ann, s_c, s_i, 1, "device", require_capacity_complete=False
                            )

                        _add_scope_constraint([single_live], _pci_pred)
                        if baseline_state not in matching_sgl_states:
                            unverifiable.append(
                                f"device {name!r}: map-dependent allocation-unit/capacity "
                                "cannot be verified without --chip-id-map"
                            )
                    else:
                        if has_live_tpu7x and single_live.generation == "tpu7x":
                            allowed_tpu7x_modes.clear()
                        if rec_unit is not None and rec_unit != exp_unit_label:
                            errors.append(
                                f"device {name!r}: stale freetpu.dev/allocation-unit {rec_unit!r} "
                                f"(host expects {exp_unit_label!r})"
                            )
                        for s_err in _collect_capacity_mismatches(
                            ann,
                            sgl_complete,
                            sgl_inc,
                            1,
                            "device",
                            require_capacity_complete=False,
                        ):
                            errors.append(f"device {name!r}: {s_err}")
            elif name.startswith("group-pci-"):
                for ek, ev in _collect_effective_env_keys(_composable_forbidden_env_keys).items():
                    errors.append(
                        f"device {name!r}: composable PCI selector must not inject {ek}={ev!r}"
                    )
                expected_sel = _shared_group_selector(expected_live_bdfs)
                if name != expected_sel:
                    errors.append(
                        f"device {name!r}: shared-group PCI selector name does not match verified "
                        f"VFIO group membership {expected_live_bdfs} (expected selector {expected_sel!r})"
                    )
                elif all(b in live_chips_by_bdf for b in expected_live_bdfs):
                    grp_live_chips = [live_chips_by_bdf[b] for b in expected_live_bdfs]
                    grp_complete, grp_incomplete = _count_complete_chips(
                        grp_live_chips,
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    grp_mismatches = _collect_capacity_mismatches(
                        ann, grp_complete, grp_incomplete, len(grp_live_chips), "group"
                    )
                    grp_modes_with = _feasible_paired_outcomes_with_modes(grp_live_chips, ann)
                    if grp_mismatches:
                        if (
                            chip_id_map is None
                            and ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                            and grp_modes_with
                        ):
                            if has_live_tpu7x and any(c.generation == "tpu7x" for c in grp_live_chips):
                                allowed_tpu7x_modes &= {
                                    md for _cc, _ci, md in grp_modes_with if md is not None
                                }
                            def _grp_pred(
                                lm: Optional[int],
                                pm: Dict[str, frozenset[str]],
                                *,
                                _grp: List[DiscoveredChip] = list(grp_live_chips),
                                _ann: Dict[str, Any] = ann,
                            ) -> bool:
                                cc, ci, _dom = _eval_scope_layout(_grp, lm, pm)
                                return not _collect_capacity_mismatches(
                                    _ann, cc, ci, len(_grp), "group"
                                )

                            _add_scope_constraint(grp_live_chips, _grp_pred)
                            unverifiable.append(
                                f"device {name!r}: map-dependent shared-group chip pairing "
                                "cannot be verified without --chip-id-map"
                            )
                        else:
                            for g_err in grp_mismatches:
                                errors.append(f"device {name!r}: {g_err}")
                    else:
                        if has_live_tpu7x and any(c.generation == "tpu7x" for c in grp_live_chips):
                            grp_md = {md for _cc, _ci, md in grp_modes_with if md is not None}
                            if grp_md:
                                allowed_tpu7x_modes &= grp_md

                        def _grp_direct_pred(
                            lm: Optional[int],
                            pm: Dict[str, frozenset[str]],
                            *,
                            _grp: List[DiscoveredChip] = list(grp_live_chips),
                            _ann: Dict[str, Any] = ann,
                        ) -> bool:
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and any(c.generation == "tpu7x" for c in _grp)
                                and lm != live_tpu7x_nomap_per_chip
                            ):
                                return False
                            cc, ci, _dom = _eval_scope_layout(_grp, lm, pm)
                            return not _collect_capacity_mismatches(
                                _ann, cc, ci, len(_grp), "group"
                            )

                        _add_scope_constraint(grp_live_chips, _grp_direct_pred)
            elif name.startswith("numa") or name.startswith("pcie") or _RANGE_SLICE_RE.match(name):
                sl_live_chips: List[DiscoveredChip] = []
                sl_modes_with: List[Tuple[int, int, Optional[int]]] = []
                if all(b in live_chips_by_bdf for b in expected_live_bdfs):
                    sl_live_chips = [live_chips_by_bdf[b] for b in expected_live_bdfs]
                    sl_complete, sl_inc = _count_complete_chips(
                        sl_live_chips,
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    sl_mismatches = _collect_capacity_mismatches(
                        ann, sl_complete, sl_inc, len(sl_live_chips), "slice"
                    )
                    sl_modes_with = _feasible_paired_outcomes_with_modes(sl_live_chips, ann)
                    sl_map_fallback_ok = bool(
                        chip_id_map is None
                        and ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                        and sl_modes_with
                    )
                    if sl_mismatches and not sl_map_fallback_ok:
                        for sl_err in sl_mismatches:
                            errors.append(f"device {name!r}: {sl_err}")
                    else:
                        if has_live_tpu7x and any(c.generation == "tpu7x" for c in sl_live_chips):
                            sl_md = {md for _cc, _ci, md in sl_modes_with if md is not None}
                            if sl_md:
                                allowed_tpu7x_modes &= sl_md
                        def _sl_cap_pred(
                            lm: Optional[int],
                            pm: Dict[str, frozenset[str]],
                            *,
                            _sl: List[DiscoveredChip] = list(sl_live_chips),
                            _ann: Dict[str, Any] = ann,
                        ) -> bool:
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and any(c.generation == "tpu7x" for c in _sl)
                                and lm != live_tpu7x_nomap_per_chip
                            ):
                                return False
                            cc, ci, _dom = _eval_scope_layout(_sl, lm, pm)
                            return not _collect_capacity_mismatches(
                                _ann, cc, ci, len(_sl), "slice"
                            )

                        _add_scope_constraint(sl_live_chips, _sl_cap_pred)
                slice_domains = {
                    _topology_domain_key(live_chips_by_bdf[b])
                    for b in expected_live_bdfs
                    if b in live_chips_by_bdf
                }
                if len(slice_domains) > 1:
                    errors.append(
                        f"device {name!r}: sub-host slice crosses NUMA / PCIe root complex boundaries ({expected_live_bdfs})"
                    )
                expected_slice = expected_slices_by_name.get(name)
                check_slice = expected_slice
                range_match = _RANGE_SLICE_RE.match(name)
                live_slice_for_bdfs = (
                    expected_slices_by_bdfs.get(tuple(expected_live_bdfs))
                    if range_match is not None
                    else None
                )
                range_width_matches = False
                if range_match is not None and live_slice_for_bdfs is not None:
                    r_parts = name.split("-", 1)
                    start_idx = _parse_ascii_uint(r_parts[0])
                    end_idx = _parse_ascii_uint(r_parts[1])
                    range_width_matches = (
                        start_idx is not None
                        and end_idx is not None
                        and end_idx >= start_idx
                        and (end_idx - start_idx + 1)
                        == len(live_slice_for_bdfs.physical_indices)
                    )
                uses_explicit_chip_map = ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                unpaired_domain_check: Optional[Tuple[Optional[int], str]] = None
                if expected_slice is None:
                    # When a map-dependent slice (`freetpu.dev/chip-id-source=chip-id-map`)
                    # is validated WITHOUT `--chip-id-map`, `_compute_topology_slices` may
                    # withhold it either because (a) separate-slot multi-function chips need
                    # `--chip-id-map` for pairing, or (b) non-contiguous sysfs `chip_id`s
                    # (e.g. `8,9,12,13`) require `--chip-id-map` to verify slice topology.
                    # Verify all hardware/PCI/VFIO/domain/bounds invariants independently;
                    # if everything matches the intact live domain, classify as `unverifiable`
                    # rather than confirmed drift so healthy specs are preserved.
                    unpaired_map_match = False
                    if (
                        chip_id_map is None
                        and (
                            live_slice_for_bdfs is None
                            or (not range_width_matches and uses_explicit_chip_map)
                        )
                        and len(slice_domains) == 1
                        and expected_live_bdfs
                        and all(b in live_chips_by_bdf for b in expected_live_bdfs)
                        and uses_explicit_chip_map
                    ):
                        slice_live_chips = [live_chips_by_bdf[b] for b in expected_live_bdfs]
                        domain_key = next(iter(slice_domains))
                        domain_inv_bdfs = {
                            c.pci_bdf
                            for c in live_pci_inventory
                            if _topology_domain_key(c) == domain_key
                        }
                        domain_expected_bdfs = sorted(
                            domain_inv_bdfs | merged_live_observed.get(domain_key, set())
                        )
                        live_group_to_domains: Dict[str, set[Tuple[str, Optional[int], str]]] = {}
                        for inv_c in live_pci_inventory:
                            live_group_to_domains.setdefault(inv_c.iommu_group, set()).add(
                                _topology_domain_key(inv_c)
                            )
                        splits_iommu = any(
                            len(live_group_to_domains.get(c.iommu_group, set())) > 1
                            for c in slice_live_chips
                        )
                        slice_per_chip_set = {
                            live_per_chip_by_bdf.get(
                                c.pci_bdf, _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
                            )
                            for c in slice_live_chips
                        }
                        slice_gens_live: List[str] = []
                        for c in slice_live_chips:
                            if c.generation not in slice_gens_live:
                                slice_gens_live.append(c.generation)
                        base_per_chip_set = (
                            slice_per_chip_set if len(slice_per_chip_set) == 1 else set()
                        )
                        cand_per_chips = sorted(base_per_chip_set)
                        if (
                            base_per_chip_set == {1}
                            and slice_gens_live == ["tpu7x"]
                            and live_tpu7x_nomap_per_chip == 1
                            and not host_forced_tpu7x_pair
                            and not host_forced_tpu7x_orphan
                        ):
                            cand_per_chips = [1, 2]
                        slice_is_nomap_complete = _has_complete_chip_functions(
                            slice_live_chips,
                            live_bdf_to_phys,
                            expected_fns_by_bdf=live_per_chip_by_bdf,
                        )
                        live_slice_vis_nomap = _resolve_verified_visibility_ordinals(
                            slice_live_chips,
                            live_chips,
                            live_bdf_to_phys,
                            chip_id_map=None,
                            host_pci_inventory=live_pci_inventory,
                            expected_fns_by_bdf=live_per_chip_by_bdf,
                            observed_domain_bdfs=merged_live_observed,
                        )
                        needs_map_noncontig = bool(
                            live_slice_vis_nomap is not None
                            and live_slice_vis_nomap[0]
                            != list(
                                range(
                                    live_slice_vis_nomap[0][0],
                                    live_slice_vis_nomap[0][0] + len(live_slice_vis_nomap[0]),
                                )
                            )
                        )
                        valid_unpaired_states: set[Tuple[int, Optional[int]]] = set()
                        if (
                            expected_live_bdfs == domain_expected_bdfs
                            and not splits_iommu
                            and cand_per_chips
                        ):
                            sl_feas = sl_modes_with or _feasible_paired_outcomes_with_modes(
                                slice_live_chips, ann
                            )
                            for per_chip in cand_per_chips:
                                needs_map_p = (
                                    per_chip > 1
                                    and (not slice_is_nomap_complete or per_chip not in slice_per_chip_set)
                                ) or (
                                    per_chip in slice_per_chip_set and needs_map_noncontig
                                )
                                if not needs_map_p or len(slice_live_chips) % per_chip != 0:
                                    continue
                                inferred_chips = len(slice_live_chips) // per_chip
                                if not any(
                                    cc == inferred_chips
                                    and ci == 0
                                    and (md is None or md == per_chip)
                                    for cc, ci, md in sl_feas
                                ):
                                    continue
                                if not _is_supported_single_host_chip_count(
                                    inferred_chips, slice_gens_live, subhost_slice=True
                                ):
                                    continue
                                dom_numa = domain_key[1]
                                dom_root = domain_key[2]
                                dom_root_token = _pci_bdf_token(dom_root)
                                expected_hw_name = (
                                    f"numa{dom_numa}-pcie-{dom_root_token}-{inferred_chips}"
                                    if dom_numa is not None
                                    else f"pcie-{dom_root_token}-{inferred_chips}"
                                )
                                name_matches = name == expected_hw_name
                                if not name_matches and range_match is not None:
                                    r_parts = name.split("-", 1)
                                    start_idx = _parse_ascii_uint(r_parts[0])
                                    end_idx = _parse_ascii_uint(r_parts[1])
                                    name_matches = (
                                        start_idx is not None
                                        and end_idx is not None
                                        and end_idx >= start_idx
                                        and (end_idx - start_idx + 1) == inferred_chips
                                    )
                                chip_count_ok = (
                                    "freetpu.dev/chip-count" not in ann
                                    or _parse_ascii_uint(ann.get("freetpu.dev/chip-count"))
                                    == inferred_chips
                                )
                                exp_slice_topo = dict(
                                    kv.split("=", 1)
                                    for kv in _build_device_env(
                                        inferred_chips,
                                        slice_gens_live,
                                        single_host_env=True,
                                        include_bounds_env=True,
                                        verified_visibility=None,
                                        omit_visible_env=True,
                                    )
                                    if "=" in kv
                                )
                                topo_env_ok = True
                                for env_src in (
                                    global_edits.get("env") if isinstance(global_edits, dict) else None,
                                    edits.get("env") if isinstance(edits, dict) else None,
                                ):
                                    if isinstance(env_src, list):
                                        for entry in env_src:
                                            if isinstance(entry, str) and "=" in entry:
                                                ek, ev = entry.split("=", 1)
                                                if ek in ("TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE", "TPU_SKIP_MDS_QUERY"):
                                                    if ev != exp_slice_topo.get(ek):
                                                        topo_env_ok = False
                                if name_matches and chip_count_ok and topo_env_ok:
                                    valid_unpaired_states.add(
                                        (
                                            inferred_chips,
                                            per_chip if "tpu7x" in slice_gens_live else None,
                                        )
                                    )
                                    unpaired_domain_check = (dom_numa, dom_root)
                            if valid_unpaired_states:
                                unpaired_map_match = True
                                if has_live_tpu7x and "tpu7x" in slice_gens_live:
                                    allowed_tpu7x_modes &= {
                                        st_md
                                        for _st_cc, st_md in valid_unpaired_states
                                        if st_md is not None
                                    }

                                def _unp_pred(
                                    lm: Optional[int],
                                    pm: Dict[str, frozenset[str]],
                                    *,
                                    _sl: List[DiscoveredChip] = list(slice_live_chips),
                                    _valid: frozenset[Tuple[int, Optional[int]]] = frozenset(
                                        valid_unpaired_states
                                    ),
                                    _has_t7x: bool = "tpu7x" in slice_gens_live,
                                ) -> bool:
                                    cc, ci, _dom = _eval_scope_layout(_sl, lm, pm)
                                    eff_md = lm if _has_t7x else None
                                    return ci == 0 and (cc, eff_md) in _valid

                                _add_scope_constraint(slice_live_chips, _unp_pred)

                    if (
                        range_width_matches
                        and chip_id_map is None
                        and live_slice_for_bdfs is not None
                        and uses_explicit_chip_map
                    ):
                        unverifiable.append(
                            f"device {name!r}: numeric range alias was generated with "
                            "--chip-id-map and cannot be verified without that map "
                            "(underlying VFIO/PCI topology still matches live host)"
                        )
                        check_slice = live_slice_for_bdfs
                    elif unpaired_map_match:
                        unverifiable.append(
                            f"device {name!r}: map-dependent slice topology/pairing cannot be "
                            "verified without --chip-id-map (underlying VFIO/PCI topology and "
                            "domain still match live host)"
                        )
                    else:
                        errors.append(
                            f"device {name!r}: slice alias does not match any live host topology slice "
                            f"(live aliases: {sorted(expected_slices_by_name)})"
                        )
                elif expected_live_bdfs != list(expected_slice.pci_bdfs):
                    if (
                        range_width_matches
                        and chip_id_map is None
                        and live_slice_for_bdfs is not None
                        and uses_explicit_chip_map
                    ):
                        unverifiable.append(
                            f"device {name!r}: numeric range alias was generated with --chip-id-map "
                            "and cannot be verified without that map (underlying VFIO/PCI topology "
                            "still matches live host)"
                        )
                        check_slice = live_slice_for_bdfs
                    else:
                        errors.append(
                            f"device {name!r}: slice alias PCI membership {expected_live_bdfs} does not "
                            f"match live host topology for {name!r} ({list(expected_slice.pci_bdfs)})"
                        )
                        check_slice = None

                expected_dom_numa: Optional[int] = None
                expected_dom_root: Optional[str] = None
                if check_slice is not None:
                    expected_dom_numa = check_slice.numa_node
                    expected_dom_root = check_slice.pcie_root
                elif unpaired_domain_check is not None:
                    expected_dom_numa, expected_dom_root = unpaired_domain_check

                if expected_dom_root is not None:
                    if (
                        "freetpu.dev/pcie-root" in ann
                        and ann.get("freetpu.dev/pcie-root") != expected_dom_root
                    ):
                        errors.append(
                            f"device {name!r}: stale freetpu.dev/pcie-root "
                            f"{ann.get('freetpu.dev/pcie-root')!r} (host has {expected_dom_root!r})"
                        )
                    if expected_dom_numa is None and "freetpu.dev/numa-node" in ann:
                        errors.append(
                            f"device {name!r}: unexpected freetpu.dev/numa-node "
                            f"{ann.get('freetpu.dev/numa-node')!r} when host sysfs reports no NUMA node"
                        )
                    elif (
                        expected_dom_numa is not None
                        and "freetpu.dev/numa-node" in ann
                        and ann.get("freetpu.dev/numa-node") != str(expected_dom_numa)
                    ):
                        errors.append(
                            f"device {name!r}: stale freetpu.dev/numa-node "
                            f"{ann.get('freetpu.dev/numa-node')!r} (host has {str(expected_dom_numa)!r})"
                        )
                if check_slice is not None:
                    if (
                        "freetpu.dev/chip-count" in ann
                        and ann.get("freetpu.dev/chip-count") != str(len(check_slice.physical_indices))
                    ):
                        errors.append(
                            f"device {name!r}: stale freetpu.dev/chip-count "
                            f"{ann.get('freetpu.dev/chip-count')!r} (host slice has "
                            f"{len(check_slice.physical_indices)})"
                        )
                    slice_expected_topo = dict(
                        kv.split("=", 1)
                        for kv in _build_device_env(
                            len(check_slice.physical_indices),
                            check_slice.generations,
                            single_host_env=True,
                            include_bounds_env=True,
                            verified_visibility=None,
                            omit_visible_env=True,
                        )
                        if "=" in kv
                    )
                    slice_injected_topo = _collect_effective_env_keys(_topo_env_keys)
                    for sl_topo_err in _collect_topo_env_mismatches(
                        slice_injected_topo, slice_expected_topo, "live host slice expects"
                    ):
                        errors.append(f"device {name!r}: {sl_topo_err}")
            elif name == "all":
                all_pci_bdfs = sorted(c.pci_bdf for c in live_pci_inventory)
                if expected_live_bdfs != all_pci_bdfs:
                    errors.append(
                        f"device 'all': exposed VFIO groups {expected_live_bdfs} do not match "
                        f"all live host TPU PCI devices {all_pci_bdfs}"
                    )
                else:
                    # Revalidate recorded chip capacity and injected topology overrides
                    # (e.g. `TPU_CHIPS_PER_HOST_BOUNDS`, `TPU_ACCELERATOR_TYPE`,
                    # `TPU_SKIP_MDS_QUERY`) on `all` even when `--omit-visible-env`
                    # omitted `TPU_VISIBLE_CHIPS`/`TPU_VISIBLE_DEVICES`.
                    live_all_gens: List[str] = []
                    for c in live_chips:
                        if c.generation not in live_all_gens:
                            live_all_gens.append(c.generation)
                    live_all_complete, live_all_incomplete = _count_complete_chips(
                        live_chips,
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    live_all_supported_base = _is_supported_all_topology(
                        live_chips,
                        live_bdf_to_phys,
                        live_all_gens,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    live_all_supported = live_all_supported_base
                    live_all_vis = _resolve_verified_visibility_ordinals(
                        live_chips,
                        live_chips,
                        live_bdf_to_phys,
                        chip_id_map=chip_id_map,
                        host_pci_inventory=live_pci_inventory,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                        observed_domain_bdfs=merged_live_observed,
                    )
                    live_obs_bdfs: set[str] = set()
                    for dom_bdfs in merged_live_observed.values():
                        live_obs_bdfs.update(dom_bdfs)
                    live_all_bdfs_set = set(all_pci_bdfs)
                    live_missing_obs = bool(
                        live_obs_bdfs and not live_obs_bdfs.issubset(live_all_bdfs_set)
                    )
                    live_missing_map = bool(
                        chip_id_map and any(b not in live_all_bdfs_set for b in chip_id_map)
                    )
                    live_all_fully_mapped = bool(
                        chip_id_map and all(c.pci_bdf in chip_id_map for c in live_chips)
                    )
                    live_noncontig_sysfs = bool(
                        not live_all_fully_mapped
                        and live_all_vis is not None
                        and len(live_all_vis[0]) >= 2
                        and live_all_vis[0]
                        != list(
                            range(
                                live_all_vis[0][0],
                                live_all_vis[0][0] + len(live_all_vis[0]),
                            )
                        )
                    )
                    if live_all_complete >= 2 and (
                        live_missing_obs or live_missing_map or live_noncontig_sysfs
                    ):
                        live_all_supported = False
                    expected_all_topo = dict(
                        kv.split("=", 1)
                        for kv in _build_device_env(
                            live_all_complete,
                            live_all_gens,
                            single_host_env=True,
                            include_bounds_env=live_all_supported,
                            verified_visibility=None,
                            omit_visible_env=True,
                        )
                        if "=" in kv
                    )
                    all_injected_topo: Dict[str, str] = {}
                    for env_src in (
                        global_edits.get("env") if isinstance(global_edits, dict) else None,
                        edits.get("env") if isinstance(edits, dict) else None,
                    ):
                        if isinstance(env_src, list):
                            for entry in env_src:
                                if isinstance(entry, str) and "=" in entry:
                                    ek, ev = entry.split("=", 1)
                                    if ek in ("TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE", "TPU_SKIP_MDS_QUERY"):
                                        all_injected_topo[ek] = ev
                    all_mismatches = _collect_capacity_mismatches(
                        ann, live_all_complete, live_all_incomplete, len(live_chips), "host"
                    )
                    all_mismatches.extend(
                        _collect_topo_env_mismatches(
                            all_injected_topo,
                            expected_all_topo if live_all_supported else {},
                            "live host topology authorizes",
                        )
                    )
                    if all_mismatches:
                        uses_explicit_chip_map_all = (
                            ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                        )
                        base_topo_env = dict(
                            kv.split("=", 1)
                            for kv in _build_device_env(
                                live_all_complete,
                                live_all_gens,
                                single_host_env=True,
                                include_bounds_env=live_all_supported_base,
                                verified_visibility=None,
                                omit_visible_env=True,
                            )
                            if "=" in kv
                        )
                        noncontig_map_only = (
                            live_noncontig_sysfs
                            and live_all_supported_base
                            and not live_missing_obs
                            and not _collect_capacity_mismatches(
                                ann, live_all_complete, live_all_incomplete, len(live_chips), "host"
                            )
                            and _topo_env_matches(all_injected_topo, base_topo_env)
                        )
                        plausible_paired_all = False
                        plausible_all_modes: set[int] = set()
                        if chip_id_map is None and uses_explicit_chip_map_all:
                            def _all_map_pred(
                                lm: Optional[int],
                                pm: Dict[str, frozenset[str]],
                                *,
                                _ann: Dict[str, Any] = ann,
                                _inj: Dict[str, str] = dict(all_injected_topo),
                                _noncontig: bool = noncontig_map_only,
                            ) -> bool:
                                cc, ci, dom_counts = _eval_scope_layout(live_chips, lm, pm)
                                if (
                                    _noncontig
                                    and (lm is None or lm == live_tpu7x_nomap_per_chip)
                                    and (cc, ci) == (live_all_complete, live_all_incomplete)
                                ):
                                    return True
                                if _collect_capacity_mismatches(
                                    _ann, cc, ci, len(live_chips), "host"
                                ):
                                    return False
                                dom_list = sorted(v for v in dom_counts.values() if v > 0)
                                p_sup = (
                                    cc >= 1
                                    and ci == 0
                                    and (cc < 2 or not live_missing_obs)
                                    and _is_supported_all_domain_counts(cc, dom_list, live_all_gens)
                                )
                                p_env = dict(
                                    kv.split("=", 1)
                                    for kv in _build_device_env(
                                        cc,
                                        live_all_gens,
                                        single_host_env=True,
                                        include_bounds_env=p_sup,
                                        verified_visibility=None,
                                        omit_visible_env=True,
                                    )
                                    if "=" in kv
                                )
                                return _topo_env_matches(_inj, p_env)

                            all_bk_keys = sorted(free_buckets)
                            test_all_modes = (
                                ([1] if mode1_allowed else []) + [2]
                                if has_live_tpu7x
                                else [None]
                            )
                            rep_comb_total = 0
                            for tm in test_all_modes:
                                mode_prod = 1
                                for bk in all_bk_keys:
                                    if bk[0] == "tpu7x" and tm == 1:
                                        continue
                                    mode_prod *= len(free_buckets[bk]) // 2 + 1
                                rep_comb_total += mode_prod

                            if rep_comb_total <= 4096:
                                for tm in test_all_modes:
                                    bk_reps: List[Dict[str, frozenset[str]]] = [{}]
                                    for bk in all_bk_keys:
                                        items = free_buckets[bk]
                                        if bk[0] == "tpu7x" and tm == 1:
                                            continue
                                        choices: List[Dict[str, frozenset[str]]] = []
                                        for p_cnt in range(len(items) // 2 + 1):
                                            pm_part: Dict[str, frozenset[str]] = {}
                                            for pi in range(p_cnt):
                                                pr = frozenset(
                                                    (items[2 * pi], items[2 * pi + 1])
                                                )
                                                pm_part[items[2 * pi]] = pr
                                                pm_part[items[2 * pi + 1]] = pr
                                            choices.append(pm_part)
                                        nxt_reps: List[Dict[str, frozenset[str]]] = []
                                        for cur_r in bk_reps:
                                            for ch_r in choices:
                                                if not ch_r:
                                                    nxt_reps.append(cur_r)
                                                elif not cur_r:
                                                    nxt_reps.append(ch_r)
                                                else:
                                                    merged_r = dict(cur_r)
                                                    merged_r.update(ch_r)
                                                    nxt_reps.append(merged_r)
                                        bk_reps = nxt_reps
                                    if any(_all_map_pred(tm, rpm) for rpm in bk_reps):
                                        plausible_paired_all = True
                                        if tm is not None:
                                            plausible_all_modes.add(tm)
                            else:
                                sup_dom_matches = _feasible_paired_outcomes_with_modes(
                                    live_chips,
                                    ann,
                                    all_domain_gens=live_all_gens,
                                    missing_obs=live_missing_obs,
                                )
                                for paired_chips, paired_inc, md in _feasible_paired_outcomes_with_modes(
                                    live_chips, ann
                                ):
                                    paired_supported = any(
                                        sc == paired_chips and si == paired_inc and sm == md
                                        for sc, si, sm in sup_dom_matches
                                    )
                                    paired_topo_env = dict(
                                        kv.split("=", 1)
                                        for kv in _build_device_env(
                                            paired_chips,
                                            live_all_gens,
                                            single_host_env=True,
                                            include_bounds_env=paired_supported,
                                            verified_visibility=None,
                                            omit_visible_env=True,
                                        )
                                        if "=" in kv
                                    )
                                    if _topo_env_matches(all_injected_topo, paired_topo_env):
                                        plausible_paired_all = True
                                        if md is not None:
                                            plausible_all_modes.add(md)
                            if plausible_paired_all:
                                _add_scope_constraint(live_chips, _all_map_pred)
                        if (
                            chip_id_map is None
                            and uses_explicit_chip_map_all
                            and (plausible_paired_all or noncontig_map_only)
                        ):
                            if has_live_tpu7x:
                                if plausible_paired_all and not noncontig_map_only:
                                    allowed_tpu7x_modes &= plausible_all_modes
                                elif live_tpu7x_nomap_per_chip in (1, 2):
                                    allowed_tpu7x_modes &= {live_tpu7x_nomap_per_chip}
                            unverifiable.append(
                                "device 'all': map-dependent chip pairing/topology "
                                "cannot be verified without --chip-id-map "
                                "(underlying VFIO/PCI endpoints still match live host)"
                            )
                        else:
                            for m_err in all_mismatches:
                                errors.append(f"device 'all': {m_err}")
                    else:
                        if has_live_tpu7x:
                            direct_all_modes = {
                                md
                                for cc, ci, md in _feasible_paired_outcomes_with_modes(live_chips, ann)
                                if cc == live_all_complete
                                and ci == live_all_incomplete
                                and md is not None
                            }
                            if direct_all_modes:
                                allowed_tpu7x_modes &= direct_all_modes

                        def _all_direct_pred(
                            lm: Optional[int],
                            pm: Dict[str, frozenset[str]],
                            *,
                            _ann: Dict[str, Any] = ann,
                            _inj: Dict[str, str] = dict(all_injected_topo),
                        ) -> bool:
                            if (
                                has_live_tpu7x
                                and _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and lm != live_tpu7x_nomap_per_chip
                            ):
                                return False
                            cc, ci, dom_counts = _eval_scope_layout(live_chips, lm, pm)
                            if _collect_capacity_mismatches(
                                _ann, cc, ci, len(live_chips), "host"
                            ):
                                return False
                            dom_list = sorted(v for v in dom_counts.values() if v > 0)
                            p_sup = (
                                cc >= 1
                                and ci == 0
                                and (cc < 2 or not live_missing_obs)
                                and _is_supported_all_domain_counts(cc, dom_list, live_all_gens)
                            )
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and cc >= 2
                                and (live_missing_obs or live_missing_map or live_noncontig_sysfs)
                            ):
                                p_sup = False
                            p_env = dict(
                                kv.split("=", 1)
                                for kv in _build_device_env(
                                    cc,
                                    live_all_gens,
                                    single_host_env=True,
                                    include_bounds_env=p_sup,
                                    verified_visibility=None,
                                    omit_visible_env=True,
                                )
                                if "=" in kv
                            )
                            return _topo_env_matches(_inj, p_env)

                        _add_scope_constraint(live_chips, _all_direct_pred)
            else:
                if expected_live_bdfs and all(b in live_chips_by_bdf for b in expected_live_bdfs):
                    cust_chips = [live_chips_by_bdf[b] for b in expected_live_bdfs]
                    cust_gens = list(dict.fromkeys(c.generation for c in cust_chips))
                    cust_complete, cust_inc = _count_complete_chips(
                        cust_chips,
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    cust_doms = {_topology_domain_key(c) for c in cust_chips}
                    cust_bdfs_set = {c.pci_bdf for c in cust_chips}
                    cust_covers_all = cust_bdfs_set == {c.pci_bdf for c in live_chips}
                    cust_obs_bdfs = (
                        {b for bset in merged_live_observed.values() for b in bset}
                        if cust_covers_all
                        else {b for dk in cust_doms for b in merged_live_observed.get(dk, set())}
                    )
                    cust_missing_obs = bool(
                        cust_obs_bdfs and not cust_obs_bdfs.issubset(cust_bdfs_set)
                    )
                    cust_extra_map_missing = bool(
                        chip_id_map and any(b not in cust_bdfs_set for b in chip_id_map)
                    )
                    cust_all_mapped = bool(
                        chip_id_map and all(c.pci_bdf in chip_id_map for c in cust_chips)
                    )
                    cust_noncontig_sysfs = bool(
                        not cust_all_mapped
                        and cust_complete >= 2
                        and all(c.runtime_chip_id is not None for c in cust_chips)
                        and len({c.runtime_chip_id for c in cust_chips}) >= 2
                    )
                    if cust_noncontig_sysfs:
                        cust_vis = _resolve_verified_visibility_ordinals(
                            cust_chips,
                            live_chips,
                            live_bdf_to_phys,
                            chip_id_map=chip_id_map,
                            host_pci_inventory=live_pci_inventory,
                            expected_fns_by_bdf=live_per_chip_by_bdf,
                            observed_domain_bdfs=merged_live_observed,
                        )
                        cust_noncontig_sysfs = bool(
                            cust_vis is not None
                            and len(cust_vis[0]) >= 2
                            and cust_vis[0]
                            != list(range(cust_vis[0][0], cust_vis[0][0] + len(cust_vis[0])))
                        )
                    cust_supported_base = _is_supported_all_topology(
                        cust_chips,
                        live_bdf_to_phys,
                        cust_gens,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    cust_supported = cust_supported_base and not (
                        cust_complete >= 2
                        and (
                            cust_missing_obs
                            or (cust_covers_all and cust_extra_map_missing)
                            or cust_noncontig_sysfs
                        )
                    )
                    cust_expected_topo = dict(
                        kv.split("=", 1)
                        for kv in _build_device_env(
                            cust_complete,
                            cust_gens,
                            single_host_env=True,
                            include_bounds_env=cust_supported,
                            verified_visibility=None,
                            omit_visible_env=True,
                        )
                        if "=" in kv
                    )
                    cust_injected_topo = _collect_effective_env_keys(_topo_env_keys)
                    cust_mismatches = _collect_capacity_mismatches(
                        ann,
                        cust_complete,
                        cust_inc,
                        len(cust_chips),
                        "selector",
                        require_capacity_complete=False,
                    )
                    cust_mismatches.extend(
                        _collect_topo_env_mismatches(
                            cust_injected_topo,
                            cust_expected_topo if cust_supported else {},
                            "live host selector authorizes",
                        )
                    )
                    cust_modes_with = _feasible_paired_outcomes_with_modes(
                        cust_chips,
                        ann,
                        require_capacity_complete=False,
                        all_domain_gens=cust_gens if cust_injected_topo else None,
                        missing_obs=cust_missing_obs,
                    )
                    cust_matching_modes: List[Optional[int]] = []
                    for pc, pi, md in cust_modes_with:
                        p_sup_c = pc >= 1 and pi == 0 and (pc < 2 or not cust_missing_obs)
                        p_topo = dict(
                            kv.split("=", 1)
                            for kv in _build_device_env(
                                pc,
                                cust_gens,
                                single_host_env=True,
                                include_bounds_env=p_sup_c,
                                verified_visibility=None,
                                omit_visible_env=True,
                            )
                            if "=" in kv
                        )
                        if _topo_env_matches(cust_injected_topo, p_topo):
                            cust_matching_modes.append(md)
                    cust_map_fallback_ok = bool(
                        chip_id_map is None
                        and ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
                        and cust_matching_modes
                    )
                    if cust_mismatches and not cust_map_fallback_ok:
                        for c_err in cust_mismatches:
                            errors.append(f"device {name!r}: {c_err}")
                    else:
                        if has_live_tpu7x and any(c.generation == "tpu7x" for c in cust_chips):
                            cust_md = {md for md in cust_matching_modes if md is not None}
                            if cust_md:
                                allowed_tpu7x_modes &= cust_md
                        def _cust_pred(
                            lm: Optional[int],
                            pm: Dict[str, frozenset[str]],
                            *,
                            _cust: List[DiscoveredChip] = list(cust_chips),
                            _ann: Dict[str, Any] = ann,
                            _gens: List[str] = list(cust_gens),
                            _inj: Dict[str, str] = dict(cust_injected_topo),
                            _miss_obs: bool = cust_missing_obs,
                        ) -> bool:
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and any(c.generation == "tpu7x" for c in _cust)
                                and lm != live_tpu7x_nomap_per_chip
                            ):
                                return False
                            cc, ci, dom_counts = _eval_scope_layout(_cust, lm, pm)
                            if _collect_capacity_mismatches(
                                _ann,
                                cc,
                                ci,
                                len(_cust),
                                "selector",
                                require_capacity_complete=False,
                            ):
                                return False
                            if _inj:
                                dom_list = sorted(v for v in dom_counts.values() if v > 0)
                                p_sup = (
                                    cc >= 1
                                    and ci == 0
                                    and (cc < 2 or not _miss_obs)
                                    and _is_supported_all_domain_counts(cc, dom_list, _gens)
                                )
                                p_env = dict(
                                    kv.split("=", 1)
                                    for kv in _build_device_env(
                                        cc,
                                        _gens,
                                        single_host_env=True,
                                        include_bounds_env=p_sup,
                                        verified_visibility=None,
                                        omit_visible_env=True,
                                    )
                                    if "=" in kv
                                )
                                return _topo_env_matches(_inj, p_env)
                            return True

                        _add_scope_constraint(cust_chips, _cust_pred)
                        if cust_mismatches:
                            unverifiable.append(
                                f"device {name!r}: map-dependent selector capacity "
                                "cannot be verified without --chip-id-map"
                            )

        # Revalidate any injected `TPU_VISIBLE_CHIPS` / `TPU_VISIBLE_DEVICES` env
        # masks against live verified runtime ordinals for this selector's PCI BDFs
        # so non-range slices whose chip IDs changed (e.g. `0,1,4,5` -> `2,3,6,7`)
        # are detected as stale instead of remaining published.
        injected_vis: Dict[str, str] = {}
        dev_parsed_chips_vis: Optional[List[int]] = None
        dev_parsed_devs_vis: Optional[List[int]] = None
        for env_src in (
            global_edits.get("env") if isinstance(global_edits, dict) else None,
            edits.get("env") if isinstance(edits, dict) else None,
        ):
            if isinstance(env_src, list):
                for entry in env_src:
                    if isinstance(entry, str) and "=" in entry:
                        ek, ev = entry.split("=", 1)
                        if ek in ("TPU_VISIBLE_CHIPS", "TPU_VISIBLE_DEVICES"):
                            injected_vis[ek] = ev

        if injected_vis and expected_live_bdfs and all(
            b in live_chips_by_bdf for b in expected_live_bdfs
        ):
            dev_live_chips = [live_chips_by_bdf[b] for b in expected_live_bdfs]
            live_vis = _resolve_verified_visibility_ordinals(
                dev_live_chips,
                live_chips,
                live_bdf_to_phys,
                chip_id_map=chip_id_map,
                host_pci_inventory=live_pci_inventory,
                expected_fns_by_bdf=live_per_chip_by_bdf,
                observed_domain_bdfs=merged_live_observed,
            )
            def _parse_vis_ordinals(raw_list: str) -> Optional[List[int]]:
                parts = [p.strip() for p in raw_list.split(",")]
                if not parts:
                    return None
                vals: List[int] = []
                for p in parts:
                    v = _parse_ascii_uint(p)
                    if v is None:
                        return None
                    vals.append(v)
                if len(set(vals)) != len(vals):
                    return None
                return vals

            uses_explicit_chip_map_env = ann.get("freetpu.dev/chip-id-source") == "chip-id-map"
            vis_structural_errors: List[str] = []
            parsed_chips_vis = (
                _parse_vis_ordinals(injected_vis["TPU_VISIBLE_CHIPS"])
                if "TPU_VISIBLE_CHIPS" in injected_vis
                else None
            )
            parsed_devs_vis = (
                _parse_vis_ordinals(injected_vis["TPU_VISIBLE_DEVICES"])
                if "TPU_VISIBLE_DEVICES" in injected_vis
                else None
            )
            if "TPU_VISIBLE_CHIPS" in injected_vis and parsed_chips_vis is None:
                vis_structural_errors.append(
                    f"device {name!r}: invalid TPU_VISIBLE_CHIPS={injected_vis['TPU_VISIBLE_CHIPS']!r}"
                )
            if "TPU_VISIBLE_DEVICES" in injected_vis and parsed_devs_vis is None:
                vis_structural_errors.append(
                    f"device {name!r}: invalid TPU_VISIBLE_DEVICES={injected_vis['TPU_VISIBLE_DEVICES']!r}"
                )
            chiplets_set = {
                max(
                    TPU_CHIPLETS_PER_PKG.get(c.generation, 1),
                    _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1),
                )
                for c in dev_live_chips
            }
            if not vis_structural_errors and len(chiplets_set) != 1:
                vis_structural_errors.append(
                    f"device {name!r}: cannot inject visibility ordinals across mixed-generation devices"
                )
            if not vis_structural_errors and len(chiplets_set) == 1:
                chiplets = next(iter(chiplets_set))
                req_cc_vis = not name.startswith("pci-")
                if chip_id_map is None and uses_explicit_chip_map_env:
                    feasible_outcomes_modes = _feasible_paired_outcomes_with_modes(
                        dev_live_chips,
                        ann,
                        require_capacity_complete=req_cc_vis,
                    )
                else:
                    lc, li = _count_complete_chips(
                        dev_live_chips,
                        live_bdf_to_phys,
                        expected_fns_by_bdf=live_per_chip_by_bdf,
                    )
                    base_md: Optional[int] = (
                        live_tpu7x_nomap_per_chip
                        if (has_live_tpu7x and any(c.generation == "tpu7x" for c in dev_live_chips))
                        else None
                    )
                    feasible_outcomes_modes = [(lc, li, base_md)]
                rec_cc_raw = ann.get("freetpu.dev/chip-count")
                rec_cc = _parse_ascii_uint(rec_cc_raw) if "freetpu.dev/chip-count" in ann else None
                matching_vis_outcomes = [
                    (cc, ci, md)
                    for cc, ci, md in feasible_outcomes_modes
                    if cc > 0 and ("freetpu.dev/chip-count" not in ann or rec_cc == cc)
                ]
                allowed_pkg_counts = {cc for cc, _ci, _md in matching_vis_outcomes}
                if parsed_chips_vis is not None and not (
                    1 <= len(parsed_chips_vis) <= len(dev_live_chips)
                    and len(parsed_chips_vis) in allowed_pkg_counts
                ):
                    vis_structural_errors.append(
                        f"device {name!r}: TPU_VISIBLE_CHIPS length {len(parsed_chips_vis)} "
                        f"does not match selector chip count {sorted(allowed_pkg_counts)}"
                    )
                elif (
                    parsed_chips_vis is not None
                    and chiplets > 1
                    and any(
                        c_ord * chiplets + (chiplets - 1) > 65535
                        for c_ord in parsed_chips_vis
                    )
                ):
                    vis_structural_errors.append(
                        f"device {name!r}: TPU_VISIBLE_CHIPS={injected_vis['TPU_VISIBLE_CHIPS']!r} "
                        f"exceeds maximum derived TPU_VISIBLE_DEVICES ordinal 65535 "
                        f"for chiplets-per-pkg={chiplets}"
                    )
                if parsed_devs_vis is not None:
                    if len(parsed_devs_vis) % chiplets != 0 or not (
                        1 <= len(parsed_devs_vis) // chiplets <= len(dev_live_chips)
                        and (len(parsed_devs_vis) // chiplets) in allowed_pkg_counts
                    ):
                        vis_structural_errors.append(
                            f"device {name!r}: TPU_VISIBLE_DEVICES length {len(parsed_devs_vis)} "
                            f"incompatible with chiplets-per-pkg={chiplets} and chip count"
                        )
                    elif chiplets > 1 and parsed_chips_vis is None and any(
                        parsed_devs_vis[i * chiplets + off]
                        != (parsed_devs_vis[i * chiplets] // chiplets) * chiplets + off
                        or parsed_devs_vis[i * chiplets] % chiplets != 0
                        for i in range(len(parsed_devs_vis) // chiplets)
                        for off in range(chiplets)
                    ):
                        vis_structural_errors.append(
                            f"device {name!r}: TPU_VISIBLE_DEVICES={injected_vis['TPU_VISIBLE_DEVICES']!r} "
                            "violates intra-package chiplet pairing"
                        )
                if parsed_chips_vis is not None and parsed_devs_vis is not None:
                    expected_paired_devs = [
                        c_ord * chiplets + off
                        for c_ord in parsed_chips_vis
                        for off in range(chiplets)
                    ]
                    if parsed_devs_vis != expected_paired_devs:
                        vis_structural_errors.append(
                            f"device {name!r}: TPU_VISIBLE_DEVICES={injected_vis['TPU_VISIBLE_DEVICES']!r} "
                            f"does not match TPU_VISIBLE_CHIPS={injected_vis['TPU_VISIBLE_CHIPS']!r} "
                            f"(expected {','.join(str(x) for x in expected_paired_devs)!r})"
                        )
                if not vis_structural_errors:
                    dev_parsed_chips_vis = parsed_chips_vis
                    dev_parsed_devs_vis = parsed_devs_vis
                    vis_target_cc: Optional[int] = None
                    if parsed_chips_vis is not None:
                        vis_target_cc = len(parsed_chips_vis)
                    elif parsed_devs_vis is not None:
                        vis_target_cc = len(parsed_devs_vis) // chiplets
                    if vis_target_cc is not None:
                        if has_live_tpu7x and any(c.generation == "tpu7x" for c in dev_live_chips):
                            vis_modes = {
                                md
                                for cc, _ci, md in matching_vis_outcomes
                                if cc == vis_target_cc and md is not None
                            }
                            if vis_modes:
                                allowed_tpu7x_modes &= vis_modes

                        def _vis_pred(
                            lm: Optional[int],
                            pm: Dict[str, frozenset[str]],
                            *,
                            _dev_chips: List[DiscoveredChip] = list(dev_live_chips),
                            _ann: Dict[str, Any] = ann,
                            _target_cc: int = vis_target_cc,
                            _req_cc: bool = req_cc_vis,
                            _rec_cc: Optional[int] = rec_cc,
                            _has_rec_cc: bool = "freetpu.dev/chip-count" in ann,
                        ) -> bool:
                            if (
                                _ann.get("freetpu.dev/chip-id-source") != "chip-id-map"
                                and any(c.generation == "tpu7x" for c in _dev_chips)
                                and lm != live_tpu7x_nomap_per_chip
                            ):
                                return False
                            cc, ci, _dom = _eval_scope_layout(_dev_chips, lm, pm)
                            return (
                                cc == _target_cc
                                and (not _req_cc or ci == 0)
                                and (not _has_rec_cc or _rec_cc == cc)
                            )

                        _add_scope_constraint(dev_live_chips, _vis_pred)

            if vis_structural_errors:
                errors.extend(vis_structural_errors)
            elif live_vis is not None:
                exp_chips, exp_devs = live_vis
                expected_env_map = {
                    "TPU_VISIBLE_CHIPS": ",".join(str(x) for x in exp_chips),
                    "TPU_VISIBLE_DEVICES": ",".join(str(x) for x in exp_devs),
                }
                for ek, injected_val in injected_vis.items():
                    exp_val = expected_env_map[ek]
                    if injected_val != exp_val:
                        if chip_id_map is None and uses_explicit_chip_map_env:
                            unverifiable.append(
                                f"device {name!r}: injected {ek}={injected_val!r} was generated "
                                "with --chip-id-map and cannot be verified without that map"
                            )
                        else:
                            errors.append(
                                f"device {name!r}: stale injected {ek}={injected_val!r} "
                                f"(live host expects {exp_val!r})"
                            )
            elif chip_id_map is None and uses_explicit_chip_map_env:
                unverifiable.append(
                    f"device {name!r}: injected {', '.join(sorted(injected_vis))} was generated "
                    "with --chip-id-map and cannot be verified without that map"
                )
            elif chip_id_map is None:
                errors.append(
                    f"device {name!r}: injected {', '.join(sorted(injected_vis))} cannot be "
                    "verified against live host sysfs chip_id ordinals (conflicting or missing sysfs chip_id)"
                )
            else:
                errors.append(
                    f"device {name!r}: injected {', '.join(sorted(injected_vis))} cannot be "
                    "verified against supplied --chip-id-map and live host topology"
                )

        if isinstance(name, str) and expected_live_bdfs and all(
            b in live_chips_by_bdf for b in expected_live_bdfs
        ):
            scope_chips_vc = [live_chips_by_bdf[b] for b in expected_live_bdfs]
            vc_chiplets_set = {
                max(
                    TPU_CHIPLETS_PER_PKG.get(c.generation, 1),
                    _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1),
                )
                for c in scope_chips_vc
            }
            vc_chiplets = next(iter(vc_chiplets_set)) if len(vc_chiplets_set) == 1 else None
            range_chip_set: Optional[frozenset[int]] = None
            if _RANGE_SLICE_RE.match(name):
                rp_vc = name.split("-", 1)
                s_vc = _parse_ascii_uint(rp_vc[0])
                e_vc = _parse_ascii_uint(rp_vc[1])
                if (
                    s_vc is not None
                    and e_vc is not None
                    and e_vc >= s_vc
                    and (e_vc - s_vc + 1) <= len(expected_live_bdfs)
                ):
                    range_chip_set = frozenset(range(s_vc, e_vc + 1))
            vis_chip_set: Optional[frozenset[int]] = (
                frozenset(dev_parsed_chips_vis)
                if dev_parsed_chips_vis is not None
                else None
            )
            vis_dev_set: Optional[frozenset[int]] = (
                frozenset(dev_parsed_devs_vis)
                if dev_parsed_devs_vis is not None
                else None
            )
            if (
                range_chip_set is not None
                and vis_chip_set is not None
                and vis_chip_set != range_chip_set
            ):
                errors.append(
                    f"device {name!r}: TPU_VISIBLE_CHIPS={injected_vis['TPU_VISIBLE_CHIPS']!r} "
                    f"conflicts with numeric range slice bounds {name!r}"
                )
            elif vis_chip_set is None and range_chip_set is not None:
                vis_chip_set = range_chip_set
            if vc_chiplets is not None:
                if vis_chip_set is not None and vis_dev_set is None:
                    vis_dev_set = frozenset(
                        p * vc_chiplets + off
                        for p in vis_chip_set
                        for off in range(vc_chiplets)
                    )
                elif vis_dev_set is not None and vis_chip_set is None:
                    vis_chip_set = frozenset(d // vc_chiplets for d in vis_dev_set)
            if vis_chip_set is not None or vis_dev_set is not None:
                vis_claims.append(
                    (name, frozenset(expected_live_bdfs), vis_chip_set, vis_dev_set)
                )

        recorded_dev_dn = _parse_vfio_devnums_annotation(ann.get("freetpu.dev/vfio-devnums"))
        for cp in matched_group_paths:
            live_dn = live_devnums_by_container_path.get(cp)
            if live_dn and recorded_dev_dn.get(cp) != live_dn:
                errors.append(
                    f"device {name!r}: stale or missing VFIO device number for {cp} "
                    f"(spec recorded {recorded_dev_dn.get(cp)!r}, host has {live_dn!r})"
                )

    def _scope_phys_dev_bounds(
        bdfs_set: frozenset[str],
        *,
        for_outside: bool = False,
    ) -> Tuple[int, int]:
        """Upper-bound complete physical packages and logical devices inside `bdfs_set`."""
        phys_ub = 0
        devs_ub = 0
        seen_forced_pkgs_b: set[frozenset[str]] = set()
        free_v2_cnt = 0
        free_t7x_cnt = 0
        t7x_nomap_two_fn_fixed = bool(
            chip_id_map is None and (live_tpu7x_nomap_per_chip == 2 or not mode1_allowed)
        )
        for b in bdfs_set:
            c_b = live_chips_by_bdf.get(b)
            if c_b is None:
                phys_ub += 1
                devs_ub += 1
                continue
            gen_b = c_b.generation
            chip_mult = TPU_CHIPLETS_PER_PKG.get(gen_b, 1)
            fn_mult = _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(gen_b, 1)
            if b in inv_forced_packages:
                f_pkg = inv_forced_packages[b]
                if f_pkg not in seen_forced_pkgs_b:
                    seen_forced_pkgs_b.add(f_pkg)
                    if for_outside or f_pkg.issubset(bdfs_set):
                        phys_ub += 1
                devs_ub += 1
                continue
            if gen_b not in ("tpu7x", "v2-v3"):
                phys_ub += 1
                devs_ub += chip_mult
            elif gen_b == "v2-v3":
                free_v2_cnt += 1
                devs_ub += max(chip_mult, fn_mult) // 2
            else:
                if chip_id_map is not None:
                    per_fn_b = live_per_chip_by_bdf.get(b, 2)
                    if per_fn_b == 1:
                        phys_ub += 1
                        devs_ub += chip_mult
                    else:
                        free_t7x_cnt += 1
                        devs_ub += 1
                elif t7x_nomap_two_fn_fixed:
                    free_t7x_cnt += 1
                    devs_ub += 1
                else:
                    phys_ub += 1
                    devs_ub += chip_mult
        phys_ub += (free_v2_cnt + 1) // 2 if for_outside else free_v2_cnt // 2
        phys_ub += (free_t7x_cnt + 1) // 2 if for_outside else free_t7x_cnt // 2
        return phys_ub, devs_ub

    for ci, (n1, s1, c1, d1) in enumerate(vis_claims):
        for n2, s2, c2, d2 in vis_claims[ci + 1 :]:
            same_scope = s1 == s2
            sub_12 = s1 < s2
            sub_21 = s2 < s1
            disjoint = s1.isdisjoint(s2)
            chip_conflict = False
            dev_conflict = False
            inter_phys_ub = 0
            inter_devs_ub = 0
            out1_phys_ub = 0
            out2_phys_ub = 0
            out1_devs_ub = 0
            out2_devs_ub = 0
            if not disjoint and not same_scope and not sub_12 and not sub_21:
                inter_phys_ub, inter_devs_ub = _scope_phys_dev_bounds(s1 & s2, for_outside=False)
                out1_phys_ub, out1_devs_ub = _scope_phys_dev_bounds(s1 - s2, for_outside=True)
                out2_phys_ub, out2_devs_ub = _scope_phys_dev_bounds(s2 - s1, for_outside=True)

            if c1 is not None and c2 is not None:
                if same_scope:
                    if c1 != c2:
                        chip_conflict = True
                elif sub_12:
                    if not c1.issubset(c2):
                        chip_conflict = True
                elif sub_21:
                    if not c2.issubset(c1):
                        chip_conflict = True
                elif disjoint:
                    if not c1.isdisjoint(c2):
                        chip_conflict = True
                else:
                    min_sh_1 = max(0, len(c1) - out1_phys_ub)
                    min_sh_2 = max(0, len(c2) - out2_phys_ub)
                    inter_len_c = len(c1 & c2)
                    if (
                        inter_len_c < (min_sh_1 + min_sh_2 - inter_phys_ub)
                        or inter_len_c > inter_phys_ub
                    ):
                        chip_conflict = True
            if d1 is not None and d2 is not None:
                if same_scope:
                    if d1 != d2:
                        dev_conflict = True
                elif sub_12:
                    if not d1.issubset(d2):
                        dev_conflict = True
                elif sub_21:
                    if not d2.issubset(d1):
                        dev_conflict = True
                elif disjoint:
                    if not d1.isdisjoint(d2):
                        dev_conflict = True
                else:
                    if len(d1 & d2) > inter_devs_ub:
                        dev_conflict = True
                    elif c1 is None or c2 is None:
                        min_sh_d1 = max(0, len(d1) - out1_devs_ub)
                        min_sh_d2 = max(0, len(d2) - out2_devs_ub)
                        if len(d1 & d2) < (min_sh_d1 + min_sh_d2 - inter_devs_ub):
                            dev_conflict = True
            if chip_conflict or dev_conflict:
                errors.append(
                    f"conflicting visible ordinal assumptions between selectors {n1!r} and {n2!r}"
                )

    def _kuhn_matches_all(adj: Dict[int, List[int]], n_slots: int) -> bool:
        if len(adj) > n_slots:
            return False
        match_slot = [-1] * n_slots

        def _dfs_k(u_ord: int, vis_slots: set[int]) -> bool:
            for sl in adj[u_ord]:
                if sl in vis_slots:
                    continue
                vis_slots.add(sl)
                if match_slot[sl] == -1 or _dfs_k(match_slot[sl], vis_slots):
                    match_slot[sl] = u_ord
                    return True
            return False

        for u_ord in sorted(adj):
            if not _dfs_k(u_ord, set()):
                return False
        return True

    if vis_claims:
        phys_units: List[Tuple[frozenset[str], bool, int]] = []
        seen_fp_units: set[frozenset[str]] = set()
        t7x_nomap_two_fn_u = bool(
            chip_id_map is None and (live_tpu7x_nomap_per_chip == 2 or not mode1_allowed)
        )
        for c in live_chips:
            if c.pci_bdf in inv_forced_packages:
                f_pkg = inv_forced_packages[c.pci_bdf]
                if f_pkg not in seen_fp_units:
                    seen_fp_units.add(f_pkg)
                    ch_u = TPU_CHIPLETS_PER_PKG.get(c.generation, 1)
                    fn_u = _PCI_FUNCTIONS_PER_PHYSICAL_CHIP.get(c.generation, 1)
                    phys_units.append((f_pkg, True, max(ch_u, fn_u)))
            elif c.generation not in ("tpu7x", "v2-v3"):
                phys_units.append((frozenset((c.pci_bdf,)), True, TPU_CHIPLETS_PER_PKG.get(c.generation, 1)))
            else:
                if c.generation == "tpu7x" and (
                    (chip_id_map is not None and live_per_chip_by_bdf.get(c.pci_bdf, 2) == 1)
                    or (chip_id_map is None and not t7x_nomap_two_fn_u)
                ):
                    d_cap = TPU_CHIPLETS_PER_PKG.get("tpu7x", 2)
                else:
                    d_cap = 1
                phys_units.append((frozenset((c.pci_bdf,)), False, d_cap))

        full_c_selectors: List[Tuple[frozenset[str], frozenset[int]]] = []
        full_d_selectors: List[Tuple[frozenset[str], frozenset[int]]] = []
        for _n, s_k, c_k, d_k in vis_claims:
            s_exact = all(
                (not u_b.issubset(s_k)) or is_exact
                for u_b, is_exact, _dc in phys_units
            )
            if s_exact:
                exact_comp = sum(1 for u_b, _ie, _dc in phys_units if u_b.issubset(s_k))
                exact_devs = sum(dc for u_b, _ie, dc in phys_units if u_b.issubset(s_k))
                if c_k is not None and exact_comp == len(c_k):
                    full_c_selectors.append((s_k, c_k))
                if d_k is not None and exact_devs == len(d_k):
                    full_d_selectors.append((s_k, d_k))

        all_c_ords = sorted({o for _n, _s, c_k, _d in vis_claims if c_k for o in c_k})
        if all_c_ords:
            c_adj: Dict[int, List[int]] = {}
            for o in all_c_ords:
                req_scopes = [s_k for _n, s_k, c_k, _d in vis_claims if c_k is not None and o in c_k]
                c_adj[o] = [
                    ui
                    for ui, (u_b, _ie, _dc) in enumerate(phys_units)
                    if all(u_b.issubset(s_k) for s_k in req_scopes)
                    and all(o in fs_c for fs_s, fs_c in full_c_selectors if u_b.issubset(fs_s))
                ]
            if not _kuhn_matches_all(c_adj, len(phys_units)):
                errors.append(
                    "conflicting visible ordinal assumptions across spec selectors "
                    "(physical chip ordinals have no valid multi-selector assignment)"
                )

        all_d_ords = sorted({o for _n, _s, _c, d_k in vis_claims if d_k for o in d_k})
        if all_d_ords:
            dev_slot_units: List[frozenset[str]] = []
            for u_b, _ie, d_cap in phys_units:
                for _ in range(d_cap):
                    dev_slot_units.append(u_b)
            d_adj: Dict[int, List[int]] = {}
            for o in all_d_ords:
                req_scopes_d = [s_k for _n, s_k, _c, d_k in vis_claims if d_k is not None and o in d_k]
                d_adj[o] = [
                    si
                    for si, u_b in enumerate(dev_slot_units)
                    if all(u_b.issubset(s_k) for s_k in req_scopes_d)
                    and all(o in fs_d for fs_s, fs_d in full_d_selectors if u_b.issubset(fs_s))
                ]
            if not _kuhn_matches_all(d_adj, len(dev_slot_units)):
                errors.append(
                    "conflicting visible ordinal assumptions across spec selectors "
                    "(logical device ordinals have no valid multi-selector assignment)"
                )

    def _has_consistent_host_layout() -> str:
        def _matching_count_small(n_items: int) -> int:
            a, b = 1, 1
            for k in range(2, n_items + 1):
                a, b = b, b + (k - 1) * a
            return b

        def _enum_matchings(items: Tuple[str, ...]) -> List[Dict[str, frozenset[str]]]:
            if len(items) < 2:
                return [{}]
            first = items[0]
            rest = items[1:]
            res = _enum_matchings(rest)
            for p_idx, partner in enumerate(rest):
                rem = rest[:p_idx] + rest[p_idx + 1 :]
                pair = frozenset((first, partner))
                for sub in _enum_matchings(rem):
                    merged_pm = dict(sub)
                    merged_pm[first] = pair
                    merged_pm[partner] = pair
                    res.append(merged_pm)
            return res

        def _pair_list_pm(
            pairs_list: Sequence[Tuple[str, str]],
        ) -> Dict[str, frozenset[str]]:
            pm: Dict[str, frozenset[str]] = {}
            for u, v in pairs_list:
                pr = frozenset((u, v))
                pm[u] = pr
                pm[v] = pr
            return pm

        all_bk_keys = sorted(free_buckets)
        bucket_sets = {bk: frozenset(free_buckets[bk]) for bk in all_bk_keys}
        zero_preds: List[Callable[[Optional[int], Dict[str, frozenset[str]]], bool]] = []
        sym_global_preds: List[
            Callable[[Optional[int], Dict[str, frozenset[str]]], bool]
        ] = []
        comp_parent = {bk: bk for bk in all_bk_keys}

        def _find_comp(x: Tuple[str, Tuple[str, Optional[int], str]]) -> Tuple[str, Tuple[str, Optional[int], str]]:
            while comp_parent[x] != x:
                comp_parent[x] = comp_parent[comp_parent[x]]
                x = comp_parent[x]
            return x

        def _union_comp(
            a: Tuple[str, Tuple[str, Optional[int], str]],
            b: Tuple[str, Tuple[str, Optional[int], str]],
        ) -> None:
            ra, rb = _find_comp(a), _find_comp(b)
            if ra != rb:
                comp_parent[rb] = ra

        raw_sub_preds: List[
            Tuple[
                List[Tuple[str, Tuple[str, Optional[int], str]]],
                frozenset[str],
                Callable[[Optional[int], Dict[str, frozenset[str]]], bool],
            ]
        ] = []
        for s_bdfs, pred in scope_constraints:
            touched = [bk for bk in all_bk_keys if s_bdfs & bucket_sets[bk]]
            # Any singleton scope (<= 1 BDF, e.g. `pci-*`) cannot contain a
            # 2-function pair, so partner maps never affect it; keep it in
            # `zero_preds` so per-BDF singletons never defeat symmetry reduction.
            if not touched or len(s_bdfs) <= 1:
                zero_preds.append(pred)
            elif all(bucket_sets[bk].issubset(s_bdfs) for bk in touched):
                sym_global_preds.append(pred)
            else:
                for bk in touched[1:]:
                    _union_comp(touched[0], bk)
                raw_sub_preds.append((touched, s_bdfs, pred))

        comp_buckets: Dict[
            Tuple[str, Tuple[str, Optional[int], str]],
            List[Tuple[str, Tuple[str, Optional[int], str]]],
        ] = {}
        for bk in all_bk_keys:
            comp_buckets.setdefault(_find_comp(bk), []).append(bk)

        comp_preds_map: Dict[
            Tuple[str, Tuple[str, Optional[int], str]],
            List[
                Tuple[
                    frozenset[str],
                    Callable[[Optional[int], Dict[str, frozenset[str]]], bool],
                ]
            ],
        ] = {ck: [] for ck in comp_buckets}
        for touched, s_bdfs, pred in raw_sub_preds:
            comp_preds_map[_find_comp(touched[0])].append((s_bdfs, pred))

        def _solve_component(
            comp_bks: Sequence[Tuple[str, Tuple[str, Optional[int], str]]],
            lm: Optional[int],
            comp_preds: Sequence[
                Tuple[
                    frozenset[str],
                    Callable[[Optional[int], Dict[str, frozenset[str]]], bool],
                ]
            ],
        ) -> Tuple[Dict[Tuple[int, ...], Dict[str, frozenset[str]]], bool]:
            active_bks = [
                bk
                for bk in comp_bks
                if not (bk[0] == "tpu7x" and lm == 1) and len(free_buckets[bk]) >= 2
            ]
            if not active_bks:
                if all(p(lm, {}) for _sb, p in comp_preds):
                    return {(): {}}, False
                return {}, False
            bk_idx_map = {bk: i for i, bk in enumerate(active_bks)}
            comp_prod = 1
            for bk in active_bks:
                comp_prod *= _matching_count_small(len(free_buckets[bk]))
                if comp_prod > 4096:
                    break
            if comp_prod <= 4096:
                acc_s: List[Tuple[List[int], Dict[str, frozenset[str]]]] = [
                    ([0] * len(active_bks), {})
                ]
                for bk in active_bks:
                    bi = bk_idx_map[bk]
                    items = tuple(free_buckets[bk])
                    part_maps = (
                        _enum_matchings(items)
                        if comp_preds
                        else [
                            _pair_list_pm(
                                [(items[2 * j], items[2 * j + 1]) for j in range(pc)]
                            )
                            for pc in range(len(items) // 2 + 1)
                        ]
                    )
                    nxt_s: List[Tuple[List[int], Dict[str, frozenset[str]]]] = []
                    for p_part in part_maps:
                        pc = len(p_part) // 2
                        for cnts, pm in acc_s:
                            nc = list(cnts)
                            nc[bi] = pc
                            nm = dict(pm)
                            nm.update(p_part)
                            nxt_s.append((nc, nm))
                    acc_s = nxt_s
                out_reps: Dict[Tuple[int, ...], Dict[str, frozenset[str]]] = {}
                for cnts, pm in acc_s:
                    kt = tuple(cnts)
                    if kt not in out_reps and all(p(lm, pm) for _sb, p in comp_preds):
                        out_reps[kt] = pm
                return out_reps, False

            # > 4096 component states: exact signature-symmetry collapsing backtracking.
            sig_by_bdf: Dict[str, Tuple[int, ...]] = {}
            ordered_items: Dict[
                Tuple[str, Tuple[str, Optional[int], str]], Tuple[str, ...]
            ] = {}
            for bk in active_bks:
                for b in free_buckets[bk]:
                    sig_by_bdf[b] = tuple(
                        pi for pi, (sb, _fn) in enumerate(comp_preds) if b in sb
                    )
                ordered_items[bk] = tuple(
                    sorted(
                        free_buckets[bk],
                        key=lambda b: (not bool(sig_by_bdf[b]), sig_by_bdf[b], b),
                    )
                )
            bt_results: Dict[Tuple[int, ...], Dict[str, frozenset[str]]] = {}
            bt_work = [20000]
            bt_exhausted = [False]

            def _bt(
                bi_pos: int,
                rem: Tuple[str, ...],
                cur_pm: Dict[str, frozenset[str]],
                cur_cnts: List[int],
            ) -> None:
                if bt_work[0] <= 0:
                    bt_exhausted[0] = True
                    return
                bt_work[0] -= 1
                if bi_pos >= len(active_bks):
                    kt = tuple(cur_cnts)
                    if kt not in bt_results and all(
                        p(lm, cur_pm) for _sb, p in comp_preds
                    ):
                        bt_results[kt] = dict(cur_pm)
                    return
                next_rem = (
                    ordered_items[active_bks[bi_pos + 1]]
                    if bi_pos + 1 < len(active_bks)
                    else ()
                )
                if len(rem) < 2:
                    _bt(bi_pos + 1, next_rem, cur_pm, cur_cnts)
                    return
                rem_sigs = {sig_by_bdf[b] for b in rem}
                if len(rem_sigs) == 1:
                    base_c = cur_cnts[bi_pos]
                    for pc in range(len(rem) // 2 + 1):
                        added = _pair_list_pm(
                            [(rem[2 * j], rem[2 * j + 1]) for j in range(pc)]
                        )
                        cur_pm.update(added)
                        cur_cnts[bi_pos] = base_c + pc
                        _bt(bi_pos + 1, next_rem, cur_pm, cur_cnts)
                        for rk in added:
                            cur_pm.pop(rk, None)
                        if bt_exhausted[0]:
                            break
                    cur_cnts[bi_pos] = base_c
                    return
                first = rem[0]
                rest = rem[1:]
                _bt(bi_pos, rest, cur_pm, cur_cnts)
                if bt_exhausted[0]:
                    return
                tried_sigs: set[Tuple[int, ...]] = set()
                for p_i, partner in enumerate(rest):
                    if bt_exhausted[0]:
                        break
                    psig = sig_by_bdf[partner]
                    if psig in tried_sigs:
                        continue
                    tried_sigs.add(psig)
                    pair = frozenset((first, partner))
                    cur_pm[first] = pair
                    cur_pm[partner] = pair
                    cur_cnts[bi_pos] += 1
                    _bt(bi_pos, rest[:p_i] + rest[p_i + 1 :], cur_pm, cur_cnts)
                    cur_cnts[bi_pos] -= 1
                    cur_pm.pop(first, None)
                    cur_pm.pop(partner, None)

            _bt(0, ordered_items[active_bks[0]], {}, [0] * len(active_bks))
            return bt_results, bt_exhausted[0]

        cand_modes: List[Optional[int]]
        if has_live_tpu7x:
            cand_modes = [
                m
                for m in sorted(allowed_tpu7x_modes)
                if (m != 1 or mode1_allowed)
            ]
        else:
            cand_modes = [None]

        comp_keys_sorted = sorted(comp_buckets)
        any_exhausted = False
        for lm in cand_modes:
            if not all(p(lm, {}) for p in zero_preds):
                continue
            comp_rep_lists: List[List[Dict[str, frozenset[str]]]] = []
            possible = True
            for ck in comp_keys_sorted:
                solved, comp_exh = _solve_component(
                    comp_buckets[ck], lm, comp_preds_map[ck]
                )
                if comp_exh:
                    any_exhausted = True
                if not solved:
                    possible = False
                    break
                comp_rep_lists.append(list(solved.values()))
            if not possible:
                continue
            if not sym_global_preds:
                return "consistent"
            comp_rep_lists.sort(key=len)
            global_work = [20000]
            global_exhausted = [False]

            def _dfs_global(
                comp_pos: int, cur_gpm: Dict[str, frozenset[str]]
            ) -> bool:
                if global_work[0] <= 0:
                    global_exhausted[0] = True
                    return False
                if comp_pos >= len(comp_rep_lists):
                    global_work[0] -= 1
                    return all(gp(lm, cur_gpm) for gp in sym_global_preds)
                for c_pm in comp_rep_lists[comp_pos]:
                    if global_work[0] <= 0:
                        global_exhausted[0] = True
                        return False
                    if c_pm:
                        cur_gpm.update(c_pm)
                    if _dfs_global(comp_pos + 1, cur_gpm):
                        return True
                    if c_pm:
                        for rk in c_pm:
                            cur_gpm.pop(rk, None)
                    if global_exhausted[0]:
                        return False
                return False

            if _dfs_global(0, {}):
                return "consistent"
            if global_exhausted[0]:
                any_exhausted = True
        return "budget_exhausted" if any_exhausted else "contradiction"

    tpu7x_mode_conflict = has_live_tpu7x and not allowed_tpu7x_modes
    if tpu7x_mode_conflict:
        errors.append(
            "conflicting Ironwood tpu7x PCI layout assumptions across spec selectors "
            "(1-fn and 2-fn layouts cannot hold simultaneously on live host)"
        )
    elif chip_id_map is None and scope_constraints:
        layout_status = _has_consistent_host_layout()
        if layout_status == "budget_exhausted":
            unverifiable.append(
                "cross-selector chip-pairing verification exceeded search budget; "
                "supply --chip-id-map to verify"
            )
        elif layout_status != "consistent":
            errors.append(
                "conflicting chip-pairing or capacity assumptions across spec selectors "
                "(no single physical chip assignment satisfies all selectors simultaneously)"
            )

    return errors, unverifiable


def verify_spec_against_host(
    spec: Any,
    *,
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
    iommu_dev_path: Optional[Path] = None,
    vfio_mode: str = "auto",
    chip_id_map: Optional[Dict[str, int]] = None,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_generations: Optional[Sequence[str]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> List[str]:
    """Revalidate all effective global and per-device CDI nodes against live host VFIO/iommufd state."""
    confirmed, unverifiable = _verify_spec_against_host_detailed(
        spec,
        sysfs_root=sysfs_root,
        dev_root=dev_root,
        iommu_dev_path=iommu_dev_path,
        vfio_mode=vfio_mode,
        chip_id_map=chip_id_map,
        observed_domain_bdfs=observed_domain_bdfs,
        observed_generations=observed_generations,
        observed_tpu7x_two_fn=observed_tpu7x_two_fn,
    )
    return confirmed + unverifiable


def _write_spec_atomic(path: Path, rendered: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(rendered)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _invalidate_spec(path: Path) -> Tuple[bool, Optional[str]]:
    """Remove a stale CDI spec file if present. Returns (removed, cleanup_error)."""
    try:
        if path.exists() or path.is_symlink():
            path.unlink()
            return True, None
    except OSError as exc:
        return False, str(exc)
    return False, None


def _format_invalidation_suffix(path: Path, removed: bool, cleanup_err: Optional[str]) -> str:
    if removed:
        return f" (removed stale {path})"
    if cleanup_err:
        return f" (FAILED to remove stale {path}: {cleanup_err})"
    return ""


def reconcile_cdi_spec(
    output_path: Path,
    *,
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
    kind: str = CDI_KIND,
    network_mode: str = "host",
    single_host_env: bool = False,
    iommu_dev_path: Optional[Path] = None,
    cdi_version: str = DEFAULT_CDI_VERSION,
    vfio_mode: str = "auto",
    chip_id_map: Optional[Dict[str, int]] = None,
    omit_visible_env: bool = False,
    observed_domain_bdfs: Optional[Dict[Tuple[str, Optional[int], str], set[str]]] = None,
    observed_bdf_generations: Optional[Dict[str, str]] = None,
    observed_generations: Optional[set[str] | Sequence[str]] = None,
    observed_tpu7x_two_fn: bool = False,
) -> Tuple[bool, str]:
    """Generate, validate, and atomically publish a live CDI spec, invalidating stale files on error."""
    if not isinstance(kind, str) or not _CDI_KIND_RE.match(kind):
        return False, f"Invalid CDI kind {kind!r} (existing spec preserved)"
    if network_mode not in NETWORK_MODES:
        return False, f"Invalid network_mode {network_mode!r} (existing spec preserved)"
    if not isinstance(cdi_version, str) or cdi_version not in SUPPORTED_CDI_VERSIONS:
        return False, f"Unsupported CDI version {cdi_version!r} (existing spec preserved)"
    if vfio_mode not in VFIO_MODES:
        return False, f"Invalid vfio_mode {vfio_mode!r} (existing spec preserved)"

    # Keep caller-managed in-memory `sync` observations separate from disk
    # history so persisted specs without a verified boot-id match never
    # promote `tpu7x` topology into fresh discovery or host validation.
    disk_domains, disk_gens, disk_gen_names, disk_two_fn, disk_pos_boot = (
        _load_disk_same_boot_history(output_path)
    )
    caller_observed: _ObservedDomainBdfs = _ObservedDomainBdfs(
        {k: set(v) for k, v in (observed_domain_bdfs or {}).items()},
        tpu7x_two_fn=bool(
            observed_tpu7x_two_fn
            or getattr(observed_domain_bdfs, "tpu7x_two_fn", False)
        ),
    )
    caller_gens: Dict[str, str] = dict(observed_bdf_generations or {})
    caller_gen_names: set[str] = {
        str(g).strip()
        for g in (observed_generations or ())
        if isinstance(g, str) and str(g).strip()
    }
    caller_gen_names.update(g for g in caller_gens.values() if g)

    try:
        chips, vfio_container, full_pci_inventory = _discover_tpu_chips_with_inventory(
            sysfs_root=sysfs_root,
            dev_root=dev_root,
            allow_missing_vfio=False,
            iommu_dev_path=iommu_dev_path,
            vfio_mode=vfio_mode,
        )
        live_bridges = _scan_pcie_bridge_roots(sysfs_root)
        f_disk_doms, f_disk_gens, f_disk_gen_names, f_disk_two_fn = (
            _filter_disk_history_for_inventory(
                disk_domains,
                disk_gens,
                disk_gen_names,
                disk_two_fn,
                disk_pos_boot,
                full_pci_inventory,
                chip_id_map=chip_id_map,
                bridge_bus_to_roots=live_bridges,
            )
        )
        prior_observed: _ObservedDomainBdfs = _ObservedDomainBdfs(
            {k: set(v) for k, v in caller_observed.items()},
            tpu7x_two_fn=bool(caller_observed.tpu7x_two_fn or f_disk_two_fn),
        )
        for d_k, bdfs_s in f_disk_doms.items():
            prior_observed.setdefault(d_k, set()).update(bdfs_s)
        prior_observed_gens: Dict[str, str] = dict(caller_gens)
        for b_k, g_v in f_disk_gens.items():
            prior_observed_gens.setdefault(b_k, g_v)
        prior_observed_gen_names = set(caller_gen_names) | set(f_disk_gen_names)
        prior_tpu7x_two_fn = bool(caller_observed.tpu7x_two_fn or f_disk_two_fn)

        merged_observed = _merge_observed_domain_bdfs(prior_observed, full_pci_inventory)
        merged_observed_gens = dict(prior_observed_gens)
        merged_observed_gen_names = set(prior_observed_gen_names)
        verify_observed = _merge_observed_domain_bdfs(caller_observed, full_pci_inventory)
        verify_gen_names = set(caller_gen_names)
        if disk_pos_boot:
            for d_k, bdfs_s in f_disk_doms.items():
                verify_observed.setdefault(d_k, set()).update(bdfs_s)
            verify_gen_names.update(f_disk_gen_names)
        verify_two_fn = bool(caller_observed.tpu7x_two_fn or f_disk_two_fn)

        for inv_c in full_pci_inventory:
            merged_observed_gens[inv_c.pci_bdf] = inv_c.generation
            merged_observed_gen_names.add(inv_c.generation)
            verify_gen_names.add(inv_c.generation)
        if observed_bdf_generations is not None:
            observed_bdf_generations.update(merged_observed_gens)
        if isinstance(observed_generations, set):
            observed_generations.update(merged_observed_gen_names)
        spec = build_cdi_spec(
            chips,
            vfio_container,
            kind=kind,
            network_mode=network_mode,
            single_host_env=single_host_env,
            cdi_version=cdi_version,
            chip_id_map=chip_id_map,
            omit_visible_env=omit_visible_env,
            host_pci_inventory=full_pci_inventory,
            observed_domain_bdfs=merged_observed,
            observed_bdf_generations=merged_observed_gens,
            observed_generations=sorted(merged_observed_gen_names),
            bridge_bus_to_roots=live_bridges,
            observed_tpu7x_two_fn=prior_tpu7x_two_fn,
        )
        built_two_fn = bool(
            prior_tpu7x_two_fn or _extract_observed_tpu7x_two_fn_from_spec(spec)
        )
        if isinstance(merged_observed, _ObservedDomainBdfs):
            merged_observed.tpu7x_two_fn = built_two_fn
        if isinstance(verify_observed, _ObservedDomainBdfs):
            verify_observed.tpu7x_two_fn = bool(
                verify_two_fn or _extract_observed_tpu7x_two_fn_from_spec(spec)
            )
        if observed_domain_bdfs is not None:
            observed_domain_bdfs.clear()
            for d_k, bdfs_s in merged_observed.items():
                observed_domain_bdfs[d_k] = set(bdfs_s)
            if isinstance(observed_domain_bdfs, _ObservedDomainBdfs):
                observed_domain_bdfs.tpu7x_two_fn = built_two_fn
        verify_two_fn = bool(verify_two_fn or _extract_observed_tpu7x_two_fn_from_spec(spec))
    except Exception as exc:  # noqa: BLE001
        removed, cleanup_err = _invalidate_spec(output_path)
        suffix = _format_invalidation_suffix(output_path, removed, cleanup_err)
        return False, f"discovery failed: {exc}{suffix}"

    errors = validate_cdi_spec(spec)
    if not errors:
        errors.extend(
            verify_spec_against_host(
                spec,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                iommu_dev_path=iommu_dev_path,
                vfio_mode=vfio_mode,
                chip_id_map=chip_id_map,
                observed_domain_bdfs=verify_observed,
                observed_generations=sorted(verify_gen_names),
                observed_tpu7x_two_fn=verify_two_fn,
            )
        )
    if errors:
        removed, cleanup_err = _invalidate_spec(output_path)
        suffix = _format_invalidation_suffix(output_path, removed, cleanup_err)
        return False, f"validation failed: {'; '.join(errors)}{suffix}"

    rendered = json.dumps(spec, indent=2) + "\n"
    try:
        if output_path.exists() and output_path.read_text(encoding="utf-8") == rendered:
            return True, f"unchanged ({len(chips)} chip(s), kind={kind}) at {output_path}"
    except OSError:
        pass

    try:
        _write_spec_atomic(output_path, rendered)
    except OSError as exc:
        removed, cleanup_err = _invalidate_spec(output_path)
        suffix = _format_invalidation_suffix(output_path, removed, cleanup_err)
        return False, f"publication failed: {exc}{suffix}"

    return True, f"updated CNCF CDI v{cdi_version} spec ({len(chips)} chip(s), kind={kind}) at {output_path}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="freetpu-cdi",
        description=f"FreeTPU CNCF CDI (default v{DEFAULT_CDI_VERSION}) spec generator & container toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser(
        "generate",
        help=(
            f"Write a point-in-time boot/topology CNCF CDI (default v{DEFAULT_CDI_VERSION}) JSON snapshot "
            "(before any VFIO/PCI unbind or rebind: stop consumers, stop `sync` if "
            "running, remove the CDI spec and confirm runtime withdrawal, rebind, "
            "then regenerate)."
        ),
    )
    gen.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CDI JSON path (default boot-scoped tmpfs: {DEFAULT_OUTPUT_PATH}).",
    )
    gen.add_argument(
        "--stdout",
        action="store_true",
        help="Print generated CDI JSON to stdout instead of writing a file.",
    )
    gen.add_argument(
        "--validate",
        action="store_true",
        help="Validate generated CDI spec against CNCF CDI rules before emitting.",
    )
    gen.add_argument(
        "--kind",
        default=CDI_KIND,
        help=f"CDI vendor/class kind (default: {CDI_KIND}).",
    )
    gen.add_argument(
        "--cdi-version",
        choices=list(SUPPORTED_CDI_VERSIONS),
        default=DEFAULT_CDI_VERSION,
        help=(
            f"CNCF CDI spec version to emit (default: {DEFAULT_CDI_VERSION}, "
            "the minimum version needed by generated fields and compatible with "
            "unaffected/patched containerd releases: 2.0.x, >=2.1.9, >=2.2.5, "
            ">=2.3.2, >=2.4.0)."
        ),
    )
    gen.add_argument(
        "--vfio-mode",
        choices=sorted(VFIO_MODES),
        default="auto",
        help=(
            "VFIO device interface mode: 'auto' (default: preserves legacy VFIO "
            "/dev/vfio/<group> + /dev/vfio/vfio whenever usable, falling back to "
            "iommufd only when legacy /dev/vfio/vfio is absent and /dev/iommu exists), "
            "'legacy', or 'iommufd'/'cdev' (explicit Linux 6.8+ iommufd cdev opt-in)."
        ),
    )
    gen.add_argument(
        "--network-mode",
        choices=sorted(NETWORK_MODES),
        default="host",
        help=(
            "Container networking mode (default: 'host', preserving workload-provided "
            "libtpu peer discovery, visibility, and host bounds for multi-host compatibility; "
            "pass 'isolated' or --single-host-env to opt into single-host loopback "
            "Megascale/bounds/MDS-skip overrides)."
        ),
    )
    gen.add_argument(
        "--single-host-env",
        action="store_true",
        default=False,
        help=(
            "Opt in to injecting single-host isolated libtpu env overrides "
            "(MEGASCALE_COORDINATOR_ADDRESS=127.0.0.1:8353, TPU_HOST_BOUNDS=1,1,1, "
            "TPU_WORKER_HOSTNAMES=localhost, TPU_WORKER_ID=0, TPU_SKIP_MDS_QUERY=true, "
            "plus TPU_CHIPS_PER_HOST_BOUNDS, TPU_ACCELERATOR_TYPE, and verified "
            "TPU_VISIBLE_CHIPS / TPU_VISIBLE_DEVICES when runtime ordinals are verified "
            "via sysfs chip_id or --chip-id-map unless --omit-visible-env is set)."
        ),
    )
    gen.add_argument(
        "--omit-visible-env",
        action="store_true",
        default=False,
        help=(
            "With --single-host-env, omit TPU_VISIBLE_CHIPS and TPU_VISIBLE_DEVICES "
            "while keeping isolated networking and topology settings (for slice-aware "
            "multi-process launchers such as PyTorch/XLA that set both process count "
            "and each rank's assigned chip ID rather than inheriting a full-slice mask)."
        ),
    )
    gen.add_argument(
        "--chip-id-map",
        default=None,
        help=(
            "Optional JSON object or file path mapping PCI BDF -> verified runtime "
            "chip/device ordinal (used with --single-host-env to emit authoritative "
            "TPU_VISIBLE_CHIPS / TPU_VISIBLE_DEVICES on sub-host slices)."
        ),
    )
    gen.add_argument(
        "--sysfs-root",
        type=Path,
        default=Path("/sys"),
        help="Sysfs root path (default: /sys).",
    )
    gen.add_argument(
        "--dev-root",
        type=Path,
        default=Path("/dev"),
        help="Devfs root path (default: /dev).",
    )
    gen.add_argument(
        "--iommu-dev",
        type=Path,
        default=None,
        help="Optional override path for /dev/iommu probing (default: <dev-root>/iommu).",
    )
    gen.add_argument(
        "--allow-missing-vfio",
        action="store_true",
        help="Do not fail if /dev/vfio nodes are absent (dry-run inspection only; requires --stdout).",
    )

    val = sub.add_parser(
        "validate",
        help="Validate a CNCF CDI JSON spec file (or '-' for stdin).",
    )
    val.add_argument(
        "spec_path",
        help="Path to CDI JSON file, or '-' to read from stdin.",
    )
    val.add_argument(
        "--check-host",
        action="store_true",
        help="Also revalidate every VFIO/iommufd unit's PCI BDF identity and isolation against live sysfs.",
    )
    val.add_argument(
        "--remove-if-stale",
        action="store_true",
        help="With --check-host, unlink spec_path if live host VFIO verification fails.",
    )
    val.add_argument(
        "--vfio-mode",
        choices=sorted(VFIO_MODES),
        default="auto",
        help="VFIO interface mode for --check-host (default: auto, matching spec's declared mode).",
    )
    val.add_argument(
        "--sysfs-root",
        type=Path,
        default=Path("/sys"),
        help="Sysfs root path for --check-host (default: /sys).",
    )
    val.add_argument(
        "--dev-root",
        type=Path,
        default=Path("/dev"),
        help="Devfs root path for --check-host (default: /dev).",
    )
    val.add_argument(
        "--iommu-dev",
        type=Path,
        default=None,
        help="Optional override path for /dev/iommu probing in --check-host mode.",
    )
    val.add_argument(
        "--chip-id-map",
        default=None,
        help=(
            "Optional JSON object or file path mapping PCI BDF -> verified runtime "
            "chip/device ordinal (used with --check-host to verify numeric range aliases)."
        ),
    )

    sync = sub.add_parser(
        "sync",
        help=(
            "Continuously reconcile a boot-scoped CDI spec against live VFIO/iommufd topology, "
            "removing stale specs on drift/error (before any planned VFIO/PCI unbind or "
            "rebind: stop affected consumers, stop/pause `sync` so it cannot recreate "
            "the spec during maintenance, delete the CDI spec and confirm the runtime "
            "withdrew its selectors, rebind, then resume `sync`)."
        ),
    )
    sync.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CDI JSON path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    sync.add_argument(
        "--interval",
        type=float,
        default=15.0,
        help="Revalidation interval in seconds (default: 15.0).",
    )
    sync.add_argument(
        "--once",
        action="store_true",
        help="Run a single reconciliation pass and exit (0 if valid, 1 if invalidated).",
    )
    sync.add_argument(
        "--unlink-on-exit",
        action="store_true",
        help="Remove the published CDI spec file on graceful shutdown (SIGTERM/SIGINT).",
    )
    sync.add_argument(
        "--kind",
        default=CDI_KIND,
        help=f"CDI vendor/class kind (default: {CDI_KIND}).",
    )
    sync.add_argument(
        "--cdi-version",
        choices=list(SUPPORTED_CDI_VERSIONS),
        default=DEFAULT_CDI_VERSION,
        help=f"CNCF CDI spec version to emit (default: {DEFAULT_CDI_VERSION}).",
    )
    sync.add_argument(
        "--vfio-mode",
        choices=sorted(VFIO_MODES),
        default="auto",
        help="VFIO device interface mode ('auto' default, 'legacy', or 'iommufd'/'cdev').",
    )
    sync.add_argument(
        "--network-mode",
        choices=sorted(NETWORK_MODES),
        default="host",
        help="Container networking mode ('host' default preserving workload env; 'isolated' or --single-host-env opts into single-host overrides).",
    )
    sync.add_argument(
        "--single-host-env",
        action="store_true",
        default=False,
        help="Opt in to injecting single-host isolated libtpu environment overrides.",
    )
    sync.add_argument(
        "--omit-visible-env",
        action="store_true",
        default=False,
        help=(
            "With --single-host-env, omit TPU_VISIBLE_CHIPS and TPU_VISIBLE_DEVICES "
            "for slice-aware multi-process launchers (e.g. PyTorch/XLA) that set both "
            "process count and each rank's assigned chip ID."
        ),
    )
    sync.add_argument(
        "--sysfs-root",
        type=Path,
        default=Path("/sys"),
        help="Sysfs root path (default: /sys).",
    )
    sync.add_argument(
        "--dev-root",
        type=Path,
        default=Path("/dev"),
        help="Devfs root path (default: /dev).",
    )
    sync.add_argument(
        "--iommu-dev",
        type=Path,
        default=None,
        help="Optional override path for /dev/iommu probing (default: <dev-root>/iommu).",
    )
    sync.add_argument(
        "--chip-id-map",
        default=None,
        help=(
            "Optional JSON object or file path mapping PCI BDF -> verified runtime "
            "chip/device ordinal for --single-host-env sub-host slice visibility."
        ),
    )

    dargs = sub.add_parser(
        "docker-args",
        help="Print recommended Docker / Podman CLI flags for FreeTPU CDI passthrough.",
    )
    dargs.add_argument(
        "--device",
        default="all",
        help="CDI device selector suffix (default: all -> <kind>=all).",
    )
    dargs.add_argument(
        "--kind",
        default=CDI_KIND,
        help=f"CDI vendor/class kind (default: {CDI_KIND}).",
    )
    dargs.add_argument(
        "--network-mode",
        choices=sorted(NETWORK_MODES),
        default="isolated",
        help="Container networking mode (default: isolated omits --net=host; 'host' adds --net=host).",
    )
    dargs.add_argument(
        "--cap-ipc-lock",
        action="store_true",
        help="Emit --cap-add=IPC_LOCK instead of --ulimit memlock=-1:-1 (fallback when RLIMIT_MEMLOCK cannot be raised).",
    )
    return parser


def _revalidate_existing_spec_on_map_failure(
    output_path: Path,
    *,
    sysfs_root: Path,
    dev_root: Path,
    iommu_dev_path: Optional[Path],
    vfio_mode: str,
) -> str:
    """Validate any already-published CDI spec against live PCI/VFIO hardware
    when `--chip-id-map` cannot be loaded or reloaded, withdrawing it
    immediately on confirmed hardware drift while preserving intact hardware specs.
    """
    if not output_path.exists():
        return ""
    confirmed_drift: List[str] = []
    try:
        existing_spec = _load_json_strict_keys(output_path.read_text(encoding="utf-8"))
        confirmed_drift.extend(validate_cdi_spec(existing_spec))
        if not confirmed_drift:
            # Always revalidate the already-published spec in ITS OWN VFIO mode
            # (not a newly requested CLI `--vfio-mode`) so a failed map load while
            # switching modes never deletes a healthy spec without a replacement.
            existing_mode = _detect_spec_vfio_mode(existing_spec)
            reval_vfio_mode = existing_mode if existing_mode != "auto" else vfio_mode
            host_confirmed, _unverifiable = _verify_spec_against_host_detailed(
                existing_spec,
                sysfs_root=sysfs_root,
                dev_root=dev_root,
                iommu_dev_path=iommu_dev_path,
                vfio_mode=reval_vfio_mode,
                chip_id_map=None,
            )
            confirmed_drift.extend(host_confirmed)
    except Exception as check_exc:  # noqa: BLE001
        confirmed_drift.append(f"existing spec unreadable: {check_exc}")
    if confirmed_drift:
        removed, cleanup_err = _invalidate_spec(output_path)
        inv = _format_invalidation_suffix(output_path, removed, cleanup_err)
        return f"; confirmed hardware drift ({confirmed_drift[0]}){inv}"
    return ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "generate":
        if not isinstance(args.kind, str) or not _CDI_KIND_RE.match(args.kind):
            sys.stderr.write(f"freetpu-cdi generate failed: Invalid CDI kind {args.kind!r}\n")
            return 1
        if args.allow_missing_vfio and not args.stdout:
            sys.stderr.write(
                "freetpu-cdi generate failed: --allow-missing-vfio is for dry-run inspection only "
                "and requires --stdout (refusing to overwrite a live CDI spec file)\n"
            )
            return 1

        try:
            parsed_chip_map = _load_chip_id_map(args.chip_id_map)
        except Exception as exc:  # noqa: BLE001
            drift_suffix = ""
            if not args.stdout and not args.allow_missing_vfio:
                drift_suffix = _revalidate_existing_spec_on_map_failure(
                    args.output,
                    sysfs_root=args.sysfs_root,
                    dev_root=args.dev_root,
                    iommu_dev_path=args.iommu_dev,
                    vfio_mode=args.vfio_mode,
                )
            sys.stderr.write(
                f"freetpu-cdi generate failed: invalid --chip-id-map: {exc}{drift_suffix}\n"
            )
            return 1

        if not args.stdout and not args.allow_missing_vfio:
            (
                disk_gen_observed,
                disk_gen_observed_gens,
                disk_gen_observed_names,
                disk_gen_tpu7x_two_fn,
                disk_gen_pos_boot,
            ) = _load_disk_same_boot_history(args.output)
        else:
            disk_gen_observed = {}
            disk_gen_observed_gens = {}
            disk_gen_observed_names = set()
            disk_gen_tpu7x_two_fn = False
            disk_gen_pos_boot = False
        try:
            chips, vfio_container, full_pci_inventory = _discover_tpu_chips_with_inventory(
                sysfs_root=args.sysfs_root,
                dev_root=args.dev_root,
                allow_missing_vfio=args.allow_missing_vfio,
                iommu_dev_path=args.iommu_dev,
                vfio_mode=args.vfio_mode,
            )
            gen_bridges = _scan_pcie_bridge_roots(args.sysfs_root)
            (
                prior_gen_observed,
                prior_gen_observed_gens,
                prior_gen_observed_gen_names,
                prior_gen_tpu7x_two_fn,
            ) = _filter_disk_history_for_inventory(
                disk_gen_observed,
                disk_gen_observed_gens,
                disk_gen_observed_names,
                disk_gen_tpu7x_two_fn,
                disk_gen_pos_boot,
                full_pci_inventory,
                chip_id_map=parsed_chip_map,
                bridge_bus_to_roots=gen_bridges,
            )
            merged_gen_observed = _merge_observed_domain_bdfs(
                prior_gen_observed, full_pci_inventory
            )
            merged_gen_observed_gens = dict(prior_gen_observed_gens)
            merged_gen_observed_gen_names = set(prior_gen_observed_gen_names)
            for inv_c in full_pci_inventory:
                merged_gen_observed_gens[inv_c.pci_bdf] = inv_c.generation
                merged_gen_observed_gen_names.add(inv_c.generation)
            spec = build_cdi_spec(
                chips,
                vfio_container,
                kind=args.kind,
                network_mode=args.network_mode,
                single_host_env=args.single_host_env,
                cdi_version=args.cdi_version,
                chip_id_map=parsed_chip_map,
                omit_visible_env=args.omit_visible_env,
                host_pci_inventory=full_pci_inventory,
                observed_domain_bdfs=merged_gen_observed,
                observed_bdf_generations=merged_gen_observed_gens,
                observed_generations=sorted(merged_gen_observed_gen_names),
                bridge_bus_to_roots=gen_bridges,
                observed_tpu7x_two_fn=prior_gen_tpu7x_two_fn,
            )
        except Exception as exc:  # noqa: BLE001
            if not args.stdout and not args.allow_missing_vfio:
                removed, cleanup_err = _invalidate_spec(args.output)
                if removed:
                    sys.stderr.write(f"Removed stale CDI spec at {args.output}\n")
                elif cleanup_err:
                    sys.stderr.write(f"Failed to remove stale CDI spec at {args.output}: {cleanup_err}\n")
            sys.stderr.write(f"freetpu-cdi generate failed: {exc}\n")
            return 1

        if args.validate:
            errors = validate_cdi_spec(spec)
            if not errors and not args.allow_missing_vfio:
                errors.extend(
                    verify_spec_against_host(
                        spec,
                        sysfs_root=args.sysfs_root,
                        dev_root=args.dev_root,
                        iommu_dev_path=args.iommu_dev,
                        vfio_mode=args.vfio_mode,
                        chip_id_map=parsed_chip_map,
                        observed_domain_bdfs=merged_gen_observed,
                        observed_generations=sorted(merged_gen_observed_gen_names),
                        observed_tpu7x_two_fn=prior_gen_tpu7x_two_fn,
                    )
                )
            if errors:
                if not args.stdout and not args.allow_missing_vfio:
                    removed, cleanup_err = _invalidate_spec(args.output)
                    if removed:
                        sys.stderr.write(f"Removed stale CDI spec at {args.output}\n")
                    elif cleanup_err:
                        sys.stderr.write(f"Failed to remove stale CDI spec at {args.output}: {cleanup_err}\n")
                for err in errors:
                    sys.stderr.write(f"CDI validation error: {err}\n")
                return 1

        rendered = json.dumps(spec, indent=2) + "\n"
        if args.stdout:
            sys.stdout.write(rendered)
            return 0

        try:
            _write_spec_atomic(args.output, rendered)
        except OSError as exc:
            removed, cleanup_err = _invalidate_spec(args.output)
            if removed:
                sys.stderr.write(f"Removed stale CDI spec at {args.output}\n")
            elif cleanup_err:
                sys.stderr.write(f"Failed to remove stale CDI spec at {args.output}: {cleanup_err}\n")
            sys.stderr.write(f"freetpu-cdi generate failed to publish {args.output}: {exc}\n")
            return 1
        sys.stderr.write(
            f"Wrote CNCF CDI v{args.cdi_version} spec ({len(chips)} chip(s), kind={args.kind}) to {args.output}\n"
        )
        return 0

    if args.command == "validate":
        if args.spec_path == "-":
            raw = sys.stdin.read()
        else:
            raw = Path(args.spec_path).read_text(encoding="utf-8")
        try:
            parsed = _load_json_strict_keys(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            if args.check_host and args.remove_if_stale and args.spec_path != "-":
                removed, cleanup_err = _invalidate_spec(Path(args.spec_path))
                if removed:
                    sys.stderr.write(f"Removed stale CDI spec at {args.spec_path}\n")
                elif cleanup_err:
                    sys.stderr.write(f"Failed to remove stale CDI spec at {args.spec_path}: {cleanup_err}\n")
            sys.stderr.write(f"Invalid JSON: {exc}\n")
            return 1
        errors = validate_cdi_spec(parsed)
        unverifiable: List[str] = []
        if not errors and args.check_host:
            try:
                val_chip_map = _load_chip_id_map(args.chip_id_map)
            except Exception as exc:  # noqa: BLE001
                drift_suffix = ""
                if args.remove_if_stale and args.spec_path != "-":
                    drift_suffix = _revalidate_existing_spec_on_map_failure(
                        Path(args.spec_path),
                        sysfs_root=args.sysfs_root,
                        dev_root=args.dev_root,
                        iommu_dev_path=args.iommu_dev,
                        vfio_mode=args.vfio_mode,
                    )
                sys.stderr.write(
                    f"freetpu-cdi validate failed: invalid --chip-id-map: {exc}{drift_suffix}\n"
                )
                return 1
            host_confirmed, unverifiable = _verify_spec_against_host_detailed(
                parsed,
                sysfs_root=args.sysfs_root,
                dev_root=args.dev_root,
                iommu_dev_path=args.iommu_dev,
                vfio_mode=args.vfio_mode,
                chip_id_map=val_chip_map,
            )
            errors.extend(host_confirmed)
        if errors:
            if args.check_host and args.remove_if_stale and args.spec_path != "-":
                removed, cleanup_err = _invalidate_spec(Path(args.spec_path))
                if removed:
                    sys.stderr.write(f"Removed stale CDI spec at {args.spec_path}\n")
                elif cleanup_err:
                    sys.stderr.write(f"Failed to remove stale CDI spec at {args.spec_path}: {cleanup_err}\n")
            for err in errors + unverifiable:
                sys.stderr.write(f"CDI validation error: {err}\n")
            return 1
        if unverifiable:
            if args.check_host and args.remove_if_stale and args.spec_path != "-":
                sys.stderr.write(
                    f"Preserved live CDI spec at {args.spec_path}: hardware/VFIO identity matched "
                    "but numeric range aliases require --chip-id-map to verify\n"
                )
            for warn in unverifiable:
                sys.stderr.write(f"CDI validation error: {warn}\n")
            return 1
        suffix = " (host VFIO identity verified)" if args.check_host else ""
        spec_ver = parsed.get("cdiVersion", DEFAULT_CDI_VERSION)
        sys.stdout.write(
            f"VALID CNCF CDI v{spec_ver} spec ({parsed.get('kind')}, {len(parsed.get('devices', []))} device entries){suffix}\n"
        )
        return 0

    if args.command == "sync":
        if not isinstance(args.kind, str) or not _CDI_KIND_RE.match(args.kind):
            sys.stderr.write(f"freetpu-cdi sync failed: Invalid CDI kind {args.kind!r}\n")
            return 1
        chip_map_is_file = bool(
            args.chip_id_map and not str(args.chip_id_map).strip().startswith(("{", "["))
        )
        parsed_chip_map: Optional[Dict[str, int]] = None
        if args.once or not chip_map_is_file:
            try:
                parsed_chip_map = _load_chip_id_map(args.chip_id_map)
            except Exception as exc:  # noqa: BLE001
                drift_suffix = _revalidate_existing_spec_on_map_failure(
                    args.output,
                    sysfs_root=args.sysfs_root,
                    dev_root=args.dev_root,
                    iommu_dev_path=args.iommu_dev,
                    vfio_mode=args.vfio_mode,
                )
                sys.stderr.write(
                    f"freetpu-cdi sync failed: invalid --chip-id-map: {exc}{drift_suffix}\n"
                )
                return 1
        if args.once:
            ok, msg = reconcile_cdi_spec(
                args.output,
                sysfs_root=args.sysfs_root,
                dev_root=args.dev_root,
                kind=args.kind,
                network_mode=args.network_mode,
                single_host_env=args.single_host_env,
                iommu_dev_path=args.iommu_dev,
                cdi_version=args.cdi_version,
                vfio_mode=args.vfio_mode,
                chip_id_map=parsed_chip_map,
                omit_visible_env=args.omit_visible_env,
            )
            sys.stderr.write(f"freetpu-cdi sync: {msg}\n")
            return 0 if ok else 1

        stop_requested = False

        def _handle_signal(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        last_msg = ""
        interval = max(1.0, float(args.interval))
        (
            sync_doms_raw,
            sync_observed_gens,
            sync_observed_gen_names,
            sync_two_fn,
            _sync_pos_boot,
        ) = _load_disk_same_boot_history(args.output)
        sync_observed_domains = _ObservedDomainBdfs(
            {k: set(v) for k, v in sync_doms_raw.items()},
            tpu7x_two_fn=sync_two_fn,
        )
        while not stop_requested:
            tick_chip_map = parsed_chip_map
            if chip_map_is_file:
                try:
                    tick_chip_map = _load_chip_id_map(args.chip_id_map)
                except Exception as exc:  # noqa: BLE001
                    ok = False
                    drift_suffix = _revalidate_existing_spec_on_map_failure(
                        args.output,
                        sysfs_root=args.sysfs_root,
                        dev_root=args.dev_root,
                        iommu_dev_path=args.iommu_dev,
                        vfio_mode=args.vfio_mode,
                    )
                    msg = (
                        f"failed to reload --chip-id-map {args.chip_id_map!r}: {exc}"
                        f"{drift_suffix or ' (preserving verified hardware spec; skipping publish)'}"
                    )
                    if msg != last_msg or not ok:
                        sys.stderr.write(f"freetpu-cdi sync: {msg}\n")
                        sys.stderr.flush()
                        last_msg = msg
                    deadline = time.monotonic() + interval
                    while not stop_requested and time.monotonic() < deadline:
                        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
                    continue
            try:
                ok, msg = reconcile_cdi_spec(
                    args.output,
                    sysfs_root=args.sysfs_root,
                    dev_root=args.dev_root,
                    kind=args.kind,
                    network_mode=args.network_mode,
                    single_host_env=args.single_host_env,
                    iommu_dev_path=args.iommu_dev,
                    cdi_version=args.cdi_version,
                    vfio_mode=args.vfio_mode,
                    chip_id_map=tick_chip_map,
                    omit_visible_env=args.omit_visible_env,
                    observed_domain_bdfs=sync_observed_domains,
                    observed_bdf_generations=sync_observed_gens,
                    observed_generations=sync_observed_gen_names,
                )
            except Exception as exc:  # noqa: BLE001
                removed, cleanup_err = _invalidate_spec(args.output)
                suffix = _format_invalidation_suffix(args.output, removed, cleanup_err)
                ok = False
                msg = f"unexpected sync error: {exc}{suffix}"
            if msg != last_msg or not ok:
                sys.stderr.write(f"freetpu-cdi sync: {msg}\n")
                sys.stderr.flush()
                last_msg = msg
            deadline = time.monotonic() + interval
            while not stop_requested and time.monotonic() < deadline:
                time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        if args.unlink_on_exit:
            removed, cleanup_err = _invalidate_spec(args.output)
            if removed:
                sys.stderr.write(f"freetpu-cdi sync: withdrew CDI spec at {args.output} on exit\n")
            elif cleanup_err:
                sys.stderr.write(
                    f"freetpu-cdi sync: failed to withdraw CDI spec at {args.output} on exit: {cleanup_err}\n"
                )
        return 0

    if args.command == "docker-args":
        if not isinstance(args.kind, str) or not _CDI_KIND_RE.match(args.kind):
            sys.stderr.write(f"freetpu-cdi docker-args failed: invalid CDI kind {args.kind!r}\n")
            return 1
        flags = [f"--device={args.kind}={args.device}"]
        if args.network_mode == "host":
            flags.append("--net=host")
        if args.cap_ipc_lock:
            flags.append("--cap-add=IPC_LOCK")
        else:
            flags.append("--ulimit memlock=-1:-1")
        sys.stdout.write(" ".join(flags) + "\n")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
