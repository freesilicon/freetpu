#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Day-1 ggml-cloudtpu test-backend-ops + FreeTile Mosaic + llama-bench matrix (BF16 & FP8 f8E4M3FN) for Ironwood tpu7x.
set -euo pipefail

DRY_RUN=0
MOCK_MODE=0
RUN_MOSAIC=1
SKIP_GCS_SYNC=0
INCLUDE_671B=0
SPMD_CHIPS="auto"
MODELS_DIR="${MODELS_DIR:-/opt/models}"
GCS_MODEL_BUCKET="${GCS_MODEL_BUCKET:-}"
TPU_ZONE="${TPU_ZONE:-}"
XLA_CACHE="${XLA_COMPILATION_CACHE_DIR:-}"
PCI_SYSFS_DIR="${PCI_SYSFS_DIR:-/sys/bus/pci/devices}"
STAGED_RUNS_ROOT="${STAGED_RUNS_ROOT:-}"
OUT_DIR=""

usage() {
  cat <<'EOF'
Usage: 01_ggml_cloudtpu_ops_bench.sh [--models-dir DIR] [--gcs-model-bucket gs://...] [--tpu-zone ZONE]
                                     [--skip-gcs-sync] [--spmd N|auto] [--xla-cache DIR|gs://...]
                                     [--no-mosaic] [--include-671b] [--out-dir DIR] [--dry-run] [--mock]

Runs Ironwood Day-1 verification & benchmarks for ggml-cloudtpu:
  0. Auto-discovers staged libtpu.so from Step 00 (runs/ironwood-day1*/) when LIBTPU_PATH is unset,
     optional same-region GCS model staging (when GCS_MODEL_BUCKET / --gcs-model-bucket is set), &
     persistent XLA_COMPILATION_CACHE_DIR setup (gs://... or local fallback)
  1. test-backend-ops -b CLOUDTPU (BF16 pure StableHLO baseline, CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_FREETILE_MOSAIC=0)
  2. Dedicated live FP8 f8E4M3FN parity gate (1e-2 NMSE via test_cloudtpu_host --fp8-parity-only) + MAPS_LIBPYTHON=0
  3. FreeTile Mosaic Q4_K/Q6_K pass (CLOUDTPU_FREETILE_MOSAIC=1) verifying actual Mosaic kernel dispatch
     (reports MOSAIC_COMPARISON_STATUS=FALLBACK_ONLY if Mosaic falls back to pure StableHLO)
  4. llama-bench sweep across named 1t bracket tiers (8B, Qwen3-32B, Llama-3.3-70B, gpt-oss-120b, Qwen3-235B)
     plus DeepSeek-V3/R1 671B (FP8/Q4) hero tpu7x-standard-4t tier (gated on >=8 chiplets / 768 GiB HBM or --include-671b)
EOF
}

require_arg() {
  if [[ "$1" -lt 2 ]]; then
    echo "Option $2 requires an argument" >&2
    usage >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --models-dir)
      require_arg "$#" "$1"
      MODELS_DIR="$2"
      shift 2
      ;;
    --gcs-model-bucket)
      require_arg "$#" "$1"
      GCS_MODEL_BUCKET="$2"
      shift 2
      ;;
    --tpu-zone)
      require_arg "$#" "$1"
      TPU_ZONE="$2"
      shift 2
      ;;
    --skip-gcs-sync)
      SKIP_GCS_SYNC=1
      shift
      ;;
    --spmd)
      require_arg "$#" "$1"
      SPMD_CHIPS="$2"
      shift 2
      ;;
    --xla-cache)
      require_arg "$#" "$1"
      XLA_CACHE="$2"
      shift 2
      ;;
    --no-mosaic)
      RUN_MOSAIC=0
      shift
      ;;
    --include-671b)
      INCLUDE_671B=1
      shift
      ;;
    --out-dir)
      require_arg "$#" "$1"
      OUT_DIR="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mock)
      MOCK_MODE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${SPMD_CHIPS}" == "AUTO" ]]; then
  SPMD_CHIPS="auto"
fi
if [[ "${SPMD_CHIPS}" != "auto" && ( ! "${SPMD_CHIPS}" =~ ^[1-9][0-9]*$ || "${#SPMD_CHIPS}" -gt 2 || "${SPMD_CHIPS}" -gt 16 ) ]]; then
  echo "ERROR: --spmd must be 'auto' or an integer between 1 and 16 (got '${SPMD_CHIPS}')" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
if [[ -z "${STAGED_RUNS_ROOT}" ]]; then
  STAGED_RUNS_ROOT="${REPO_ROOT}/runs"
fi
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${REPO_ROOT}/runs/ironwood-day1-${TIMESTAMP}"
fi
mkdir -p "${OUT_DIR}"
LOG="${OUT_DIR}/01_ggml_cloudtpu_ops_bench.txt"

log() {
  echo "$*" | tee -a "${LOG}"
}

resolve_staged_libtpu() {
  if [[ -n "${LIBTPU_PATH:-}" ]]; then
    log "[LIBTPU] Using caller-provided LIBTPU_PATH=${LIBTPU_PATH}"
    return 0
  fi
  if [[ -n "${TPU_LIBRARY_PATH:-}" ]]; then
    export LIBTPU_PATH="${TPU_LIBRARY_PATH}"
    log "[LIBTPU] Using caller-provided TPU_LIBRARY_PATH=${LIBTPU_PATH}"
    return 0
  fi
  local search_dirs=()
  if [[ -d "${OUT_DIR}" ]]; then
    search_dirs+=("${OUT_DIR}")
  fi
  local d=""
  for d in "${STAGED_RUNS_ROOT}/ironwood-day1" "${STAGED_RUNS_ROOT}"/ironwood-day1-*; do
    if [[ -d "${d}" && "${d}" != "${OUT_DIR}" ]]; then
      search_dirs+=("${d}")
    fi
  done
  if [[ "${#search_dirs[@]}" -eq 0 ]]; then
    return 0
  fi
  local latest_so=""
  if command -v python3 >/dev/null 2>&1; then
    latest_so="$(python3 - "${search_dirs[@]}" <<'PYEOF'
import os
import sys
from pathlib import Path

best_path = ""
best_mtime = -1.0
for raw_dir in sys.argv[1:]:
    p = Path(raw_dir)
    if not p.is_dir():
        continue
    for entry in p.glob("libtpu*.so"):
        try:
            st = entry.stat()
        except OSError:
            continue
        if st.st_size > 0 and st.st_mtime >= best_mtime:
            best_mtime = st.st_mtime
            best_path = str(entry)
print(best_path)
PYEOF
)"
  else
    local had_nullglob=0 cand_dir="" cand_so=""
    local cand_files=()
    shopt -q nullglob && had_nullglob=1
    shopt -s nullglob
    for cand_dir in "${search_dirs[@]}"; do
      for cand_so in "${cand_dir}"/libtpu*.so; do
        if [[ -s "${cand_so}" ]]; then
          cand_files+=("${cand_so}")
        fi
      done
    done
    if [[ "${had_nullglob}" -eq 0 ]]; then
      shopt -u nullglob
    fi
    if [[ "${#cand_files[@]}" -gt 0 ]]; then
      latest_so="$(ls -t -- "${cand_files[@]}" 2>/dev/null | head -n 1 || true)"
    fi
  fi
  if [[ -n "${latest_so}" && -s "${latest_so}" ]]; then
    export LIBTPU_PATH="${latest_so}"
    log "[LIBTPU] Auto-discovered staged libtpu.so from Step 00: LIBTPU_PATH=${LIBTPU_PATH}"
  else
    log "[LIBTPU] LIBTPU_PATH unset and no staged libtpu*.so found under ${OUT_DIR} or ${STAGED_RUNS_ROOT}/ironwood-day1* (will rely on system/Python libtpu.so)"
  fi
}

resolve_chip_counts() {
  local survey_file="${SURVEY_FILE:-${OUT_DIR}/00_pci_vfio_survey.txt}"
  if [[ "${MOCK_MODE}" -eq 1 ]]; then
    local avail=8 eff=8 iw=8
    if [[ "${SPMD_CHIPS}" =~ ^[0-9]+$ ]]; then
      eff="${SPMD_CHIPS}"
    fi
    printf '%s|%s|%s' "${eff}" "${iw}" "${avail}"
    return 0
  fi

  local eff=0 iw=0 sysfs_t7x_seen=0 sysfs_legacy_other_seen=0 sysfs_unlisted_other_seen=0 sysfs_other_seen=0
  local sysfs_total_fns=0 sysfs_iw_pkgs=0 sysfs_unlisted_pkgs=0 sysfs_total_pkgs=0 sysfs_incomplete_fns=0 sysfs_bdf_did_sig=""

  if [[ -d "${PCI_SYSFS_DIR}" ]] && command -v python3 >/dev/null 2>&1; then
    local py_res=""
    py_res="$(python3 - "${PCI_SYSFS_DIR}" <<'PYEOF'
import re, sys
from collections import defaultdict
from pathlib import Path

sysfs_dir = Path(sys.argv[1])
LEGACY_DIDS = {"0x0027", "0x0056", "0x005e", "0x0062", "0x0063", "0x006e", "0x006f"}

def is_tpu_cls(c: str) -> bool:
    c = c.lower()
    if c.startswith("0x02"):
        return False
    return c.startswith(("0xff", "0x12", "0x0b", "0x08"))

def read_cid(p: Path):
    try:
        raw = (p / "chip_id").read_bytes()
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        s = raw.decode("ascii")
    except UnicodeDecodeError:
        return None
    s = s.strip(" \t\r\n")
    if not s or len(s) > 5 or not s.isdigit():
        return None
    v = int(s, 10)
    return v if 0 <= v <= 65535 else None

t7x = []
legacy_rows = []
unlisted = []
bdf_did_pairs = []
for ep in sorted(sysfs_dir.iterdir()):
    try:
        vid = (ep / "vendor").read_text().strip().lower()
    except OSError:
        continue
    if vid != "0x1ae0":
        continue
    try:
        cls = (ep / "class").read_text().strip().lower()
        did = (ep / "device").read_text().strip().lower()
    except OSError:
        continue
    if not is_tpu_cls(cls):
        continue
    bdf = ep.name
    bdf_did_pairs.append((bdf, did))
    if did in ("0x0075", "0x0076") or did not in LEGACY_DIDS:
        root = bdf[:7]
        m = re.search(r"/pci([0-9a-fA-F]{4}:[0-9a-fA-F]{2})", str(ep.resolve()))
        if m:
            root = m.group(1).lower()
        try:
            nt = (ep / "numa_node").read_bytes().decode("ascii", errors="surrogateescape").strip(" \t\r\n")
            numa_v = int(nt, 10) if re.fullmatch(r"[0-9]+", nt) and len(nt) <= 9 else -1
        except OSError:
            numa_v = -1
        dom = ("numa", numa_v, root) if numa_v >= 0 else ("pcie", None, root)
        row = (bdf, did, dom, read_cid(ep))
        if did in ("0x0075", "0x0076"):
            t7x.append(row)
        else:
            unlisted.append(row)
    else:
        legacy_rows.append((bdf, did))

def count_verified_pkgs(group_rows, require_0076=False):
    if not group_rows:
        return 0, 0
    slot_groups = defaultdict(list)
    cid_cnt = defaultdict(int)
    for row in group_rows:
        bdf, _did, dom, cid = row
        slot_groups[bdf.rsplit(".", 1)[0]].append(row)
        if cid is not None:
            cid_cnt[(dom, cid)] += 1
    two_fn = bool(
        (require_0076 and any(d == "0x0076" for _, d, _, _ in group_rows))
        or any(not b.endswith(".0") for b, _, _, _ in group_rows)
        or len(group_rows) > 4
        or any(len(v) > 1 for v in slot_groups.values())
        or any(v > 1 for v in cid_cnt.values())
    )
    if not two_fn:
        return len(group_rows), 0
    verified_pkgs = 0
    incomplete = 0
    remaining = []
    for _slot, srows in sorted(slot_groups.items()):
        if len(srows) == 2:
            verified_pkgs += 1
        elif len(srows) > 2:
            incomplete += len(srows)
        else:
            remaining.extend(srows)
    rem_cid_counts = defaultdict(int)
    for _b, _d, dom, cid in remaining:
        if cid is not None:
            rem_cid_counts[(dom, cid)] += 1
    pair_buckets = defaultdict(list)
    for bdf, _d, dom, cid in remaining:
        if cid is not None and rem_cid_counts[(dom, cid)] == 2 and cid_cnt[(dom, cid)] == 2:
            pair_buckets[(dom, cid)].append(bdf)
        else:
            incomplete += 1
    for _k, pbdfs in pair_buckets.items():
        if len(pbdfs) == 2 and all(b.endswith(".0") for b in pbdfs):
            verified_pkgs += 1
        else:
            incomplete += len(pbdfs)
    return verified_pkgs, incomplete

verified_iw_pkgs, iw_inc = count_verified_pkgs(t7x, require_0076=True)
unlisted_pkgs, unl_inc = count_verified_pkgs(unlisted, require_0076=False)
v23_slots = defaultdict(list)
leg_pkgs = 0
leg_inc = 0
for bdf, did in legacy_rows:
    if did == "0x0027":
        v23_slots[bdf.rsplit(".", 1)[0]].append(bdf)
    else:
        leg_pkgs += 1
for _s, srows in v23_slots.items():
    if len(srows) == 2:
        leg_pkgs += 1
    else:
        leg_inc += len(srows)
total_pkgs = verified_iw_pkgs + unlisted_pkgs + leg_pkgs
total_inc = iw_inc + unl_inc + leg_inc
iw_chips = 2 * verified_iw_pkgs
other_cnt = len(legacy_rows) + len(unlisted)
sig = ";".join(f"{b}={d}" for b, d in sorted(bdf_did_pairs))
print(f"{other_cnt + iw_chips}|{iw_chips}|{len(t7x)}|{len(legacy_rows)}|{len(unlisted)}|{other_cnt}|{verified_iw_pkgs}|{unlisted_pkgs}|{total_pkgs}|{total_inc}|{sig}")
PYEOF
)"
    IFS='|' read -r eff iw sysfs_t7x_seen sysfs_legacy_other_seen sysfs_unlisted_other_seen sysfs_other_seen sysfs_iw_pkgs sysfs_unlisted_pkgs sysfs_total_pkgs sysfs_incomplete_fns sysfs_bdf_did_sig <<< "${py_res}"
    sysfs_total_fns=$((sysfs_t7x_seen + sysfs_other_seen))
  elif [[ -d "${PCI_SYSFS_DIR}" ]]; then
    local dev_path="" vid="" did="" cls="" bdf="" cid="" root="" realp="" numa_raw="" numa_v="" dom=""
    local t7x_rows=() unlisted_rows=() v23_slots_seen="" bdf_did_pairs=()
    local leg_1fn_pkgs=0 leg_v23_pkgs=0 leg_v23_inc=0
    for dev_path in "${PCI_SYSFS_DIR}"/*; do
      [[ -e "${dev_path}/vendor" ]] || continue
      vid="$(tr '[:upper:]' '[:lower:]' < "${dev_path}/vendor" 2>/dev/null || echo unknown)"
      [[ "${vid}" == "0x1ae0" ]] || continue
      cls="$(tr '[:upper:]' '[:lower:]' < "${dev_path}/class" 2>/dev/null || echo unknown)"
      case "${cls}" in
        0x02*) continue ;;
        0xff*|0x12*|0x0b*|0x08*) ;;
        *) continue ;;
      esac
      did="$(tr '[:upper:]' '[:lower:]' < "${dev_path}/device" 2>/dev/null || echo unknown)"
      bdf="$(basename "${dev_path}")"
      bdf_did_pairs+=("${bdf}=${did}")
      if [[ "${did}" == "0x0075" || "${did}" == "0x0076" ]]; then
        sysfs_t7x_seen=$((sysfs_t7x_seen + 1))
        cid=""
        if [[ -r "${dev_path}/chip_id" ]]; then
          cid="$(LC_ALL=C tr '\000' 'X' < "${dev_path}/chip_id" 2>/dev/null | LC_ALL=C awk '{ txt = (NR == 1 ? $0 : txt "\n" $0) } END { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", txt); if (txt ~ /^[0-9]+$/ && length(txt) <= 5 && (txt + 0) <= 65535) print (txt + 0) }' || true)"
        fi
        realp="$(cd -P "${dev_path}" 2>/dev/null && pwd -P || printf '%s' "${dev_path}")"
        root="$(printf '%s' "${realp}" | sed -n 's#.*/pci\([0-9a-fA-F]\{4\}:[0-9a-fA-F]\{2\}\)/.*#\1#p' | tr '[:upper:]' '[:lower:]')"
        [[ -n "${root}" ]] || root="$(printf '%s' "${bdf:0:7}" | tr '[:upper:]' '[:lower:]')"
        numa_raw=""
        if [[ -r "${dev_path}/numa_node" ]]; then
          numa_raw="$(LC_ALL=C awk '{ txt = (NR == 1 ? $0 : txt "\n" $0) } END { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", txt); printf "%s", txt }' < "${dev_path}/numa_node" 2>/dev/null || true)"
        fi
        if [[ "${numa_raw}" =~ ^[0-9]+$ && "${#numa_raw}" -le 9 ]]; then
          numa_v=$((10#${numa_raw}))
          dom="numa:${numa_v}:${root}"
        else
          dom="pcie:none:${root}"
        fi
        t7x_rows+=("${bdf}|${did}|${dom}|${cid}")
      else
        case "${did}" in
          0x0027)
            sysfs_legacy_other_seen=$((sysfs_legacy_other_seen + 1))
            v23_slots_seen+="${bdf%.*}"$'\n'
            ;;
          0x0056|0x005e|0x0062|0x0063|0x006e|0x006f)
            sysfs_legacy_other_seen=$((sysfs_legacy_other_seen + 1))
            leg_1fn_pkgs=$((leg_1fn_pkgs + 1))
            ;;
          *)
            sysfs_unlisted_other_seen=$((sysfs_unlisted_other_seen + 1))
            cid=""
            if [[ -r "${dev_path}/chip_id" ]]; then
              cid="$(LC_ALL=C tr '\000' 'X' < "${dev_path}/chip_id" 2>/dev/null | LC_ALL=C awk '{ txt = (NR == 1 ? $0 : txt "\n" $0) } END { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", txt); if (txt ~ /^[0-9]+$/ && length(txt) <= 5 && (txt + 0) <= 65535) print (txt + 0) }' || true)"
            fi
            realp="$(cd -P "${dev_path}" 2>/dev/null && pwd -P || printf '%s' "${dev_path}")"
            root="$(printf '%s' "${realp}" | sed -n 's#.*/pci\([0-9a-fA-F]\{4\}:[0-9a-fA-F]\{2\}\)/.*#\1#p' | tr '[:upper:]' '[:lower:]')"
            [[ -n "${root}" ]] || root="$(printf '%s' "${bdf:0:7}" | tr '[:upper:]' '[:lower:]')"
            numa_raw=""
            if [[ -r "${dev_path}/numa_node" ]]; then
              numa_raw="$(LC_ALL=C awk '{ txt = (NR == 1 ? $0 : txt "\n" $0) } END { gsub(/^[ \t\r\n]+|[ \t\r\n]+$/, "", txt); printf "%s", txt }' < "${dev_path}/numa_node" 2>/dev/null || true)"
            fi
            if [[ "${numa_raw}" =~ ^[0-9]+$ && "${#numa_raw}" -le 9 ]]; then
              numa_v=$((10#${numa_raw}))
              dom="numa:${numa_v}:${root}"
            else
              dom="pcie:none:${root}"
            fi
            unlisted_rows+=("${bdf}|${did}|${dom}|${cid}")
            ;;
        esac
      fi
    done
    sysfs_other_seen=$((sysfs_legacy_other_seen + sysfs_unlisted_other_seen))
    sysfs_total_fns=$((sysfs_t7x_seen + sysfs_other_seen))
    if [[ "${#bdf_did_pairs[@]}" -gt 0 ]]; then
      sysfs_bdf_did_sig="$(printf '%s\n' "${bdf_did_pairs[@]}" | LC_ALL=C sort | LC_ALL=C awk '{ printf "%s%s", (NR > 1 ? ";" : ""), $0 }')"
    fi
    _awk_count_pkgs() {
      local req76="$1"
      shift
      printf '%s\n' "$@" | LC_ALL=C awk -F'|' -v req76="${req76}" '
        {
          n++
          bdf[n] = $1
          did[n] = $2
          dom[n] = $3
          cid[n] = $4
          slot[n] = $1
          sub(/\.[^.]+$/, "", slot[n])
          slot_cnt[slot[n]]++
          if (req76 && did[n] == "0x0076") has_0076 = 1
          if (bdf[n] !~ /\.0$/) has_non_dot0 = 1
          if (slot_cnt[slot[n]] > 1) has_shared_slot = 1
          if (cid[n] != "") {
            dk = dom[n] "|" cid[n]
            dom_cid_cnt[dk]++
            if (dom_cid_cnt[dk] > 1) has_dup_cid = 1
          }
        }
        END {
          two_fn = (has_0076 || has_non_dot0 || n > 4 || has_shared_slot || has_dup_cid) ? 1 : 0
          pkgs = 0
          inc = 0
          if (!two_fn) {
            pkgs = n
          } else {
            for (s in slot_cnt) {
              if (slot_cnt[s] == 2) pkgs++
              else if (slot_cnt[s] > 2) inc += slot_cnt[s]
            }
            for (i = 1; i <= n; i++) {
              if (slot_cnt[slot[i]] == 1) {
                if (cid[i] != "") {
                  dk = dom[i] "|" cid[i]
                  rem_cnt[dk]++
                } else {
                  inc++
                }
              }
            }
            for (i = 1; i <= n; i++) {
              if (slot_cnt[slot[i]] == 1 && cid[i] != "") {
                dk = dom[i] "|" cid[i]
                if (rem_cnt[dk] == 2 && dom_cid_cnt[dk] == 2 && bdf[i] ~ /\.0$/) {
                  dot0_cnt[dk]++
                } else if (rem_cnt[dk] != 2 || dom_cid_cnt[dk] != 2) {
                  inc++
                }
              }
            }
            for (dk in rem_cnt) {
              if (rem_cnt[dk] == 2 && dom_cid_cnt[dk] == 2) {
                if (dot0_cnt[dk] == 2) pkgs++
                else inc += 2
              }
            }
          }
          printf "%d|%d|%d", pkgs + 0, inc + 0, 2 * (pkgs + 0)
        }
      '
    }
    local iw_inc_sh=0 unl_inc_sh=0
    if [[ "${#t7x_rows[@]}" -gt 0 ]]; then
      local awk_iw_res=""
      awk_iw_res="$(_awk_count_pkgs 1 "${t7x_rows[@]}")"
      IFS='|' read -r sysfs_iw_pkgs iw_inc_sh iw <<< "${awk_iw_res}"
    else
      sysfs_iw_pkgs=0
      iw=0
    fi
    if [[ "${#unlisted_rows[@]}" -gt 0 ]]; then
      local awk_unl_res="" _unused_unl_chips=""
      awk_unl_res="$(_awk_count_pkgs 0 "${unlisted_rows[@]}")"
      IFS='|' read -r sysfs_unlisted_pkgs unl_inc_sh _unused_unl_chips <<< "${awk_unl_res}"
    else
      sysfs_unlisted_pkgs=0
    fi
    if [[ -n "${v23_slots_seen}" ]]; then
      local v23_res=""
      v23_res="$(printf '%s' "${v23_slots_seen}" | LC_ALL=C awk 'NF { c[$1]++ } END { for (s in c) { if (c[s] == 2) p++; else inc += c[s] } printf "%d|%d", p + 0, inc + 0 }')"
      IFS='|' read -r leg_v23_pkgs leg_v23_inc <<< "${v23_res}"
    fi
    sysfs_total_pkgs=$((sysfs_iw_pkgs + sysfs_unlisted_pkgs + leg_1fn_pkgs + leg_v23_pkgs))
    sysfs_incomplete_fns=$((iw_inc_sh + unl_inc_sh + leg_v23_inc))
    eff=$((sysfs_other_seen + iw))
  fi

  if [[ -r "${survey_file}" ]]; then
    # Never let a mock survey override live hardware counts/tiers unless MOCK_MODE=1.
    if ! grep -qE '(^mock_mode=1|^\[MOCK\])' "${survey_file}"; then
      local survey_pjrt_n="" survey_pjrt_kind="unknown" survey_non_ironwood=0 survey_mismatch=0 survey_ironwood_ok=0
      local survey_total_fns="" survey_iw_fns="" survey_iw_pkgs="" survey_total_pkgs="" survey_inc_fns="" survey_pkg_verified="" survey_bdf_did_sig=""
      local survey_matches_live=0

      survey_pjrt_n="$(sed -n 's/^PJRT_LOGICAL_DEVICES=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      if [[ -z "${survey_pjrt_n}" ]] && grep -qF "JAX TPU backend returned 0 devices" "${survey_file}"; then
        survey_pjrt_n="0"
      fi
      if grep -qiE '^PJRT_DEVICE .*kind="[^"]*(v[23456]|tpu[-_ ]?v?[23456]|lite)' "${survey_file}"; then
        survey_pjrt_kind="no"
      elif grep -qiE '^PJRT_DEVICE .*kind="[^"]*(v7x|tpu7x|ironwood)' "${survey_file}"; then
        survey_pjrt_kind="yes"
      fi
      if [[ "${survey_pjrt_kind}" == "no" ]] || \
         LC_ALL=C awk '/(vendor|vid)=0x1ae0/ && !/(class|cls)=0x02/ && /(^|[[:space:]])(device|did)=0x00(27|56|5e|62|63|6e|6f)([[:space:]]|$)/ { f = 1; exit } END { exit (f ? 0 : 1) }' "${survey_file}" || \
         grep -qE 'legacy_non_ironwood_functions=[1-9][0-9]*' "${survey_file}"; then
        survey_non_ironwood=1
      fi
      if grep -qE '^(STATUS: PJRT_TOPOLOGY_MISMATCH|.*incomplete_pci_functions=[1-9])' "${survey_file}"; then
        survey_mismatch=1
      fi
      if [[ "${survey_non_ironwood}" -eq 0 && "${survey_mismatch}" -eq 0 ]] && ( \
         [[ "${survey_pjrt_kind}" == "yes" ]] || \
         LC_ALL=C awk '/(vendor|vid)=0x1ae0/ && !/(class|cls)=0x02/ && /(^|[[:space:]])(device|did)=0x007[56]([[:space:]]|$)/ { f = 1; exit } END { exit (f ? 0 : 1) }' "${survey_file}" || \
         grep -qE 'ironwood_pci_packages=[1-9][0-9]*' "${survey_file}"); then
        survey_ironwood_ok=1
      fi

      survey_total_fns="$(sed -n 's/.*total_tpu_pci_functions=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      if [[ -z "${survey_total_fns}" ]]; then
        survey_total_fns="$(sed -n 's/.*pci_tpu_functions=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      fi
      survey_total_pkgs="$(sed -n 's/.*total_tpu_pci_packages=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      if [[ -z "${survey_total_pkgs}" ]]; then
        survey_total_pkgs="$(sed -n 's/.*pci_tpu_packages=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      fi
      survey_inc_fns="$(sed -n 's/.*incomplete_pci_functions=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      survey_iw_fns="$(sed -n 's/.*ironwood_pci_functions=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      survey_iw_pkgs="$(sed -n 's/.*ironwood_pci_packages=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      survey_pkg_verified="$(sed -n 's/.*pkg_count_verified=\([0-9][0-9]*\).*/\1/p' "${survey_file}" | tail -n 1)"
      survey_bdf_did_sig="$(LC_ALL=C awk '
        /^--- TPU BDF=/ {
          bdf=""; did=""
          for (i = 1; i <= NF; i++) {
            if ($i ~ /^BDF=/) { bdf = substr($i, 5) }
            else if ($i ~ /^did=/) { did = tolower(substr($i, 5)) }
          }
          if (bdf != "" && did != "") print bdf "=" did
        }
      ' "${survey_file}" | LC_ALL=C sort | LC_ALL=C awk '{ printf "%s%s", (NR > 1 ? ";" : ""), $0 }')"

      if [[ -d "${PCI_SYSFS_DIR}" ]]; then
        survey_matches_live=1
        if [[ -n "${survey_bdf_did_sig}" && "${survey_bdf_did_sig}" != "${sysfs_bdf_did_sig}" ]]; then
          survey_matches_live=0
        elif [[ -z "${survey_total_fns}" || "${survey_total_fns}" != "${sysfs_total_fns}" ]]; then
          survey_matches_live=0
        elif [[ -n "${survey_iw_fns}" && "${survey_iw_fns}" != "${sysfs_t7x_seen}" ]]; then
          survey_matches_live=0
        elif [[ "${survey_pkg_verified}" == "1" && -n "${survey_iw_pkgs}" && "${survey_iw_pkgs}" != "${sysfs_iw_pkgs}" ]]; then
          survey_matches_live=0
        elif [[ "${survey_pkg_verified}" == "1" && -n "${survey_total_pkgs}" && "${survey_total_pkgs}" != "${sysfs_total_pkgs}" ]]; then
          survey_matches_live=0
        elif [[ "${survey_pkg_verified}" == "1" && -n "${survey_inc_fns}" && "${survey_inc_fns}" != "${sysfs_incomplete_fns}" ]]; then
          survey_matches_live=0
        fi
      fi

      if [[ "${survey_matches_live}" -eq 1 ]]; then
        local total_iw_cap=$((2 * (sysfs_iw_pkgs + sysfs_unlisted_pkgs)))
        if [[ "${survey_pjrt_n}" == "0" ]]; then
          eff=0
          iw=0
        elif [[ "${survey_pjrt_kind}" == "no" ]]; then
          # Contradictory PJRT evidence (e.g. TPU v6 lite) invalidates speculative sysfs Ironwood counts.
          iw=0
          if [[ "${survey_pjrt_n}" =~ ^[0-9]+$ && "${survey_pjrt_n}" -gt 0 ]]; then
            eff="${survey_pjrt_n}"
          fi
        elif [[ "${survey_non_ironwood}" -eq 1 || "${sysfs_legacy_other_seen}" -gt 0 ]]; then
          if [[ "${survey_pjrt_n}" =~ ^[0-9]+$ && "${survey_pjrt_n}" -gt 0 ]]; then
            eff="${survey_pjrt_n}"
          fi
        elif [[ "${survey_mismatch}" -eq 1 && "${survey_pjrt_kind}" != "yes" ]]; then
          iw=0
          if [[ "${survey_pjrt_n}" =~ ^[0-9]+$ && "${survey_pjrt_n}" -gt 0 ]]; then
            eff="${survey_pjrt_n}"
          fi
        elif [[ "${survey_pjrt_n}" =~ ^[0-9]+$ && "${survey_pjrt_n}" -gt 0 ]]; then
          eff="${survey_pjrt_n}"
          if [[ "${survey_ironwood_ok}" -eq 1 ]] && ( \
             [[ "${sysfs_t7x_seen}" -gt 0 ]] || \
             [[ "${sysfs_unlisted_other_seen}" -gt 0 && "${survey_pjrt_kind}" == "yes" ]]); then
            iw="${survey_pjrt_n}"
            if [[ -d "${PCI_SYSFS_DIR}" && "${iw}" -gt "${total_iw_cap}" ]]; then
              iw="${total_iw_cap}"
            fi
          elif [[ "${survey_pjrt_n}" -lt "${iw}" ]]; then
            iw="${survey_pjrt_n}"
          fi
        fi
      fi
    fi
  fi
  local avail="${eff}"
  if [[ "${SPMD_CHIPS}" =~ ^[0-9]+$ ]]; then
    eff="${SPMD_CHIPS}"
  fi
  printf '%s|%s|%s' "${eff}" "${iw}" "${avail}"
}

should_run_671b_tier() {
  local ironwood_chips="$1"
  local effective_chips="${2:-${ironwood_chips}}"
  local gate_chips="${ironwood_chips}"
  if [[ "${effective_chips}" =~ ^[0-9]+$ && "${effective_chips}" -lt "${gate_chips}" ]]; then
    gate_chips="${effective_chips}"
  fi
  if [[ "${INCLUDE_671B}" -eq 1 || "${gate_chips}" -ge 8 ]]; then
    return 0
  fi
  return 1
}

build_gcs_exclude_regex() {
  local run_671b="$1"
  if [[ "${run_671b}" -eq 1 ]]; then
    printf '%s' '^xla-cache/.*'
  else
    printf '%s' '(^xla-cache/.*|(?i:(?:^|.*/)(?:.*671b.*|.*deepseek[-_.]?(?:v3|r1)(?!.*(?:distill|1\.5b|7b|8b|14b|32b|70b)).*\.gguf$)))'
  fi
}

LAST_MOSAIC_STATUS="FALLBACK_ONLY"

evaluate_live_mosaic_dispatch() {
  local label="$1"
  local run_output="$2"
  local summary_counts=""
  summary_counts="$(printf '%s\n' "${run_output}" | awk '
    /ggml-cloudtpu: summary/ {
      if (match($0, /mosaic_compiles=[0-9]+/)) {
        mc += substr($0, RSTART + 16, RLENGTH - 16) + 0
        saw = 1
      }
      if (match($0, /mosaic_fallbacks=[0-9]+/)) {
        mf += substr($0, RSTART + 17, RLENGTH - 17) + 0
        saw = 1
      }
    }
    END { printf "%d %d %d\n", saw + 0, mc + 0, mf + 0 }
  ')"
  local saw=0 mc=0 mf=0
  read -r saw mc mf <<< "${summary_counts}"
  if [[ "${saw}" -eq 1 && "${mc}" -gt 0 && "${mf}" -eq 0 ]]; then
    LAST_MOSAIC_STATUS="PASS"
    log "MOSAIC_COMPARISON_STATUS=PASS (label=${label} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
  elif [[ "${saw}" -eq 1 && "${mc}" -gt 0 && "${mf}" -gt 0 ]]; then
    LAST_MOSAIC_STATUS="PARTIAL_FALLBACK"
    log "WARN: FreeTile Mosaic partially fell back to pure StableHLO (label=${label} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
    log "MOSAIC_COMPARISON_STATUS=PARTIAL_FALLBACK (label=${label} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
  elif [[ "${mf}" -gt 0 ]] || printf '%s\n' "${run_output}" | grep -Fq "FreeTile Mosaic compile failed"; then
    LAST_MOSAIC_STATUS="FALLBACK_ONLY"
    log "WARN: FreeTile Mosaic fell back to pure StableHLO without dispatching a Mosaic kernel (label=${label} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
    log "MOSAIC_COMPARISON_STATUS=FALLBACK_ONLY (label=${label} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
  else
    LAST_MOSAIC_STATUS="FALLBACK_ONLY"
    log "WARN: No FreeTile Mosaic kernel dispatch observed in ggml-cloudtpu summary (label=${label} summary_seen=${saw} mosaic_compiles=${mc} mosaic_fallbacks=${mf})"
    log "MOSAIC_COMPARISON_STATUS=FALLBACK_ONLY (label=${label} mosaic_compiles=0 mosaic_fallbacks=${mf})"
  fi
}

sync_gcs_models() {
  if [[ -z "${GCS_MODEL_BUCKET}" ]]; then
    log "[GCS] GCS_MODEL_BUCKET=unset — skipping GCS model staging (using local MODELS_DIR=${MODELS_DIR})"
    return 0
  fi
  if [[ "${SKIP_GCS_SYNC}" -eq 1 ]]; then
    log "[GCS] --skip-gcs-sync set — keeping GCS_MODEL_BUCKET=${GCS_MODEL_BUCKET} for cache defaults only"
    return 0
  fi
  local exclude_re=""
  exclude_re="$(build_gcs_exclude_regex "${RUN_671B_TIER}")"
  if [[ "${RUN_671B_TIER}" -eq 0 ]]; then
    log "[GCS] Excluding 671B/DeepSeek-V3/R1 checkpoints from sync (effective_chips=${EFFECTIVE_CHIPS}, spmd=${SPMD_CHIPS}, include_671b=${INCLUDE_671B})"
  fi
  if [[ "${DRY_RUN}" -eq 1 || "${MOCK_MODE}" -eq 1 ]]; then
    log "[GCS] Would sync same-region models (tpu_zone=${TPU_ZONE:-auto}): gcloud storage rsync --recursive --exclude='${exclude_re}' ${GCS_MODEL_BUCKET} ${MODELS_DIR}"
    return 0
  fi
  mkdir -p "${MODELS_DIR}"
  log "--- Staging models from same-region GCS (${GCS_MODEL_BUCKET}, tpu_zone=${TPU_ZONE:-auto}) -> ${MODELS_DIR} ---"
  if command -v gcloud >/dev/null 2>&1; then
    gcloud storage rsync --recursive --exclude="${exclude_re}" "${GCS_MODEL_BUCKET}" "${MODELS_DIR}" 2>&1 | tee -a "${LOG}"
  elif command -v gsutil >/dev/null 2>&1; then
    gsutil -m rsync -r -x "${exclude_re}" "${GCS_MODEL_BUCKET}" "${MODELS_DIR}" 2>&1 | tee -a "${LOG}"
  else
    log "ERROR: GCS_MODEL_BUCKET=${GCS_MODEL_BUCKET} is set, but neither gcloud nor gsutil is installed."
    return 1
  fi
}

: > "${LOG}"
log "=== FreeTPU Ironwood (tpu7x) Day-1 ggml-cloudtpu Ops & Bench ==="
CHIP_COUNTS="$(resolve_chip_counts)"
IFS='|' read -r EFFECTIVE_CHIPS IRONWOOD_CHIPS AVAIL_CHIPS <<< "${CHIP_COUNTS}"
EFFECTIVE_CHIPS="${EFFECTIVE_CHIPS:-0}"
IRONWOOD_CHIPS="${IRONWOOD_CHIPS:-0}"
AVAIL_CHIPS="${AVAIL_CHIPS:-0}"
if [[ "${SPMD_CHIPS}" =~ ^[0-9]+$ && "${SPMD_CHIPS}" -gt "${AVAIL_CHIPS}" ]]; then
  log "ERROR: --spmd=${SPMD_CHIPS} exceeds available devices (avail=${AVAIL_CHIPS}); backend rejects width ${SPMD_CHIPS}."
  exit 2
fi
RUN_671B_TIER=0
if should_run_671b_tier "${IRONWOOD_CHIPS}" "${EFFECTIVE_CHIPS}"; then
  RUN_671B_TIER=1
fi
log "timestamp_utc=${TIMESTAMP} spmd_chips=${SPMD_CHIPS} effective_chips=${EFFECTIVE_CHIPS} ironwood_chips=${IRONWOOD_CHIPS} run_671b_tier=${RUN_671B_TIER} models_dir=${MODELS_DIR} tpu_zone=${TPU_ZONE:-unset} gcs_model_bucket=${GCS_MODEL_BUCKET:-unset} run_mosaic=${RUN_MOSAIC} include_671b=${INCLUDE_671B}"

resolve_staged_libtpu

if [[ -z "${XLA_CACHE}" ]]; then
  if [[ -n "${GCS_MODEL_BUCKET}" ]]; then
    gcs_bucket_root="$(printf '%s' "${GCS_MODEL_BUCKET}" | sed -E 's#^(gs://[^/]+).*#\1#')"
    XLA_CACHE="${gcs_bucket_root}/xla-cache/tpu7x"
  else
    XLA_CACHE="${OUT_DIR}/xla_cache"
  fi
fi

export XLA_COMPILATION_CACHE_DIR="${XLA_CACHE}"
if [[ "${XLA_CACHE}" != gs://* ]]; then
  mkdir -p "${XLA_CACHE}"
fi
log "XLA_COMPILATION_CACHE_DIR=${XLA_COMPILATION_CACHE_DIR}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  sync_gcs_models
  log "[DRY-RUN] Would run test_cloudtpu_host, BF16 pure StableHLO test-backend-ops (CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_FREETILE_MOSAIC=0), live FP8 1e-2 NMSE parity gate (test_cloudtpu_host --fp8-parity-only), FreeTile Mosaic Q4_K/Q6_K pass (CLOUDTPU_FREETILE_MOSAIC=1 CLOUDTPU_VERBOSE=1 verifying mosaic_compiles>0), and llama-bench for named 1t bracket tiers (8B / Qwen3-32B / Llama-3.3-70B / gpt-oss-120b / Qwen3-235B) + DeepSeek-V3/R1 671B FP8/Q4 (when ironwood_chips>=8 or --include-671b)."
  exit 0
fi

if [[ "${MOCK_MODE}" -eq 1 ]]; then
  sync_gcs_models
  log "[MOCK] Pass 1/2: Pure StableHLO Host Mock verification under tpu7x-4t (8 logical chiplets, FP8 + D2D pairing, CLOUDTPU_FREETILE_MOSAIC=0)"
  CLOUDTPU_MOCK=1 CLOUDTPU_MOCK_PROFILE=tpu7x-4t CLOUDTPU_MOCK_DEVICES=8 CLOUDTPU_MATMUL_FP8=auto CLOUDTPU_FREETILE_MOSAIC=0 \
    "${REPO_ROOT}/llama-cpp-cloudtpu/build.sh" standalone 2>&1 | tee -a "${LOG}"
  if [[ "${RUN_MOSAIC}" -eq 1 ]]; then
    HOST_TEST_BIN="${REPO_ROOT}/llama-cpp-cloudtpu/build-standalone/test_cloudtpu_host"
    if [[ ! -x "${HOST_TEST_BIN}" ]]; then
      log "ERROR: test_cloudtpu_host binary not found at ${HOST_TEST_BIN}"
      exit 1
    fi
    log "[MOCK] Pass 2/2: FreeTile Mosaic Q4_K/Q6_K Host Mock comparison (CLOUDTPU_FREETILE_MOSAIC=1 vs pure StableHLO baseline)"
    mosaic_mock_rc=0
    mosaic_mock_out="$(CLOUDTPU_MOCK=1 CLOUDTPU_MOCK_PROFILE=tpu7x-4t CLOUDTPU_MOCK_DEVICES=8 CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_FREETILE_MOSAIC=1 CLOUDTPU_VERBOSE=1 "${HOST_TEST_BIN}" 2>&1)" || mosaic_mock_rc=$?
    printf '%s\n' "${mosaic_mock_out}" | tee -a "${LOG}"
    if [[ "${mosaic_mock_rc}" -ne 0 ]]; then
      log "ERROR: Mock FreeTile Mosaic test_cloudtpu_host failed (exit=${mosaic_mock_rc})"
      exit "${mosaic_mock_rc}"
    fi
    if ! printf '%s\n' "${mosaic_mock_out}" | grep -Fq "[PASS] FreeTile Mosaic lowering (Q4_K_I4 S4/U4/F32-scales, Q4_0_I4 U4, Q6_K_SPLIT, fallback & dialect guard)"; then
      log "ERROR: Mock FreeTile Mosaic run did not report expected FreeTile Mosaic Q4_K/Q6_K dispatch proof marker."
      log "MOSAIC_COMPARISON_STATUS=FALLBACK_ONLY (mock: missing FreeTile Mosaic dispatch marker)"
      exit 1
    fi
    log "MOSAIC_COMPARISON_STATUS=PASS (mock: pure_stablehlo=PASS freetile_mosaic_q4k_q6k_dispatched=PASS)"
  fi
  exit 0
fi

sync_gcs_models

BIN_DIR="${REPO_ROOT}/llama-cpp-cloudtpu/build-host/bin"
log "--- Building/refreshing llama-cpp-cloudtpu host overlay ---"
"${REPO_ROOT}/llama-cpp-cloudtpu/build.sh" host 2>&1 | tee -a "${LOG}"

log "--- Standalone Host Check & MAPS_LIBPYTHON=0 Proof ---"
"${REPO_ROOT}/llama-cpp-cloudtpu/build.sh" standalone 2>&1 | tee -a "${LOG}"

log "--- Live test-backend-ops (BF16 MXU pure StableHLO baseline, CLOUDTPU_FREETILE_MOSAIC=0) ---"
CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS=1 CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_FREETILE_MOSAIC=0 \
  "${BIN_DIR}/test-backend-ops" -b CLOUDTPU \
  -o "MUL_MAT,RMS_NORM,ROPE,SOFT_MAX,GET_ROWS,SET_ROWS,ADD,MUL,CPY,SILU,SWIGLU,FLASH_ATTN_EXT" \
  2>&1 | tee -a "${LOG}"

log "--- Live FP8 f8E4M3FN accuracy gate (1e-2 NMSE via test_cloudtpu_host --fp8-parity-only) ---"
log "Note: Using dedicated FP8 1e-2 NMSE gate instead of upstream test-backend-ops MUL_MAT because upstream hardcodes a 5e-4 Q8_0 NMSE threshold while OCP E4M3FN scaling+rounding yields ~6.7e-3 NMSE."
HOST_TEST_BIN="${REPO_ROOT}/llama-cpp-cloudtpu/build-standalone/test_cloudtpu_host"
if [[ ! -x "${HOST_TEST_BIN}" ]]; then
  log "ERROR: test_cloudtpu_host binary not found at ${HOST_TEST_BIN}"
  exit 1
fi
CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS=1 CLOUDTPU_MATMUL_FP8=auto CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_FREETILE_MOSAIC=0 \
  "${HOST_TEST_BIN}" --fp8-parity-only 2>&1 | tee -a "${LOG}"

if [[ "${RUN_MOSAIC}" -eq 1 ]]; then
  log "--- Live FreeTile Mosaic Q4_K & Q6_K ops gate (CLOUDTPU_FREETILE_MOSAIC=1 CLOUDTPU_VERBOSE=1, verified independently per quant type) ---"
  mosaic_q4k_status="FALLBACK_ONLY"
  mosaic_q6k_status="FALLBACK_ONLY"
  for qtype in q4_K q6_K; do
    log "--- Live FreeTile Mosaic MUL_MAT (${qtype}) ---"
    mosaic_ops_rc=0
    mosaic_ops_out="$(CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS=1 CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_FREETILE_MOSAIC=1 CLOUDTPU_VERBOSE=1 \
      "${BIN_DIR}/test-backend-ops" -b CLOUDTPU -o "MUL_MAT" -p "type_a=${qtype}" 2>&1)" || mosaic_ops_rc=$?
    printf '%s\n' "${mosaic_ops_out}" | tee -a "${LOG}"
    if [[ "${mosaic_ops_rc}" -ne 0 ]]; then
      log "ERROR: Live FreeTile Mosaic test-backend-ops (${qtype}) failed (exit=${mosaic_ops_rc})"
      exit "${mosaic_ops_rc}"
    fi
    evaluate_live_mosaic_dispatch "test-backend-ops:MUL_MAT:${qtype}" "${mosaic_ops_out}"
    if [[ "${qtype}" == "q4_K" ]]; then
      mosaic_q4k_status="${LAST_MOSAIC_STATUS}"
    else
      mosaic_q6k_status="${LAST_MOSAIC_STATUS}"
    fi
  done
  if [[ "${mosaic_q4k_status}" == "PASS" && "${mosaic_q6k_status}" == "PASS" ]]; then
    log "MOSAIC_OPS_GATE_STATUS=PASS (q4_K=${mosaic_q4k_status} q6_K=${mosaic_q6k_status})"
  elif [[ "${mosaic_q4k_status}" == "PASS" || "${mosaic_q6k_status}" == "PASS" || "${mosaic_q4k_status}" == "PARTIAL_FALLBACK" || "${mosaic_q6k_status}" == "PARTIAL_FALLBACK" ]]; then
    log "MOSAIC_OPS_GATE_STATUS=PARTIAL_FALLBACK (q4_K=${mosaic_q4k_status} q6_K=${mosaic_q6k_status})"
  else
    log "MOSAIC_OPS_GATE_STATUS=FALLBACK_ONLY (q4_K=${mosaic_q4k_status} q6_K=${mosaic_q6k_status})"
  fi
fi

find_model_gguf() {
  local model_regex="$1"
  local size_regex="$2"
  local quant_regex="${3:-q4_k_m}"
  local exclude_regex="${4:-}"
  local model_path=""
  if [[ -d "${MODELS_DIR}" ]]; then
    local matches=()
    local line=""
    local base_lc=""
    while IFS= read -r line; do
      [[ -n "${line}" ]] || continue
      base_lc="$(basename "${line}" | tr '[:upper:]' '[:lower:]')"
      if [[ -n "${exclude_regex}" ]] && printf '%s\n' "${base_lc}" | grep -Eq "${exclude_regex}"; then
        continue
      fi
      if [[ -n "${model_regex}" ]] && ! printf '%s\n' "${base_lc}" | grep -Eq "${model_regex}"; then
        continue
      fi
      if printf '%s\n' "${base_lc}" | grep -Eq "(^|[^0-9a-z.])${size_regex}([^0-9a-z]|$)" &&
         printf '%s\n' "${base_lc}" | grep -Eq "${quant_regex}"; then
        matches+=("${line}")
      fi
    done < <(find -L "${MODELS_DIR}" -maxdepth 3 -type f -iname "*.gguf" 2>/dev/null | LC_ALL=C sort)

    local f=""
    for f in "${matches[@]+"${matches[@]}"}"; do
      if [[ ! "${f}" =~ -[0-9]+-of-[0-9]+\.[gG][gG][uU][fF]$ ]]; then
        model_path="${f}"
        break
      fi
    done
    if [[ -z "${model_path}" ]]; then
      for f in "${matches[@]+"${matches[@]}"}"; do
        if [[ "${f}" =~ -00001-of-[0-9]+\.[gG][gG][uU][fF]$ ]]; then
          model_path="${f}"
          break
        fi
      done
    fi
  fi
  printf '%s' "${model_path}"
}

run_bench_tier() {
  local tier="$1"
  local model_regex="$2"
  local size_regex="$3"
  local quant_regex="${4:-q4_k_m}"
  local exclude_regex="${5:-}"
  local model_path=""
  model_path="$(find_model_gguf "${model_regex}" "${size_regex}" "${quant_regex}" "${exclude_regex}")"
  if [[ -z "${model_path}" ]]; then
    log "[SKIP] ${tier}: no single-file or shard-00001 GGUF matching model='${model_regex:-any}' size='${size_regex}' quant='${quant_regex}' in ${MODELS_DIR}"
    return 0
  fi
  local ckpt_name=""
  ckpt_name="$(basename "${model_path}")"
  log "[MATCH] ${tier} -> checkpoint=${ckpt_name} path=${model_path}"

  log "--- llama-bench ${tier} checkpoint=${ckpt_name} spmd=${SPMD_CHIPS} fp8=0 mosaic=0 (pure StableHLO BF16) ---"
  CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS="${SPMD_CHIPS}" CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_FREETILE_MOSAIC=0 \
    "${BIN_DIR}/llama-bench" -m "${model_path}" -ngl 99 -fa 1 -sm none -mg 0 -p 512 -n 64 \
    2>&1 | tee -a "${LOG}"

  if [[ "${RUN_MOSAIC}" -eq 1 ]]; then
    log "--- llama-bench ${tier} checkpoint=${ckpt_name} spmd=${SPMD_CHIPS} fp8=0 mosaic=1 (FreeTile Mosaic Q4_K/Q6_K) ---"
    local mosaic_bench_rc=0
    local mosaic_bench_out=""
    mosaic_bench_out="$(CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS="${SPMD_CHIPS}" CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_MATMUL_FP8=0 CLOUDTPU_FREETILE_MOSAIC=1 CLOUDTPU_VERBOSE=1 \
      "${BIN_DIR}/llama-bench" -m "${model_path}" -ngl 99 -fa 1 -sm none -mg 0 -p 512 -n 64 2>&1)" || mosaic_bench_rc=$?
    printf '%s\n' "${mosaic_bench_out}" | tee -a "${LOG}"
    if [[ "${mosaic_bench_rc}" -ne 0 ]]; then
      log "ERROR: FreeTile Mosaic llama-bench failed for ${tier} checkpoint=${ckpt_name} (exit=${mosaic_bench_rc})"
      exit "${mosaic_bench_rc}"
    fi
    evaluate_live_mosaic_dispatch "llama-bench:${tier}:${ckpt_name}" "${mosaic_bench_out}"
  fi

  log "--- llama-bench ${tier} checkpoint=${ckpt_name} spmd=${SPMD_CHIPS} fp8=auto mosaic=0 (FP8 f8E4M3FN) ---"
  CLOUDTPU_MOCK=0 CLOUDTPU_SPMD_CHIPS="${SPMD_CHIPS}" CLOUDTPU_MATMUL_BF16=1 CLOUDTPU_MATMUL_FP8=auto CLOUDTPU_FREETILE_MOSAIC=0 \
    "${BIN_DIR}/llama-bench" -m "${model_path}" -ngl 99 -fa 1 -sm none -mg 0 -p 512 -n 64 \
    2>&1 | tee -a "${LOG}"
}

# 1t bracket tiers (fit within 192 GiB single-package bracket, also sharded across 8 chiplets on 4t)
run_bench_tier "8B (1t bracket)" "" "8b" "q4_k_m" "distill"
run_bench_tier "Qwen3-32B (1t bracket)" "qwen[-_.]?3" "32b" "q4_k_m" "distill"
run_bench_tier "Llama-3.3-70B (1t bracket)" "llama[-_.]?3[._-]?3" "70b" "q4_k_m" "distill"
run_bench_tier "gpt-oss-120b (1t bracket)" "gpt[-_.]?oss" "120b" "q4_k_m"
run_bench_tier "Qwen3-235B (1t bracket)" "qwen[-_.]?3" "235b" "q4_k_m" "distill"

# Hero 4t tier (tpu7x-standard-4t: 768 GiB across 8 logical chiplets)
if [[ "${RUN_671B_TIER}" -eq 1 ]]; then
  run_bench_tier "DeepSeek-V3/R1-671B (4t hero 768GiB)" "deepseek[-_.]?(v3|r1)" "(671b|deepseek[-_.]?(v3|r1))" "(q4_k_m|q4_k|q4_0|iq4|fp8|f8e4m3)" "(distill|1\.5b|7b|8b|14b|32b|70b)"
else
  log "SKIP: 671B tier requires >=8 Ironwood chiplets (768 GiB HBM) or --include-671b (ironwood_chips=${IRONWOOD_CHIPS}, effective_chips=${EFFECTIVE_CHIPS}, spmd=${SPMD_CHIPS})"
fi

echo "Benchmark log written to: ${LOG}"
