// SPDX-License-Identifier: Apache-2.0
#ifndef OPENTPU_INTERNAL_H_
#define OPENTPU_INTERNAL_H_

#include "opentpu.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ot {

static constexpr size_t kTile128x128Bf16Bytes = 128u * 128u * sizeof(uint16_t);

enum class BufferLayout : uint8_t {
  kRaw = 0,
  kTiled2x128Bf16 = 1,
};

struct PciDiscoveryEntry {
  std::string bdf;
  uint16_t vendor_id = 0;
  uint16_t device_id = 0;
  uint32_t pci_class = 0;
  std::string driver;
  uint32_t iommu_group = 0xffffffffu;
  uint64_t bar0_size = 0;
  uint64_t bar2_size = 0;
  uint64_t bar4_size = 0;
};

struct RebarCapabilityInfo {
  bool found = false;
  uint16_t cap_offset = 0;
  uint32_t num_bars = 0;
  uint64_t bar_bytes[6] = {};
};

// Parse a 0x1234 hex sysfs attribute safely (no exceptions).
bool parse_hex_u64(const std::string& text, uint64_t* out);

// Parse an unsigned 16-bit non-zero PCI device ID (no sign/overflow/trailing junk).
bool parse_mock_device_id(const char* raw, uint16_t* out);

struct MockProfileSpec {
  uint16_t device_id = 0x0063u;
  ot_chip_gen_t chip_gen = OT_CHIP_V5E;
  size_t pci_funcs = 1;
  size_t chiplets_per_func = 1;
  bool is_tpu7x_two_fn = false;
  bool has_named_topo = false;
  bool single_fn_only = false;
};

// Shared validation/resolution of OPENTPU_MOCK_TOPOLOGY / _DEVICE_ID / _CHIP
// used identically by both HAL ot_context_create() and PJRT_Client_Create().
bool resolve_mock_profile(MockProfileSpec* out, std::string* err);

// Inspect PCI sysfs directory for 2-fn Ironwood evidence (0x0076, non-.0 functions,
// >4 TPU7x functions, multifunction slot siblings, or same-domain shared chip_id).
bool probe_tpu7x_two_fn_layout_from_sysfs(const char* sysfs_pci_root);
bool probe_linux_tpu7x_two_fn_layout();

// HAL geometry lookup across Google Cloud TPU generations (0x0063 v5e, 0x006e/0x006f v6e,
// 0x0075/0x0076 Ironwood tpu7x dual-chiplet). Returns false on unknown device_id.
bool chip_geometry_for_device_id(uint16_t device_id, ot_device_geometry_t* out);

// Clamp a PCI BAR mmap length (e.g. 64-bit Resizable BAR) so large VRAM/HBM apertures
// never exhaust host virtual address space.
size_t clamp_bar_mmap_len(uint64_t bar_size, size_t max_len);

// Parse PCIe Resizable BAR extended capability (ID 0x0015) from an extended PCI config
// space buffer beginning at byte 0x100.
bool parse_pcie_rebar_cap(const uint8_t* cfg_bytes, size_t cfg_len, RebarCapabilityInfo* out);

// Enumerate all visible 0x1ae0 Google Cloud TPU PCI functions on Linux sysfs (sorted by BDF).
bool enumerate_linux_tpus(std::vector<PciDiscoveryEntry>* out, std::string* err);

// Inspect a PCI sysfs directory for a supported vfio-pci Google Cloud TPU (0x1ae0:0x0063,
// class=0xff0000), failing closed with an explicit pre-open refusal if preferred_bdf selects
// an unvalidated 0x1ae0 vfio-pci accelerator device or class.
bool discover_vfio_tpu_in_sysfs(const char* sysfs_pci_root, const char* preferred_bdf,
                                PciDiscoveryEntry* out, std::string* err);

// Simple monotonic IOVA bump/free-list allocator over valid IOMMU ranges.
struct IovaBlock {
  uint64_t iova = 0;
  uint64_t size = 0;
  bool in_use = false;
};

class IovaAllocator {
 public:
  void init(uint64_t base, uint64_t limit);
  bool alloc(uint64_t size, uint64_t align, uint64_t* out_iova);
  void free(uint64_t iova);
  uint64_t used_bytes() const;
  uint64_t capacity_bytes() const { return limit_ > base_ ? (limit_ - base_) : 0; }

 private:
  uint64_t base_ = 0;
  uint64_t limit_ = 0;
  uint64_t next_ = 0;
  std::vector<IovaBlock> blocks_;
};

// Clean-room BAR4 device descriptor protobuf wire reader (discovered on v5e-1 at BAR4+0x08/0x10).
struct Bar4Descriptor {
  uint32_t proto_len = 0;
  uint32_t header_word = 0;
  uint32_t core_count_observed = 0;
  std::string instance_token;
  bool valid = false;
};

bool parse_bar4_descriptor(const uint8_t* bar4_page, size_t page_len, Bar4Descriptor* out);

// Allocate an anonymous page mapping of length `len` whose host virtual address
// is aligned to `align` (power of 2, >= host page size). Caller releases with munmap(p, len).
void* alloc_aligned_anon_pages(size_t len, size_t align, std::string* err);

// VFIO + PCI device transport handle.
struct VfioTransport {
  int container_fd = -1;
  int group_fd = -1;
  int device_fd = -1;

  uint64_t bar0_offset = 0;
  uint64_t bar0_size = 0;
  uint64_t bar4_offset = 0;
  uint64_t bar4_size = 0;
  uint64_t cfg_offset = 0;
  uint64_t cfg_size = 0;

  volatile uint8_t* bar0_mmio = nullptr;
  size_t bar0_mapped_len = 0;
  volatile uint8_t* bar4_mmio = nullptr;
  size_t bar4_mapped_len = 0;

  bool is_mock = false;
  std::vector<uint8_t> mock_bar0;
  std::vector<uint8_t> mock_bar4;
  std::vector<uint8_t> mock_hbm;

  uint16_t saved_pci_cmd = 0;
  bool pci_cmd_saved = false;

  // Bare-metal BAR0 + 0x10000 ring queues and pinned host staging DMA memory.
  uint8_t* ring_arena_mem = nullptr;
  size_t   ring_arena_bytes = 0;
  uint8_t* sq_ring_mem = nullptr;
  uint8_t* cq_ring_mem = nullptr;
  volatile uint32_t* status_page_mem = nullptr;
  uint8_t* host_stage_mem = nullptr;
  size_t   host_stage_size = 0;
  uint64_t host_stage_iova = 0;
  uint64_t iommu_min_page_size = 4096ULL;
  uint32_t sq_seq = 0;
  bool ring_ready = false;
  bool dma_faulted = false;
  bool last_op_timed_out = false;
  bool last_op_oom = false;
  bool mock_exec_timeout = false;
  bool mock_exec_poll_error = false;
  bool mock_core_ctrl_fail = false;
  bool mock_quant_const_upload_fail = false;
  int64_t owner_pid = 0;

  bool is_owner_process() const;
  bool register_fork_cleanup(std::string* err);

  VfioTransport() = default;
  ~VfioTransport();
  VfioTransport(const VfioTransport&) = delete;
  VfioTransport& operator=(const VfioTransport&) = delete;

  // IMEM boot/poller & kernel runtime state (initialized lazily on first live matmul).
  bool imem_booted = false;
  uint32_t loaded_prog_kind = 0;  // 0=none, 1=bf16, 2=q8, 3=q4
  uint32_t loaded_imem_bundles = 0;
  uint64_t scratch_lhs_hbm = 0;
  uint64_t scratch_rhs_hbm = 0;
  uint64_t quant_const_hbm = 0;   // 40 KiB Sel + -2304.0f + -136.0f constants
  uint32_t exec_seq = 0;
  uint32_t next_exec_seq() const { return (exec_seq == 0xffffffffu) ? 1u : (exec_seq + 1u); }

  IovaAllocator iova_alloc;
  IovaAllocator hbm_alloc;

  bool open_device(const ot_config_t& cfg, ot_device_info_t* info, std::string* err);
  void close_device();

  bool map_dma_at(void* vaddr, uint64_t iova, uint64_t size, std::string* err);
  bool map_dma(void* vaddr, uint64_t size, uint64_t* out_iova, std::string* err);
  bool unmap_dma(uint64_t iova, uint64_t size);

  bool init_ring_queues(std::string* err);
  void teardown_ring_queues();
  bool submit_sq_wait(const uint32_t desc[32], uint32_t timeout_ms,
                      uint32_t cq_out[8], std::string* err);
  bool dma_transfer_sync(uint64_t host_iova, uint64_t dev_addr, size_t len_bytes,
                         bool is_h2d, uint32_t dst_flags_hi, uint32_t w28,
                         uint32_t w29, uint32_t timeout_ms, std::string* err);
  bool dma_h2d_sync(uint64_t host_iova, uint64_t dst_hbm, size_t len_bytes,
                    uint32_t w28, uint32_t w29, uint32_t timeout_ms, std::string* err);
  bool dma_d2h_sync(uint64_t host_iova, uint64_t src_hbm, size_t len_bytes,
                    uint32_t w28, uint32_t w29, uint32_t timeout_ms, std::string* err);
  bool dma_host_to_imem(uint64_t host_iova, uint64_t dst_imem, size_t len_bytes,
                        uint32_t timeout_ms, std::string* err);
  bool submit_core_ctrl(uint32_t ctrl_word, uint32_t timeout_ms,
                        uint32_t cq_out[8], std::string* err);
  bool submit_exec_sync(uint32_t expected_exec_seq, uint32_t timeout_ms,
                        uint32_t cq_out[8], std::string* err);
  bool ensure_imem_booted(uint32_t timeout_ms, std::string* err);
  bool ensure_imem_program(uint32_t prog_kind, uint32_t timeout_ms, std::string* err);
  bool ensure_quant_constants(uint32_t timeout_ms, std::string* err);
  bool ensure_matmul_scratch_slot(uint64_t* slot, std::string* err);
  bool ensure_matmul_scratch(std::string* err);
  void teardown_imem_state();

  bool read_pci_config(uint32_t offset, void* dst, size_t len);
  bool write_pci_config(uint32_t offset, const void* src, size_t len);
  bool enable_bus_master(std::string* err);

  uint32_t read32_bar4(uint64_t off) const;
  void write32_bar4(uint64_t off, uint32_t val);
  uint32_t read32_bar0(uint64_t off) const;
  void write32_bar0(uint64_t off, uint32_t val);
};

// Internal C++ helpers shared between ot_device.cpp and ot_pjrt.cpp.
ot_status_t buffer_h2d_offset(ot_context_t* ctx, ot_buffer_t* dst, size_t dst_offset,
                              const void* host_src, size_t size_bytes);
ot_status_t buffer_h2d_tiled_128x128_bf16(ot_context_t* ctx, ot_buffer_t* dst,
                                          const void* host_src_row_major);
ot_status_t buffer_d2h_raw(ot_context_t* ctx, const ot_buffer_t* src,
                           void* host_dst, size_t size_bytes);
ot_status_t buffer_d2h_tiled_128x128_bf16(ot_context_t* ctx, const ot_buffer_t* src,
                                          void* host_dst_tiled);
uint64_t context_hbm_used_bytes(const ot_context_t* ctx);
bool validate_cq_completion(uint32_t sent_seq, const uint32_t cq[8], std::string* err);
ot_status_t classify_transport_error(bool last_op_timed_out, bool dma_faulted);
// Static allocation-free PJRT_Error fallback used when error allocation fails.
void* pjrt_static_fallback_error_raw(uint32_t error_code);
// Internal inspection helper for unit tests verifying per-device PJRT HAL contexts.
const ot_context_t* pjrt_device_context_raw(const void* pjrt_device);

}  // namespace ot

struct ot_buffer {
  ot_context_t* ctx = nullptr;
  uint64_t ctx_instance_id = 0;
  size_t size_bytes = 0;
  uint64_t hbm_addr = 0;
  bool is_mock = false;
  int64_t owner_pid = 0;
  ot::BufferLayout layout = ot::BufferLayout::kRaw;
  uint32_t tiled_rows = 0;
  uint32_t tiled_cols = 0;
};

struct ot_context {
  uint64_t instance_id = 0;
  std::mutex mu;
  ot_config_t cfg{};
  ot_device_info_t info{};
  uint32_t logical_chiplets_per_pci_func_override = 0;
  ot::VfioTransport transport{};
  ot::Bar4Descriptor bar4_desc{};
  std::vector<ot_buffer_t*> live_buffers;
  std::string last_error;
};

#endif  // OPENTPU_INTERNAL_H_
