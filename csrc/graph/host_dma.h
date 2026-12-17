// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace lmc::host_dma {
class Job;
class PackTeam;
class PackTraceFile;
#if LMC_HAS_SFA_TP_HCCL
struct TpWire;
class TpRowLog;
// One ordered exchange per TP group. All captured shapes and layers share
// one send packet, one receive buffer and one double-buffered CPU mailbox.
class TpExchange {
public:
  static std::string root();
  static size_t mailbox_bytes(int world, int lanes, int width);
  TpExchange(int rank, int world, int lanes, int width, int k, int pe, const std::string &root,
             uintptr_t mailbox, uintptr_t data, uintptr_t ready, uintptr_t stream);
  ~TpExchange();
  TpExchange(const TpExchange &) = delete;
  const int rank, world, lanes, width, k, pe;
  uint8_t *const send;
  uint8_t *const recv;
  void *const ready;
  bool agree(const int32_t *ids, const int32_t *headers, int n, int layer, int layers, size_t &total);
  void gather(const TpWire &wire, void *stream);
  uint64_t fallback_groups() const { return fallback_count.load(std::memory_order_relaxed); }
private:
  void *comm = nullptr;
  uint8_t *const mailbox;
  std::atomic<uint64_t> sequence{0};
  std::atomic<uint64_t> fallback_count{0};
};
#endif
// A binding is published on the root stream, before that replay forks. Jobs
// read CPU descriptor addresses directly and retain a snapshot while packing.
class SourceTable : public std::enable_shared_from_this<SourceTable> {
public:
  SourceTable(int rows, int lanes);
  void publish(uintptr_t stream, const int64_t *values, size_t count);
  const int rows, lanes;
private:
  friend class Job;
  std::shared_ptr<const std::vector<uintptr_t>> current_;
};
class Arena {
public:
  // Each stream publishes its own layer counter on a separate cache line.
  static constexpr size_t ready_stride = 64;
  static constexpr int max_streams = 8;
  static constexpr bool valid_stream_count(int n) {
    return n == 1 || n == 2 || n == 4 || n == max_streams;
  }
  Arena(int lanes, int width, int layers, int k_bytes, int pe_bytes,
        uintptr_t stage, uintptr_t ready_word, int streams = 1);
  ~Arena();
  int stream_id() const;
  std::vector<int> stream_ids() const;
#if LMC_HAS_SFA_TP_HCCL
  void set_tp(std::shared_ptr<TpExchange> tp);
#endif
  Arena(const Arena &) = delete;
  Arena &operator=(const Arena &) = delete;
private:
  friend class Job;
  struct Impl;
  std::unique_ptr<Impl> impl;
};
class Job {
public:
  Job(std::shared_ptr<Arena>, int lanes, int width, int layers, bool diagnostics,
      std::shared_ptr<PackTeam> pack_team = nullptr);
  ~Job();
  // All addresses are stable for the lifetime of the captured graph.
  void begin(uintptr_t stream, uintptr_t ids, int index_bytes, uintptr_t counts,
             const std::vector<uintptr_t> &lane_tables, uintptr_t slots = 0, int slot_bytes = 0,
             bool circular = false);
  void set_destinations(const std::vector<uintptr_t> &k, const std::vector<uintptr_t> &pe,
                        const std::vector<int64_t> &capacities, int k_bytes, int pe_bytes);
  void set_source_table(std::shared_ptr<SourceTable> table, std::vector<int> rows);
  void set_pack_trace(std::shared_ptr<PackTraceFile> file, const std::vector<int> &layer_ids);
#if LMC_HAS_SFA_TP_HCCL
  void enable_tp_row_log();
  std::tuple<uint32_t, uint32_t, bool> tp_rows(uint32_t replay) const;
#endif
  void wait(uintptr_t stream, int layer);
  std::vector<double> last_sample() const;
  std::vector<double> h2d_time_us() const;
  std::vector<size_t> dma_ranges() const;
  std::vector<size_t> h2d_api_calls() const;
  std::pair<size_t, double> miss_id_d2h() const;
private:
  friend struct Arena::Impl;
  static void notify(void *cookie);
  void run(int64_t notified_ns);
  std::shared_ptr<Arena> arena;
  std::shared_ptr<PackTeam> pack_team;
  std::shared_ptr<SourceTable> source_table;
  std::vector<int> source_rows;
  int lanes, width, layers, index_bytes = 0, slot_bytes = 0;
  bool ring = false;
  uintptr_t ring_device_ids = 0;
  std::vector<uintptr_t> dst_k, dst_pe;
  std::vector<int64_t> slot_counts;
  bool diagnostics;
  struct PackTrace;
  std::unique_ptr<PackTrace> pack_trace;
#if LMC_HAS_SFA_TP_HCCL
  std::unique_ptr<TpRowLog> tp_log;
#endif
  mutable std::mutex sample_mutex;
  struct Timing;
  std::unique_ptr<Timing> timing;
  std::vector<double> sample;
  std::vector<size_t> ranges, submissions;
  size_t downloaded_id_bytes = 0;
};
} // namespace lmc::host_dma
