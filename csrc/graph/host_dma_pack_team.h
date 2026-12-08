// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "host_dma_pack.h"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace lmc::host_dma {
struct PackSample;
// Shared by every graph/arena on the rank. The DMA submission thread also
// packs one range. Helpers never call ACL and sleep between payloads.
class PackTeam {
public:
  explicit PackTeam(int threads, bool size_adaptive = true);
  ~PackTeam();
  PackTeam(const PackTeam &) = delete;
  PackTeam &operator=(const PackTeam &) = delete;
  Packet pack(uint8_t *out, const std::vector<Row> &rows,
              const uintptr_t *tables, int k_bytes, int pe_bytes,
              uint8_t *valid = nullptr, int64_t slot_count = 0, PackSample *sample = nullptr);
  size_t capacity() const { return written_.size(); }
private:
  struct Work {
    uint8_t *data;
    int32_t *indices;
    const std::vector<Row> &rows;
    const uintptr_t *tables;
    int k_bytes, pe_bytes, threads;
    uint8_t *valid;
    int64_t slot_count;
    PackSample *sample;
    size_t boundary(int slice) const { return rows.size() * slice / threads; }
  };
  void stop();
  void serve();
  void copy_slice(const Work &work, int index);
  const bool size_adaptive_;
  std::vector<int> written_;
  std::vector<std::thread> helpers_;
  std::mutex dispatch_, mutex_;
  std::condition_variable start_, done_;
  uint64_t generation_ = 0;
  const Work *current_ = nullptr;
  int next_slice_ = 0, remaining_ = 0;
  bool stopping_ = false;
};
} // namespace lmc::host_dma
