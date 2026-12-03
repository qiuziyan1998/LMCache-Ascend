// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace lmc::host_dma {
class Job;
class PackTeam;
class Arena {
public:
  Arena(int lanes, int width, int layers, int k_bytes, int pe_bytes,
        uintptr_t stage, uintptr_t ready_word);
  ~Arena();
  int stream_id() const;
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
             const std::vector<uintptr_t> &lane_tables);
  void wait(uintptr_t stream, int layer);
  std::vector<double> last_sample() const;
  std::vector<double> h2d_time_us() const;
private:
  friend struct Arena::Impl;
  static void notify(void *cookie);
  void run();
  std::shared_ptr<Arena> arena;
  std::shared_ptr<PackTeam> pack_team;
  int lanes, width, layers, index_bytes = 0;
  bool diagnostics;
  int64_t notified_ns = 0;
  mutable std::mutex sample_mutex;
  struct Timing;
  std::unique_ptr<Timing> timing;
  std::vector<double> sample;
};
} // namespace lmc::host_dma
