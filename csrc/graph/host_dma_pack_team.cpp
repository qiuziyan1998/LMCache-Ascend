// SPDX-License-Identifier: Apache-2.0
#include "host_dma_pack_team.h"
#include "host_dma_pack_trace.h"
#include <stdexcept>

namespace lmc::host_dma {
PackTeam::PackTeam(int threads, bool size_adaptive) : size_adaptive_(size_adaptive) {
  if (threads < 1) throw std::invalid_argument("host DMA pack thread count must be positive");
  written_.resize(threads);
  helpers_.reserve(threads - 1);
  try {
    for (int i = 1; i < threads; ++i) helpers_.emplace_back(&PackTeam::serve, this);
  } catch (...) {
    stop();
    throw;
  }
}
void PackTeam::stop() {
  { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
  start_.notify_all();
  for (auto &thread : helpers_) thread.join();
}
PackTeam::~PackTeam() { stop(); }

void PackTeam::copy_slice(const Work &w, int index) {
  if (w.sample) w.sample->slices[index].start();
  const size_t begin = w.boundary(index);
  if (w.valid) {
    written_[index] = pack_planes_range(w.data, w.data + w.rows.size() * w.k_bytes, w.valid, w.rows,
                                        begin, w.boundary(index + 1), w.tables, w.k_bytes, w.pe_bytes, w.slot_count);
  } else {
    written_[index] = pack_range(w.indices + begin, w.data + begin * (w.k_bytes + w.pe_bytes),
                                 w.rows, begin, w.boundary(index + 1), w.tables, w.k_bytes, w.pe_bytes);
  }
  if (w.sample) w.sample->slices[index].finish();
}
void PackTeam::serve() {
  uint64_t seen = 0;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    start_.wait(lock, [&] {
      return stopping_ || (seen != generation_ && current_ && next_slice_ < current_->threads);
    });
    if (stopping_) return;
    seen = generation_;
    const int index = next_slice_++;
    const Work *work = current_;
    lock.unlock();
    copy_slice(*work, index);
    lock.lock();
    if (--remaining_ == 0) done_.notify_one();
  }
}
Packet PackTeam::pack(uint8_t *out, const std::vector<Row> &rows,
                      const uintptr_t *tables, int k_bytes, int pe_bytes, uint8_t *valid, int64_t slot_count,
                      PackSample *sample) {
  constexpr size_t min_bytes_per_thread = 256 * 1024;
  const int row_bytes = k_bytes + pe_bytes;
  const size_t participants = size_adaptive_ ? rows.size() * row_bytes / min_bytes_per_thread : rows.size();
  const int threads = static_cast<int>(std::min(written_.size(), participants));
  if (threads < 2) {
    if (sample) {
      sample->header.lock_attempt = sample->header.locked = sample->header.released = sample->header.pack_begin;
      sample->slices[0].start();
    }
    Packet result;
    if (valid) {
      const int n = pack_planes_range(out, out + rows.size() * k_bytes, valid, rows, 0, rows.size(),
                                      tables, k_bytes, pe_bytes, slot_count);
      result = {size_t(n) * row_bytes, n, 1};
    } else {
      result = lmc::host_dma::pack(out, rows, tables, k_bytes, pe_bytes);
    }
    if (sample) sample->slices[0].finish();
    return result;
  }

  // Separate arenas may use the same team. Keep a single dispatch in flight
  // while allowing in-flight H2Ds to proceed independently.
  if (sample) sample->header.lock_attempt = pack_wall_ns();
  std::lock_guard<std::mutex> dispatch(dispatch_);
  if (sample) sample->header.locked = pack_wall_ns();
  const size_t offset = valid ? 0 : header_bytes(rows.size());
  Work work{out + offset, reinterpret_cast<int32_t *>(out) + 2, rows, tables, k_bytes, pe_bytes, threads,
            valid, slot_count, sample};
  {
    std::lock_guard<std::mutex> lock(mutex_);
    current_ = &work;
    next_slice_ = 1;
    remaining_ = threads - 1;
    ++generation_;
    // Keep the lock while notifying: one helper cannot consume two wakeups.
    if (threads == static_cast<int>(written_.size())) {
      start_.notify_all();
    } else {
      for (int i = 1; i < threads; ++i) start_.notify_one();
    }
    if (sample) sample->header.released = pack_wall_ns();
  }
  copy_slice(work, 0);
  {
    std::unique_lock<std::mutex> lock(mutex_);
    done_.wait(lock, [&] { return remaining_ == 0; });
    current_ = nullptr;
  }
  // Valid misses are already in their final contiguous positions. A missing
  // layer page can leave holes between ranges. Close only those holes before DMA.
  size_t total = 0;
  for (int i = 0; i < threads; ++i) {
    const size_t begin = work.boundary(i), n = written_[i];
    if (!valid && n && begin != total) {
      std::memmove(work.indices + total, work.indices + begin, n * sizeof(int32_t));
      std::memmove(work.data + total * row_bytes, work.data + begin * row_bytes, n * row_bytes);
    }
    total += n;
  }
  if (valid) return {total * row_bytes, static_cast<int>(total), threads};
  return finish_packet(out, offset, static_cast<int>(total), row_bytes, threads);
}
} // namespace lmc::host_dma
