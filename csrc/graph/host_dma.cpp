// SPDX-License-Identifier: Apache-2.0
#include "host_dma.h"
#if LMC_HAS_SFA_HOST_DMA
#include "host_dma_pack_team.h"
#include <acl/acl_rt.h>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace lmc::host_dma {
namespace {
void check(aclError rc, const char *operation) {
  if (rc != ACL_SUCCESS)
    throw std::runtime_error(std::string("SFA host DMA ") + operation + " rc=" + std::to_string(rc));
}
int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Pinned {
  void *ptr = nullptr;
  void allocate(size_t n) { check(aclrtMallocHost(&ptr, n), "malloc host"); }
  ~Pinned() { if (ptr) aclrtFreeHost(ptr); }
  Pinned() = default;
  Pinned(const Pinned &) = delete;
  Pinned &operator=(const Pinned &) = delete;
};
struct Timer {
  aclrtEvent event = nullptr;
  Timer() { check(aclrtCreateEventWithFlag(&event, ACL_EVENT_TIME_LINE), "create timing event"); }
  ~Timer() { if (event) aclrtDestroyEvent(event); }
  Timer(const Timer &) = delete;
  Timer &operator=(const Timer &) = delete;
};
} // namespace
struct Job::Timing {
  explicit Timing(int layers) : begin(layers), end(layers) {}
  std::vector<Timer> begin, end;
};

struct Arena::Impl {
  int max_lanes, max_width, max_layers, k_bytes, pe_bytes;
  void *stage, *ready_word;
  size_t stage_size, table_stride;
  Pinned ids, counts, tables;
  std::vector<Pinned> packets;
  std::vector<Row> rows;
  aclrtContext context = nullptr;
  aclrtStream dma = nullptr;
  std::thread worker;
  std::mutex mutex;
  std::condition_variable wake;
  Job *pending = nullptr;
  Job *active = nullptr;
  bool stopped = false;

  Impl(int lanes, int width, int layers, int k, int pe, uintptr_t data, uintptr_t ready)
      : max_lanes(lanes), max_width(width), max_layers(layers), k_bytes(k), pe_bytes(pe),
        stage(reinterpret_cast<void *>(data)), ready_word(reinterpret_cast<void *>(ready)),
        stage_size(0), table_stride(0),
        packets(layers) {
    if (!data || !ready || k <= 0 || pe <= 0 || k % 32 || pe % 32 ||
        lanes < 1 || width < 1 || layers < 1 || int64_t(lanes) * width >= INT32_MAX / 8 ||
        int64_t(k) + pe >= INT32_MAX)
      throw std::invalid_argument("invalid host DMA arena geometry");
    const size_t n = size_t(lanes) * width;
    stage_size = (header_bytes(n) + n * (k + pe) + 63) & ~size_t{63};
    table_stride = (size_t(lanes) * sizeof(uintptr_t) + 63) & ~size_t{63};
    ids.allocate(n * sizeof(int64_t));
    counts.allocate(size_t(lanes) * sizeof(int32_t));
    tables.allocate(table_stride * layers);
    for (auto &p : packets) p.allocate(stage_size);
    rows.reserve(n);
    check(aclrtGetCurrentContext(&context), "get context");
    check(aclrtCreateStream(&dma), "create DMA stream");
    try {
      std::promise<aclError> initialized;
      auto result = initialized.get_future();
      worker = std::thread([this, init = std::move(initialized)]() mutable {
        try {
          const auto rc = aclrtSetCurrentContext(context);
          init.set_value(rc);
          if (rc != ACL_SUCCESS) return;
          for (;;) {
            Job *job;
            {
              std::unique_lock<std::mutex> lock(mutex);
              wake.wait(lock, [this] { return pending || stopped; });
              if (!pending) return;
              active = job = pending;
              pending = nullptr;
            }
            job->run();
            { std::lock_guard<std::mutex> lock(mutex); active = nullptr; }
            wake.notify_all();
          }
        } catch (const std::exception &e) {
          // Device graph may already be awaiting KV. Never publish partial data.
          std::fprintf(stderr, "Fatal decode host DMA worker error: %s\n", e.what());
          std::abort();
        }
      });
      check(result.get(), "set worker context");
    } catch (...) {
      if (worker.joinable()) worker.join();
      aclrtDestroyStream(dma);
      throw;
    }
  }
  ~Impl() {
    { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
    wake.notify_one();
    if (worker.joinable()) worker.join();
    if (dma) aclrtDestroyStream(dma);
  }
  void *table(int layer) const {
    return static_cast<uint8_t *>(tables.ptr) + layer * table_stride;
  }
};

Arena::Arena(int lanes, int width, int layers, int k, int pe, uintptr_t stage,
             uintptr_t ready) {
  if (layers < 1 || layers > 64) throw std::invalid_argument("invalid host DMA layer count");
  impl = std::make_unique<Impl>(lanes, width, layers, k, pe, stage, ready);
}
Arena::~Arena() = default;
int Arena::stream_id() const {
  int32_t id;
  check(aclrtStreamGetId(impl->dma, &id), "get DMA stream ID");
  return id;
}
Job::Job(std::shared_ptr<Arena> a, int n, int w, int l, bool stats, std::shared_ptr<PackTeam> team)
    : arena(std::move(a)), pack_team(std::move(team)), lanes(n), width(w), layers(l), diagnostics(stats),
      sample(stats && l > 0 && l <= 64 ? 2 + 5 * l : 0) {
  auto &s = *arena->impl;
  if (n < 1 || n > s.max_lanes || w < 1 || w > s.max_width || l < 1 || l > s.max_layers)
    throw std::invalid_argument("host DMA job exceeds arena capacity");
  if (diagnostics) timing = std::make_unique<Timing>(l);
}
Job::~Job() {
  auto &s = *arena->impl;
  std::unique_lock<std::mutex> lock(s.mutex);
  s.wake.wait(lock, [&] { return s.active != this && s.pending != this; });
}
void Job::notify(void *cookie) {
  auto &j = *static_cast<Job *>(cookie);
  auto &s = *j.arena->impl;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (s.pending || s.stopped) std::terminate();
    if (j.diagnostics) j.notified_ns = now_ns();
    s.pending = &j;
  }
  s.wake.notify_all();
}
void Job::begin(uintptr_t stream, uintptr_t selected, int bytes, uintptr_t counts,
                const std::vector<uintptr_t> &tables) {
  if ((bytes != 4 && bytes != 8) || !selected || !counts || int(tables.size()) != layers ||
      (index_bytes && index_bytes != bytes))
    throw std::invalid_argument("invalid host DMA graph payload");
  if (!index_bytes) index_bytes = bytes;
  auto &s = *arena->impl;
  auto st = reinterpret_cast<aclrtStream>(stream);
  auto download = [&](void *dst, uintptr_t src, size_t n) {
    check(aclrtMemcpyAsync(dst, n, reinterpret_cast<void *>(src), n, ACL_MEMCPY_DEVICE_TO_HOST, st), "metadata D2H");
  };
  check(aclrtValueWrite(s.ready_word, 0, 0, st), "reset ready");
  download(s.ids.ptr, selected, size_t(lanes) * width * bytes);
  download(s.counts.ptr, counts, size_t(lanes) * 4);
  for (int i = 0; i < layers; ++i) download(s.table(i), tables.at(i), size_t(lanes) * sizeof(uintptr_t));
  check(aclrtLaunchHostFunc(st, &Job::notify, this), "capture plan notification");
}
void Job::run() {
  auto &s = *arena->impl;
  std::unique_lock<std::mutex> diagnostic_lock(sample_mutex, std::defer_lock);
  if (diagnostics) diagnostic_lock.lock();
  const int64_t start = diagnostics ? now_ns() : 0;
  auto counts = static_cast<const int32_t *>(s.counts.ptr);
  if (index_bytes == 4)
    select_rows(s.rows, static_cast<const int32_t *>(s.ids.ptr), counts, lanes, width);
  else
    select_rows(s.rows, static_cast<const int64_t *>(s.ids.ptr), counts, lanes, width);
  int64_t before_pack = diagnostics ? now_ns() : 0;
  if (diagnostics) {
    sample[0] = (start - notified_ns) / 1000.;
    sample[1] = (before_pack - start) / 1000.;
  }
  for (int i = 0; i < layers; ++i) {
    auto data = static_cast<uint8_t *>(s.packets[i].ptr);
    const auto *tables = static_cast<const uintptr_t *>(s.table(i));
    const auto packet = pack_team ? pack_team->pack(data, s.rows, tables, s.k_bytes, s.pe_bytes)
                                  : pack(data, s.rows, tables, s.k_bytes, s.pe_bytes);
    const int64_t packed = diagnostics ? now_ns() : 0;
    auto *dest = static_cast<uint8_t *>(s.stage) + i * s.stage_size;
    if (timing) check(aclrtRecordEvent(timing->begin[i].event, s.dma), "time H2D begin");
    const int64_t submit = diagnostics ? now_ns() : 0;
    if (packet.rows) {
      check(aclrtMemcpyAsync(dest, s.stage_size, data, packet.bytes, ACL_MEMCPY_HOST_TO_DEVICE, s.dma), "KV H2D");
    } else {
      // A zero row count also invalidates any header left by the preceding replay.
      check(aclrtValueWrite(dest, 0, 0, s.dma), "publish empty packet");
    }
    if (diagnostics) {
      const auto p = 2 + 4 * i;
      sample[p] = (packed - before_pack) / 1000.;
      sample[p + 1] = (now_ns() - submit) / 1000.;
      sample[p + 2] = packet.rows;
      sample[p + 3] = packet.rows ? static_cast<double>(packet.bytes) : 0.;
      sample[2 + 4 * layers + i] = packet.threads;
    }
    if (timing) check(aclrtRecordEvent(timing->end[i].event, s.dma), "time H2D end");
    check(aclrtValueWrite(s.ready_word, i + 1, 0, s.dma), "publish layer");
    if (diagnostics) before_pack = now_ns();
  }
}
void Job::wait(uintptr_t stream, int layer) {
  if (layer < 0 || layer >= layers) throw std::invalid_argument("invalid host DMA layer");
  // The producer may already have filled B and C before A is scheduled.
  check(aclrtValueWait(arena->impl->ready_word, layer + 1, ACL_STREAM_WAIT_VALUE_GEQ,
                       reinterpret_cast<aclrtStream>(stream)), "wait for layer");
}
std::vector<double> Job::last_sample() const {
  // Reader is a benchmark, after graph completion. Acquire/release the sample
  // via a CPU mutex as well (a device event is not a C++ thread memory fence).
  std::lock_guard<std::mutex> lock(sample_mutex);
  return sample;
}
std::vector<double> Job::h2d_time_us() const {
  std::vector<double> values;
  if (!timing) return values;
  std::lock_guard<std::mutex> lock(sample_mutex);
  for (int i = 0; i < layers; ++i) {
    float ms;
    check(aclrtEventElapsedTime(&ms, timing->begin[i].event, timing->end[i].event), "read H2D device events");
    values.push_back(sample[2 + 4*i + 2] ? ms * 1000. : 0.);
  }
  return values;
}
} // namespace lmc::host_dma
#endif
