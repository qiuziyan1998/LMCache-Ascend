// SPDX-License-Identifier: Apache-2.0
#include "host_dma.h"
#if LMC_HAS_SFA_HOST_DMA
#include "host_dma_pack_team.h"
#include "host_dma_direct.h"
#include <acl/acl_rt.h>
#include <atomic>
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
size_t submit_direct(DirectBatch &batch, aclrtStream stream, int32_t device, bool &batch_supported) {
  if (batch.src.empty()) return 0;
  size_t calls = 0;
#if LMC_HAS_SFA_BATCH_DMA
  if (batch_supported && batch.sizes.size() > 1) {
    aclrtMemcpyBatchAttr attr{};
    attr.srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST;
    attr.dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr.dstLoc.id = static_cast<uint32_t>(device);
    size_t first = 0, failed = SIZE_MAX;
    ++calls;
    const auto rc = aclrtMemcpyBatchAsync(batch.dst.data(), batch.sizes.data(), batch.src.data(), batch.sizes.data(),
                                          batch.sizes.size(), &attr, &first, 1, &failed, stream);
    if (rc == ACL_SUCCESS) return calls;
    // Some HDKs decline batch submission. Reissuing even a partial prefix
    // is safe: these writes are disjoint, idempotent and precede publication
    // on the same stream. Both endpoints stay valid until completion.
    std::fprintf(stderr, "SFA direct DMA: batch rc=%d descriptor=%zu; using per-range H2D on this arena\n",
                 int(rc), failed);
    batch_supported = false;
  }
#endif
  for (size_t i = 0; i < batch.sizes.size(); ++i)
    check(aclrtMemcpyAsync(batch.dst[i], batch.sizes[i], batch.src[i], batch.sizes[i],
                           ACL_MEMCPY_HOST_TO_DEVICE, stream), "direct KV H2D");
  return calls + batch.sizes.size();
}
} // namespace
SourceTable::SourceTable(int rows, int lanes) : rows(rows), lanes(lanes) {
  if (rows <= 0 || lanes <= 0 || int64_t(rows) * lanes >= INT32_MAX)
    throw std::invalid_argument("invalid host source table dimensions");
  current_ = std::make_shared<const std::vector<uintptr_t>>(size_t(rows) * lanes, 0);
}

void SourceTable::publish(uintptr_t stream, const int64_t *values, size_t count) {
  if (!values || count != size_t(rows) * lanes)
    throw std::invalid_argument("invalid host source table update");
  struct Update {
    std::shared_ptr<SourceTable> table;
    std::shared_ptr<const std::vector<uintptr_t>> snapshot;
  };
  // Copy into ordinary C++ storage before enqueue. The callback uses neither
  // Python nor ACL; it remains valid even if its submitting binding is retired.
  auto update = new Update{shared_from_this(),
                           std::make_shared<const std::vector<uintptr_t>>(values, values + count)};
  auto publish = [](void *cookie) {
    std::unique_ptr<Update> update(static_cast<Update *>(cookie));
    std::atomic_store_explicit(&update->table->current_, std::move(update->snapshot),
                               std::memory_order_release);
  };
  const auto rc = aclrtLaunchHostFunc(reinterpret_cast<aclrtStream>(stream), publish, update);
  if (rc != ACL_SUCCESS) {
    delete update;
    check(rc, "publish host source table");
  }
}

struct Job::Timing {
  explicit Timing(int layers) : begin(layers), end(layers) {}
  std::vector<Timer> begin, end;
};

struct Arena::Impl {
  int max_lanes, max_width, max_layers, k_bytes, pe_bytes;
  void *stage, *ready_word;
  size_t stage_size, table_stride;
  Pinned ids, counts, tables, slots;
  std::vector<Pinned> packets;
  std::vector<Row> rows;
  std::vector<RingRange> ring_ranges;
  std::vector<uint8_t> valid;
  std::vector<DirectBatch> batches;
  int32_t device = 0;
  bool batch_supported = true;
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
    if (!ready || k <= 0 || pe <= 0 || k % 32 || pe % 32 ||
        (!data && (k % 64 || pe % 64)) ||
        lanes < 1 || width < 1 || layers < 1 || int64_t(lanes) * width >= INT32_MAX / 8 ||
        int64_t(k) + pe >= INT32_MAX)
      throw std::invalid_argument("invalid host DMA arena geometry");
    const size_t n = size_t(lanes) * width;
    stage_size = (header_bytes(n) + n * (k + pe) + 63) & ~size_t{63};
    table_stride = (size_t(lanes) * sizeof(uintptr_t) + 63) & ~size_t{63};
    ids.allocate(n * sizeof(int64_t));
    counts.allocate(size_t(lanes) * (stage ? 1 : ring_header_stride) * sizeof(int32_t));
    tables.allocate(table_stride * layers);
    if (!stage) {
      stage_size = n * (k + pe);
      slots.allocate(n * sizeof(int64_t));
      valid.resize(n);
      batches.resize(layers);
      check(aclrtGetDevice(&device), "get DMA destination device");
    }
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
      sample(stats && l > 0 && l <= 64 ? 2 + 5 * l : 0), ranges(stats && l > 0 && l <= 64 ? l : 0),
      submissions(ranges.size()) {
  auto &s = *arena->impl;
  if (n < 1 || n > s.max_lanes || w < 1 || w > s.max_width || l < 1 || l > s.max_layers)
    throw std::invalid_argument("host DMA job exceeds arena capacity");
  if (diagnostics) timing = std::make_unique<Timing>(l);
}
void Job::set_destinations(const std::vector<uintptr_t> &k, const std::vector<uintptr_t> &pe,
                           const std::vector<int64_t> &capacities, int k_bytes, int pe_bytes) {
  auto &s = *arena->impl;
  if (s.stage || index_bytes || k.size() != size_t(layers) || pe.size() != k.size() ||
      capacities.size() != k.size() || k_bytes != s.k_bytes || pe_bytes != s.pe_bytes)
    throw std::invalid_argument("invalid direct scratch destination geometry");
  for (int i = 0; i < layers; ++i) {
    if (!k[i] || !pe[i] || k[i] % 64 || pe[i] % 64 || capacities[i] <= 0)
      throw std::invalid_argument("invalid direct scratch plane");
  }
  dst_k = k;
  dst_pe = pe;
  slot_counts = capacities;
}
void Job::set_source_table(std::shared_ptr<SourceTable> table, std::vector<int> rows) {
  if (index_bytes || !table || table->lanes < lanes || int(rows.size()) != layers)
    throw std::invalid_argument("invalid host DMA source table binding");
  for (int row : rows) {
    if (row < 0 || row >= table->rows) throw std::out_of_range("invalid host source row");
  }
  source_table = std::move(table);
  source_rows = std::move(rows);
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
                const std::vector<uintptr_t> &tables, uintptr_t slots, int slot_width, bool circular) {
  auto &s = *arena->impl;
  if ((bytes != 4 && bytes != 8) || !selected || !counts ||
      (source_table ? !tables.empty() : int(tables.size()) != layers) ||
      (index_bytes && index_bytes != bytes) || (s.stage && slots) ||
      (circular && (s.stage || slots || bytes != 4 || dst_k.empty())) ||
      (!s.stage && !circular && (!slots || dst_k.empty() || (slot_width != 4 && slot_width != 8))) ||
      (index_bytes && (ring != circular || (circular && ring_device_ids != selected))) ||
      (slot_bytes && slot_width != slot_bytes))
    throw std::invalid_argument("invalid host DMA graph payload");
  if (!index_bytes) {
    index_bytes = bytes;
    ring = circular;
    ring_device_ids = circular ? selected : 0;
  }
  if (!slot_bytes) slot_bytes = slot_width;
  auto st = reinterpret_cast<aclrtStream>(stream);
  auto download = [&](void *dst, uintptr_t src, size_t n) {
    check(aclrtMemcpyAsync(dst, n, reinterpret_cast<void *>(src), n, ACL_MEMCPY_DEVICE_TO_HOST, st), "metadata D2H");
  };
  check(aclrtValueWrite(s.ready_word, 0, 0, st), "reset ready");
  // One graph-side ID snapshot serves all shared layers on every replay.
  download(s.ids.ptr, selected, size_t(lanes) * width * bytes);
  if (diagnostics) check(aclrtValueWrite(s.ready_word, 0, 0, st), "mark end of miss-ID D2H");
  if (slots) {
    download(s.slots.ptr, slots, size_t(lanes) * width * slot_width);
    if (diagnostics) check(aclrtValueWrite(s.ready_word, 0, 0, st), "mark end of slot-map D2H");
  }
  download(s.counts.ptr, counts, size_t(lanes) * (ring ? ring_header_stride : 1) * sizeof(int32_t));
  for (size_t i = 0; i < tables.size(); ++i) download(s.table(i), tables[i], size_t(lanes) * sizeof(uintptr_t));
  check(aclrtLaunchHostFunc(st, &Job::notify, this), "capture plan notification");
}
void Job::run() {
  auto &s = *arena->impl;
  std::unique_lock<std::mutex> diagnostic_lock(sample_mutex, std::defer_lock);
  if (diagnostics) diagnostic_lock.lock();
  const int64_t start = diagnostics ? now_ns() : 0;
  auto counts = static_cast<const int32_t *>(s.counts.ptr);
  if (ring) {
    if (!select_ring_rows(s.rows, s.ring_ranges, static_cast<const int32_t *>(s.ids.ptr), counts, lanes, width))
      throw std::runtime_error("invalid circular KV DMA header or source token");
    if (s.rows.empty() && !diagnostics) {
      // All consumers share these misses and wait for ready >= their layer.
      check(aclrtValueWrite(s.ready_word, layers, 0, s.dma), "publish empty ring group");
      return;
    }
    if (diagnostics) downloaded_id_bytes = size_t(lanes) * width * sizeof(int32_t);
  } else if (index_bytes == 4)
    select_rows(s.rows, static_cast<const int32_t *>(s.ids.ptr), counts, lanes, width);
  else
    select_rows(s.rows, static_cast<const int64_t *>(s.ids.ptr), counts, lanes, width);
  if (!s.stage && !ring) {
    if (slot_bytes == 4) order_by_slot(s.rows, static_cast<const int32_t *>(s.slots.ptr));
    else order_by_slot(s.rows, static_cast<const int64_t *>(s.slots.ptr));
  }
  int64_t before_pack = diagnostics ? now_ns() : 0;
  if (diagnostics) {
    sample[0] = (start - notified_ns) / 1000.;
    sample[1] = (before_pack - start) / 1000.;
  }
  const auto snapshot = source_table
      ? std::atomic_load_explicit(&source_table->current_, std::memory_order_acquire) : nullptr;
  for (int i = 0; i < layers; ++i) {
    auto data = static_cast<uint8_t *>(s.packets[i].ptr);
    const auto *tables = snapshot ? snapshot->data() + size_t(source_rows[i]) * source_table->lanes
                                  : static_cast<const uintptr_t *>(s.table(i));
    Packet packet{};
    if (s.stage) {
      packet = pack_team ? pack_team->pack(data, s.rows, tables, s.k_bytes, s.pe_bytes)
                         : pack(data, s.rows, tables, s.k_bytes, s.pe_bytes);
    } else {
      if (pack_team) {
        packet = pack_team->pack(data, s.rows, tables, s.k_bytes, s.pe_bytes, s.valid.data(), slot_counts[i]);
      } else {
        const int n = pack_planes_range(data, data + s.rows.size()*s.k_bytes, s.valid.data(), s.rows, 0,
                                        s.rows.size(), tables, s.k_bytes, s.pe_bytes, slot_counts[i]);
        packet = {size_t(n) * (s.k_bytes + s.pe_bytes), n, 1};
      }
      auto &batch = s.batches[i];
      if (ring) {
        if (size_t(packet.rows) != s.rows.size())
          throw std::runtime_error("circular DMA encountered a missing source or an out-of-range destination");
        batch.prepare_ring(s.ring_ranges, s.rows.size(), data, dst_k[i], dst_pe[i], s.k_bytes, s.pe_bytes);
      } else if (!batch.prepare(s.rows, s.valid.data(), data, dst_k[i], dst_pe[i], s.k_bytes, s.pe_bytes))
        throw std::runtime_error("conflicting host DMA rows for one physical scratch slot");
      // A duplicate idempotent destination produces only one wire row.
      packet.rows = static_cast<int>(batch.wire_rows);
      packet.bytes = batch.wire_rows * (s.k_bytes + s.pe_bytes);
    }
    const int64_t packed = diagnostics ? now_ns() : 0;
    if (timing) check(aclrtRecordEvent(timing->begin[i].event, s.dma), "time H2D begin");
    const int64_t submit = diagnostics ? now_ns() : 0;
    size_t calls = packet.rows ? 1 : 0;
    if (!s.stage) {
      calls = submit_direct(s.batches[i], s.dma, s.device, s.batch_supported);
    } else if (packet.rows) {
      auto *dest = static_cast<uint8_t *>(s.stage) + i * s.stage_size;
      check(aclrtMemcpyAsync(dest, s.stage_size, data, packet.bytes, ACL_MEMCPY_HOST_TO_DEVICE, s.dma), "KV H2D");
    } else {
      // A zero row count also invalidates any header left by the preceding replay.
      check(aclrtValueWrite(static_cast<uint8_t *>(s.stage) + i * s.stage_size, 0, 0, s.dma), "publish empty packet");
    }
    if (diagnostics) {
      const auto p = 2 + 4 * i;
      sample[p] = (packed - before_pack) / 1000.;
      sample[p + 1] = (now_ns() - submit) / 1000.;
      sample[p + 2] = packet.rows;
      sample[p + 3] = packet.rows ? static_cast<double>(packet.bytes) : 0.;
      sample[2 + 4 * layers + i] = packet.threads;
      ranges[i] = s.stage ? size_t(packet.rows != 0) : s.batches[i].sizes.size();
      submissions[i] = calls;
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
std::vector<size_t> Job::dma_ranges() const {
  std::lock_guard<std::mutex> lock(sample_mutex);
  return ranges;
}
std::vector<size_t> Job::h2d_api_calls() const {
  std::lock_guard<std::mutex> lock(sample_mutex);
  return submissions;
}
std::pair<size_t, double> Job::miss_id_d2h() const {
  std::lock_guard<std::mutex> lock(sample_mutex);
  // IDs are already in pinned memory when the worker is notified.
  return {downloaded_id_bytes, 0.0};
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
