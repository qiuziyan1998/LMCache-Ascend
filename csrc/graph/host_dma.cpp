// SPDX-License-Identifier: Apache-2.0
#include "host_dma.h"
#if LMC_HAS_SFA_HOST_DMA
#include "host_dma_pack_team.h"
#include "host_dma_pack_trace.h"
#include "host_dma_direct.h"
#include <acl/acl_rt.h>
#if LMC_HAS_SFA_TP_HCCL
#include "host_dma_tp.h"
#include <hccl/hccl.h>
#if __has_include(<hccl/hccl_comm.h>)
#include <hccl/hccl_comm.h>
#endif
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  return pack_wall_ns();
}
int64_t epoch_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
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
size_t submit_ranges(DirectBatch &batch, aclrtStream stream, aclrtMemcpyKind kind) {
  for (size_t i = 0; i < batch.sizes.size(); ++i)
    check(aclrtMemcpyAsync(batch.dst[i], batch.sizes[i], batch.src[i], batch.sizes[i], kind, stream), "direct KV copy");
  return batch.sizes.size();
}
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
    std::fprintf(stderr, "SFA direct DMA: batch rc=%d descriptor=%zu; using per-range copies on this arena\n",
                 int(rc), failed);
    batch_supported = false;
  }
#endif
  return calls + submit_ranges(batch, stream, ACL_MEMCPY_HOST_TO_DEVICE);
}
} // namespace
#if LMC_HAS_SFA_TP_HCCL
namespace {
void check_comm(HcclResult rc, const char *where) {
  if (rc != HCCL_SUCCESS)
    throw std::runtime_error(std::string("SFA TP ") + where + " rc=" + std::to_string(int(rc)));
}
} // namespace

std::string TpExchange::root() {
  HcclRootInfo info{};
  check_comm(HcclGetRootInfo(&info), "root");
  return {reinterpret_cast<const char *>(&info), sizeof(info)};
}
size_t TpExchange::mailbox_bytes(int world, int lanes, int width) {
  if (world < 2 || world > kTpMaxRanks || lanes <= 0 || lanes > kTpMaxRequests ||
      width <= 0 || width > 32768)
    throw std::invalid_argument("invalid TP transfer geometry");
  // Sequence, topology, live lane counts, then just the live int32 IDs.
  return 2 * world * ((64 + size_t(lanes) * (1 + width) * sizeof(int32_t) + 63) & ~size_t{63});
}
TpExchange::TpExchange(int r, int w, int n, int cols, int kb, int pb, const std::string &root_bytes,
                       uintptr_t shared, uintptr_t data, uintptr_t flag, uintptr_t stream)
    : rank(r), world(w), lanes(n), width(cols), k(kb), pe(pb), send(reinterpret_cast<uint8_t *>(data)),
      recv(send + ((size_t(n) + w - 1) / w) * cols * (kb + pb)), ready(reinterpret_cast<void *>(flag)),
      mailbox(reinterpret_cast<uint8_t *>(shared)) {
  HcclRootInfo info{};
  if (root_bytes.size() != sizeof(info) || rank < 0 || rank >= world || !shared || !data || !flag ||
      (shared | data | flag) % 64)
    throw std::invalid_argument("invalid TP exchange initialization");
  std::memcpy(&info, root_bytes.data(), sizeof(info));
  HcclCommConfig config{};
  HcclCommConfigInit(&config);
  config.hcclOpExpansionMode = 1;  // HcclCommConfig HOST on Atlas A2, independent of model TP.
  config.hcclBufferSize = 16;      // MiB. Large packets are chunked internally by HCCL.
  HcclComm handle = nullptr;
  check_comm(HcclCommInitRootInfoConfig(world, &info, rank, &config, &handle), "initialize");
  comm = handle;
  try {
    // Allocate algorithm resources once, before any captured graph can wait on this queue.
    int32_t rows[kTpMaxRanks]{};
    TpWire wire;
    std::fill_n(rows, world, 1);
    wire.set(rows, world, 64);
    gather(wire, reinterpret_cast<void *>(stream));
    TpWire uneven;
    rows[0] = 2;
    uneven.set(rows, world, 64);
    gather(uneven, reinterpret_cast<void *>(stream));
    check(aclrtSynchronizeStream(reinterpret_cast<aclrtStream>(stream)), "warm TP exchange");
  } catch (...) {
    HcclCommDestroy(handle);
    throw;
  }
}
TpExchange::~TpExchange() {
  if (comm) HcclCommDestroy(reinterpret_cast<HcclComm>(comm));
}
void TpExchange::gather(const TpWire &wire, void *stream) {
  auto handle = reinterpret_cast<HcclComm>(comm);
  auto queue = reinterpret_cast<aclrtStream>(stream);
  if (wire.uniform) {
    check_comm(HcclAllGather(send, recv, wire.bytes[rank], HCCL_DATA_TYPE_INT8, handle, queue), "AllGather");
  } else {
    // Job::run clears the signal before the exchange. A live row is at least
    // 128 bytes, so a 64-byte contribution denotes an idle sender.
    void *src = wire.bytes[rank] == 64 ? ready : send;
    check_comm(HcclAllGatherV(src, wire.bytes[rank], recv, wire.bytes, wire.offsets,
                              HCCL_DATA_TYPE_INT8, handle, queue), "AllGatherV");
  }
}

bool TpExchange::agree(const int32_t *ids, const int32_t *headers, int n, int layer, int layers, size_t &total) {
  // One check per indexer on the existing background thread, concurrent with
  // the indexer's AIV copy. Compare logical ids, never rank-local slot numbers.
  // A fast sender can be at most one group ahead of a reader.
  const auto ticket = sequence.fetch_add(1, std::memory_order_relaxed) + 1;
  const size_t stride = mailbox_bytes(world, lanes, width) / (2 * world);
  auto base = mailbox + (ticket & 1) * world * stride;
  auto local = base + rank * stride;
  auto metadata = reinterpret_cast<int32_t *>(local + 8);
  metadata[0] = layer;
  metadata[1] = layers;
  metadata[2] = n;
  total = 0;
  auto payload = reinterpret_cast<int32_t *>(local + 64);
  for (int lane = 0; lane < n; ++lane) {
    const int count = headers[lane * ring_header_stride];
    if (count < 0 || count > width) throw std::runtime_error("invalid TP miss count");
    payload[lane] = count;
    if (count) std::memcpy(payload + n + total, ids + lane * width, size_t(count) * sizeof(int32_t));
    total += count;
  }
  metadata[3] = static_cast<int32_t>(total);
  __atomic_store_n(reinterpret_cast<uint64_t *>(local), ticket, __ATOMIC_RELEASE);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  bool equal = true;
  for (int r = 0; r < world; ++r) {
    if (r == rank) continue;
    auto peer = base + r * stride;
    unsigned polls = 0;
    while (__atomic_load_n(reinterpret_cast<uint64_t *>(peer), __ATOMIC_ACQUIRE) != ticket) {
      if (++polls % 2048 == 0) {
        if (std::chrono::steady_clock::now() > deadline)
          throw std::runtime_error("TP miss exchange timed out waiting for rank " + std::to_string(r));
        std::this_thread::yield();
      }
    }
    auto fields = reinterpret_cast<const int32_t *>(peer + 8);
    if (fields[0] != layer || fields[1] != layers || fields[2] != n)
      throw std::runtime_error("TP ranks executed different SFA groups");
    if (fields[3] != metadata[3] || std::memcmp(payload, peer + 64, (n + total) * sizeof(int32_t)))
      equal = false;
  }
  if (!equal) fallback_count.fetch_add(1, std::memory_order_relaxed);
  return equal;
}
#endif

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
  explicit Timing(int slots) : begin(slots), end(slots) {}
  std::vector<Timer> begin, end;
  int active = 1;
};

PackTraceFile::PackTraceFile(const std::string &path) : file_(std::fopen(path.c_str(), "wb")) {
  if (!file_) throw std::runtime_error("failed to open host pack trace: " + path);
  std::setvbuf(file_, nullptr, _IONBF, 0);  // A live reader can see each completed group.
}
PackTraceFile::~PackTraceFile() { if (file_) std::fclose(file_); }
void PackTraceFile::append(const void *data, size_t size) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (file_ && std::fwrite(data, 1, size, file_) != size) {
    std::perror("SFA host pack trace write");
    std::fclose(file_);
    file_ = nullptr;
  }
}

struct Job::PackTrace {
  std::shared_ptr<PackTraceFile> file;
  std::vector<PackSample> samples;
  std::vector<uint8_t> buffer;
  void flush() {
    auto *next = buffer.data();
    for (const auto &sample : samples) {
      const auto bytes = size_t(sample.header.workers) * sizeof(PackSliceTimes);
      std::memcpy(next, &sample.header, sizeof(sample.header));
      next += sizeof(sample.header);
      std::memcpy(next, sample.slices.data(), bytes);
      next += bytes;
    }
    file->append(buffer.data(), next - buffer.data());
  }
};

struct Arena::Impl {
  int max_lanes, max_width, max_layers, k_bytes, pe_bytes;
  void *stage, *ready_word;
  size_t stage_size, table_stride;
  Pinned ids, counts, tables, slots;
  std::vector<Pinned> packets;
  std::vector<Row> rows;
  std::vector<RingRange> ring_ranges;
  std::vector<RingQueue> ring_queues;
#if LMC_HAS_SFA_TP_HCCL
  std::shared_ptr<TpExchange> tp;
  std::vector<TpRun> tp_runs;
  TpWire tp_wire;
#endif
  std::vector<uint8_t> valid;
  std::vector<DirectBatch> batches;
  int32_t device = 0;
  bool batch_supported = true;
  aclrtContext context = nullptr;
  const int streams;
  std::array<aclrtStream, Arena::max_streams> dma{};
  std::thread worker;
  std::mutex mutex;
  std::condition_variable wake;
  Job *pending = nullptr;
  int64_t pending_notified_ns = 0;
  Job *active = nullptr;
  bool stopped = false;

  void *ready_at(int stream) const {
    return static_cast<uint8_t *>(ready_word) + stream * Arena::ready_stride;
  }
  void destroy_streams() {
    for (auto stream : dma) if (stream) aclrtDestroyStream(stream);
  }
  Impl(int lanes, int width, int layers, int k, int pe, uintptr_t data, uintptr_t ready, int stream_count)
      : max_lanes(lanes), max_width(width), max_layers(layers), k_bytes(k), pe_bytes(pe),
        stage(reinterpret_cast<void *>(data)), ready_word(reinterpret_cast<void *>(ready)),
        stage_size(0), table_stride(0),
        packets(layers), streams(stream_count) {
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
      batches.resize(layers * streams);
      // Each request contributes at most two runs with two descriptors each.
      ring_ranges.reserve(2 * lanes);
      if (streams > 1) {
        ring_queues.resize(streams);
        for (auto &q : ring_queues) q.ranges.reserve(2 * lanes);
      }
      for (auto &batch : batches) batch.reserve(4 * lanes);
      check(aclrtGetDevice(&device), "get DMA destination device");
    }
    for (auto &p : packets) p.allocate(stage_size);
    rows.reserve(n);
    check(aclrtGetCurrentContext(&context), "get context");
    try {
      for (int q = 0; q < streams; ++q)
        check(aclrtCreateStream(&dma[q]), "create DMA stream");
      std::promise<aclError> initialized;
      auto result = initialized.get_future();
      worker = std::thread([this, init = std::move(initialized)]() mutable {
        try {
          const auto rc = aclrtSetCurrentContext(context);
          init.set_value(rc);
          if (rc != ACL_SUCCESS) return;
          for (;;) {
            Job *job;
            int64_t notified_ns;
            {
              std::unique_lock<std::mutex> lock(mutex);
              wake.wait(lock, [this] { return pending || stopped; });
              if (!pending) return;
              active = job = pending;
              notified_ns = pending_notified_ns;
              pending = nullptr;
            }
            job->run(notified_ns);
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
      destroy_streams();
      throw;
    }
  }
  ~Impl() {
    { std::lock_guard<std::mutex> lock(mutex); stopped = true; }
    wake.notify_one();
    if (worker.joinable()) worker.join();
    destroy_streams();
  }
  void *table(int layer) const {
    return static_cast<uint8_t *>(tables.ptr) + layer * table_stride;
  }
};

Arena::Arena(int lanes, int width, int layers, int k, int pe, uintptr_t stage,
             uintptr_t ready, int streams) {
  if (layers < 1 || layers > 64) throw std::invalid_argument("invalid host DMA layer count");
  if (!valid_stream_count(streams) || (stage && streams != 1))
    throw std::invalid_argument("ring DMA stream count must be 1, 2, 4 or 8; staged DMA uses one stream");
  impl = std::make_unique<Impl>(lanes, width, layers, k, pe, stage, ready, streams);
}
Arena::~Arena() = default;
#if LMC_HAS_SFA_TP_HCCL
void Arena::set_tp(std::shared_ptr<TpExchange> tp) {
  auto &s = *impl;
  if (s.tp || s.streams != 1 || s.stage || !tp || tp->width != s.max_width ||
      tp->k != s.k_bytes || tp->pe != s.pe_bytes)
    throw std::invalid_argument("incompatible TP ring arena");
  s.tp_runs.reserve(2 * s.max_lanes);
  s.tp = std::move(tp);
}
#endif
int Arena::stream_id() const {
  int32_t id;
  check(aclrtStreamGetId(impl->dma[0], &id), "get DMA stream ID");
  return id;
}
std::vector<int> Arena::stream_ids() const {
  std::vector<int> result(impl->streams);
  for (int q = 0; q < impl->streams; ++q)
    check(aclrtStreamGetId(impl->dma[q], &result[q]), "get DMA stream ID");
  return result;
}
Job::Job(std::shared_ptr<Arena> a, int n, int w, int l, bool stats, std::shared_ptr<PackTeam> team)
    : arena(std::move(a)), pack_team(std::move(team)), lanes(n), width(w), layers(l), diagnostics(stats),
      sample(stats && l > 0 && l <= 64 ? 2 + 5 * l : 0), ranges(stats && l > 0 && l <= 64 ? l : 0),
      submissions(ranges.size()) {
  auto &s = *arena->impl;
  if (n < 1 || n > s.max_lanes || w < 1 || w > s.max_width || l < 1 || l > s.max_layers)
    throw std::invalid_argument("host DMA job exceeds arena capacity");
  if (diagnostics) timing = std::make_unique<Timing>(l * s.streams);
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

void Job::set_pack_trace(std::shared_ptr<PackTraceFile> file, const std::vector<int> &layer_ids) {
  if (index_bytes || pack_trace || !file || int(layer_ids.size()) != layers)
    throw std::invalid_argument("invalid host pack trace binding");
  // Keep the same scalar copy when a rank has just one available CPU.
  if (!pack_team) pack_team = std::make_shared<PackTeam>(1);
  auto trace = std::make_unique<PackTrace>();
  trace->file = std::move(file);
  trace->samples.resize(layers);
  for (int i = 0; i < layers; ++i) {
    trace->samples[i].header.layer = layer_ids[i];
    trace->samples[i].slices.resize(pack_team->capacity());
  }
  trace->buffer.resize(layers * (sizeof(PackTraceHeader) + pack_team->capacity() * sizeof(PackSliceTimes)));
  pack_trace = std::move(trace);
}

#if LMC_HAS_SFA_TP_HCCL
void Job::enable_tp_row_log() {
  if (!arena->impl->tp || tp_log) throw std::logic_error("expected a new TP row log per graph job");
  tp_log = std::make_unique<TpRowLog>();
}

std::tuple<uint32_t, uint32_t, bool> Job::tp_rows(uint32_t replay) const {
  uint32_t logical, assigned;
  bool fallback;
  if (!tp_log || !tp_log->read(replay, logical, assigned, fallback))
    throw std::runtime_error("TP row sample missing for this graph replay");
  return {logical, assigned, fallback};
}
#endif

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
    if (j.diagnostics || j.pack_trace) s.pending_notified_ns = now_ns();
    s.pending = &j;
  }
  s.wake.notify_all();
}
void Job::begin(uintptr_t stream, uintptr_t selected, int bytes, uintptr_t counts,
                const std::vector<uintptr_t> &tables, uintptr_t slots, int slot_width, bool circular) {
  auto &s = *arena->impl;
  if ((bytes != 4 && bytes != 8) || !selected || !counts ||
      (source_table ? !tables.empty() : int(tables.size()) != layers) ||
      (index_bytes && index_bytes != bytes) || (s.stage && slots) || (!circular && s.streams != 1) ||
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
#if LMC_HAS_SFA_TP_HCCL
  if (s.tp && (!ring || lanes > s.tp->lanes || width != s.tp->width))
    throw std::invalid_argument("invalid TP ring geometry");
#endif
  auto download = [&](void *dst, uintptr_t src, size_t n) {
    check(aclrtMemcpyAsync(dst, n, reinterpret_cast<void *>(src), n, ACL_MEMCPY_DEVICE_TO_HOST, st), "metadata D2H");
  };
  for (int q = 0; q < s.streams; ++q)
    check(aclrtValueWrite(s.ready_at(q), 0, 0, st), "reset ready");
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
void Job::run(int64_t notified_ns) {
  auto &s = *arena->impl;
  std::unique_lock<std::mutex> diagnostic_lock(sample_mutex, std::defer_lock);
  if (diagnostics) diagnostic_lock.lock();
  const int64_t start = diagnostics || pack_trace ? now_ns() : 0;
  auto counts = static_cast<const int32_t *>(s.counts.ptr);
  int active = 1;
  size_t shard_bytes = 0;
  bool exchange = false;
#if LMC_HAS_SFA_TP_HCCL
  if (s.tp) {
    size_t total = 0;
    auto &tp = *s.tp;
    // The producer publishes this word even for empty and divergent plans.
    // The wait is stream-ordered and does not block the CPU worker.
    check(aclrtValueWait(tp.ready, 1, ACL_STREAM_WAIT_VALUE_GEQ, s.dma[0]), "wait TP indexer shard");
    check(aclrtValueWrite(tp.ready, 0, 0, s.dma[0]), "consume TP indexer signal");
    const auto ids = static_cast<const int32_t *>(s.ids.ptr);
    exchange = tp.agree(ids, counts, lanes, source_table ? source_rows[0] : -1, layers, total);
    if (exchange) {
      if (!plan_tp_ring(s.rows, s.tp_runs, s.tp_wire, ids, counts, lanes, width, s.k_bytes, s.pe_bytes,
                        tp.rank, tp.world, total, slot_counts[0]))
        throw std::runtime_error("invalid TP circular KV header");
      shard_bytes = total ? s.tp_wire.bytes[tp.rank] : 0;
    } else {
      // A different miss order would silently mix up KV. All ranks take the
      // ordinary local ring path, including reloading the indexer in full.
      static std::atomic_flag reported = ATOMIC_FLAG_INIT;
      if (!reported.test_and_set())
        std::fprintf(stderr, "SFA TP miss IDs differ across ranks; using local ring DMA for this group\n");
    }
    if (tp_log) {
      // Record once per group, before even an empty group can publish ready.
      // Empty ranks contribute a 64-byte HCCL placeholder, not a KV row.
      const size_t local = exchange ? s.rows.size() : retry_indexer_rows(counts, lanes, tp.rank, tp.world);
      tp_log->publish(total, local, !exchange);
    }
  }
#endif
  if (ring) {
    if (!exchange && !select_ring_rows(s.rows, s.ring_ranges, static_cast<const int32_t *>(s.ids.ptr),
                                       counts, lanes, width))
      throw std::runtime_error("invalid circular KV DMA header or source token");
    if (s.rows.empty() && !diagnostics && !shard_bytes) {
      // All consumers share these misses and wait for ready >= their layer.
      for (int q = 0; q < s.streams; ++q)
        check(aclrtValueWrite(s.ready_at(q), layers, 0, s.dma[q]), "publish empty ring group");
      return;
    }
    if (s.streams > 1) {
      assign_ring_streams(s.ring_ranges, s.ring_queues);
      // Positive counts fill queues from zero upwards.
      active = std::max(1, std::min(s.streams, static_cast<int>(s.ring_ranges.size())));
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
    timing->active = active;
    sample[0] = (start - notified_ns) / 1000.;
    sample[1] = (before_pack - start) / 1000.;
  }
  const auto snapshot = source_table
      ? std::atomic_load_explicit(&source_table->current_, std::memory_order_acquire) : nullptr;
  int64_t layer_begin = start;
  for (int i = 0; i < layers; ++i) {
    const int base = i * s.streams;
    auto data = static_cast<uint8_t *>(s.packets[i].ptr);
    const auto *tables = snapshot ? snapshot->data() + size_t(source_rows[i]) * source_table->lanes
                                  : static_cast<const uintptr_t *>(s.table(i));
    Packet packet{};
    auto *trace = pack_trace ? &pack_trace->samples[i] : nullptr;
    if (trace) {
      trace->header.notified = notified_ns;
      trace->header.running = start;
      trace->header.layer_begin = layer_begin;
      trace->header.pack_begin = now_ns();
    }
#if LMC_HAS_SFA_TP_HCCL
    if (exchange && (i == 0 || s.rows.empty())) {
      // Indexer shard was produced by sfa_copy_tp. Empty senders still
      // participate in all collectives when there are fewer rows than ranks.
      packet = {s.rows.size() * (s.k_bytes + s.pe_bytes), static_cast<int>(s.rows.size()), 0};
      if (trace) trace->header.packed = now_ns();
    } else
#endif
    if (s.stage) {
      packet = pack_team ? pack_team->pack(data, s.rows, tables, s.k_bytes, s.pe_bytes, nullptr, 0, trace)
                         : pack(data, s.rows, tables, s.k_bytes, s.pe_bytes);
      if (trace) trace->header.packed = now_ns();
    } else {
      if (pack_team) {
        packet = pack_team->pack(data, s.rows, tables, s.k_bytes, s.pe_bytes, s.valid.data(), slot_counts[i], trace);
      } else {
        const int n = pack_planes_range(data, data + s.rows.size()*s.k_bytes, s.valid.data(), s.rows, 0,
                                        s.rows.size(), tables, s.k_bytes, s.pe_bytes, slot_counts[i]);
        packet = {size_t(n) * (s.k_bytes + s.pe_bytes), n, 1};
      }
      if (trace) trace->header.packed = now_ns();
      if (ring) {
        if (size_t(packet.rows) != s.rows.size())
          throw std::runtime_error("circular DMA encountered a missing source or an out-of-range destination");
        if (!exchange) {
          for (int q = 0; q < active; ++q) {
            const auto &runs = s.streams == 1 ? s.ring_ranges : s.ring_queues[q].ranges;
            s.batches[base + q].prepare_ring(runs, s.rows.size(), data, dst_k[i], dst_pe[i], s.k_bytes, s.pe_bytes);
          }
        }
      } else {
        auto &batch = s.batches[base];
        if (!batch.prepare(s.rows, s.valid.data(), data, dst_k[i], dst_pe[i], s.k_bytes, s.pe_bytes))
          throw std::runtime_error("conflicting host DMA rows for one physical scratch slot");
        // A duplicate idempotent destination produces only one wire row.
        packet.rows = static_cast<int>(batch.wire_rows);
        packet.bytes = batch.wire_rows * (s.k_bytes + s.pe_bytes);
      }
    }
#if LMC_HAS_SFA_TP_HCCL
    if (exchange) {
      if (slot_counts[i] != slot_counts[0]) throw std::runtime_error("TP KV plane capacities differ");
      tp_destinations(s.batches[i], s.tp_runs, s.tp->recv, dst_k[i], dst_pe[i], s.k_bytes, s.pe_bytes);
    }
#endif
    const int64_t packed = diagnostics ? now_ns() : 0;
    int64_t submit_ns = 0;
    size_t calls = 0;
    if (trace) {
      trace->header.rows = packet.rows;
      trace->header.bytes = packet.bytes;
      trace->header.workers = packet.threads;
      trace->header.submit = now_ns();
      trace->header.api_begin_epoch = epoch_ns();
    }
    for (int q = 0; q < active; ++q) {
      auto stream = s.dma[q];
      if (timing) check(aclrtRecordEvent(timing->begin[base + q].event, stream), "time H2D begin");
      const int64_t submit = diagnostics ? now_ns() : 0;
#if LMC_HAS_SFA_TP_HCCL
      if (exchange) {
        if (i > 0 && packet.bytes) {
          check(aclrtMemcpyAsync(s.tp->send, shard_bytes, data, packet.bytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE, stream), "TP packed H2D");
          ++calls;
        }
        if (shard_bytes) {
          s.tp->gather(s.tp_wire, stream);
          // CANN 8.5.1 batch copies are H2D/D2H only. A gathered packet is already on device.
          submit_ranges(s.batches[i], stream, ACL_MEMCPY_DEVICE_TO_DEVICE);
        }
      } else
#endif
      if (!s.stage) {
        calls += submit_direct(s.batches[base + q], stream, s.device, s.batch_supported);
      } else if (packet.rows) {
        auto *dest = static_cast<uint8_t *>(s.stage) + i * s.stage_size;
        check(aclrtMemcpyAsync(dest, s.stage_size, data, packet.bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream), "KV H2D");
        ++calls;
      } else {
        // A zero row count also invalidates any header left by the preceding replay.
        check(aclrtValueWrite(static_cast<uint8_t *>(s.stage) + i * s.stage_size, 0, 0, stream), "publish empty packet");
      }
      if (diagnostics) submit_ns += now_ns() - submit;
      if (timing) check(aclrtRecordEvent(timing->end[base + q].event, stream), "time H2D end");
    }
    if (trace) trace->header.api_end_epoch = epoch_ns();
    if (diagnostics) {
      const auto p = 2 + 4 * i;
      sample[p] = (packed - before_pack) / 1000.;
      sample[p + 1] = submit_ns / 1000.;
      sample[p + 2] = packet.rows;
      sample[p + 3] = packet.rows ? static_cast<double>(packet.bytes) : 0.;
      sample[2 + 4 * layers + i] = packet.threads;
      ranges[i] = s.stage ? size_t(packet.rows != 0) : 0;
      if (!s.stage) {
        for (int q = 0; q < active; ++q) ranges[i] += s.batches[base + q].sizes.size();
      }
      submissions[i] = calls;
    }
    for (int q = 0; q < active; ++q)
      check(aclrtValueWrite(s.ready_at(q), i + 1, 0, s.dma[q]), "publish layer");
    // Release unused queues once for the group, after the first H2Ds are
    // in flight so idle queues never delay the first batch submission.
    if (i == 0) {
      for (int q = active; q < s.streams; ++q)
        check(aclrtValueWrite(s.ready_at(q), layers, 0, s.dma[q]), "publish idle DMA stream");
    }
    if (trace) layer_begin = now_ns();
    if (diagnostics) before_pack = now_ns();
  }
  // One host-file write after the whole group has submitted its ready signals.
  if (pack_trace) pack_trace->flush();
}
void Job::wait(uintptr_t stream, int layer) {
  if (layer < 0 || layer >= layers) throw std::invalid_argument("invalid host DMA layer");
  // The producer may already have filled B and C before A is scheduled.
  auto &s = *arena->impl;
  for (int q = 0; q < s.streams; ++q)
    check(aclrtValueWait(s.ready_at(q), layer + 1, ACL_STREAM_WAIT_VALUE_GEQ,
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
    // Same-stream events only. This is the slowest stream's elapsed DMA
    // time, not the sum of overlapping copies or the consumer's wall time.
    double longest = 0;
    if (sample[2 + 4*i + 2]) {
      for (int q = 0; q < timing->active; ++q) {
        const int slot = i * arena->impl->streams + q;
        float ms;
        check(aclrtEventElapsedTime(&ms, timing->begin[slot].event, timing->end[slot].event), "read H2D device events");
        longest = std::max(longest, ms * 1000.);
      }
    }
    values.push_back(longest);
  }
  return values;
}
} // namespace lmc::host_dma
#endif
