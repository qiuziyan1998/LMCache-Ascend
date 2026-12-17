// SPDX-License-Identifier: Apache-2.0
// Compile with csrc/graph/{host_dma,host_dma_pack_team}.cpp, -DLMC_HAS_SFA_HOST_DMA=1 and
// -Itests/native/host_dma_mock. Independent CPU FIFOs model ACL stream ordering.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/graph/host_dma.h"
#include "../../csrc/graph/host_dma_direct.h"
#include "../../csrc/graph/host_dma_pack_team.h"
#include "../../csrc/graph/host_dma_pack_trace.h"
#include <acl/acl_rt.h>
#include <array>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

struct Stream {
  using Task = std::function<void()>;
  std::deque<Task> queue;
  std::mutex lock;
  std::condition_variable changed;
  bool quit = false, capture = false;
  std::vector<Task> graph;
  std::thread thread{[this] {
    for (;;) {
      Task task;
      {
        std::unique_lock<std::mutex> guard(lock);
        changed.wait(guard, [&] { return quit || !queue.empty(); });
        if (queue.empty()) return;
        task = std::move(queue.front());
        queue.pop_front();
      }
      task();
    }
  }};
  void add(Task f) {
    if (capture) { graph.push_back(std::move(f)); return; }
    { std::lock_guard<std::mutex> guard(lock); queue.push_back(std::move(f)); }
    changed.notify_one();
  }
  void drain() {
    std::promise<void> done;
    add([&] { done.set_value(); });
    assert(done.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready);
  }
  ~Stream() {
    { std::lock_guard<std::mutex> guard(lock); quit = true; }
    changed.notify_one();
    thread.join();
  }
};
static std::mutex flag_lock;
static std::condition_variable flag_changed;
static bool reject_batch = false;
static uintptr_t traced_ids = 0, traced_ids_end = 0;
static Stream *id_graph_stream = nullptr;
static std::atomic<size_t> id_bytes{0}, id_copies{0};
static std::atomic<size_t> downloads{0}, worker_publications{0};
int aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return *p ? 0 : 1; }
int aclrtFreeHost(void *p) { std::free(p); return 0; }
int aclrtGetCurrentContext(void **p) { *p = nullptr; return 0; }
int aclrtGetDevice(int32_t *p) { *p = 0; return 0; }
int aclrtSetCurrentContext(void *) { return 0; }
int aclrtCreateStream(void **p) { *p = new Stream; return 0; }
int aclrtDestroyStream(void *p) { delete static_cast<Stream *>(p); return 0; }
int aclrtStreamGetId(void *, int32_t *id) { *id = 19; return 0; }
int aclrtValueWait(void *p, uint64_t val, uint32_t cond, void *s) {
  static_cast<Stream *>(s)->add([=] {
    std::unique_lock<std::mutex> guard(flag_lock);
    assert(flag_changed.wait_for(guard, std::chrono::seconds(10), [&] {
      const auto value = *static_cast<uint64_t *>(p);
      return cond == ACL_STREAM_WAIT_VALUE_GEQ ? value >= val : value == val;
    }));
  });
  return 0;
}
int aclrtValueWrite(void *p, uint64_t val, uint32_t, void *s) {
  static_cast<Stream *>(s)->add([=] {
    if (val) ++worker_publications;
    { std::lock_guard<std::mutex> g(flag_lock); *static_cast<uint64_t *>(p) = val; }
    flag_changed.notify_all();
  });
  return 0;
}
int aclrtMemcpyAsync(void *dst, size_t capacity, const void *src, size_t n, aclrtMemcpyKind kind, void *s) {
  assert(n <= capacity);
  static_cast<Stream *>(s)->add([=] {
    const auto address = reinterpret_cast<uintptr_t>(src);
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST) ++downloads;
    if (kind == ACL_MEMCPY_DEVICE_TO_HOST && address >= traced_ids && address < traced_ids_end) {
      assert(s == id_graph_stream && address == traced_ids && n == traced_ids_end - traced_ids);
      ++id_copies;
      id_bytes += n;
    }
    std::memcpy(dst, src, n);
  });
  return 0;
}
int aclrtLaunchHostFunc(void *s, void (*f)(void *), void *arg) {
  static_cast<Stream *>(s)->add([=] { f(arg); });
  return 0;
}
int aclrtMemcpyBatchAsync(void **dst, size_t *cap, void **src, size_t *sizes, size_t n,
                          aclrtMemcpyBatchAttr *attrs, size_t *start, size_t na, size_t *fail, void *s) {
  assert(n && na == 1 && start[0] == 0);
  const bool upload = attrs->srcLoc.type == ACL_MEM_LOCATION_TYPE_HOST;
  assert(upload ? attrs->dstLoc.type == ACL_MEM_LOCATION_TYPE_DEVICE && attrs->dstLoc.id == 0 :
                  attrs->srcLoc.type == ACL_MEM_LOCATION_TYPE_DEVICE && attrs->srcLoc.id == 0);
  const auto direction = upload ? ACL_MEMCPY_HOST_TO_DEVICE :
      attrs->dstLoc.type == ACL_MEM_LOCATION_TYPE_DEVICE ? ACL_MEMCPY_DEVICE_TO_DEVICE : ACL_MEMCPY_DEVICE_TO_HOST;
  assert(direction != ACL_MEMCPY_DEVICE_TO_DEVICE);
  *fail = SIZE_MAX;
  if (reject_batch) {
    // Exercise a partially submitted batch. The worker must publish only
    // after resubmitting the full set on this stream.
    aclrtMemcpyAsync(dst[0], cap[0], src[0], sizes[0], direction, s);
    return ACL_ERROR_FEATURE_UNSUPPORTED;
  }
  for (size_t i = n; i-- > 0;) aclrtMemcpyAsync(dst[i], cap[i], src[i], sizes[i], direction, s);
  return 0;
}
using Stamp = std::chrono::steady_clock::time_point;
int aclrtCreateEventWithFlag(void **p, int) { *p = new Stamp; return 0; }
int aclrtDestroyEvent(void *e) { delete static_cast<Stamp *>(e); return 0; }
int aclrtRecordEvent(void *e, void *s) {
  static_cast<Stream *>(s)->add([=] { *static_cast<Stamp *>(e) = std::chrono::steady_clock::now(); });
  return 0;
}
int aclrtEventElapsedTime(float *ms, void *start, void *end) {
  *ms = std::chrono::duration<float,std::milli>(*static_cast<Stamp *>(end)-*static_cast<Stamp *>(start)).count();
  return 0;
}

template <class Index, int W = 5, int steps = 100, bool direct = false, class Slot = int64_t> void replays() {
  using namespace lmc::host_dma;
  constexpr int L = direct ? 4 : 3, R = 2, K = 1024, P = 128, chunk = 4, capacity = R*W + 4;
  const auto stride = header_bytes(R * W) + R * W * (K + P);
  std::vector<uint8_t> stage(L * stride);
  uint64_t ready = 0;
  Stream side;
  auto st = reinterpret_cast<uintptr_t>(&side);
  auto arena = std::make_shared<Arena>(R, W, L, K, P, direct ? 0 : (uintptr_t)stage.data(), (uintptr_t)&ready);
  auto team = std::make_shared<PackTeam>(4);
  Job job(arena, R, W, L, true, team);
  std::array<std::array<std::array<uint8_t, 8*(K+P)>, R>, L> pages{};
  int64_t desc[L][R][6]{};
  uintptr_t handles[L][R]{};
  std::vector<uintptr_t> tables;
  Index ids[R*W]{};
  Slot slots[R*W]{};
  std::array<std::vector<uint8_t>, L> k_storage, pe_storage;
  std::vector<uintptr_t> dst_k, dst_pe;
  int32_t counts[R]{};
  for (int l=0; l<L; ++l) {
    if (direct) {
      k_storage[l].resize(capacity*K + 63);
      pe_storage[l].resize(capacity*P + 63);
      dst_k.push_back(((uintptr_t)k_storage[l].data()+63) & ~uintptr_t{63});
      dst_pe.push_back(((uintptr_t)pe_storage[l].data()+63) & ~uintptr_t{63});
    }
    tables.push_back((uintptr_t)handles[l]);
    for (int r=0; r<R; ++r) {
      auto *d=desc[l][r];
      d[0]=7; d[1]=chunk;
      for (int c=0; c<2; ++c) {
        auto *p=pages[l][r].data()+c*chunk*(K+P);
        d[2+2*c]=(intptr_t)p; d[3+2*c]=(intptr_t)(p+chunk*K);
        for (int i=0; i<chunk; ++i) {
          const int v=30*l+10*r+chunk*c+i;
          std::memset(p+i*K,v,K); std::memset(p+chunk*K+i*P,v+120,P);
        }
      }
    }
  }
  if (direct) job.set_destinations(dst_k, dst_pe, std::vector<int64_t>(L, capacity), K, P);
  side.capture = true;
  job.begin(st, (uintptr_t)ids, sizeof(Index), (uintptr_t)counts, tables,
            direct ? (uintptr_t)slots : 0, direct ? sizeof(Slot) : 0);
  for (int l=0; l<L; ++l) {
    job.wait(st,l);
    side.add([&,l] {
      const auto *data=stage.data()+l*stride;
      const auto *h=reinterpret_cast<const int32_t *>(data);
      int n=0;
      std::vector<int> expected(direct ? capacity : 0, -1);
      for (int r=0; r<R; ++r) for (int col=0; col<std::min(counts[r],W); ++col) {
        const int flat=r*W+col;
        if (!handles[l][r] || ids[flat]<0 || ids[flat]>=7) continue;
        const int v=30*l+10*r+int(ids[flat]);
        if (direct) {
          if (slots[flat] >= 0 && slots[flat] < capacity) expected[slots[flat]] = v;
        } else {
          assert(h[2+n]==flat);
          const auto *p=data+h[1]+n++*(K+P);
          assert(std::all_of(p,p+K,[&](int x){return x==v;}));
          assert(std::all_of(p+K,p+K+P,[&](int x){return x==v+120;}));
        }
      }
      if (direct) {
        for (int i=0; i<capacity; ++i) {
          const uint8_t *pk=(uint8_t *)dst_k[l]+i*K, *pp=(uint8_t *)dst_pe[l]+i*P;
          const int k=expected[i] < 0 ? 0xa5 : expected[i], pe=expected[i] < 0 ? 0x5a : expected[i]+120;
          assert(std::all_of(pk,pk+K,[=](int x){return x==k;}));
          assert(std::all_of(pp,pp+P,[=](int x){return x==pe;}));
        }
      } else assert(h[0]==n);
    });
  }
  side.capture=false;
  for (int step=0; step<steps; ++step) {
    side.add([&,step] {
      for (int i=0;i<R*W;++i) ids[i]=Index((step+3*i)%11-2);
      if (direct) {
        for (int i=0; i<R*W; ++i)
          slots[i] = i % 31 == 2 ? Slot(-1) : i % 31 == 4 ? Slot(capacity) :
                     Slot((step % 2 ? capacity-i : i+step) % capacity);
        for (int l=0; l<L; ++l) {
          std::memset((void *)dst_k[l],0xa5,capacity*K);
          std::memset((void *)dst_pe[l],0x5a,capacity*P);
        }
      }
      if constexpr(sizeof(Index)==8) ids[0]=Index(INT64_C(1)<<40);
      counts[0]=W > 5 && step%3 ? W : step%6; counts[1]=(step%4==0)?-1:W+3;
      for(int l=0;l<L;++l) for(int r=0;r<R;++r) handles[l][r]=step%7==0?0:(uintptr_t)desc[l][r];
    });
    for(const auto &f:side.graph) side.add(f);
  }
  side.drain();
  const auto sample = job.last_sample();
  assert(sample.size() == 2+5*L);
  for (int i=2+4*L; i<2+5*L; ++i) assert(sample[i] == (W > 5 ? 4 : 1));
  for (auto us : job.h2d_time_us()) assert(us >= 0);
}
void ring_replays(int streams) {
  using namespace lmc::host_dma;
  constexpr int lanes = 2, width = 8, block = 4, layers = 3, cap = 36;
  constexpr int k_bytes = 64, pe_bytes = 64, history = 64;
  Stream side;
  alignas(64) uint64_t ready[Arena::max_streams][Arena::ready_stride / sizeof(uint64_t)]{};
  auto arena = std::make_shared<Arena>(lanes, width, layers, k_bytes, pe_bytes, 0, (uintptr_t)ready, streams);
  assert(arena->stream_ids().size() == size_t(streams));
  Job job(arena, lanes, width, layers, true, std::make_shared<PackTeam>(2));
  alignas(64) uint8_t k[layers][cap][k_bytes]{}, pe[layers][cap][pe_bytes]{};
  uint8_t pages[layers][lanes][history*(k_bytes+pe_bytes)]{};
  int64_t descriptions[layers][lanes][4]{};
  uintptr_t handles[layers][lanes]{};
  std::vector<uintptr_t> tables, dst_k, dst_pe;
  int expected[layers][cap]{}, ids[lanes][width]{}, headers[lanes][16]{};
  int cursor[lanes]{};
  for (int l=0; l<layers; ++l) {
    dst_k.push_back((uintptr_t)k[l]);
    dst_pe.push_back((uintptr_t)pe[l]);
    tables.push_back((uintptr_t)handles[l]);
    for (int r=0; r<lanes; ++r) {
      auto *src = pages[l][r];
      auto *d = descriptions[l][r];
      d[0] = history; d[1] = history;
      d[2] = (intptr_t)src; d[3] = (intptr_t)(src+history*k_bytes);
      handles[l][r] = (uintptr_t)d;
      for (int t=0; t<history; ++t) {
        const int value = 1 + l*36 + r*12 + t;
        std::memset(src+t*k_bytes, value, k_bytes);
        std::memset(src+history*k_bytes+t*pe_bytes, value+80, pe_bytes);
      }
    }
  }
  job.set_destinations(dst_k, dst_pe, std::vector<int64_t>(layers, cap), k_bytes, pe_bytes);
  traced_ids = reinterpret_cast<uintptr_t>(ids);
  traced_ids_end = traced_ids + sizeof(ids);
  id_graph_stream = &side;
  side.capture = true;
  job.begin((uintptr_t)&side, (uintptr_t)ids, 4, (uintptr_t)headers, tables, 0, 0, true);
  for (int l=0; l<layers; ++l) {
    job.wait((uintptr_t)&side, l);
    side.add([&,l] {
      for (int slot=0; slot<cap; ++slot) {
        const int v = expected[l][slot];
        assert(std::all_of(k[l][slot], k[l][slot]+k_bytes, [=](int x){return x==v;}));
        assert(std::all_of(pe[l][slot], pe[l][slot]+pe_bytes, [=](int x){return x==(v ? v+80 : 0);}));
      }
    });
  }
  side.capture = false;
  for (int step=0; step<120; ++step) {
    size_t ranges = 0, misses = 0;
    for (int r=0; r<lanes; ++r) {
      const int base = 1 + r*4;
      const int n = step%7 ? (step*5+r*3)%(width+1) : 0;
      headers[r][0] = n; headers[r][1] = cursor[r];
      headers[r][2] = base; headers[r][3] = block;
      misses += n;
      ranges += n ? 2*(1+(cursor[r]+n > 2*width)) : 0;
      for (int i=0; i<n; ++i) {
        ids[r][i] = (step*11+i*23+r)%history;
        const int slot = base*block + (cursor[r]+i)%(2*width);
        for (int l=0; l<layers; ++l) expected[l][slot] = 1+l*36+r*12+ids[r][i];
      }
      cursor[r] = (cursor[r]+n)%(2*width);
    }
    id_bytes = 0;
    id_copies = 0;
    for (const auto &task : side.graph) side.add(task);
    side.drain();
    assert(job.dma_ranges() == std::vector<size_t>(layers,ranges));
    assert(id_copies == 1 && id_bytes == sizeof(ids));
    const auto downloaded = job.miss_id_d2h();
    assert(downloaded.first == id_bytes && downloaded.second == 0.0);
    const auto sample = job.last_sample();
    for (int l = 0; l < layers; ++l) assert(sample[5 + 4 * l] == misses * (k_bytes + pe_bytes));
#if LMC_HAS_SFA_BATCH_DMA
    const size_t expected_calls = std::min(size_t(streams), ranges / 2);
#else
    const size_t expected_calls = ranges;
#endif
    assert(job.h2d_api_calls() == std::vector<size_t>(layers,expected_calls));
    for (int q = 0; q < streams; ++q) assert(ready[q][0] == layers);
    for (auto us : job.h2d_time_us()) assert(us >= 0 && (misses || us == 0));
  }
  traced_ids = traced_ids_end = 0;
  id_graph_stream = nullptr;
}

static void serving_width_id_download(bool diagnostics,
    std::shared_ptr<lmc::host_dma::PackTraceFile> trace = nullptr,
    std::shared_ptr<lmc::host_dma::PackTeam> team = nullptr) {
  using namespace lmc::host_dma;
  constexpr int lanes = 16, width = 4096, block = 128, bytes = 64, slots = (lanes + 1) * block;
  Stream side;
  uint64_t ready = 0;
  auto arena = std::make_shared<Arena>(lanes, width, 1, bytes, bytes, 0, (uintptr_t)&ready);
  Job job(arena, lanes, width, 1, diagnostics, team);
  if (trace) job.set_pack_trace(trace, {53});
  alignas(64) static uint8_t k[slots][bytes], pe[slots][bytes];
  uint8_t host_k[8][bytes], host_pe[8][bytes];
  for (int i = 0; i < 8; ++i) {
    std::memset(host_k[i], i + 1, bytes);
    std::memset(host_pe[i], i + 11, bytes);
  }
  const int64_t source[] = {8, 8, (intptr_t)host_k, (intptr_t)host_pe};
  std::vector<uintptr_t> handles(lanes, (uintptr_t)source);
  std::vector<int32_t> ids(lanes * width, -1), headers(lanes * ring_header_stride);
  job.set_destinations({(uintptr_t)k}, {(uintptr_t)pe}, {slots}, bytes, bytes);
  side.capture = true;
  job.begin((uintptr_t)&side, (uintptr_t)ids.data(), 4, (uintptr_t)headers.data(),
            {(uintptr_t)handles.data()}, 0, 0, true);
  job.wait((uintptr_t)&side, 0);
  side.capture = false;
  traced_ids = (uintptr_t)ids.data();
  traced_ids_end = traced_ids + ids.size() * sizeof(int32_t);
  id_graph_stream = &side;
  for (int total : {0, 1, 128, 0}) {
    std::fill(ids.begin(), ids.end(), -1);
    for (int lane = 0; lane < lanes; ++lane) {
      const int n = total == 128 ? 8 : int(total == 1 && lane == lanes - 1);
      auto *h = headers.data() + lane * ring_header_stride;
      h[0] = n; h[2] = lane + 1; h[3] = block;
      for (int j = 0; j < n; ++j) ids[lane * width + j] = j;
    }
    id_bytes = 0;
    id_copies = 0;
    for (const auto &task : side.graph) side.add(task);
    side.drain();
    assert(id_copies == 1 && id_bytes == ids.size() * sizeof(int32_t));
    if (total) assert(k[lanes * block][0] == 1 && pe[lanes * block][0] == 11);
    if (diagnostics) {
      assert(job.miss_id_d2h().first == id_bytes && job.miss_id_d2h().second == 0.0);
      assert(job.last_sample()[5] == total * (2 * bytes));
    }
  }
  traced_ids = traced_ids_end = 0;
  id_graph_stream = nullptr;
  std::printf("PASS 16x4096 ring (diagnostics=%d): 0/1/128/0 misses, one 262144-byte ID D2H per replay\n",
              diagnostics);
}

static void check_pack_trace() {
  using namespace lmc::host_dma;
  const auto path = std::filesystem::temp_directory_path() / ("sfa-pack-" + std::to_string(pack_wall_ns()));
  for (int count : {1, 4}) {
    serving_width_id_download(false, std::make_shared<PackTraceFile>(path.string()),
                              count == 1 ? nullptr : std::make_shared<PackTeam>(count, false));
    std::ifstream input(path, std::ios::binary);
    for (int rows : {1, 128}) {
      PackTraceHeader h;
      assert(input.read(reinterpret_cast<char *>(&h), sizeof(h)));
      assert(h.magic == 0x53465031 && h.layer == 53 && h.rows == rows && h.bytes == rows * 128);
      assert(h.workers == std::min(rows, count) && h.api_end_epoch >= h.api_begin_epoch);
      assert(h.notified > 0 && h.notified <= h.running && h.running <= h.layer_begin);
      assert(h.layer_begin <= h.pack_begin && h.pack_begin <= h.locked && h.locked <= h.released);
      for (int i = 0; i < h.workers; ++i) {
        PackSliceTimes s;
        assert(input.read(reinterpret_cast<char *>(&s), sizeof(s)));
        assert(h.released <= s.begin && s.begin <= s.end && s.end <= h.packed && h.packed <= h.submit);
#ifdef __linux__
        assert(s.cpu_ns >= 0 && s.tid > 0);
#endif
      }
    }
    assert(input.peek() == EOF);  // The two zero-miss replays kept their one-write fast path.
  }
  std::filesystem::remove(path);
  std::puts("PASS host pack CPU trace: scalar and parallel, per-slice clocks, unchanged ring output");
}

// Queue every binding and replay before allowing either FIFO to execute. The
// root forks the feeder and joins all consumers before publishing the next
// binding, just like the captured serving graph.
static void queued_host_bindings(int streams) {
  using namespace lmc::host_dma;
  constexpr int layers = 3, bytes = 64, slots = 4, versions = 3;
  Stream root, feeder;
  alignas(64) uint64_t ready[Arena::max_streams][Arena::ready_stride / sizeof(uint64_t)]{};
  auto arena = std::make_shared<Arena>(1, 1, layers, bytes, bytes, 0, (uintptr_t)ready, streams);
  Job job(arena, 1, 1, layers, false);
  auto sources = std::make_shared<SourceTable>(layers, 1);
  job.set_source_table(sources, {2, 0, 1});
  alignas(64) uint8_t k[layers][slots][bytes]{}, pe[layers][slots][bytes]{};
  std::vector<uintptr_t> dst_k, dst_pe;
  for (int l = 0; l < layers; ++l) {
    dst_k.push_back((uintptr_t)k[l]);
    dst_pe.push_back((uintptr_t)pe[l]);
  }
  job.set_destinations(dst_k, dst_pe, std::vector<int64_t>(layers, slots), bytes, bytes);
  alignas(64) int32_t ids[1]{}, header[ring_header_stride]{};
  header[2] = 1;
  header[3] = 1;
  feeder.capture = true;
  job.begin((uintptr_t)&feeder, (uintptr_t)ids, 4, (uintptr_t)header, {}, 0, 0, true);
  for (int l = 0; l < layers; ++l) job.wait((uintptr_t)&feeder, l);
  feeder.capture = false;

  uint8_t host_k[versions][layers][bytes], host_pe[versions][layers][bytes];
  int64_t descriptors[versions][layers][4];
  std::promise<void> start, fork[versions], join[versions];
  auto release = start.get_future();
  root.add([&] { release.wait(); });
  downloads = worker_publications = 0;
  for (int v = 0; v < versions; ++v) {
    int64_t rows[layers];
    for (int r = 0; r < layers; ++r) {
      const int value = 1 + 10 * v + r;
      std::memset(host_k[v][r], value, bytes);
      std::memset(host_pe[v][r], value + 100, bytes);
      auto *d = descriptors[v][r];
      d[0] = d[1] = 1;
      d[2] = (intptr_t)host_k[v][r]; d[3] = (intptr_t)host_pe[v][r];
      rows[r] = (intptr_t)d;
    }
    sources->publish((uintptr_t)&root, rows, layers);
    std::fill(rows, rows + layers, 0);
    root.add([&, v] { header[0] = v == 1 ? 0 : 1; fork[v].set_value(); });
    feeder.add([&, v] { fork[v].get_future().wait(); });
    for (const auto &task : feeder.graph) feeder.add(task);
    feeder.add([&, v] {
      for (int l = 0; l < layers; ++l) {
        const int expected = 1 + 10 * (v == 1 ? 0 : v) + (l + 2) % layers;
        for (int i = 0; i < bytes; ++i) {
          assert(k[l][1][i] == expected && pe[l][1][i] == expected + 100);
        }
      }
      join[v].set_value();
    });
    root.add([&, v] { join[v].get_future().wait(); });
  }
  start.set_value();
  root.drain();
  feeder.drain();
  assert(downloads == versions * 2 && worker_publications == (layers + streams - 1) * 2 + streams);
  std::printf("PASS %d streams, queued bindings, empty/idle streams, one shared metadata snapshot\n", streams);
}

#if LMC_HAS_SFA_TP_HCCL
#include <hccl/hccl.h>
#include "../../csrc/graph/host_dma_tp.h"
int aclrtSynchronizeStream(void *s) { static_cast<Stream *>(s)->drain(); return 0; }
HcclResult HcclCommInitRootInfoConfig(uint32_t world, const HcclRootInfo *, uint32_t rank,
                                      const HcclCommConfig *c, HcclComm *comm) {
  assert(world == 4 && rank < world && c->hcclOpExpansionMode == 1);
  *comm = reinterpret_cast<void *>(uintptr_t(rank + 1));
  return HCCL_SUCCESS;
}
static int all_gathers = 0, variable_gathers = 0;
HcclResult HcclAllGatherV(void *src, uint64_t bytes, void *dst, const void *counts, const void *offsets,
                          HcclDataType type, HcclComm comm, aclrtStream stream) {
  assert(bytes && type == HCCL_DATA_TYPE_INT8);
  const auto r = reinterpret_cast<uintptr_t>(comm) - 1;
  std::array<uint64_t, 4> lens{}, starts{};
  for (int i = 0; i < 4; ++i) {
    lens[i] = counts ? static_cast<const uint64_t *>(counts)[i] : bytes;
    starts[i] = offsets ? static_cast<const uint64_t *>(offsets)[i] : i * bytes;
    assert(starts[i] == (i ? starts[i-1] + lens[i-1] : 0));
  }
  assert(lens[r] == bytes);
  const bool variable = counts != nullptr;
  static_cast<Stream *>(stream)->add([=] {
    static std::mutex mutex;
    static std::condition_variable changed;
    static int arrivals = 0;
    static std::array<uint64_t, 4> sizes;
    static bool mode;
    static void *in[4], *out[4];
    std::unique_lock<std::mutex> lock(mutex);
    if (!arrivals) { sizes = lens; mode = variable; }
    assert(sizes == lens && variable == mode);
    in[r] = src; out[r] = dst;
    const int current = all_gathers;
    if (++arrivals == 4) {
      for (auto p : out) {
        for (int i = 0; i < 4; ++i) std::memcpy(static_cast<char *>(p) + starts[i], in[i], lens[i]);
      }
      variable_gathers += variable;
      arrivals = 0;
      ++all_gathers;
      changed.notify_all();
    } else {
      assert(changed.wait_for(lock, std::chrono::seconds(10), [&] { return current != all_gathers; }));
    }
  });
  return HCCL_SUCCESS;
}
HcclResult HcclAllGather(void *src, void *dst, uint64_t bytes, HcclDataType type, HcclComm comm, aclrtStream stream) {
  return HcclAllGatherV(src, bytes, dst, nullptr, nullptr, type, comm, stream);
}
static void tp_replays() {
  using namespace lmc::host_dma;
  constexpr int width = 16, bytes = 64, capacity = 24, layers = 4, world = 4;
  alignas(64) uint8_t box[4096]{};
  assert(TpExchange::mailbox_bytes(world, 1, width) <= sizeof(box));
  const auto info = TpExchange::root();
  std::vector<std::thread> ranks;
  for (int r = 0; r < world; ++r) ranks.emplace_back([&, r] {
    Stream root;
    auto stream = uintptr_t(&root);
    alignas(64) uint64_t signal[8]{};
    alignas(64) uint64_t ready = 0;
    alignas(64) uint8_t packets[(world + 1) * width * 2 * bytes]{};
    alignas(64) uint8_t kv[layers][2][capacity + 1][bytes]{};
    uint8_t host[layers][2][width][bytes];
    int64_t tables[layers][4];
    uintptr_t lane_tables[layers][1];
    std::vector<uintptr_t> k, pe, sources;
    for (int l = 0; l < layers; ++l) {
      k.push_back(uintptr_t(kv[l][0]));
      pe.push_back(uintptr_t(kv[l][1]));
      auto &d = tables[l];
      d[0] = d[1] = width;
      d[2] = intptr_t(host[l][0]); d[3] = intptr_t(host[l][1]);
      lane_tables[l][0] = uintptr_t(d);
      sources.push_back(uintptr_t(lane_tables[l]));
      for (int field = 0; field < 2; ++field)
        for (int t = 0; t < width; ++t) std::memset(host[l][field][t], 1 + 40*l + 16*field + t, bytes);
    }
    auto arena = std::make_shared<Arena>(1, width, layers, bytes, bytes, 0, uintptr_t(&ready));
    arena->set_tp(std::make_shared<TpExchange>(r, world, 1, width, bytes, bytes, info,
                  uintptr_t(box), uintptr_t(packets), uintptr_t(&signal), stream));
    Job job(arena, 1, width, layers, false);
    job.set_destinations(k, pe, std::vector<int64_t>(layers, capacity + 1), bytes, bytes);
    int32_t ids[width]{}, header[ring_header_stride]{};
    root.capture = true;
    job.begin(stream, uintptr_t(ids), 4, uintptr_t(header), sources, 0, 0, true);
    for (int l = 0; l < layers; ++l) job.wait(stream, l);
    root.capture = false;
    job.enable_tp_row_log();
    for (int trial = 0; trial < 32; ++trial) {
      const int count = trial % width;
      header[0] = count; header[1] = capacity - r - 1; header[2] = header[3] = 1; header[5] = capacity;
      for (int j = 0; j < count; ++j) ids[j] = (j+trial+(trial == 9 && r == 2)) % width;
      // A single live request always belongs to rank 0, even if it wraps.
      for (int j = 0; r == 0 && j < count; ++j) {
        for (int f = 0; f < 2; ++f)
          std::memcpy(packets + (j + f*count)*bytes, host[0][f][ids[j]], bytes);
      }
      std::memset(kv, 0, sizeof(kv));
      aclrtValueWrite(&signal, 1, 0, &root);
      for (auto &op : root.graph) root.add(op);
      root.drain();
      assert(!signal[0]);
      const auto [logical, assigned, fallback] = job.tp_rows(trial + 1);
      assert(logical == uint32_t(count) && assigned == uint32_t(r == 0 ? count : 0));
      assert(fallback == (trial == 9));
      for (int j = 0; j < count; ++j) {
        int slot = 1 + (header[1] + j) % capacity;
        for (int l = 0; l < layers; ++l)
          for (int f = 0; f < 2; ++f) assert(!std::memcmp(kv[l][f][slot], host[l][f][ids[j]], bytes));
      }
    }
  });
  for (auto &rank : ranks) rank.join();
  assert(all_gathers == 2 + (32 - 2 - 1) * layers);
  assert(variable_gathers == all_gathers - 1);
  std::puts("PASS TP4, 32 shared graph replays, empty shards, mismatch fallback, exact layer delivery");
}
#endif

int main() {
#if LMC_HAS_SFA_TP_HCCL
  tp_replays();
#endif
  check_pack_trace();
  replays<int32_t>(); replays<int64_t>();
  replays<int32_t, 1536, 12>(); replays<int64_t, 1536, 12>();
  replays<int32_t, 5, 32, true>();
  reject_batch = true;
  replays<int64_t, 5, 32, true, int32_t>();
  reject_batch = false;
  replays<int32_t, 1536, 12, true>();
  for (int streams : {1, 2, 4, 8}) {
    ring_replays(streams);
    queued_host_bindings(streams);
  }
  serving_width_id_download(false);
  serving_width_id_download(true);
  std::puts("PASS ring DMA: 4 x 120 replays, one full miss-ID D2H shared by three layers, wrap and byte-exact K/PE");
  std::puts("PASS staged and direct four-layer asynchronous replays, bit-exact K/PE and untouched scratch holes");
}
