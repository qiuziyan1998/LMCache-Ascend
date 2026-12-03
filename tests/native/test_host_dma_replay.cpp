// SPDX-License-Identifier: Apache-2.0
// Compile with csrc/graph/{host_dma,host_dma_pack_team}.cpp, -DLMC_HAS_SFA_HOST_DMA=1 and
// -Itests/native/host_dma_mock. Two independent CPU FIFOs model ACL ordering.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/graph/host_dma.h"
#include "../../csrc/graph/host_dma_pack_team.h"
#include <acl/acl_rt.h>
#include <array>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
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
int aclrtMallocHost(void **p, size_t n) { *p = std::malloc(n); return *p ? 0 : 1; }
int aclrtFreeHost(void *p) { std::free(p); return 0; }
int aclrtGetCurrentContext(void **p) { *p = nullptr; return 0; }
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
    { std::lock_guard<std::mutex> g(flag_lock); *static_cast<uint64_t *>(p) = val; }
    flag_changed.notify_all();
  });
  return 0;
}
int aclrtMemcpyAsync(void *dst, size_t capacity, const void *src, size_t n, aclrtMemcpyKind, void *s) {
  assert(n <= capacity);
  static_cast<Stream *>(s)->add([=] { std::memcpy(dst, src, n); });
  return 0;
}
int aclrtLaunchHostFunc(void *s, void (*f)(void *), void *arg) {
  static_cast<Stream *>(s)->add([=] { f(arg); });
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

template <class Index, int W = 5, int steps = 100> void replays() {
  using namespace lmc::host_dma;
  constexpr int L = 3, R = 2, K = 1024, P = 128, chunk = 4;
  const auto stride = header_bytes(R * W) + R * W * (K + P);
  std::vector<uint8_t> stage(L * stride);
  uint64_t ready = 0;
  Stream side;
  auto st = reinterpret_cast<uintptr_t>(&side);
  auto arena = std::make_shared<Arena>(R, W, L, K, P, (uintptr_t)stage.data(), (uintptr_t)&ready);
  auto team = std::make_shared<PackTeam>(4);
  Job job(arena, R, W, L, true, team);
  std::array<std::array<std::array<uint8_t, 8*(K+P)>, R>, L> pages{};
  int64_t desc[L][R][6]{};
  uintptr_t handles[L][R]{};
  std::vector<uintptr_t> tables;
  Index ids[R*W]{};
  int32_t counts[R]{};
  for (int l=0; l<L; ++l) {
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
  side.capture = true;
  job.begin(st, (uintptr_t)ids, sizeof(Index), (uintptr_t)counts, tables);
  for (int l=0; l<L; ++l) {
    job.wait(st,l);
    side.add([&,l] {
      const auto *data=stage.data()+l*stride;
      const auto *h=reinterpret_cast<const int32_t *>(data);
      int n=0;
      for (int r=0; r<R; ++r) for (int col=0; col<std::min(counts[r],W); ++col) {
        const int flat=r*W+col;
        if (!handles[l][r] || ids[flat]<0 || ids[flat]>=7) continue;
        assert(h[2+n]==flat);
        const auto *p=data+h[1]+n++*(K+P);
        const int v=30*l+10*r+int(ids[flat]);
        assert(std::all_of(p,p+K,[&](int x){return x==v;}));
        assert(std::all_of(p+K,p+K+P,[&](int x){return x==v+120;}));
      }
      assert(h[0]==n);
    });
  }
  side.capture=false;
  for (int step=0; step<steps; ++step) {
    side.add([&,step] {
      for (int i=0;i<R*W;++i) ids[i]=Index((step+3*i)%11-2);
      if constexpr(sizeof(Index)==8) ids[0]=Index(INT64_C(1)<<40);
      counts[0]=W > 5 && step%3 ? W : step%6; counts[1]=(step%4==0)?-1:W+3;
      for(int l=0;l<L;++l) for(int r=0;r<R;++r) handles[l][r]=step%7==0?0:(uintptr_t)desc[l][r];
    });
    for(const auto &f:side.graph) side.add(f);
  }
  side.drain();
  const auto sample = job.last_sample();
  assert(sample.size() == 17);
  for (int i = 14; i < 17; ++i) assert(sample[i] == (W > 5 ? 4 : 1));
  for (auto us : job.h2d_time_us()) assert(us >= 0);
}
int main() {
  replays<int32_t>(); replays<int64_t>();
  replays<int32_t, 1536, 12>(); replays<int64_t, 1536, 12>();
  std::puts("PASS 224 asynchronous replays, 672 layer payloads, single- and four-thread bit-exact K/PE");
}
