// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#ifdef __linux__
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#endif

namespace lmc::host_dma {
inline int64_t pack_wall_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline int64_t pack_thread_cpu_ns() {
#ifdef __linux__
  timespec value;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0)
    return int64_t(value.tv_sec) * 1000000000 + value.tv_nsec;
#endif
  return -1;
}

struct PackSliceTimes {
  int64_t begin, end, cpu_ns, tid, cpu_id;
  void start() {
    begin = pack_wall_ns();
#ifdef __linux__
    static thread_local const int64_t thread = syscall(SYS_gettid);
    tid = thread;
    cpu_id = sched_getcpu();
#else
    tid = cpu_id = -1;
#endif
    cpu_ns = pack_thread_cpu_ns();
  }
  void finish() {
    const auto cpu_end = pack_thread_cpu_ns();
    cpu_ns = cpu_ns >= 0 && cpu_end >= cpu_ns ? cpu_end - cpu_ns : -1;
    end = pack_wall_ns();
  }
};

// Little-endian int64 records on Ascend hosts. The header is followed by
// exactly 'workers' slices; index zero is the DMA submission thread.
struct PackTraceHeader {
  int64_t magic = 0x53465031, layer = -1, rows = 0, bytes = 0, workers = 0;
  int64_t notified = 0, running = 0, layer_begin = 0, pack_begin = 0;
  int64_t lock_attempt = 0, locked = 0, released = 0, packed = 0, submit = 0;
  int64_t api_begin_epoch = 0, api_end_epoch = 0;
};
static_assert(sizeof(PackTraceHeader) == 16 * sizeof(int64_t));
static_assert(sizeof(PackSliceTimes) == 5 * sizeof(int64_t));

struct PackSample {
  PackTraceHeader header;
  std::vector<PackSliceTimes> slices;
};

class PackTraceFile {
public:
  explicit PackTraceFile(const std::string &path);
  ~PackTraceFile();
  void append(const void *data, size_t size);
private:
  std::mutex mutex_;
  std::FILE *file_;
};
} // namespace lmc::host_dma
