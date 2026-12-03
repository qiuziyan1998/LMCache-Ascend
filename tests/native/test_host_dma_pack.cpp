// SPDX-License-Identifier: Apache-2.0
// c++ -O3 -std=c++17 -pthread tests/native/test_host_dma_pack.cpp \
//   csrc/graph/host_dma_pack_team.cpp -o /tmp/test_host_dma_pack
// The optional --bench [rank0-ids.txt] runs without ACL, torch or an NPU.
// VLLM_ASCEND_SFA_HOST_PACK_THREADS=N compares 1 and N threads (unset: 1/2/4).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../../csrc/graph/host_dma_pack_team.h"
#include <array>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#ifdef __linux__
#include <sched.h>
#endif

using namespace lmc::host_dma;
namespace {
constexpr int k = 1024, pe = 128, row_bytes = k + pe;
struct Storage {
  explicit Storage(size_t bytes) : raw(bytes + 63) {}
  uint8_t *data() {
    const auto p = reinterpret_cast<uintptr_t>(raw.data());
    return reinterpret_cast<uint8_t *>((p + 63) & ~uintptr_t{63});
  }
  std::vector<uint8_t> raw;
};
struct Pages {
  int lanes, history, chunk;
  Storage data;
  std::vector<int64_t> tables;
  std::vector<uintptr_t> handles;

  Pages(int n, int tokens, int block, int layer)
      : lanes(n), history(tokens), chunk(block), data(size_t(n) * tokens * row_bytes),
        tables(n * (2 + 2 * tokens / block)), handles(n) {
    assert(tokens % block == 0);
    for (int lane = 0; lane < n; ++lane) {
      auto *table = tables.data() + lane * (2 + 2 * tokens / block);
      handles[lane] = reinterpret_cast<uintptr_t>(table);
      table[0] = tokens;
      table[1] = block;
      for (int token = 0; token < tokens; token += block) {
        auto *key = data.data() + (size_t(lane) * tokens + token) * row_bytes;
        auto *pos = key + block * k;
        const int c = token / block;
        table[2 + 2*c] = reinterpret_cast<intptr_t>(key);
        table[3 + 2*c] = reinterpret_cast<intptr_t>(pos);
        for (int r = 0; r < block; ++r) {
          const int value = 31 * layer + 17 * lane + token + r;
          std::memset(key + r*k, value, k);
          std::memset(pos + r*pe, value + 117, pe);
        }
      }
    }
  }
};
Storage buffer(size_t rows) {
  return Storage(header_bytes(rows) + rows * row_bytes);
}
void check_packet(const uint8_t *actual, const Packet &a, const uint8_t *ref, const Packet &r) {
  assert(a.rows == r.rows && a.bytes == r.bytes);
  const auto *header = reinterpret_cast<const int32_t *>(ref);
  assert(std::memcmp(actual, ref, (r.rows + 2) * sizeof(int32_t)) == 0);
  assert(std::memcmp(actual + header[1], ref + header[1], size_t(r.rows) * row_bytes) == 0);
}
void check_ranges() {
  Pages p(4, 1024, 128, 0);
  auto ref = buffer(2048), actual = buffer(2048);
  PackTeam team(4);
  PackTeam fixed(16, false);
  for (int n : {0, 1, 3, 15, 16, 400, 520, 730, 1592}) {
    for (int case_id = 0; case_id < 4; ++case_id) {
      std::vector<Row> rows;
      for (int i = 0; i < n; ++i)
        rows.push_back({case_id == 1 ? 2 : i%4, i*3, (i*37) % 1024});
      auto handles = p.handles;
      if (case_id == 2) {
        handles[1] = 0;
        for (int i = 0; i < n; i += 7) rows[i].token = 1024;
      }
      if (case_id == 3) std::fill(handles.begin(), handles.end(), 0);
      const auto expected = pack(ref.data(), rows, handles.data(), k, pe);
      const auto got = team.pack(actual.data(), rows, handles.data(), k, pe);
      check_packet(actual.data(), got, ref.data(), expected);
      const int threads = std::clamp(n * row_bytes / (256*1024), 1, 4);
      assert(got.threads == threads);
      const auto forced = fixed.pack(actual.data(), rows, handles.data(), k, pe);
      check_packet(actual.data(), forced, ref.data(), expected);
      assert(forced.threads == std::clamp(n, 1, 16));
    }
  }
  // Two graph arenas can share one team. A slow caller must not lose its
  // dispatch or write into the other caller's packet.
  std::array<std::thread, 2> callers;
  for (int j = 0; j < 2; ++j) callers[j] = std::thread([&, j] {
    std::vector<Row> rows(1592);
    for (int i = 0; i < 1592; ++i) rows[i] = {j, i, (i + j*113)%1024};
    auto mine = buffer(rows.size()), reference = buffer(rows.size());
    const auto expected = pack(reference.data(), rows, p.handles.data(), k, pe);
    for (int replay = 0; replay < 32; ++replay) {
      const auto got = team.pack(mine.data(), rows, p.handles.data(), k, pe);
      check_packet(mine.data(), got, reference.data(), expected);
    }
  });
  for (auto &caller : callers) caller.join();
  std::puts("[HOST_PACK] byte parity passed, holes, skew, empty, adaptive and explicit 16 workers, concurrent arenas");
}

constexpr int lanes = 16, history = 24576;
std::vector<Row> benchmark_rows(const char *ids_file) {
  std::vector<Row> rows;
  std::mt19937 random(19);
  std::ifstream input;
  if (ids_file) { input.open(ids_file); assert(input); }
  for (int lane = 0; lane < lanes; ++lane) {
    std::vector<int> ids;
    if (ids_file) {
      int count;
      input >> count;
      assert(input && count >= 0 && count <= 4096);
      ids.resize(count);
      for (int &id : ids) { input >> id; assert(input && id >= 0 && id < history); }
    } else {
      for (int id = 0; id < history; ++id)
        if (id / 128 % 4 == 0) ids.push_back(id);
      std::shuffle(ids.begin(), ids.end(), random);
      ids.resize(lane < 8 ? 100 : 99);
      std::sort(ids.begin(), ids.end());
    }
    for (size_t i = 0; i < ids.size(); ++i)
      rows.push_back({lane, lane*4096 + static_cast<int>(i), ids[i]});
  }
  assert(rows.size() == 1592);
  return rows;
}
using Clock = std::chrono::steady_clock;
void observe_packet(uint8_t *out) {
  // Keep the writes observable even in builds that inline the scalar packer.
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" : : "r"(out) : "memory");
#else
  (void)out;
#endif
}
double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return (values[(values.size()-1)/2] + values[values.size()/2]) / 2;
}
void locality_control(const std::vector<Row> &base, const std::vector<Pages> &sources,
                      std::array<Storage, 3> &out, bool rotate) {
  std::array<std::vector<double>, 2> times;
  auto scattered = base, contiguous = base;
  std::array<int, lanes> per_lane{};
  for (auto &r : contiguous) r.token = per_lane[r.lane]++;
  auto local = contiguous;
  for (int pair = -4; pair < 24; ++pair) {
    const int shift = rotate ? (pair + 4) * 512 : 0;
    for (size_t i = 0; i < base.size(); ++i) {
      scattered[i].token = (base[i].token + shift) % history;
      local[i].token = (contiguous[i].token + base[i].lane * 1024 + shift) % history;
    }
    for (int j = 0; j < 2; ++j) {
      const int arm = (j + pair + 4) % 2;
      const auto &rows = arm ? scattered : local;
      const auto start = Clock::now();
      for (int l = 0; l < 3; ++l) {
        auto p = pack(out[l].data(), rows, sources[l].handles.data(), k, pe);
        assert(p.rows == 1592);
        observe_packet(out[l].data());
      }
      const auto us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
      if (pair >= 0) times[arm].push_back(us);
      // Read the result outside the timed interval. Both arms issue exactly
      // two memcpys per row and write the same amount to the same staging.
      const auto &r = rows.back();
      assert(out[2].data()[header_bytes(rows.size()) + (rows.size()-1)*row_bytes] ==
             static_cast<uint8_t>(62 + 17*r.lane + r.token));
    }
  }
  std::printf("[HOST_PACK_LOCALITY] %s threads=1 pairs=24 ABC_median_us "
              "contiguous_tokens=%.2f scattered_tokens=%.2f\n",
              rotate ? "rotating" : "fixed", median(times[0]), median(times[1]));
}
std::vector<int> benchmark_limits(const char *setting) {
  if (!setting) return {1, 2, 4};
  char *end = nullptr;
  errno = 0;
  const long value = std::strtol(setting, &end, 10);
  if (end == setting || errno == ERANGE || value < 1 || value > INT_MAX) return {};
  while (std::isspace(static_cast<unsigned char>(*end))) ++end;
  if (*end) return {};
  return value == 1 ? std::vector<int>{1} : std::vector<int>{1, static_cast<int>(value)};
}
int available_cpus() {
#ifdef __linux__
  cpu_set_t allowed;
  if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) return std::max(1, CPU_COUNT(&allowed));
#endif
  return static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
}
template <class Emit> void print_list(size_t begin, size_t size, Emit emit) {
  for (size_t i = begin; i < size; ++i) {
    if (i > begin) std::putchar('/');
    emit(i);
  }
}
void benchmark(const char *ids_file, const std::vector<int> &limits, bool size_adaptive) {
  std::vector<Pages> sources;
  sources.reserve(3);
  for (int l = 0; l < 3; ++l) sources.emplace_back(lanes, history, 1024, l);
  const auto base = benchmark_rows(ids_file);
  std::array<Storage, 3> out{buffer(base.size()), buffer(base.size()), buffer(base.size())};
  std::array<Storage, 3> ref = out;
  const size_t arms = limits.size();
  const int cpus = available_cpus();
  std::vector<std::unique_ptr<PackTeam>> teams(arms);
  for (size_t i = 1; i < arms; ++i) {
    const int capacity = std::min(limits[i], cpus);
    if (capacity > 1) teams[i] = std::make_unique<PackTeam>(capacity, size_adaptive);
  }
  for (bool rotate : {false, true}) {
    // Balance every permutation. Each arm sees the same token list in a
    // pair. Exclude initialization, byte comparisons and profile tooling.
    std::vector<std::vector<double>> group_times(arms), first_times(arms), paired(arms);
    std::vector<int> order(arms), active_threads(arms);
    std::iota(order.begin(), order.end(), 0);
    std::vector<double> elapsed(arms);
    auto rows = base;
    for (int round = -6; round < 24; ++round) {
      int shift = rotate ? ((round + 6) * 512) % history : 0;
      for (size_t i = 0; i < rows.size(); ++i) rows[i].token = (base[i].token + shift) % history;
      std::array<Packet, 3> golden;
      // Validate after the round. Avoid reading/warming the sources with a
      // reference copy before the first experimental arm sees a rotated list.
      for (int arm : order) {
        auto start = Clock::now();
        Clock::time_point first;
        for (int l = 0; l < 3; ++l) {
          const auto *tables = sources[l].handles.data();
          const auto got = teams[arm] ? teams[arm]->pack(out[l].data(), rows, tables, k, pe)
                                      : pack(out[l].data(), rows, tables, k, pe);
          assert(got.rows == 1592 && got.threads >= 1 && got.threads <= std::min(limits[arm], cpus));
          active_threads[arm] = got.threads;
          observe_packet(out[l].data());
          golden[l] = got;
          if (!l) first = Clock::now();
        }
        elapsed[arm] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        if (round >= 0) {
          group_times[arm].push_back(elapsed[arm]);
          first_times[arm].push_back(std::chrono::duration<double, std::micro>(first - start).count());
        }
      }
      for (int l = 0; l < 3; ++l) {
        const auto expected = pack(ref[l].data(), rows, sources[l].handles.data(), k, pe);
        check_packet(out[l].data(), golden[l], ref[l].data(), expected);
      }
      if (round >= 0) for (size_t arm = 1; arm < arms; ++arm) paired[arm].push_back(elapsed[0] - elapsed[arm]);
      std::next_permutation(order.begin(), order.end());
    }
    const auto bytes = header_bytes(base.size()) + base.size() * row_bytes;
    std::printf("[HOST_PACK] %s rows=1592 wire_bytes/layer=%zu pairs=24 threads=", rotate ? "rotating" : "fixed", bytes);
    print_list(0, arms, [&](size_t i) { std::printf("%d", limits[i]); });
    std::printf(" active_threads=");
    print_list(0, arms, [&](size_t i) { std::printf("%d", active_threads[i]); });
    std::printf(" A_median_us=");
    print_list(0, arms, [&](size_t i) { std::printf("%.2f", median(first_times[i])); });
    std::printf(" ABC_median_us=");
    print_list(0, arms, [&](size_t i) { std::printf("%.2f", median(group_times[i])); });
    if (arms > 1) {
      std::printf(" paired_saved_us_");
      print_list(1, arms, [&](size_t i) { std::printf("%d", limits[i]); });
      std::putchar('=');
      print_list(1, arms, [&](size_t i) { std::printf("%+.2f", median(paired[i])); });
    }
    std::putchar('\n');
    locality_control(base, sources, out, rotate);
  }
}
} // namespace
int main(int argc, char **argv) {
  if (argc == 1) {
    assert((benchmark_limits(nullptr) == std::vector<int>{1, 2, 4}));
    assert((benchmark_limits("1") == std::vector<int>{1}));
    assert((benchmark_limits("3") == std::vector<int>{1, 3}));
    for (const char *value : {"", "0", "-1", "4x", "99999999999999999999"})
      assert(benchmark_limits(value).empty());
    check_ranges();
    return 0;
  }
  if (std::string(argv[1]) != "--bench" || argc > 3) return 2;
  const char *setting = std::getenv("VLLM_ASCEND_SFA_HOST_PACK_THREADS");
  const auto limits = benchmark_limits(setting);
  if (limits.empty()) {
    std::fputs("VLLM_ASCEND_SFA_HOST_PACK_THREADS must be a positive integer\n", stderr);
    return 2;
  }
  check_ranges();
  benchmark(argc == 3 ? argv[2] : nullptr, limits, setting == nullptr);
}
