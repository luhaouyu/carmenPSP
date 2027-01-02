#include "perf_hint.hpp"

#if defined(__ANDROID__)
#include <android/log.h>
#include <dirent.h>
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#endif

namespace mhf::host {

#if defined(__ANDROID__)
namespace {

constexpr const char *kTag = "carmenPSP-perf";
constexpr std::int64_t k60FpsNs = 16'666'667LL;

using GetManager = void *(*)();
using CreateSession = void *(*)(void *, const std::int32_t *, std::size_t, std::int64_t);
using ReportActual = int (*)(void *, std::int64_t);
using UpdateTarget = int (*)(void *, std::int64_t);
using CloseSession = int (*)(void *);

struct Adpf {
    GetManager get_manager{};
    CreateSession create{};
    ReportActual report{};
    UpdateTarget update_target{};
    CloseSession close{};
    bool ok{};
};

Adpf g_adpf;
cpu_set_t g_fast_mask;
cpu_set_t g_little_mask;
bool g_masks_valid{};
std::atomic<float> g_thermal_headroom{1.0f};
std::atomic<int> g_thermal_c{0};

std::mutex g_lock;
std::vector<std::int32_t> g_tids;
std::vector<std::int32_t> g_fast_tids;
void *g_session{};
bool g_dirty{};
std::int64_t g_target_ns = k60FpsNs;
std::once_flag g_once;

std::uint64_t read_sysfs_u64(const char *path) {
    std::ifstream f(path);
    unsigned long long val = 0;
    if (f >> val) return static_cast<std::uint64_t>(val);
    return 0;
}

std::uint64_t read_cpu_capacity(int cpu) {
    char path[128];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
    return read_sysfs_u64(path);
}

std::uint64_t max_cpu_freq_khz(int cpu) {
    char path[128];
    std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", cpu);
    const std::uint64_t hz = read_sysfs_u64(path);
    return hz / 1000ull;
}

bool is_arm_big_part(unsigned part) {
    switch (part) {
    // Cortex-A57/A72/A73/A75/A76/A77/A78/A78C/A710/A715/A720/A725 & Cortex-X1/X2/X3/X4/X925 + Kryo/Oryon
    case 0xD07: case 0xD08: case 0xD09: case 0xD0A: case 0xD0B: case 0xD0C: case 0xD0D:
    case 0xD40: case 0xD41: case 0xD44: case 0xD47: case 0xD48: case 0xD4B: case 0xD4D:
    case 0xD4E: case 0xD81: case 0xD82: case 0xD85: case 0xD87:
        return true;
    default:
        return false;
    }
}

void detect_clusters() {
    CPU_ZERO(&g_fast_mask);
    CPU_ZERO(&g_little_mask);
    cpu_set_t available;
    CPU_ZERO(&available);
    sched_getaffinity(0, sizeof available, &available);
    const int max_cpu = CPU_SETSIZE < 64 ? CPU_SETSIZE : 64;

    // Tier 1: Kernel EAS cpu_capacity (works even when cpufreq is SELinux-blocked on Android 13-16).
    std::uint64_t max_cap = 0, min_cap = ~0ull;
    std::uint64_t caps[64]{};
    for (int c = 0; c < max_cpu; ++c) {
        if (!CPU_ISSET(c, &available)) continue;
        caps[c] = read_cpu_capacity(c);
        if (caps[c] > 0) {
            max_cap = std::max(max_cap, caps[c]);
            min_cap = std::min(min_cap, caps[c]);
        }
    }
    const char *tier = "none";
    if (max_cap > 0 && max_cap > min_cap) {
        tier = "cpu_capacity";
        const std::uint64_t thresh = (max_cap + min_cap) / 2;
        for (int c = 0; c < max_cpu; ++c) {
            if (!CPU_ISSET(c, &available)) continue;
            if (caps[c] >= thresh) CPU_SET(c, &g_fast_mask);
            else CPU_SET(c, &g_little_mask);
        }
    }

    // Tier 2: cpufreq/cpuinfo_max_freq fallback.
    if (CPU_COUNT(&g_fast_mask) == 0) {
        std::uint64_t max_freq = 0, min_freq = ~0ull;
        std::uint64_t freqs[64]{};
        for (int c = 0; c < max_cpu; ++c) {
            if (!CPU_ISSET(c, &available)) continue;
            freqs[c] = max_cpu_freq_khz(c);
            if (freqs[c] > 0) {
                max_freq = std::max(max_freq, freqs[c]);
                min_freq = std::min(min_freq, freqs[c]);
            }
        }
        if (max_freq > 0 && max_freq > min_freq) {
            tier = "cpufreq";
            const std::uint64_t fast_threshold = max_freq * 85 / 100;
            for (int c = 0; c < max_cpu; ++c) {
                if (!CPU_ISSET(c, &available)) continue;
                if (freqs[c] >= fast_threshold) CPU_SET(c, &g_fast_mask);
                else CPU_SET(c, &g_little_mask);
            }
        }
    }

    // Tier 3: midr_el1 / /proc/cpuinfo ARM CPU part ID fallback (UNISOC / restricted SELinux SoCs).
    if (CPU_COUNT(&g_fast_mask) == 0) {
        unsigned parts[64]{};
        bool found_part = false;
        for (int c = 0; c < max_cpu; ++c) {
            if (!CPU_ISSET(c, &available)) continue;
            char path[128];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/regs/identification/midr_el1", c);
            std::ifstream mf(path);
            std::string hex;
            if (mf >> hex) {
                const unsigned long long midr = std::strtoull(hex.c_str(), nullptr, 0);
                parts[c] = static_cast<unsigned>((midr >> 4u) & 0xFFFu);
                if (parts[c] != 0) found_part = true;
            }
        }
        if (!found_part) {
            std::ifstream cf("/proc/cpuinfo");
            std::string line;
            int cur_cpu = -1;
            while (std::getline(cf, line)) {
                if (line.rfind("processor", 0) == 0) {
                    const auto colon = line.find(':');
                    if (colon != std::string::npos) cur_cpu = std::atoi(line.c_str() + colon + 1);
                } else if (cur_cpu >= 0 && cur_cpu < max_cpu && line.rfind("CPU part", 0) == 0) {
                    const auto colon = line.find(':');
                    if (colon != std::string::npos) {
                        parts[cur_cpu] = static_cast<unsigned>(std::strtoul(line.c_str() + colon + 1, nullptr, 0));
                        if (parts[cur_cpu] != 0) found_part = true;
                    }
                }
            }
        }
        if (found_part) {
            tier = "midr/cpuinfo";
            for (int c = 0; c < max_cpu; ++c) {
                if (!CPU_ISSET(c, &available)) continue;
                if (is_arm_big_part(parts[c])) CPU_SET(c, &g_fast_mask);
                else CPU_SET(c, &g_little_mask);
            }
        }
    }

    if (CPU_COUNT(&g_fast_mask) == 0) {
        g_masks_valid = false;
        __android_log_print(ANDROID_LOG_INFO, kTag, "clusters: homogeneous or unavailable (affinity disabled)");
        return;
    }
    if (CPU_COUNT(&g_little_mask) == 0) g_little_mask = g_fast_mask;
    g_masks_valid = true;
    __android_log_print(ANDROID_LOG_INFO, kTag, "clusters [%s]: %d fast, %d efficiency cores",
                        tier, CPU_COUNT(&g_fast_mask), CPU_COUNT(&g_little_mask));
}

void thermal_monitor() {
    // Reading sysfs on the render thread stalls it; do it here at ~3 Hz and publish atomic cached values.
    // Also re-detect big/little affinity if Android thermal-offlines or restores a perf core (SummerHeat blueprint).
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    int tick = 0;
    int last_fast_online = g_masks_valid ? CPU_COUNT(&g_fast_mask) : 0;
    for (;;) {
        int hottest = 0;
        if (DIR *dir = opendir("/sys/class/thermal")) {
            while (struct dirent *e = readdir(dir)) {
                if (e->d_name[0] != 't' || e->d_name[1] != 'h') continue;
                char path[256];
                std::snprintf(path, sizeof path, "/sys/class/thermal/%s/temp", e->d_name);
                std::ifstream f(path);
                int millic = 0;
                if (f >> millic) hottest = std::max(hottest, millic / 1000);
            }
            closedir(dir);
        }
        g_thermal_c.store(hottest, std::memory_order_relaxed);
        // 45 C -> full headroom, >= 75 C -> no headroom.
        const float headroom = std::clamp((75.0f - static_cast<float>(hottest)) / 30.0f, 0.0f, 1.0f);
        g_thermal_headroom.store(headroom, std::memory_order_relaxed);

        // Every ~3 s, check if online perf cores changed and re-pin fast threads (game + GE).
        if ((++tick % 9) == 0 && g_masks_valid) {
            cpu_set_t avail;
            CPU_ZERO(&avail);
            if (sched_getaffinity(0, sizeof avail, &avail) == 0) {
                cpu_set_t online_fast;
                CPU_ZERO(&online_fast);
                CPU_AND(&online_fast, &avail, &g_fast_mask);
                const int now_fast = CPU_COUNT(&online_fast);
                if (now_fast > 0 && now_fast != last_fast_online) {
                    last_fast_online = now_fast;
                    std::lock_guard lock(g_lock);
                    for (std::int32_t tid : g_fast_tids) {
                        sched_setaffinity(tid, sizeof online_fast, &online_fast);
                    }
                    __android_log_print(ANDROID_LOG_INFO, kTag,
                                        "affinity re-pinned: %d perf cores online (temp=%dC)", now_fast, hottest);
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(330));
    }
}

void init_once() {
    detect_clusters();
    void *lib = dlopen("libandroid.so", RTLD_NOW);
    if (lib != nullptr) {
        auto find = [&](const char *a, const char *b) {
            void *sym = dlsym(lib, a);
            return sym != nullptr ? sym : dlsym(lib, b);
        };
        g_adpf.get_manager = reinterpret_cast<GetManager>(find("APerformanceHint_getManager", "APerformanceHintManager_getInstance"));
        g_adpf.create = reinterpret_cast<CreateSession>(find("APerformanceHint_createSession", "APerformanceHintManager_createSession"));
        g_adpf.report = reinterpret_cast<ReportActual>(find("APerformanceHint_reportActualWorkDuration", "APerformanceHintManager_reportActualWorkDuration"));
        g_adpf.update_target = reinterpret_cast<UpdateTarget>(find("APerformanceHint_updateTargetWorkDuration", "APerformanceHintManager_updateTargetWorkDuration"));
        g_adpf.close = reinterpret_cast<CloseSession>(find("APerformanceHint_closeSession", "APerformanceHintManager_closeSession"));
        g_adpf.ok = g_adpf.get_manager != nullptr && g_adpf.create != nullptr && g_adpf.report != nullptr && g_adpf.close != nullptr;
    }
    __android_log_print(ANDROID_LOG_INFO, kTag, "ADPF %s (60 FPS target)", g_adpf.ok ? "available" : "unavailable");
    std::thread(thermal_monitor).detach();
}

} // namespace

void perf_init() {
    std::call_once(g_once, init_once);
}

void perf_thread(bool fast) {
    perf_init();
    const std::int32_t tid = static_cast<std::int32_t>(syscall(SYS_gettid));
    if (g_masks_valid) {
        const cpu_set_t &mask = fast ? g_fast_mask : g_little_mask;
        sched_setaffinity(0, sizeof mask, &mask);
    }
    if (fast) {
        // Best-effort higher scheduling priority for game & GE worker threads (matches SummerHeat EE nice=-10).
        setpriority(PRIO_PROCESS, static_cast<id_t>(tid), -8);
    }
    std::lock_guard lock(g_lock);
    if (fast && g_fast_tids.size() < 8 && std::find(g_fast_tids.begin(), g_fast_tids.end(), tid) == g_fast_tids.end()) {
        g_fast_tids.push_back(tid);
    }
    if (!g_adpf.ok) return;
    if (g_tids.size() < 8 && std::find(g_tids.begin(), g_tids.end(), tid) == g_tids.end()) {
        g_tids.push_back(tid);
        g_dirty = true;
    }
}

float thermal_headroom() {
    return g_thermal_headroom.load(std::memory_order_relaxed);
}

int thermal_temp_c() {
    return g_thermal_c.load(std::memory_order_relaxed);
}

void perf_frame(std::int64_t frame_ns) {
    if (!g_adpf.ok || frame_ns <= 0) return;
    std::lock_guard lock(g_lock);
    if (g_dirty && !g_tids.empty()) {
        if (g_session != nullptr) g_adpf.close(g_session);
        g_session = g_adpf.create(g_adpf.get_manager(), g_tids.data(), g_tids.size(), g_target_ns);
        g_dirty = false;
        __android_log_print(ANDROID_LOG_INFO, kTag, "ADPF session %s for %zu threads",
                            g_session != nullptr ? "created" : "failed", g_tids.size());
    }
    if (g_session == nullptr) return;
    // Stay on a 60 FPS budget, with a small thermal slack before DVFS throttles the cluster.
    const float headroom = g_thermal_headroom.load(std::memory_order_relaxed);
    const std::int64_t desired = (headroom < 0.30f) ? 18'500'000LL : k60FpsNs;
    if (desired != g_target_ns && g_adpf.update_target != nullptr) {
        g_target_ns = desired;
        g_adpf.update_target(g_session, g_target_ns);
    }
    g_adpf.report(g_session, std::clamp<std::int64_t>(frame_ns, 1'000'000LL, 80'000'000LL));
}

#else

void perf_init() {}
void perf_thread(bool) {}
void perf_frame(std::int64_t) {}
float thermal_headroom() { return 1.0f; }
int thermal_temp_c() { return 0; }

#endif

} // namespace mhf::host
