#pragma once

// Android 60 FPS scheduling and thermal hints (adapted from the P5R ARM64 optimized fork).
//
// Three pieces, all no-ops off Android:
//   - perf_init(): detect the big/little CPU clusters, start the background thermal monitor and resolve ADPF
//     (Android Dynamic Performance Framework, API 33+) via dlsym so older Android versions still work.
//   - perf_thread(fast): pin the calling thread to the fast or efficiency cluster and add it to the ADPF session.
//     Helper threads (texture decode, frame interpolation) belong on little cores; the render/game threads on fast ones.
//   - perf_frame(ns): report the frame's actual work duration to ADPF for a 60 FPS target, backing off slightly when
//     thermal headroom is low so MediaTek/DVFS clocks stay steady instead of throttling mid-fight.
//
// Thermal sysfs is polled by a detached low-priority thread, never on the render thread.

#include <cstdint>

namespace mhf::host {

void perf_init();
void perf_thread(bool fast);
void perf_frame(std::int64_t frame_ns);
float thermal_headroom();
int thermal_temp_c();

} // namespace mhf::host
