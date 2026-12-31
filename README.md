# carmenPSP — High-Performance PSP Static Recompilation SDK for Android ARM64 (Vulkan 1.1)

**carmenPSP** is an upgraded, mobile-first **PSP (PlayStation Portable) static recompilation SDK & Vulkan 1.1 GE runtime** built for native **Android ARM64-v8a**, forked and heavily optimized from the MHForever / PSPRecomp base.

Flagship showcase title included in this repository: **Gods Eater Burst (PSP, USA `ULUS10563`)** — 99.1% static Allegrex MIPS -> C++20 recompilation coverage (10,473 functions / 559,227 instructions).

> **No game data or ISO is included.** Place your own legally dumped `Gods Eater Burst.iso` in `/storage/emulated/0/GEB/`. The runtime automatically reads and decrypts `EBOOT.BIN` in RAM.

## What Makes `carmenPSP` Faster on Mobile GPUs (Mali / Adreno / Xclipse)
1. **Dual Early-Z FP16 Fragment Shaders (`draw_opaque.frag` + `draw.frag`):**
   - Opaque draws (no active alpha-test or z-range discard) automatically bind `draw_opaque.frag` (zero `discard;` instructions + FP16 `mediump` ALU), unlocking **Hardware Early-Z / Mali Forward Pixel Kill (FPK) / Adreno LRZ** to reject hidden fragments before fragment shading.
   - Alpha-tested / z-range draws bind the FP16-optimized `draw.frag`.
2. **Hardware Backface Culling (`VK_CULL_MODE_BACK_BIT` / `FRONT_BIT`):**
   - Translates PSP `kCullFaceEnable` (`0x1D`) and `kCull` (`0x9B`) directly to Vulkan rasterizer culling for 3D triangle primitives (`LIST` / `STRIP` / `FAN`), cutting hidden-surface fragment work by ~40–50% while automatically bypassing 2D `through`, `clear`, `sprite`, `line`, and `point` draws (`CARMEN_HW_CULL=0` disables if debugging).
3. **Real GE `BOUNDINGBOX` (`0x07`) & `BJUMP` (`0x09`) Frustum Culling:**
   - Evaluates PSP hardware bounding boxes against the 6 clip planes (with a generous 1.25× widescreen safety margin for 20:9 phones) so off-screen objects and entire scene chunks are skipped before vertex decode & skinning (`CARMEN_BBOX_CULL=0` disables if debugging).
4. **ARM64 NEON SIMD GE Transform & 8-Bone Skinning (`platforms/psp/gpu/ge.cpp`):**
   - Vectorizes `mul43`, `mul44`, `mul44_m43`, `mul44_p3`, and the 8-bone skinning accumulator using ARM64 NEON FMA (`vfmaq_n_f32`) plus a 128-entry post-transform vertex cache.
5. **3-Tier big.LITTLE CPU Topology + Android ADPF (`core/host/perf_hint.cpp`):**
   - Detects Big/Prime vs Efficiency cores across Android 10–16 via **Tier 1 `cpu_capacity` → Tier 2 `cpufreq` → Tier 3 `midr_el1`/`/proc/cpuinfo`**, pinning the GE/recomp thread to Big cores and interpolation workers to Efficiency cores, paired with ADPF 60 FPS frame-budget reporting.
6. **Vulkan 1.1 Triple-Buffered Engine:**
   - 3 frames in flight, 16 MB/frame upload ring, persistent `VkPipelineCache`, `VK_KHR_push_descriptor` fast path, RAM-scaled LRU texture cache, and smoothed **30 / 60 / 90 / 120 FPS** motion interpolation.

## Android Setup (Gods Eater Burst Showcase)
1. Install `carmenPSP-GodsEaterBurst-arm64-v8a.apk` (`applicationId: com.carmenpsp.geb` — installs side-by-side with the legacy APK for direct FPS comparison).
2. Grant **All Files Access** and place `Gods Eater Burst.iso` inside `/storage/emulated/0/GEB/`.
3. Optional: place custom tracks (`.mp3`/`.m4a`/`.ogg`/`.wav`/`.flac`) inside `/storage/emulated/0/GEB/music/`.

## Credits & Upstream Foundations
- **carmenPSP Maintainer & Mobile Vulkan/NEON Architecture:** `carmenestar` (`luhaouyu`) & `Antigravity`
- **Upstream PSP Static Recompiler & HLE Base:** [MHForever](https://github.com/Mango77x/MHForever) (`psprecomp`, PSP HLE, Vulkan/GLES GE backend) & [PPSSPP](https://github.com/hrydgard/ppsspp) (`PrxDecrypter` / `libkirk`)
- **Libraries:** SDL3, FFmpeg, stb, Basis Universal, Liberation Sans, Noto Sans JP
- **Original Showcase Game:** *Gods Eater Burst* © BANDAI NAMCO Entertainment / Shift
