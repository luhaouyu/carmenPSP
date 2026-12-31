# carmenPSP — High-Performance PSP Static Recompilation SDK for Android ARM64 (Vulkan 1.1)

**carmenPSP** is an upgraded, mobile-first **PSP (PlayStation Portable) static recompilation SDK & Vulkan 1.1 GE runtime** built for native **Android ARM64-v8a**, forked and heavily optimized from the MHForever / PSPRecomp base.

Flagship showcase title included in this repository: **Gods Eater Burst (PSP, USA `ULUS10563`)** — 99.1% static Allegrex MIPS -> C++20 recompilation coverage (10,473 functions / 559,227 instructions).

> **No game data or ISO is included.** Place your own legally dumped `Gods Eater Burst.iso` in `/storage/emulated/0/GEB/`. The runtime automatically reads and decrypts `EBOOT.BIN` in RAM.

## What Makes `carmenPSP` Faster on Mobile GPUs (Mali / Adreno / Xclipse)
1. **Full GPU Hardware T&L (`draw_hw.vert` + Vulkan 1.1 Dynamic UBO Ring):**
   - Moves 3D vertex processing **100% onto the GPU**: **8-bone hardware skinning**, **World/View/Proj transform**, **full PSP 4-light Phong/Blinn-Phong lighting**, **TexGen**, **view-space fog**, and **hardware frustum clipping** all run natively in Vulkan Vertex Shader (`set 1` `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC` inside the 16 MB/frame ring buffer), plus **GPU-side 60 FPS motion interpolation replay** with zero CPU vertex re-projection (`CARMEN_HW_TL=0` falls back to ARM64 NEON CPU T&L for debugging).
2. **Dual Early-Z FP16 Fragment Shaders (`draw_opaque.frag` + `draw.frag`):**
   - Opaque draws (no active alpha-test or z-range discard) automatically bind `draw_opaque.frag` (zero `discard;` instructions + FP16 `mediump` ALU), unlocking **Hardware Early-Z / Mali Forward Pixel Kill (FPK) / Adreno LRZ** to reject hidden fragments before fragment shading.
   - Alpha-tested / z-range draws bind the FP16-optimized `draw.frag`.
3. **Hardware Backface Culling (`VK_CULL_MODE_BACK_BIT` / `FRONT_BIT`):**
   - Translates PSP `kCullFaceEnable` (`0x1D`) and `kCull` (`0x9B`) directly to Vulkan rasterizer culling for 3D triangle primitives (`LIST` / `STRIP` / `FAN`), cutting hidden-surface fragment work by ~40–50% while automatically bypassing 2D `through`, `clear`, `sprite`, `line`, and `point` draws (`CARMEN_HW_CULL=0` disables if debugging).
4. **Real GE `BOUNDINGBOX` (`0x07`) & `BJUMP` (`0x09`) Frustum Culling:**
   - Evaluates PSP hardware bounding boxes against the 6 clip planes (with a generous 1.25× widescreen safety margin for 20:9 phones) so off-screen objects and entire scene chunks are skipped before vertex decode & GPU upload (`CARMEN_BBOX_CULL=0` disables if debugging).
5. **True Native 60 FPS Patch (`ULUS10563`) & Zero-Interpolation Mode:**
   - Unlocks Gods Eater Burst's internal frame limiter (`0x08A6B418 = 0`) and applies base-address-independent PRX speed fixes (`god_g999_Base + 0x122A4`, `god_g000_Field + 0x21170 / 0x22874`) so input, camera, skeletal animations, and combat run at **true native 60 FPS with zero speedup** and **zero fake interpolation overhead** (`CARMEN_NATIVE_60FPS=0` reverts to 30→60 interpolation).
6. **65K Fast-ICache + Call-Cache Dynamic PRX Interpreter (`interpreter.cpp`):**
   - Eliminates per-instruction `decode_allegrex()` + `std::string` allocations with a 65,536-slot 16-byte POD decoded instruction cache, 4,096-slot native/HLE call cache, and inline `aot_load/store` fast paths — accelerating all dynamic PRX modules (Base, Field, and every Aragami monster) by 4×–6×.
7. **Mali/Adreno TBDR Tile-Memory Passes + 3-Tier big.LITTLE + Android ADPF:**
   - Uses `LOAD_OP_CLEAR` + `STORE_OP_DONT_CARE` depth passes, pre-transitions textures for unbroken tile passes, single-arena zero-duplicate HW vertex upload, and 3-tier topology detection (**`cpu_capacity` → `cpufreq` → `midr_el1`/`/proc/cpuinfo`**).

## Android Setup (Gods Eater Burst Showcase)
1. Install `carmenPSP-GodsEaterBurst-arm64-v8a.apk` (`applicationId: com.carmenpsp.geb` — installs side-by-side with the legacy APK for direct FPS comparison).
2. Grant **All Files Access** and place `Gods Eater Burst.iso` inside `/storage/emulated/0/GEB/`.
3. Optional: place custom tracks (`.mp3`/`.m4a`/`.ogg`/`.wav`/`.flac`) inside `/storage/emulated/0/GEB/music/`.

## Credits & Upstream Foundations
- **carmenPSP Maintainer & Mobile Vulkan/NEON Architecture:** `carmenestar` (`luhaouyu`) & `Antigravity`
- **Upstream PSP Static Recompiler & HLE Base:** [MHForever](https://github.com/Mango77x/MHForever) (`psprecomp`, PSP HLE, Vulkan/GLES GE backend) & [PPSSPP](https://github.com/hrydgard/ppsspp) (`PrxDecrypter` / `libkirk`)
- **Libraries:** SDL3, FFmpeg, stb, Basis Universal, Liberation Sans, Noto Sans JP
- **Original Showcase Game:** *Gods Eater Burst* © BANDAI NAMCO Entertainment / Shift
