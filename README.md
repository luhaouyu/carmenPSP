# carmenPSP — Universal PSP Static Recompilation SDK for Android (ARM64) & PC (Windows x64)

**carmenPSP** is a mobile-first, universal **PSP (PlayStation Portable) static recompilation SDK & Vulkan 1.1 GE runtime** for creating unofficial native **Android (ARM64-v8a)** and **PC (Windows x64)** ports of PSP games. Games are statically recompiled from their MIPS Allegrex + VFPU ELF/PRX modules into freestanding C++20 ahead of time, with Sony PSP SDK syscalls & libraries implemented at the host API/HLE level, graphics drawn with native **Vulkan 1.1 Hardware T&L** (OpenGL ES fallback), and audio mixed through **SDL3**.

Flagship showcase title included in this repository: **Gods Eater Burst (PSP, USA `ULUS10563`)** — 99.1% static AOT recompilation of `EBOOT.BIN` (10,473 functions / 559,227 instructions) **plus** native AOT PRX overlays for `god_g999_Base` (**97.8%**, 2,509 functions) and `god_g000_Field` (**99.6%**, 613 functions).

> **No game data or ISO is included.** Place your own legally dumped `Gods Eater Burst.iso` in `/storage/emulated/0/GEB/`. The runtime automatically reads and decrypts `EBOOT.BIN` in RAM.

## What Makes `carmenPSP` Fast & Universal
1. **AOT Dynamic PRX Overlay Recompilation (`carmenpsp::recomp --main-elf --base --imm-patch`):**
   - Statically recompiles dynamically loaded PSP `.prx` modules directly against the main `EBOOT.BIN` export table (resolving all guest stubs & variable relocation sites at compile time) into freestanding C++20 overlays, automatically activated by `sceKernelLoadModule` and deactivated on `sceKernelUnloadModule` (`CARMEN_AOT_PRX=0` disables for A/B benchmarking).
2. **Host Intrinsics Engine (`mhf/psp/intrinsics.hpp`):**
   - Intercepts hot statically-linked / exported PSP SDK routines (`memcpy`, `memmove`, `memset`, `memcmp`, `strlen`, `strcpy`, `strcmp`) at the API level and routes them directly to native host ARM64/x64 SIMD implementations.
3. **Full GPU Hardware T&L (`draw_hw.vert` + `draw_hw_fast.vert` + Vulkan 1.1 Dynamic UBO Ring):**
   - Moves 3D vertex processing **100% onto the GPU**: **8-bone hardware skinning**, **World/View/Proj transform**, **full PSP 4-light Phong/Blinn-Phong lighting**, **TexGen**, **view-space fog**, and **hardware frustum clipping** all run natively in Vulkan Vertex Shaders (`set 1` `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC`), with a fast rigid/unlit shader (`draw_hw_fast.vert`) and compact 44-byte `HwVertex`.
4. **Dual Early-Z FP16 Fragment Shaders (`draw_opaque.frag` + `draw.frag`) + HW Culling + GE BBox:**
   - Opaque draws bind `draw_opaque.frag` (zero `discard;` + FP16 `mediump` ALU), unlocking **Hardware Early-Z / Mali Forward Pixel Kill (FPK) / Adreno LRZ**, paired with Vulkan rasterizer backface culling (`VK_CULL_MODE_*`) and real GE `BOUNDINGBOX`/`BJUMP` frustum culling.
5. **True Native 60 FPS Patch (`ULUS10563`) & True Zero-Interpolation Mode (`factor=1`):**
   - Unlocks Gods Eater Burst's internal frame limiter (`0x08A6B418 = 0`) with runtime-toggleable `native_60fps` speed fixes (`god_g999_Base + 0x122A4`, `god_g000_Field + 0x21170 / 0x22874`) and **true `factor=1` direct presentation** (zero `render_between` / `match_v2` / `tape_hw_` overhead — every real 60 Hz frame presents once directly like a native PC engine).
6. **65K Fast-ICache + Call-Cache Fallback Interpreter (`interpreter.cpp`):**
   - For non-AOT dynamic PRX modules (such as per-mission Aragami monster PRXs), a 65,536-slot 16-byte POD decoded instruction cache + 4,096-slot call cache eliminates per-instruction decode and `std::string` allocations.
7. **Mali/Adreno TBDR Tile-Memory Passes + 3-Tier big.LITTLE + Android ADPF:**
   - Uses `LOAD_OP_CLEAR` + `STORE_OP_DONT_CARE` depth passes, pre-transitions textures for unbroken tile passes, `-O2` AOT guest codegen, and 3-tier topology detection (**`cpu_capacity` → `cpufreq` → `midr_el1`/`/proc/cpuinfo`**).

## Android Setup (Gods Eater Burst Showcase)
1. Install `carmenPSP-GodsEaterBurst-arm64-v8a.apk` (`applicationId: com.carmenpsp.geb` — installs side-by-side with the legacy APK for direct FPS comparison).
2. Grant **All Files Access** and place `Gods Eater Burst.iso` inside `/storage/emulated/0/GEB/`.
3. Optional: place custom tracks (`.mp3`/`.m4a`/`.ogg`/`.wav`/`.flac`) inside `/storage/emulated/0/GEB/music/`.

## Credits & Upstream Foundations
- **carmenPSP Maintainer & Mobile Vulkan/NEON Architecture:** `carmenestar` (`luhaouyu`) & `Antigravity`
- **Upstream PSP Static Recompiler & HLE Base:** [MHForever](https://github.com/Mango77x/MHForever) (`psprecomp`, PSP HLE, Vulkan/GLES GE backend) & [PPSSPP](https://github.com/hrydgard/ppsspp) (`PrxDecrypter` / `libkirk`)
- **Libraries:** SDL3, FFmpeg, stb, Basis Universal, Liberation Sans, Noto Sans JP
- **Original Showcase Game:** *Gods Eater Burst* © BANDAI NAMCO Entertainment / Shift
