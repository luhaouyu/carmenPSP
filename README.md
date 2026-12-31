# carmenPSP — Reusable PSP Static Recompilation Base for Android (ARM64) & PC (Windows x64)

**carmenPSP** is a mobile-first, reusable **PSP (PlayStation Portable) static recompilation base & Vulkan 1.1 GE runtime** for building unofficial native **Android (ARM64-v8a)** and **PC (Windows x64)** ports of PSP games. Game code is statically recompiled ahead of time from MIPS Allegrex + VFPU ELF/PRX binaries into freestanding C++20, Sony PSP SDK syscalls and libraries run via native host HLE, 3D graphics run on **Vulkan 1.1 Hardware T&L** (OpenGL ES fallback), and audio/input run through **SDL3**.

Current working titles powered by **carmenPSP**:
- **Gods Eater Burst (PSP, USA `ULUS10563`)** — **15,349 native ARM64 AOT functions** across `EBOOT.BIN` (**99.1%**, 10,793 entries / 559,227 instructions) **plus** hot-swapped native AOT PRX overlays for `god_g999_Base` (**97.8%**, 3,409 entries) and `god_g000_Field` (**99.6%**, 1,147 entries) — locked **59–60 FPS** on Mali-G57 MC2.
- **Dissidia: Final Fantasy (PSP, USA `ULUS10437`)** ([DissidiaFF-Android](https://github.com/luhaouyu/DissidiaFF-Android)) — **17,477 native ARM64 AOT functions** (`1,012,349` instructions, **100% lowered / `0` unlowered VFPU**, native 60 FPS battle target, Genshin-style white glass HUD + right-screen touch-swipe camera).

> **No game data or ISO is included.** Place your own legally dumped `Gods Eater Burst.iso` in `/storage/emulated/0/GEB/`. The runtime reads and decrypts `EBOOT.BIN` and dynamic PRX modules directly in RAM.

## Verified Performance (Gods Eater Burst — Mali-G57 MC2, 2× Res, 4× Aniso, True 60 FPS)

| Scene | Phase 6 (Legacy `factor=2`) | Phase 8 (Interp PRX + GPU Opts) | **Phase 9 (Full AOT PRX + GPU Opts)** |
|---|---:|---:|---:|
| **Base (`god_g999_Base`)** | 32.9–44.0 FPS | 58.4–59.9 FPS (`game 38%`) | **59.1–60.0 FPS** (`game 34–37%`, 0 interp fallback) |
| **Combat Field (`god_g000_Field` + Aragami)** | ~35–42 FPS | 58.0–58.9 FPS (`game 53–56%`) | **59.3–59.9 FPS** (`game 49–51%`, ~36.5k verts/frame) |

## Core Architecture & Mobile Optimizations
1. **Static AOT `EBOOT.BIN` + Dynamic PRX Overlay Recompilation (`mhf_recomp --main-elf --base --imm-patch`):**
   - Statically recompiles dynamically loaded `.prx` overlays against the main `EBOOT.BIN` export table (resolving all guest import stubs and HI16/LO16/R2 variable relocations at compile time) into freestanding C++20 modules compiled at `-O1` (stable on Clang ARM64 + warm `ccache`).
   - `sceKernelLoadModule` automatically activates matching AOT overlays by `(module_name, base_address)` and `sceKernelUnloadModule` deactivates and invalidates interpreter caches cleanly.
2. **Full GPU Hardware T&L (`draw_hw.vert` + `draw_hw_fast.vert` + Vulkan 1.1 Dynamic UBO Ring):**
   - Offloads 3D vertex processing 100% to Vulkan vertex shaders: **8-bone hardware skinning**, **World/View/Proj transform**, **full PSP 4-light Phong/Blinn-Phong lighting**, **TexGen**, **view-space fog**, and **hardware frustum clipping** via dynamic UBOs (`set 1`), with a lean rigid/unlit shader (`draw_hw_fast.vert`) and compact 44-byte `HwVertex`.
3. **Dual Early-Z FP16 Fragment Shaders + HW Culling + GE BBox:**
   - Opaque draws bind `draw_opaque.frag` (zero `discard;` + FP16 `mediump` ALU) to unlock **Hardware Early-Z / Mali Forward Pixel Kill (FPK) / Adreno LRZ**, combined with Vulkan rasterizer backface culling (`VK_CULL_MODE_*`) and real GE `BOUNDINGBOX`/`BJUMP` frustum culling.
4. **NEON `XXH3_64bits()` + Adaptive Lazy Texture Cache + 4× Aniso + 0 VRAM Readback:**
   - Replaces serial FNV-1a texture hashing with NEON-vectorized **`XXH3_64bits()`** and adaptive lazy verification (`CARMEN_LAZY_TEX=1`: VRAM/CLUT/mutating textures verify every frame; static main-RAM textures stable ≥ 8 frames stagger every 4th frame).
   - Enables **4× hardware anisotropic filtering** on linear GE samplers (`CARMEN_ANISO=4`) and disables costly GPU→CPU framebuffer readbacks by default on Android (`CARMEN_VRAM_READBACK=0`).
5. **True Native 60 FPS (`factor=1`) + Alias-Safe Host Intrinsics + 16 MB ISO LRU Cache:**
   - Unlocks GEB's internal frame limiter (`0x08A6B418 = 0`) with base-relative speed fixes (`god_g999_Base + 0x122A4`, `god_g000_Field + 0x21170 / 0x22874`) and **true `factor=1` direct presentation** (zero frame-interpolation overhead).
   - Alias-safe native host `memcpy`/`memmove`/`memset` (`mhf/psp/intrinsics.hpp` & `KernelMemcpy`) handle cached/uncached PSP memory mirrors (`0x08xxxxxx` vs `0x48xxxxxx`) and forward overlapping copies safely.
   - 16 MB LRU disc cache in `iso9660.cpp` skips per-block `XXH64` hashing unless `MHF_ISO_CACHE_VERIFY=1`.
6. **65K Fast-ICache + Call-Cache Fallback Interpreter + TBDR + 3-Tier big.LITTLE:**
   - Unrecompiled dynamic modules (e.g., per-mission creature PRXs) run in a 65,536-slot 16-byte POD decoded instruction cache + 4,096-slot call cache.
   - Mali/Adreno TBDR tile passes (`LOAD_OP_CLEAR` + `STORE_OP_DONT_CARE` depth), pre-transitioned sampled textures, Android ADPF frame pacing hints, and 3-tier big.LITTLE topology detection (`cpu_capacity` → `cpufreq` → `midr_el1`/`/proc/cpuinfo`).

## Android Setup (Gods Eater Burst)
1. Install `carmenPSP-GodsEaterBurst-arm64-v8a.apk` (`applicationId: com.carmenpsp.geb`).
2. Grant **All Files Access** and place `Gods Eater Burst.iso` inside `/storage/emulated/0/GEB/`.
3. Optional: place custom tracks (`.mp3`/`.m4a`/`.ogg`/`.wav`/`.flac`) inside `/storage/emulated/0/GEB/music/`.

## Reusing This Base for Another PSP Game
1. **Extract & recompile `EBOOT.BIN`:** decrypt the retail `~PSP` `EBOOT.BIN` and run `mhf_recomp --elf EBOOT.elf --out generated/<game> --name <game> --parts 16`.
2. **Recompile hot `.prx` overlays (optional):** for games that dynamically load large gameplay PRXs at a fixed base address, run `mhf_recomp --elf <mod>.prx --main-elf EBOOT.elf --base 0x<addr> --no-registry --out generated/<game> --name <game>_prx_<mod> --parts 4` and register them via `rt.add_prx_overlay(...)`.
3. **Create `games/<game>/`:** copy `games/geb/` (`CMakeLists.txt`, `host/main.cpp`, `host/*_hle.cpp`, `android/`) and wire up any game-specific HLE NIDs, save/ISO paths, or 60 FPS patches.
4. **Build:** Android ARM64 via Gradle/CMake (`.github/workflows/build.yml`) or Windows x64 via CMake (`.github/workflows/build-windows.yml`).

## Runtime Tuning Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `CARMEN_NATIVE_60FPS` | `1` | Enable GEB true 60 Hz engine tick + speed fixes (`0` reverts to 30→60 interpolated) |
| `CARMEN_AOT_PRX` | `1` | Enable AOT native PRX overlays (`0` forces Fast-ICache interpreter for A/B testing) |
| `CARMEN_HW_TL` | `1` | Vulkan GPU Hardware T&L (`0` falls back to CPU T&L) |
| `CARMEN_HW_CULL` | `1` | Hardware rasterizer backface culling |
| `CARMEN_ANISO` | `4` | Hardware anisotropic filtering level on linear GE samplers (`0`–`16`) |
| `CARMEN_LAZY_TEX` | `1` | Adaptive lazy texture re-hashing for stable main-RAM textures |
| `CARMEN_VRAM_READBACK` | `0` (Android) / `1` (PC) | GPU→CPU framebuffer readback into guest VRAM |
| `MHF_ISO_CACHE_MB` | `16` | ISO9660 LRU disc cache size in MB |

## Credits & Upstream Foundations
- **Author & Maintainer (carmenPSP Mobile Vulkan/NEON/AOT-PRX Base):** **Carmenestar ([luhaouyu](https://github.com/luhaouyu))** (`https://github.com/luhaouyu/carmenPSP`)
- **Upstream PSP Static Recompiler & HLE Base:** [MHForever](https://github.com/Mango77x/MHForever) (`psprecomp`, PSP HLE, Vulkan/GLES GE backend) & [PPSSPP](https://github.com/hrydgard/ppsspp) (`PrxDecrypter` / `libkirk`)
- **Libraries:** SDL3, FFmpeg, xxHash, stb, Basis Universal, Liberation Sans, Noto Sans JP
- **Showcase Title:** *Gods Eater Burst* © BANDAI NAMCO Entertainment / Shift

## License & Copyright
**Copyright © 2026 Carmenestar ([luhaouyu](https://github.com/luhaouyu))** — Licensed under the **GNU General Public License v3.0 (GPL-3.0)**. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms and redistribution requirements (GPL-3.0 Sections 4, 5(a) & 6).
