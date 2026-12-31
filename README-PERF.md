# GodsEaterBurst-VulkanTest — Tahap 2 (Full Vulkan 1.1 GE Backend + Frame Pacing Fix)

Repo eksperimen turunan dari `luhaouyu/GodsEaterBurst-Port`. **Renderer PSP GE sekarang berjalan penuh di Vulkan 1.1** (`vk_backend.cpp`), bukan GLES 3.0 lagi (`MHF_RENDERER=gl` tetap tersedia untuk debug/fallback).

## Perubahan Utama

### 1. Hardware Vulkan 1.1 PSP GE Backend (`platforms/psp/frontend/vk_backend.cpp`)
Terinspirasi dari arsitektur Vulkan Android ARM64 di `BloodyRoarExtreme-Port`:
- **3 frames in flight** (`kFrames = 3`) dengan per-frame command pool/buffer, fence, acquire semaphore, dan **16 MB linear upload ring** (vertex + texture staging tanpa `vkMapMemory` churn).
- **Pre-compiled SPIR-V 1.1 GE shaders** (`vk_shaders/draw.vert`, `vk_shaders/draw.frag` -> `vk_shaders.inc`), 80-byte push constants, nol kompilasi shader saat runtime.
- **Persistent `VkPipelineCache`** (`memstick/vk_pipeline_cache.bin`) + 6 dynamic states (viewport, scissor, blend constants, stencil ref/compare/write masks) untuk meminimalkan variasi pipeline & menghilangkan stutter setelah launch pertama.
- **Descriptor fast path**: `VK_KHR_push_descriptor` bila tersedia, atau per-frame persistent descriptor set cache (tanpa alokasi per draw / tanpa `vkDeviceWaitIdle`).
- **Batched GE render pass**: tetap dalam satu render pass selama target & layout sama (mengurangi tile/GMEM resolve di Mali & Adreno).
- **Quirk Gods Eater Burst**: stencil-in-alpha mirroring (bloom), dual fixed blend factor `FIXA`/`FIXB`, render-to-texture + feedback copy, block transfer VRAM/RAM, CPU screen upload (PMF/loading), async non-blocking VRAM readback, RAM-scaled LRU texture cache (128/224/320/512 MB), widescreen HUD narrowing, dan live resolution scale.
- **Android Vulkan lifecycle aman**: `VK_SUBOPTIMAL_KHR` tidak memicu recreate swapchain tiap frame pada layar landscape Android; bounded acquire timeout (500 ms) & pemulihan `VK_ERROR_SURFACE_LOST_KHR` saat resume.

### 2. Perbaikan Frame Pacing (60 FPS halus dari 30 FPS PSP)
- **Fix bug ADPF di `psp_frontend.cpp`**: sebelumnya `host::perf_frame()` dipanggil di setiap `kernel_host_poll` (~100 µs), membuat governor ADPF mengira CPU terlalu cepat dan men-downclock CPU. Sekarang `perf_frame()` dilaporkan **sekali per frame present nyata**.
- **Smoothed 30->60 FPS cadence** (`vk_backend.cpp` & `gl_backend.cpp`): interval flip dihaluskan dengan EMA yang ditambatkan ke grid 30 Hz PSP (`33.366 ms`), mencegah microstutter bolak-balik `14 ms / 19 ms`.
- **Start `mid_list_most_ = factor_` + anti-burst guard**: pacing 60 FPS langsung aktif sejak flip awal, mencegah double-swap back-to-back `< 6 ms` saat `flush_pictures()` bertemu flip baru.
- **Prompt tick di GE worker (`hle_ge.cpp`)**: tick frame pacing yang jatuh tempo dijalankan antar display list (tidak menunggu `idle()` penuh), dan `PR_SET_TIMERSLACK` 50 µs dipasang di Android (`hle_ge.cpp` & `kernel.cpp`) agar `wait_until` / `sleep_for` akurat di slot `16.683 ms`.
- **Swapchain present mode Android**: `MAILBOX` bila tersedia, else `FIFO` triple-buffered (menghindari tearing `IMMEDIATE` di SurfaceFlinger).
- **Telemetri FPS nyata**: HUD FPS Android menampilkan jumlah frame present & frame time sebenarnya.

### 3. Build & CI
- `games/geb/host/main.cpp`: default renderer ke `"vulkan"`.
- `.github/workflows/build.yml`: `-DMHF_VULKAN=ON` untuk build APK ARM64 Android.

## Variabel lingkungan

| Var | Fungsi |
|---|---|
| `MHF_RENDERER=vulkan\|gl` | Pilih backend GPU (default: `vulkan`) |
| `MHF_TEXTURE_BUDGET_MB=<n>` | Anggaran cache tekstur (MB), `0` = tak terbatas |
| `MHF_ISO_CACHE_MB=<n>` | Anggaran cache blok ISO (MB), `0` = mati |
| `MHF_ISO_CACHE_VERIFY=1` | Verifikasi xxHash64 tiap blok ISO cache |
| `MHF_VULKAN_VALIDATION=1` | Aktifkan validation layer Vulkan |
| `MHF_VULKAN_DEVICE=<idx>` | Pilih device Vulkan |

## Build & test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMHF_BUILD_TESTS=ON -DMHF_VULKAN=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

## Catatan lisensi

GPL-3.0, sama seperti `GodsEaterBurst-Port` — lihat `LICENSE`.
