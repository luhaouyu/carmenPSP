#pragma once

// Hardware Vulkan 1.1 drawing for the PSP GE.
//
// Runs on the GE worker thread: renders every framebuffer the game draws into upscaled Vulkan render targets,
// caches decoded PSP textures with a RAM-scaled LRU budget, interpolates 30 FPS game flips to 60 FPS with
// smoothed frame pacing, and presents through vk::Presenter with 3 frames in flight.

#include "gl_backend.hpp"
#include "vk_context.hpp"
#include "vk_present.hpp"

#include <filesystem>
#include <memory>

namespace mhf::psp {

std::unique_ptr<gpu::Backend> make_vk_backend(vk::Context &context, vk::Presenter &presenter, int scale,
                                              psprecomp::GuestMemory &memory,
                                              TextureFilter texture_filter = TextureFilter::Auto,
                                              OverlayImage *overlay = nullptr, int target_fps = 60,
                                              LiveSettings *live = nullptr,
                                              std::filesystem::path pipeline_cache_path = {});

} // namespace mhf::psp
