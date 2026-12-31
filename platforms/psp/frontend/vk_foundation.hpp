#pragma once

// Foundation for the future Vulkan PSP GE backend (Tahap 1).
//
// vk_context/vk_present already own the Vulkan instance, device, swapchain and presentation pass. This file adds the
// reusable pieces a hardware GE renderer needs, following the P5R ARM64 optimized Vulkan fork:
//   - UploadRing:      host-visible staging ring for vertex/index/texture uploads, reset once per frame.
//   - FrameSync:       3 frames in flight with per-frame fences and semaphores (no render-thread GPU stall).
//   - PipelineCache:   persistent VkPipelineCache on disk to avoid recompiling pipelines on every launch.
//   - DescriptorWriter: delta push descriptors (VK_KHR_push_descriptor) with descriptor-set fallback.
//
// None of this changes the active GLES 3.0 GE renderer yet; it is compiled and unit-tested so the Vulkan port can
// build on top of verified code instead of starting from scratch.

#include "vk_context.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace mhf::psp::vk {

struct Capabilities {
    bool astc{};
    bool shader_fp16{};
    bool push_descriptor{};
    bool descriptor_update_template{};
    std::uint32_t api_version{};

    static Capabilities from(const Context &ctx);
};

// Host-visible linear staging ring. Call reset() at the start of a frame once the fence for the previous use of the
// ring has signaled. allocate() returns an offset into buffer(); uploads are flushed on flush().
class UploadRing {
public:
    UploadRing(Context &ctx, VkDeviceSize size = 16u << 20);
    ~UploadRing();
    UploadRing(const UploadRing &) = delete;
    UploadRing &operator=(const UploadRing &) = delete;

    [[nodiscard]] bool valid() const { return buffer_ != VK_NULL_HANDLE; }
    [[nodiscard]] VkBuffer buffer() const { return buffer_; }
    [[nodiscard]] VkDeviceSize capacity() const { return size_; }
    [[nodiscard]] VkDeviceSize cursor() const { return cursor_; }
    void reset() { cursor_ = 0; }

    // Returns VK_WHOLE_SIZE (UINT64_MAX) when the request does not fit this frame.
    VkDeviceSize allocate(VkDeviceSize bytes, VkDeviceSize alignment = 256);
    bool write(VkDeviceSize offset, const void *data, VkDeviceSize bytes);
    bool flush();

private:
    Context &ctx_;
    VkDeviceSize size_{};
    VkDeviceSize cursor_{};
    VkBuffer buffer_{};
    VkDeviceMemory memory_{};
    void *mapped_{};
};

// Three frames in flight, so the game thread records frame N+1 while the GPU finishes frame N-1.
class FrameSync {
public:
    static constexpr std::uint32_t kFrames = 3;

    explicit FrameSync(Context &ctx);
    ~FrameSync();
    FrameSync(const FrameSync &) = delete;
    FrameSync &operator=(const FrameSync &) = delete;

    // Waits for the fence of the returned slot, then resets it for recording.
    std::uint32_t begin();
    // Submits `cmd` on the slot's fence. When a swapchain image index is given, waits on `acquired` and signals
    // `rendered[index]` (provided by vk::Presenter).
    bool submit(std::uint32_t slot, VkCommandBuffer cmd, bool present = false,
                VkSemaphore acquired = VK_NULL_HANDLE, VkSemaphore rendered = VK_NULL_HANDLE);

private:
    Context &ctx_;
    std::array<VkFence, kFrames> fences_{};
};

// Persistent pipeline cache: loading last run's binary makes cold shader/pipeline creation much shorter.
class PipelineCache {
public:
    PipelineCache(Context &ctx, std::filesystem::path path);
    ~PipelineCache();
    PipelineCache(const PipelineCache &) = delete;
    PipelineCache &operator=(const PipelineCache &) = delete;

    [[nodiscard]] VkPipelineCache handle() const { return cache_; }
    bool save() const;

private:
    Context &ctx_;
    std::filesystem::path path_;
    VkPipelineCache cache_{};
};

// Collects descriptor writes for one bind point and commits them with the least driver work available:
// push descriptors when VK_KHR_push_descriptor is present (no descriptor pool allocation per draw), otherwise a
// cached descriptor set updated only where bindings actually changed (delta writes).
class DescriptorWriter {
public:
    explicit DescriptorWriter(Context &ctx);
    ~DescriptorWriter();
    DescriptorWriter(const DescriptorWriter &) = delete;
    DescriptorWriter &operator=(const DescriptorWriter &) = delete;

    void reset(VkPipelineBindPoint point, VkPipelineLayout layout, VkDescriptorSetLayout set_layout);
    void write(std::uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo &image);
    void write(std::uint32_t binding, VkDescriptorType type, VkDescriptorBufferInfo buffer);
    void commit(VkCommandBuffer cmd, std::uint32_t set = 0);

private:
    struct Written {
        std::uint32_t binding{};
        VkDescriptorType type{};
        VkDescriptorImageInfo image{};
        VkDescriptorBufferInfo buffer{};
        bool is_image{};
    };

    Context &ctx_;
    VkPipelineBindPoint point_{};
    VkPipelineLayout layout_{};
    VkDescriptorSetLayout set_layout_{};
    VkDescriptorPool pool_{};
    VkDescriptorSet set_{};
    std::vector<Written> pending_;
    std::vector<Written> bound_;
};

} // namespace mhf::psp::vk
