#include "vk_foundation.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace mhf::psp::vk {

Capabilities Capabilities::from(const Context &ctx) {
    Capabilities c;
    c.astc = ctx.has_astc;
    c.shader_fp16 = ctx.has_shader_fp16;
    c.push_descriptor = ctx.has_push_descriptor && ctx.api.vkCmdPushDescriptorSetKHR != nullptr;
    c.descriptor_update_template = ctx.has_descriptor_update_template &&
                                   ctx.api.vkCreateDescriptorUpdateTemplateKHR != nullptr;
    c.api_version = ctx.properties.apiVersion;
    return c;
}

// ---------------------------------------------------------------- UploadRing

UploadRing::UploadRing(Context &ctx, VkDeviceSize size) : ctx_(ctx), size_(size) {
    auto info = vk::make<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    info.size = size_;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!check(ctx_.api.vkCreateBuffer(ctx_.device, &info, nullptr, &buffer_), "vkCreateBuffer (upload ring)")) return;

    VkMemoryRequirements req{};
    ctx_.api.vkGetBufferMemoryRequirements(ctx_.device, buffer_, &req);
    const std::uint32_t type = ctx_.memory_type(req.memoryTypeBits,
                                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) {
        std::fprintf(stderr, "[vulkan] no host-visible memory for the upload ring\n");
        ctx_.api.vkDestroyBuffer(ctx_.device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return;
    }
    auto alloc = vk::make<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = type;
    if (!check(ctx_.api.vkAllocateMemory(ctx_.device, &alloc, nullptr, &memory_), "vkAllocateMemory (upload ring)")) {
        ctx_.api.vkDestroyBuffer(ctx_.device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
        return;
    }
    if (!check(ctx_.api.vkBindBufferMemory(ctx_.device, buffer_, memory_, 0), "vkBindBufferMemory (upload ring)")) return;
    void *mapped = nullptr;
    if (!check(ctx_.api.vkMapMemory(ctx_.device, memory_, 0, size_, 0, &mapped), "vkMapMemory (upload ring)")) return;
    mapped_ = mapped;
}

UploadRing::~UploadRing() {
    if (ctx_.device == VK_NULL_HANDLE) return;
    if (mapped_ != nullptr) ctx_.api.vkUnmapMemory(ctx_.device, memory_);
    if (memory_ != VK_NULL_HANDLE) ctx_.api.vkFreeMemory(ctx_.device, memory_, nullptr);
    if (buffer_ != VK_NULL_HANDLE) ctx_.api.vkDestroyBuffer(ctx_.device, buffer_, nullptr);
}

VkDeviceSize UploadRing::allocate(VkDeviceSize bytes, VkDeviceSize alignment) {
    if (mapped_ == nullptr || alignment == 0 || bytes > size_) return VK_WHOLE_SIZE;
    const VkDeviceSize aligned = (cursor_ + alignment - 1) & ~(alignment - 1);
    if (aligned > size_ || bytes > size_ - aligned) return VK_WHOLE_SIZE;
    cursor_ = aligned + bytes;
    return aligned;
}

bool UploadRing::write(VkDeviceSize offset, const void *data, VkDeviceSize bytes) {
    if (mapped_ == nullptr || offset > size_ || bytes > size_ - offset) return false;
    if (bytes != 0) std::memcpy(static_cast<std::uint8_t *>(mapped_) + offset, data, static_cast<std::size_t>(bytes));
    return true;
}

bool UploadRing::flush() {
    if (mapped_ == nullptr) return false;
    auto range = vk::make<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
    range.memory = memory_;
    range.offset = 0;
    range.size = cursor_;
    return check(ctx_.api.vkFlushMappedMemoryRanges(ctx_.device, 1, &range), "vkFlushMappedMemoryRanges");
}

// ---------------------------------------------------------------- FrameSync

FrameSync::FrameSync(Context &ctx) : ctx_(ctx) {
    for (auto &fence : fences_) {
        auto info = vk::make<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        info.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (!check(ctx_.api.vkCreateFence(ctx_.device, &info, nullptr, &fence), "vkCreateFence")) return;
    }
}

FrameSync::~FrameSync() {
    if (ctx_.device == VK_NULL_HANDLE) return;
    for (auto &fence : fences_) {
        if (fence != VK_NULL_HANDLE) ctx_.api.vkDestroyFence(ctx_.device, fence, nullptr);
    }
}

std::uint32_t FrameSync::begin() {
    static thread_local std::uint32_t next = 0;
    const std::uint32_t slot = next;
    next = (next + 1) % kFrames;
    if (fences_[slot] != VK_NULL_HANDLE) {
        ctx_.api.vkWaitForFences(ctx_.device, 1, &fences_[slot], VK_TRUE, UINT64_MAX);
        ctx_.api.vkResetFences(ctx_.device, 1, &fences_[slot]);
    }
    return slot;
}

bool FrameSync::submit(std::uint32_t slot, VkCommandBuffer cmd, bool present, VkSemaphore acquired,
                       VkSemaphore rendered) {
    if (slot >= kFrames || fences_[slot] == VK_NULL_HANDLE) return false;
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    auto info = vk::make<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    if (present && acquired != VK_NULL_HANDLE) {
        info.waitSemaphoreCount = 1;
        info.pWaitSemaphores = &acquired;
        info.pWaitDstStageMask = &wait_stage;
    }
    info.commandBufferCount = 1;
    info.pCommandBuffers = &cmd;
    if (present && rendered != VK_NULL_HANDLE) {
        info.signalSemaphoreCount = 1;
        info.pSignalSemaphores = &rendered;
    }
    return check(ctx_.api.vkQueueSubmit(ctx_.queue, 1, &info, fences_[slot]), "vkQueueSubmit");
}

// ---------------------------------------------------------------- PipelineCache

PipelineCache::PipelineCache(Context &ctx, std::filesystem::path path) : ctx_(ctx), path_(std::move(path)) {
    std::vector<std::uint8_t> data;
    std::error_code ec;
    if (std::filesystem::exists(path_, ec)) {
        std::ifstream f(path_, std::ios::binary);
        if (f) {
            data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
    }
    auto info = vk::make<VkPipelineCacheCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO);
    if (data.size() >= sizeof(std::uint32_t) * 2) {
        info.initialDataSize = data.size();
        info.pInitialData = data.data();
    }
    check(ctx_.api.vkCreatePipelineCache(ctx_.device, &info, nullptr, &cache_), "vkCreatePipelineCache");
}

PipelineCache::~PipelineCache() {
    if (cache_ != VK_NULL_HANDLE && ctx_.device != VK_NULL_HANDLE) {
        save();
        ctx_.api.vkDestroyPipelineCache(ctx_.device, cache_, nullptr);
    }
}

bool PipelineCache::save() const {
    if (cache_ == VK_NULL_HANDLE) return false;
    std::size_t size = 0;
    if (!check(ctx_.api.vkGetPipelineCacheData(ctx_.device, cache_, &size, nullptr), "vkGetPipelineCacheData")) return false;
    if (size == 0) return true;
    std::vector<std::uint8_t> data(size);
    if (!check(ctx_.api.vkGetPipelineCacheData(ctx_.device, cache_, &size, data.data()), "vkGetPipelineCacheData")) return false;
    std::error_code ec;
    std::filesystem::create_directories(path_.parent_path(), ec);
    std::ofstream f(path_, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(size));
    return static_cast<bool>(f);
}

// ---------------------------------------------------------------- DescriptorWriter

DescriptorWriter::DescriptorWriter(Context &ctx) : ctx_(ctx) {
    const VkDescriptorPoolSize sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16},
    };
    auto info = vk::make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    info.maxSets = 2;
    info.poolSizeCount = static_cast<std::uint32_t>(std::size(sizes));
    info.pPoolSizes = sizes;
    check(ctx_.api.vkCreateDescriptorPool(ctx_.device, &info, nullptr, &pool_), "vkCreateDescriptorPool");
}

DescriptorWriter::~DescriptorWriter() {
    if (pool_ != VK_NULL_HANDLE && ctx_.device != VK_NULL_HANDLE) {
        ctx_.api.vkDestroyDescriptorPool(ctx_.device, pool_, nullptr);
    }
}

void DescriptorWriter::reset(VkPipelineBindPoint point, VkPipelineLayout layout, VkDescriptorSetLayout set_layout) {
    point_ = point;
    layout_ = layout;
    set_layout_ = set_layout;
    pending_.clear();
}

void DescriptorWriter::write(std::uint32_t binding, VkDescriptorType type, const VkDescriptorImageInfo &image) {
    Written w{};
    w.binding = binding;
    w.type = type;
    w.image = image;
    w.is_image = true;
    pending_.push_back(w);
}

void DescriptorWriter::write(std::uint32_t binding, VkDescriptorType type, VkDescriptorBufferInfo buffer) {
    Written w{};
    w.binding = binding;
    w.type = type;
    w.buffer = buffer;
    pending_.push_back(w);
}

void DescriptorWriter::commit(VkCommandBuffer cmd, std::uint32_t set) {
    if (pending_.empty()) return;
    std::vector<VkDescriptorImageInfo> images;
    std::vector<VkDescriptorBufferInfo> buffers;
    images.reserve(pending_.size());
    buffers.reserve(pending_.size());
    for (const auto &w : pending_) {
        if (w.is_image) images.push_back(w.image);
        else buffers.push_back(w.buffer);
    }
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(pending_.size());
    std::size_t image_index = 0, buffer_index = 0;
    const bool push = ctx_.has_push_descriptor && ctx_.api.vkCmdPushDescriptorSetKHR != nullptr;
    for (const auto &w : pending_) {
        auto d = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        d.dstBinding = w.binding;
        d.descriptorCount = 1;
        d.descriptorType = w.type;
        if (w.is_image) d.pImageInfo = &images[image_index++];
        else d.pBufferInfo = &buffers[buffer_index++];
        writes.push_back(d);
    }

    if (push) {
        ctx_.api.vkCmdPushDescriptorSetKHR(cmd, point_, layout_, set, static_cast<std::uint32_t>(writes.size()), writes.data());
        pending_.clear();
        return;
    }

    if (set_ == VK_NULL_HANDLE) {
        auto alloc = vk::make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        alloc.descriptorPool = pool_;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &set_layout_;
        if (!check(ctx_.api.vkAllocateDescriptorSets(ctx_.device, &alloc, &set_), "vkAllocateDescriptorSets")) {
            pending_.clear();
            return;
        }
    }
    // Delta update: only rewrite bindings whose contents actually changed since the last commit.
    std::vector<VkWriteDescriptorSet> delta;
    for (std::size_t i = 0; i < pending_.size(); ++i) {
        const auto &w = pending_[i];
        const bool same = std::any_of(bound_.begin(), bound_.end(), [&](const Written &b) {
            if (b.binding != w.binding || b.type != w.type || b.is_image != w.is_image) return false;
            if (w.is_image) return b.image.imageView == w.image.imageView && b.image.sampler == w.image.sampler &&
                                   b.image.imageLayout == w.image.imageLayout;
            return b.buffer.buffer == w.buffer.buffer && b.buffer.offset == w.buffer.offset &&
                   b.buffer.range == w.buffer.range;
        });
        if (!same) {
            delta.push_back(writes[i]);
            delta.back().dstSet = set_;
        }
    }
    if (!delta.empty()) {
        ctx_.api.vkUpdateDescriptorSets(ctx_.device, static_cast<std::uint32_t>(delta.size()), delta.data(), 0, nullptr);
    }
    ctx_.api.vkCmdBindDescriptorSets(cmd, point_, layout_, set, 1, &set_, 0, nullptr);
    bound_ = pending_;
    pending_.clear();
}

} // namespace mhf::psp::vk
