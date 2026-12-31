// Offscreen smoke test for the Vulkan GE backend foundation (upload ring, frame sync, pipeline cache, descriptors).
// Exits 77 (CTest SKIP_RETURN_CODE) when no Vulkan 1.1 loader/device is available.

#include "vk_foundation.hpp"

#include "check.hpp"
#include "host/sdl_host.hpp"

#include <SDL3/SDL.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

constexpr int kSkipCode = 77;

} // namespace

int main() {
    mhf::host::SdlHost host;
    mhf::host::HostOptions options;
    options.title = "test_vk_foundation";
    options.hidden = true;
    options.scale = 1;
    options.vulkan = true;
    if (!host.open(options)) {
        std::printf("no window for Vulkan: skipped\n");
        return kSkipCode;
    }
    mhf::host::VulkanWindow window;
    if (!host.vulkan_window(window)) {
        std::printf("no Vulkan loader: skipped\n");
        return kSkipCode;
    }
    mhf::psp::vk::WindowHooks hooks;
    hooks.get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(window.get_instance_proc_addr);
    hooks.instance_extensions = window.instance_extensions;
    auto context = mhf::psp::vk::Context::create(hooks); // no surface -> offscreen device
    if (!context) {
        std::printf("no Vulkan 1.1 device: skipped\n");
        return kSkipCode;
    }
    const auto &api = context->api;
    auto caps = mhf::psp::vk::Capabilities::from(*context);
    MHF_CHECK(caps.api_version >= VK_API_VERSION_1_1);
    std::printf("capabilities: ASTC=%d FP16=%d pushDescriptor=%d updateTemplate=%d\n", caps.astc, caps.shader_fp16,
                caps.push_descriptor, caps.descriptor_update_template);

    // Upload ring: alignment, bounds, write and flush.
    mhf::psp::vk::UploadRing ring(*context, 64 * 1024);
    MHF_CHECK(ring.valid());
    const VkDeviceSize a = ring.allocate(1000, 256);
    MHF_CHECK(a == 0);
    const std::vector<std::uint8_t> bytes(1000, 0xA5);
    MHF_CHECK(ring.write(a, bytes.data(), bytes.size()));
    MHF_CHECK(ring.flush());
    const VkDeviceSize b = ring.allocate(64 * 1024, 256);
    MHF_CHECK(b == VK_WHOLE_SIZE);
    ring.reset();
    MHF_CHECK(ring.allocate(1000, 256) == 0);

    // Command pool/buffer for frame sync and descriptor commit.
    auto pool_info = mhf::psp::vk::make<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    pool_info.queueFamilyIndex = context->queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    MHF_CHECK(api.vkCreateCommandPool(context->device, &pool_info, nullptr, &pool) == VK_SUCCESS);
    auto cmd_info = mhf::psp::vk::make<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cmd_info.commandPool = pool;
    cmd_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_info.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    MHF_CHECK(api.vkAllocateCommandBuffers(context->device, &cmd_info, &cmd) == VK_SUCCESS);

    // Frame sync: three frames in flight, wrapping around and waiting on fences.
    mhf::psp::vk::FrameSync sync(*context);
    for (int i = 0; i < static_cast<int>(mhf::psp::vk::FrameSync::kFrames) + 1; ++i) {
        const std::uint32_t slot = sync.begin();
        auto begin = mhf::psp::vk::make<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        MHF_CHECK(api.vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
        MHF_CHECK(api.vkEndCommandBuffer(cmd) == VK_SUCCESS);
        MHF_CHECK(sync.submit(slot, cmd));
    }

    // Pipeline cache: save, reload and save again.
    const auto cache_path = std::filesystem::temp_directory_path() / "mhf_test_vk_pipeline_cache.bin";
    {
        mhf::psp::vk::PipelineCache cache(*context, cache_path);
        MHF_CHECK(cache.handle() != VK_NULL_HANDLE);
        MHF_CHECK(cache.save());
    }
    MHF_CHECK(std::filesystem::exists(cache_path));
    {
        mhf::psp::vk::PipelineCache cache(*context, cache_path);
        MHF_CHECK(cache.handle() != VK_NULL_HANDLE);
        MHF_CHECK(cache.save());
    }
    std::error_code ec;
    std::filesystem::remove(cache_path, ec);

    // Descriptor writer: one combined-image-sampler binding, committed through push or cached descriptor set.
    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binding.descriptorCount = 1;
    binding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    auto layout_info = mhf::psp::vk::make<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;
    if (caps.push_descriptor) layout_info.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    MHF_CHECK(api.vkCreateDescriptorSetLayout(context->device, &layout_info, nullptr, &set_layout) == VK_SUCCESS);
    auto pipe_info = mhf::psp::vk::make<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pipe_info.setLayoutCount = 1;
    pipe_info.pSetLayouts = &set_layout;
    VkPipelineLayout pipe_layout = VK_NULL_HANDLE;
    MHF_CHECK(api.vkCreatePipelineLayout(context->device, &pipe_info, nullptr, &pipe_layout) == VK_SUCCESS);

    VkSampler sampler = VK_NULL_HANDLE;
    auto sampler_info = mhf::psp::vk::make<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
    sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.minFilter = VK_FILTER_NEAREST;
    MHF_CHECK(api.vkCreateSampler(context->device, &sampler_info, nullptr, &sampler) == VK_SUCCESS);

    {
        mhf::psp::vk::DescriptorWriter writer(*context);
        auto begin = mhf::psp::vk::make<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        MHF_CHECK(api.vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);
        for (int i = 0; i < 2; ++i) {
            writer.reset(VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_layout, set_layout);
            VkDescriptorImageInfo image{};
            image.sampler = sampler;
            image.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            writer.write(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, image);
            writer.commit(cmd);
        }
        MHF_CHECK(api.vkEndCommandBuffer(cmd) == VK_SUCCESS);
        const std::uint32_t slot = sync.begin();
        MHF_CHECK(sync.submit(slot, cmd));
    }

    api.vkDestroySampler(context->device, sampler, nullptr);
    api.vkDestroyPipelineLayout(context->device, pipe_layout, nullptr);
    api.vkDestroyDescriptorSetLayout(context->device, set_layout, nullptr);
    api.vkFreeCommandBuffers(context->device, pool, 1, &cmd);
    api.vkDestroyCommandPool(context->device, pool, nullptr);
    context.reset();
    return mhf::test::finish("test_vk_foundation");
}
