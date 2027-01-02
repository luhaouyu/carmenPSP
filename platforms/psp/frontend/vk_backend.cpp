// Hardware Vulkan 1.1 drawing for the PSP GE (vk_backend.hpp).
//
// Modelled after the proven Android ARM64 Vulkan 1.1 architecture (3 frames in flight, per-frame 16 MB upload
// rings, persistent pipeline cache, dynamic stencil/blend-constant states, per-frame persistent descriptor caches
// with VK_KHR_push_descriptor fast path, batched GE render passes, and RAM-scaled LRU texture cache), combined
// with smoothed 60 FPS frame interpolation and pacing.

#include "vk_backend.hpp"

#include "frame_matching.hpp"
#include "ge.hpp"
#include "host/perf_hint.hpp"
#include "vk_foundation.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mhf::psp {

namespace {

#include "vk_shaders.inc"

// GE registers used for rasterization state (see platforms/psp/gpu/ge.cpp).
enum Reg : std::uint32_t {
    kVertexType = 0x12,
    kCullFaceEnable = 0x1D,
    kTextureMapEnable = 0x1E,
    kFogEnable = 0x1F,
    kAlphaBlendEnable = 0x21,
    kAlphaTestEnable = 0x22,
    kZTestEnable = 0x23,
    kStencilTestEnable = 0x24,
    kShadeMode = 0x50,
    kCull = 0x9B,
    kFramebufPtr = 0x9C,
    kFramebufWidth = 0x9D,
    kTexAddr0 = 0xA0,
    kTexBufWidth0 = 0xA8,
    kClutAddr = 0xB0,
    kClutAddrUpper = 0xB1,
    kTexSize0 = 0xB8,
    kTexMode = 0xC2,
    kTexFormat = 0xC3,
    kClutFormat = 0xC5,
    kTexFilter = 0xC6,
    kTexWrap = 0xC7,
    kTexFunc = 0xC9,
    kTexEnvColor = 0xCA,
    kFogColor = 0xCF,
    kFramebufPixFormat = 0xD2,
    kClearMode = 0xD3,
    kScissor1 = 0xD4,
    kScissor2 = 0xD5,
    kMinZ = 0xD6,
    kMaxZ = 0xD7,
    kAlphaTest = 0xDB,
    kStencilTest = 0xDC,
    kStencilOp = 0xDD,
    kZTest = 0xDE,
    kBlendMode = 0xDF,
    kBlendFixedA = 0xE0,
    kBlendFixedB = 0xE1,
    kZWriteDisable = 0xE7,
    kMaskRgb = 0xE8,
    kMaskAlpha = 0xE9,
    kViewportXScale = 0x42,
    kViewportYScale = 0x43,
    kViewportZScale = 0x44,
    kViewportXCenter = 0x45,
    kViewportYCenter = 0x46,
    kViewportZCenter = 0x47,
    kOffsetX = 0x4C,
    kOffsetY = 0x4D,
};

constexpr std::array<std::uint32_t, 40> kStateRegs = {
    kVertexType, kCullFaceEnable, kTextureMapEnable, kFogEnable, kAlphaBlendEnable, kAlphaTestEnable, kZTestEnable,
    kStencilTestEnable, kShadeMode, kCull, kFramebufPtr, kFramebufWidth, kTexAddr0, kTexBufWidth0, kClutAddr,
    kClutAddrUpper, kTexSize0, kTexMode, kTexFormat, kClutFormat, kTexFilter, kTexWrap, kTexFunc, kTexEnvColor,
    kFogColor, kFramebufPixFormat, kClearMode, kScissor1, kScissor2, kMinZ, kMaxZ, kAlphaTest, kStencilTest,
    kStencilOp, kZTest, kBlendMode, kBlendFixedA, kBlendFixedB, kZWriteDisable, kMaskRgb,
};

using DrawKey = std::array<std::uint32_t, kStateRegs.size() + 2>;

constexpr std::array<int, 256> kKeyIndex = [] {
    std::array<int, 256> index{};
    index.fill(-1);
    for (std::size_t i = 0; i < kStateRegs.size(); ++i) index[kStateRegs[i] & 0xFFu] = static_cast<int>(i);
    return index;
}();

constexpr std::size_t state_index(std::uint32_t reg) {
    for (std::size_t i = 0; i < kStateRegs.size(); ++i) {
        if (kStateRegs[i] == reg) return i;
    }
    return kStateRegs.size();
}

std::uint32_t key_reg(const DrawKey &key, std::uint32_t reg) {
    if (reg == kMaskAlpha) return key[kStateRegs.size() + 1];
    const int i = kKeyIndex[reg & 0xFFu];
    return i >= 0 ? key[static_cast<std::size_t>(i)] : 0u;
}

// Matches vk_shaders/draw.vert & draw.frag push constants (80 bytes, std430).
struct DrawPushConstants {
    float uv_xform[4]{1, 1, 0, 0};
    float env_clear[4]{0, 0, 0, 0};
    float fog_enable[4]{0, 0, 0, 0};
    float target_zrange[4]{480, 272, 0, 65535};
    std::uint32_t flags[4]{0, 1, 0, 0};
};
static_assert(sizeof(DrawPushConstants) == 80);

struct GpuVertex {
    float x, y, z, inv_w;
    float u, v;
    std::uint8_t color[4];
    std::uint8_t spec[4];
    float fog;
};
static_assert(sizeof(GpuVertex) == 36);

std::uint8_t to_byte(float v) { return static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f) + 0.5f); }

std::uint32_t expand(std::uint32_t v, int bits) {
    return bits == 5 ? (v << 3u) | (v >> 2u) : bits == 6 ? (v << 2u) | (v >> 4u) : (v << 4u) | v;
}

std::uint32_t framebuffer_pixel(const std::uint8_t *p, std::uint32_t format) {
    if (format == 3) {
        std::uint32_t c;
        std::memcpy(&c, p, 4);
        return c;
    }
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    std::uint32_t r, g, b, a;
    if (format == 0) {
        r = expand(v & 31u, 5);
        g = expand((v >> 5u) & 63u, 6);
        b = expand((v >> 11u) & 31u, 5);
        a = 255;
    } else if (format == 1) {
        r = expand(v & 31u, 5);
        g = expand((v >> 5u) & 31u, 5);
        b = expand((v >> 10u) & 31u, 5);
        a = (v & 0x8000u) ? 255u : 0u;
    } else {
        r = expand(v & 15u, 4);
        g = expand((v >> 4u) & 15u, 4);
        b = expand((v >> 8u) & 15u, 4);
        a = expand((v >> 12u) & 15u, 4);
    }
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

void pack_pixel(const std::uint8_t *p, std::uint32_t format, std::uint8_t *out) {
    if (format == 3) {
        std::memcpy(out, p, 4);
        return;
    }
    std::uint16_t v;
    if (format == 0) v = static_cast<std::uint16_t>((p[0] >> 3) | ((p[1] >> 2) << 5) | ((p[2] >> 3) << 11));
    else if (format == 1) v = static_cast<std::uint16_t>((p[0] >> 3) | ((p[1] >> 3) << 5) | ((p[2] >> 3) << 10) | ((p[3] >> 7) << 15));
    else v = static_cast<std::uint16_t>((p[0] >> 4) | ((p[1] >> 4) << 4) | ((p[2] >> 4) << 8) | ((p[3] >> 4) << 12));
    std::memcpy(out, &v, 2);
}

void unpack_rgb(std::uint32_t c, float out[3]) {
    out[0] = static_cast<float>(c & 0xFFu) / 255.0f;
    out[1] = static_cast<float>((c >> 8u) & 0xFFu) / 255.0f;
    out[2] = static_cast<float>((c >> 16u) & 0xFFu) / 255.0f;
}

std::uint64_t device_texture_budget_vk() {
    if (const char *e = std::getenv("MHF_TEXTURE_BUDGET_MB"); e != nullptr && e[0] != '\0') {
        const int mb = std::atoi(e);
        if (mb > 0) return static_cast<std::uint64_t>(mb) * (1ull << 20);
        if (mb == 0) return 0;
    }
    std::uint64_t mem_mb = 0;
    if (std::FILE *f = std::fopen("/proc/meminfo", "r")) {
        char name[64] = {};
        unsigned long long kb = 0;
        if (std::fscanf(f, "%63s %llu", name, &kb) == 2 && std::string_view(name) == "MemTotal:") mem_mb = kb / 1024;
        std::fclose(f);
    }
    if (mem_mb >= 12288) return 512ull << 20;
    if (mem_mb >= 8192) return 320ull << 20;
    if (mem_mb >= 6144) return 224ull << 20;
    return 128ull << 20;
}

VkBlendFactor vk_blend_factor(std::uint32_t f, bool source_side, std::uint32_t fixed, bool &uses_constant) {
    switch (f) {
    case 0: return source_side ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_SRC_COLOR;
    case 1: return source_side ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 2: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 3: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 4: return VK_BLEND_FACTOR_DST_ALPHA;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 6: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 7: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 8: return VK_BLEND_FACTOR_DST_ALPHA;
    case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    default:
        if ((fixed & 0xFFFFFFu) == 0xFFFFFFu) return VK_BLEND_FACTOR_ONE;
        if ((fixed & 0xFFFFFFu) == 0u) return VK_BLEND_FACTOR_ZERO;
        uses_constant = true;
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    }
}

void layout_masks(VkImageLayout layout, VkPipelineStageFlags &stage, VkAccessFlags &access) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_UNDEFINED:
        stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        access = 0;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        access = VK_ACCESS_TRANSFER_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        access = VK_ACCESS_TRANSFER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        access = VK_ACCESS_SHADER_READ_BIT;
        break;
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        break;
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        break;
    default:
        stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        break;
    }
}

// ---------------------------------------------------------------- frame interpolation types (shared design with gl_backend)

struct DrawSetup {
    DrawKey key{};
    std::uint64_t texture_id{}; // 0 = untextured; monotonic VkImg::id otherwise
    float uv_xform[4]{1, 1, 0, 0};
    std::uint8_t clear_stencil{};
    bool through{};
    bool cullable{}; // 3D triangle primitives (LIST/STRIP/FAN); never lines/points/sprites/2D
    float tex_width{1}, tex_height{1};
    std::uint32_t target{}; // VRAM offset
    bool self_sampled{};
    std::uint32_t layer{0xFFFFu};
    float wide[2]{1, 240};
    bool wide_clamp{};
    float overlay_stretch{1};
};

struct Camera {
    std::array<float, 12> view{};
    std::array<float, 16> proj{};
    std::array<float, 8> viewport{};
    bool operator==(const Camera &) const = default;
};
constexpr std::uint16_t kNoCamera = 0xFFFFu;

struct Origin {
    float x_world[3]{}, y_world[3]{};
    std::uint64_t x_key{}, y_key{};
    std::uint16_t camera{kNoCamera};
    bool sprite{};
    bool x_moved{}, y_moved{};
    float x_before[3]{}, y_before[3]{};
};

struct RawVertex {
    float world[3];
    float u, v;
    std::uint8_t color[4], spec[4];
    float fog;
};

struct RawTriangle {
    RawVertex v[3];
    std::uint32_t draw;
};

struct RawRun {
    std::uint32_t draw, count;
};

class KeyCounts {
public:
    void reset(std::size_t keys) {
        std::size_t capacity = 64;
        while (capacity < keys * 2) capacity <<= 1;
        slots_.assign(capacity, Slot{});
    }
    std::uint32_t &operator[](std::uint64_t key) {
        Slot &s = slots_[place(key)];
        s.key = key | (key == 0);
        return s.count;
    }
    [[nodiscard]] std::uint32_t count(std::uint64_t key) const { return slots_.empty() ? 0u : slots_[place(key)].count; }

private:
    struct Slot {
        std::uint64_t key{};
        std::uint32_t count{};
    };
    [[nodiscard]] std::size_t place(std::uint64_t key) const {
        key |= key == 0;
        const std::size_t mask = slots_.size() - 1;
        std::size_t i = static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> 20u) & mask;
        while (slots_[i].key != 0 && slots_[i].key != key) i = (i + 1) & mask;
        return i;
    }
    std::vector<Slot> slots_;
};

struct TapeEntry {
    DrawSetup setup;
    std::vector<GpuVertex> vertices;
    std::vector<Origin> origins;
    std::vector<RawTriangle> raw;
    std::vector<RawRun> runs;
    bool raw_complete = true;
    // carmenPSP GPU Hardware T&L replay indices into per-frame flat HwArena (zero heap alloc per draw).
    bool is_hw{false};
    bool hw_fast{false};
    std::uint32_t hw_draw_index{0xFFFFFFFFu};
    std::uint64_t hw_ubo_gen{0};
    std::uint32_t hw_vfirst{}, hw_vcount{}, hw_ifirst{}, hw_icount{}, hw_ubo_idx{};
};

struct HwArena {
    std::vector<gpu::HwVertex> verts;
    std::vector<std::uint32_t> indices;
    std::vector<gpu::HwUniforms> ubos;
    void clear() {
        verts.clear();
        indices.clear();
        ubos.clear();
    }
};

bool is_effect(const DrawKey &key) {
    return (key[state_index(kAlphaBlendEnable)] & 1u) != 0 && (key[state_index(kZWriteDisable)] & 1u) != 0;
}

bool clearing(const DrawSetup &s) { return (key_reg(s.key, kClearMode) & 1u) != 0; }

bool clears_screen(const std::vector<TapeEntry> &batches) {
    for (const TapeEntry &e : batches) {
        const std::uint32_t mode = key_reg(e.setup.key, kClearMode);
        if ((mode & 1u) != 0 && (mode & 0x100u) != 0) return true;
    }
    return false;
}

bool nearly_equal(float a, float b) { return std::fabs(a - b) <= 1e-3f * std::max(1.0f, std::fabs(a)); }

constexpr float kMaxMove = 96.0f;
constexpr float kMaxUvChange = 0.01f;
constexpr float kMaxRigidSkew = 0.5f;
constexpr std::size_t kMaxChangedSprites = 6;

enum class Move { Still, Blend, Refuse };

Move classify_triangle(const GpuVertex *before, const GpuVertex *now) {
    float dx[3], dy[3];
    bool still = true;
    for (int k = 0; k < 3; ++k) {
        dx[k] = now[k].x - before[k].x;
        dy[k] = now[k].y - before[k].y;
        if (std::fabs(now[k].u - before[k].u) > kMaxUvChange || std::fabs(now[k].v - before[k].v) > kMaxUvChange) {
            return Move::Refuse;
        }
        if (std::fabs(dx[k]) > kMaxMove || std::fabs(dy[k]) > kMaxMove) return Move::Refuse;
        still = still && std::fabs(dx[k]) < 0.01f && std::fabs(dy[k]) < 0.01f;
    }
    if (still) return Move::Still;
    for (int k = 1; k < 3; ++k) {
        if (std::fabs(dx[k] - dx[0]) > kMaxRigidSkew || std::fabs(dy[k] - dy[0]) > kMaxRigidSkew) return Move::Refuse;
    }
    return Move::Blend;
}

void blend_vertices(const std::vector<GpuVertex> &before, std::span<GpuVertex> out, float t) {
    for (std::size_t i = 0; i + 2 < out.size(); i += 3) {
        if (classify_triangle(&before[i], &out[i]) != Move::Blend) continue;
        for (std::size_t k = 0; k < 3; ++k) {
            out[i + k].x = before[i + k].x + (out[i + k].x - before[i + k].x) * t;
            out[i + k].y = before[i + k].y + (out[i + k].y - before[i + k].y) * t;
        }
    }
}

bool same_batch(const TapeEntry &a, const TapeEntry &b) {
    return a.setup.through == b.setup.through && a.setup.texture_id == b.setup.texture_id &&
           a.vertices.size() == b.vertices.size() && clearing(a.setup) == clearing(b.setup);
}

std::size_t analyze_2d(const std::vector<TapeEntry> &now, const std::vector<TapeEntry> &before, std::vector<int> &partner) {
    partner.assign(now.size(), -1);
    std::vector<bool> used(before.size(), false);
    std::size_t next = 0, changed = 0;
    for (std::size_t i = 0; i < now.size(); ++i) {
        const TapeEntry &e = now[i];
        if (!e.setup.through) continue;
        for (std::size_t look = 0; look < 4 && next + look < before.size(); ++look) {
            if (same_batch(e, before[next + look])) {
                partner[i] = static_cast<int>(next + look);
                used[next + look] = true;
                next += look + 1;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < now.size(); ++i) {
        const TapeEntry &e = now[i];
        if (!e.setup.through || clearing(e.setup) || e.setup.texture_id == 0) continue;
        if (partner[i] < 0) {
            changed += e.vertices.size() / 6;
            continue;
        }
        const TapeEntry &b = before[static_cast<std::size_t>(partner[i])];
        std::size_t refused = 0;
        for (std::size_t v = 0; v + 2 < e.vertices.size(); v += 3) {
            refused += classify_triangle(&b.vertices[v], &e.vertices[v]) == Move::Refuse ? 1u : 0u;
        }
        changed += (refused + 1) / 2;
    }
    for (std::size_t j = 0; j < before.size(); ++j) {
        const TapeEntry &b = before[j];
        if (!used[j] && b.setup.through && !clearing(b.setup) && b.setup.texture_id != 0) changed += b.vertices.size() / 6;
    }
    return changed;
}

const Camera *continued_camera(const Camera &now, const std::vector<Camera> &before) {
    const Camera *best = nullptr;
    float best_distance = 0;
    for (const Camera &c : before) {
        bool same_lens = true;
        for (std::size_t i = 0; i < c.proj.size() && same_lens; ++i) same_lens = nearly_equal(now.proj[i], c.proj[i]);
        for (std::size_t i = 0; i < c.viewport.size() && same_lens; ++i) same_lens = nearly_equal(now.viewport[i], c.viewport[i]);
        if (!same_lens) continue;
        float turn = 0, distance = 0;
        for (std::size_t i = 0; i < 12; ++i) {
            const float d = std::fabs(now.view[i] - c.view[i]);
            if (i < 9) turn += d;
            distance += d;
        }
        if (turn > 0.75f) continue;
        if (best == nullptr || distance < best_distance) {
            best = &c;
            best_distance = distance;
        }
    }
    return best;
}

Camera between(const Camera &a, const Camera &b, float t) {
    Camera c = b;
    for (std::size_t i = 0; i < c.view.size(); ++i) c.view[i] = a.view[i] + (b.view[i] - a.view[i]) * t;
    for (std::size_t i = 0; i < c.proj.size(); ++i) c.proj[i] = a.proj[i] + (b.proj[i] - a.proj[i]) * t;
    return c;
}

bool project(const Camera &c, const float p[3], float out[4]) {
    float view[3];
    for (std::size_t i = 0; i < 3; ++i) {
        view[i] = p[0] * c.view[i] + p[1] * c.view[3 + i] + p[2] * c.view[6 + i] + c.view[9 + i];
    }
    float clip[4];
    for (std::size_t i = 0; i < 4; ++i) {
        clip[i] = view[0] * c.proj[i] + view[1] * c.proj[4 + i] + view[2] * c.proj[8 + i] + c.proj[12 + i];
    }
    if (!(clip[3] > 0.0f) || !(clip[2] > -clip[3])) return false;
    const float inv_w = 1.0f / clip[3];
    out[0] = clip[0] * inv_w * c.viewport[0] + c.viewport[3] - c.viewport[6];
    out[1] = clip[1] * inv_w * c.viewport[1] + c.viewport[4] - c.viewport[7];
    out[2] = clip[2] * inv_w * c.viewport[2] + c.viewport[5];
    out[3] = inv_w;
    return std::isfinite(out[0]) && std::isfinite(out[1]);
}

bool place_point(const float world[3], const float *was, const Camera &camera, float t, float out[4]) {
    if (!project(camera, world, out)) return false;
    if (was == nullptr) return true;
    const float moved[3] = {was[0] + (world[0] - was[0]) * t, was[1] + (world[1] - was[1]) * t,
                            was[2] + (world[2] - was[2]) * t};
    float s[4];
    if (project(camera, moved, s) && std::fabs(s[0] - out[0]) <= kMaxMove && std::fabs(s[1] - out[1]) <= kMaxMove) {
        std::copy(s, s + 4, out);
    }
    return true;
}

void unpair_jumping_particles(std::vector<Origin> &origins) {
    for (const Origin &o : origins) {
        if (o.sprite) return;
    }
    const std::size_t count = origins.size() / 3;
    if (count == 0) return;
    const auto distance = [](const float *a, const float *b) {
        const float dx = a[0] - b[0], dy = a[1] - b[1], dz = a[2] - b[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };
    std::vector<bool> jumped(count, false);
    bool any = false;
    for (std::size_t t = 0; t < count; ++t) {
        const Origin *p = &origins[t * 3];
        if (!p[0].x_moved || !p[1].x_moved || !p[2].x_moved) continue;
        const float size = std::max({distance(p[0].x_world, p[1].x_world), distance(p[1].x_world, p[2].x_world),
                                     distance(p[0].x_world, p[2].x_world)});
        const float jump = std::max({distance(p[0].x_world, p[0].x_before), distance(p[1].x_world, p[1].x_before),
                                     distance(p[2].x_world, p[2].x_before)});
        jumped[t] = jump > 2.0f * size;
        any = any || jumped[t];
    }
    if (!any) return;
    std::vector<std::size_t> parent(count);
    for (std::size_t i = 0; i < count; ++i) parent[i] = i;
    const auto root = [&](std::size_t i) {
        while (parent[i] != i) i = parent[i] = parent[parent[i]];
        return i;
    };
    std::unordered_map<std::uint64_t, std::size_t> owner;
    owner.reserve(origins.size());
    for (std::size_t i = 0; i < origins.size(); ++i) {
        if (origins[i].x_key == 0) continue;
        const auto [it, fresh] = owner.emplace(origins[i].x_key, i / 3);
        if (!fresh) parent[root(i / 3)] = root(it->second);
    }
    std::vector<bool> piece_jumped(count, false);
    for (std::size_t t = 0; t < count; ++t) {
        if (jumped[t]) piece_jumped[root(t)] = true;
    }
    for (std::size_t t = 0; t < count; ++t) {
        if (!piece_jumped[root(t)]) continue;
        for (std::size_t a = t * 3; a < t * 3 + 3; ++a) origins[a].x_moved = origins[a].y_moved = false;
    }
}

// Worker pool on efficiency cores for parallel vertex interpolation.
class Crew {
public:
    Crew() = default;
    Crew(const Crew &) = delete;
    Crew &operator=(const Crew &) = delete;
    ~Crew() {
        {
            std::lock_guard lock(mutex_);
            quit_ = true;
        }
        wake_.notify_all();
        for (std::thread &t : threads_) t.join();
    }

    void run(std::size_t count, std::size_t grain, const std::function<void(std::size_t, std::size_t)> &work) {
        const unsigned cores = std::thread::hardware_concurrency();
        if (count <= grain || cores < 3) {
            if (count > 0) work(0, count);
            return;
        }
        {
            std::lock_guard lock(mutex_);
            if (threads_.empty()) {
                for (unsigned k = 1; k < std::min(4u, cores - 1u); ++k) threads_.emplace_back([this] { help(); });
            }
            work_ = &work;
            count_ = count;
            grain_ = grain;
            next_.store(0, std::memory_order_relaxed);
            ++job_;
        }
        wake_.notify_all();
        take(work, count, grain);
        std::unique_lock lock(mutex_);
        work_ = nullptr;
        done_.wait(lock, [this] { return busy_ == 0; });
    }

private:
    void take(const std::function<void(std::size_t, std::size_t)> &work, std::size_t count, std::size_t grain) {
        for (;;) {
            const std::size_t from = next_.fetch_add(grain, std::memory_order_relaxed);
            if (from >= count) return;
            work(from, std::min(count, from + grain));
        }
    }
    void help() {
        host::perf_thread(false);
        std::uint64_t last = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            wake_.wait(lock, [&] { return quit_ || (work_ != nullptr && job_ != last); });
            if (quit_) return;
            last = job_;
            const auto *work = work_;
            const std::size_t count = count_, grain = grain_;
            ++busy_;
            lock.unlock();
            take(*work, count, grain);
            lock.lock();
            if (--busy_ == 0 && work_ == nullptr) done_.notify_one();
        }
    }
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_, done_;
    const std::function<void(std::size_t, std::size_t)> *work_{};
    std::size_t count_{}, grain_{};
    std::atomic<std::size_t> next_{0};
    std::uint64_t job_{};
    unsigned busy_{};
    bool quit_{};
};

// ---------------------------------------------------------------- Vulkan GE Backend

constexpr int kFrames = 3;
constexpr VkDeviceSize kUploadSize = 16ull << 20; // 16 MB per frame slot (48 MB total)
constexpr std::uint32_t kSetsPerPool = 1024;
constexpr std::size_t kPendingVertices = 65536;
constexpr std::size_t kPalettesKept = 8;

class VkBackend final : public gpu::Backend {
public:
    VkBackend(vk::Context &context, vk::Presenter &presenter, int scale, psprecomp::GuestMemory &memory,
              TextureFilter texture_filter, OverlayImage *overlay, int factor, LiveSettings *live,
              std::filesystem::path pipeline_cache_path)
        : c_(context), api_(context.api), dev_(context.device), presenter_(presenter),
          scale_(std::clamp(scale, 1, 6)), memory_(memory), live_(live != nullptr ? live : &own_live_),
          overlay_(overlay), factor_(std::clamp(factor, 1, 6)), interpolate_(factor_ > 1),
          pipeline_cache_path_(std::move(pipeline_cache_path)),
          mid_list_most_(factor_) {
        if (live == nullptr) own_live_.texture_filter = texture_filter;
        batch_.reserve(1024);
        pending_vertices_.reserve(4096);
        pending_hw_arena_.verts.reserve(8192);
        pending_hw_arena_.indices.reserve(16384);
        pending_hw_arena_.ubos.reserve(64);
    }

    ~VkBackend() override { shutdown(); }

    bool init();

    // ---- gpu::Backend interface

    void triangle(const gpu::Ge &ge, const gpu::Vertex &a, const gpu::Vertex &b, const gpu::Vertex &c) override {
        prepare(ge);
        if (!through_ && !(a.has_world && b.has_world && c.has_world)) raw_incomplete();
        const bool flat = (ge.reg(kShadeMode) & 1u) == 0;
        push(a, flat ? &c : nullptr);
        push(b, flat ? &c : nullptr);
        push(c, nullptr);
        if (needs_origins()) {
            const std::uint16_t camera = a.has_world && b.has_world && c.has_world ? camera_for(ge) : kNoCamera;
            record_origin(a, a, camera, false);
            record_origin(b, b, camera, false);
            record_origin(c, c, camera, false);
        }
    }

    void draw_started(const gpu::DrawInfo &draw) override {
        ++draw_serial_;
        const bool prim_cullable = !draw.clear && !draw.through &&
                                   (draw.primitive == 3u || draw.primitive == 4u || draw.primitive == 5u);
        if (draw.layer != draw_layer_ || prim_cullable != draw_cullable_) {
            draw_batch();
            if (prim_cullable != draw_cullable_) have_state_ = false;
        }
        draw_layer_ = draw.layer;
        draw_cullable_ = prim_cullable;
        if (!interpolate_) return;
        draw_use_ = ++draw_uses_[draw.vertex_address];
        recording_.push_back(interpolation::summarize(draw));
        recording_viewports_.push_back(draw.viewport);
    }

    [[nodiscard]] bool supports_hw_tl() const noexcept override {
        return hw_tl_enabled_ && draw_hw_vs_ != VK_NULL_HANDLE;
    }

    [[nodiscard]] float perspective_scale_x(std::uint32_t target) const noexcept override {
        return (shown_target(target) && frame_stretch_ > 1.0f) ? (1.0f / frame_stretch_) : 1.0f;
    }

    void draw_hw(const gpu::Ge &ge, const gpu::HwUniforms &ubo, std::uint64_t ubo_gen, bool continuation,
                 const gpu::HwVertex *verts, std::size_t vert_count, const std::uint32_t *indices,
                 std::size_t index_count, const float world_centroid[3], std::uint32_t centroid_weight) override {
        if (vert_count == 0u || indices == nullptr || index_count == 0u) return;
        if (!batch_.empty() || !raw_batch_.empty()) draw_batch();
        // Fast continuation: skip 40-register DrawKey copy in prepare(ge) when GE guarantees zero state changes!
        if (!continuation || !have_state_) {
            prepare(ge);
            setup_.layer = draw_layer_;
        }
        if (shown_target(setup_.target) && (key_reg(setup_.key, kClearMode) & 1u) == 0u) {
            frame_has_3d_ = true;
        }
        // Select ultra-light draw_hw_fast.vert when 0 bones, unlit, and standard UV (max Mali-G57 occupancy).
        const bool is_fast_vs = (ubo.hw_flags[0] == 0u) && ((ubo.hw_flags[1] & (1u | (3u << 8u))) == 0u);

        // Single-buffer zero-duplicate HW T&L path:
        // When interpolate_ is active, write vertices/indices/UBOs ONCE into tape_hw_ and let submit_pending()
        // upload directly from tape_hw_[pending_hw_*start_..] — cuts CPU vertex/index copies in HALF!
        HwArena &arena = interpolate_ ? tape_hw_ : pending_hw_arena_;
        const bool merge_pending =
            !pending_.empty() && pending_.back().is_hw &&
            (continuation ||
             (pending_.back().hw_ubo_gen == ubo_gen &&
              pending_.back().setup.target == setup_.target &&
              pending_.back().setup.texture_id == setup_.texture_id &&
              pending_.back().setup.cullable == setup_.cullable &&
              pending_.back().setup.key == setup_.key));

        if (merge_pending) {
            ++frame_hw_merged_;
            PendingDraw &pd = pending_.back();
            const std::uint32_t vbase = pd.hw_vcount;
            arena.verts.insert(arena.verts.end(), verts, verts + vert_count);
            frame_hw_verts_ += static_cast<std::uint32_t>(vert_count);
            const std::size_t old_isize = arena.indices.size();
            arena.indices.resize(old_isize + index_count);
            std::uint32_t *dst_i = arena.indices.data() + old_isize;
            for (std::size_t k = 0; k < index_count; ++k) dst_i[k] = indices[k] + vbase;
            pd.hw_vcount += static_cast<std::uint32_t>(vert_count);
            pd.hw_icount += static_cast<std::uint32_t>(index_count);
            if (interpolate_ && !tape_.empty() && tape_.back().is_hw) {
                TapeEntry &te = tape_.back();
                te.hw_vcount += static_cast<std::uint32_t>(vert_count);
                te.hw_icount += static_cast<std::uint32_t>(index_count);
                if (centroid_weight > 0u && te.hw_draw_index < recording_.size()) {
                    interpolation::DrawSummary &summary = recording_[te.hw_draw_index];
                    summary.world_sum[0] += world_centroid[0];
                    summary.world_sum[1] += world_centroid[1];
                    summary.world_sum[2] += world_centroid[2];
                    summary.world_points += centroid_weight;
                }
            }
        } else {
            if (interpolate_ && tape_.size() >= 20000) {
                submit_pending();
                tape_.clear();
                tape_hw_.clear();
                pending_hw_vstart_ = pending_hw_istart_ = pending_hw_ustart_ = 0;
                touched_.insert(~0u);
            }
            const std::uint32_t vfirst = static_cast<std::uint32_t>(arena.verts.size());
            const std::uint32_t ifirst = static_cast<std::uint32_t>(arena.indices.size());
            const std::uint32_t ubo_idx = static_cast<std::uint32_t>(arena.ubos.size());
            arena.verts.insert(arena.verts.end(), verts, verts + vert_count);
            frame_hw_verts_ += static_cast<std::uint32_t>(vert_count);
            arena.indices.insert(arena.indices.end(), indices, indices + index_count);
            arena.ubos.push_back(ubo);

            if (interpolate_) {
                std::uint32_t draw_idx = 0xFFFFFFFFu;
                if (!recording_.empty()) {
                    draw_idx = static_cast<std::uint32_t>(recording_.size() - 1u);
                    interpolation::DrawSummary &summary = recording_.back();
                    if (centroid_weight > 0u) {
                        summary.world_sum[0] += world_centroid[0];
                        summary.world_sum[1] += world_centroid[1];
                        summary.world_sum[2] += world_centroid[2];
                        summary.world_points += centroid_weight;
                    }
                }
                TapeEntry te{};
                te.setup = setup_;
                te.is_hw = true;
                te.hw_fast = is_fast_vs;
                te.hw_draw_index = draw_idx;
                te.hw_ubo_gen = ubo_gen;
                te.hw_vfirst = vfirst;
                te.hw_vcount = static_cast<std::uint32_t>(vert_count);
                te.hw_ifirst = ifirst;
                te.hw_icount = static_cast<std::uint32_t>(index_count);
                te.hw_ubo_idx = ubo_idx;
                tape_.push_back(std::move(te));
            }

            ++frame_hw_draws_;
            if (is_fast_vs) ++frame_hw_fast_;
            PendingDraw pd{};
            pd.setup = setup_;
            pd.is_hw = true;
            pd.hw_fast = is_fast_vs;
            pd.hw_ubo_gen = ubo_gen;
            pd.hw_vfirst = vfirst - static_cast<std::uint32_t>(pending_hw_vstart_);
            pd.hw_vcount = static_cast<std::uint32_t>(vert_count);
            pd.hw_ifirst = ifirst - static_cast<std::uint32_t>(pending_hw_istart_);
            pd.hw_icount = static_cast<std::uint32_t>(index_count);
            pd.hw_ubo_idx = ubo_idx - static_cast<std::uint32_t>(pending_hw_ustart_);
            pending_.push_back(pd);
        }
        if ((arena.verts.size() - pending_hw_vstart_) >= 65536u ||
            (arena.ubos.size() - pending_hw_ustart_) >= 2048u) {
            submit_pending();
        }
    }

    void triangle_unclipped(const gpu::Ge &ge, const gpu::Vertex &a, const gpu::Vertex &b, const gpu::Vertex &c) override {
        if (!interpolate_ || !v2_enabled_ || recording_.empty()) return;
        prepare(ge);
        if (!a.has_world || !b.has_world || !c.has_world) {
            raw_incomplete();
            return;
        }
        const bool flat = (ge.reg(kShadeMode) & 1u) == 0;
        RawTriangle t;
        t.draw = static_cast<std::uint32_t>(recording_.size() - 1);
        {
            interpolation::DrawSummary &summary = recording_.back();
            for (const gpu::Vertex *v : {&a, &b, &c}) {
                for (int k = 0; k < 3; ++k) summary.world_sum[static_cast<std::size_t>(k)] += v->world[k];
            }
            summary.world_points += 3u;
        }
        const gpu::Vertex *in[3] = {&a, &b, &c};
        for (int i = 0; i < 3; ++i) {
            const gpu::Vertex &v = *in[i];
            const gpu::Vertex &col = flat ? c : v;
            RawVertex &r = t.v[i];
            std::copy(v.world, v.world + 3, r.world);
            r.u = v.u;
            r.v = v.v;
            r.color[0] = to_byte(col.r);
            r.color[1] = to_byte(col.g);
            r.color[2] = to_byte(col.b);
            r.color[3] = to_byte(col.a);
            r.spec[0] = to_byte(col.sr);
            r.spec[1] = to_byte(col.sg);
            r.spec[2] = to_byte(col.sb);
            r.spec[3] = 0;
            r.fog = v.fog;
        }
        raw_batch_.push_back(t);
        if (raw_runs_.empty() || raw_runs_.back().draw != t.draw) raw_runs_.push_back({t.draw, 0u});
        ++raw_runs_.back().count;
    }

    void sprite(const gpu::Ge &ge, const gpu::Vertex &a, const gpu::Vertex &b) override {
        prepare(ge);
        if (!through_) raw_incomplete();
        gpu::Vertex tl = b, tr = b, bl = b, br = b;
        tl.x = a.x; tl.y = a.y; tl.u = a.u; tl.v = a.v;
        tr.x = b.x; tr.y = a.y; tr.u = b.u; tr.v = a.v;
        bl.x = a.x; bl.y = b.y; bl.u = a.u; bl.v = b.v;
        if (through_ && ((a.x < b.x && a.y > b.y) || (a.x > b.x && a.y < b.y))) {
            std::swap(tr.u, bl.u);
            std::swap(tr.v, bl.v);
        }
        for (gpu::Vertex *v : {&tl, &tr, &bl, &br}) v->w = 1.0f;
        push(tl, nullptr);
        push(tr, nullptr);
        push(bl, nullptr);
        push(tr, nullptr);
        push(br, nullptr);
        push(bl, nullptr);
        if (needs_origins()) {
            const std::uint16_t camera = a.has_world && b.has_world ? camera_for(ge) : kNoCamera;
            record_origin(a, a, camera, true);
            record_origin(b, a, camera, true);
            record_origin(a, b, camera, true);
            record_origin(b, a, camera, true);
            record_origin(b, b, camera, true);
            record_origin(a, b, camera, true);
        }
    }

    void block_transfer(std::uint32_t src, std::uint32_t src_stride, std::uint32_t sx, std::uint32_t sy,
                        std::uint32_t dst, std::uint32_t dst_stride, std::uint32_t dx, std::uint32_t dy,
                        std::uint32_t width, std::uint32_t height, std::uint32_t bpp) override;

    void flush() override { draw_batch(); }

    void present(std::uint32_t address, std::uint32_t stride, std::uint32_t pixel_format) override;

    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> next_wakeup() const override {
        if (pacing_.active) return pacing_.next_due;
        if (overlay_ != nullptr) {
            std::lock_guard lock(overlay_->mutex);
            if (overlay_->continuous) return last_show_ + std::chrono::milliseconds(16);
        }
        return std::nullopt;
    }

    void tick() override;
    void waited(std::chrono::steady_clock::duration time) override { spare_ += time; }
    [[nodiscard]] std::chrono::steady_clock::duration tick_time() const override { return mid_list_time_; }

private:
    // ---- Vulkan primitives

    struct VkImg {
        VkImage image{};
        VkDeviceMemory mem{};
        VkImageView view{};
        VkImageLayout layout{VK_IMAGE_LAYOUT_UNDEFINED};
        VkFormat format{VK_FORMAT_R8G8B8A8_UNORM};
        std::uint32_t w{}, h{};
        VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
        VkDeviceSize bytes{};
        std::uint64_t id{};
    };

    struct VkBuf {
        VkBuffer buf{};
        VkDeviceMemory mem{};
        void *mapped{};
        VkDeviceSize size{};
    };

    struct RenderTarget {
        std::uint32_t address{};
        std::uint32_t stride{};
        std::uint32_t width{}, height{};
        std::uint32_t format{};
        VkImg color;
        VkImg depth;
        VkFramebuffer fb{};
        std::uint64_t last_draw{};
        std::uint64_t last_use{};
        std::uint64_t copied{};
        [[nodiscard]] std::uint32_t bytes_per_pixel() const { return format == 3 ? 4u : 2u; }
        [[nodiscard]] std::uint32_t end() const { return address + stride * height * bytes_per_pixel(); }
    };

    struct CachedTexture {
        VkImg img;
        std::uint64_t hash{};
        std::uint64_t texels{};
        std::uint64_t checked_frame{~0ull};
        std::uint64_t checked_clut{~0ull};
        std::uint64_t last_use{};
        std::uint32_t width{}, height{};
        std::uint32_t stable_frames{};
        std::uint64_t bytes{};
    };

    struct RetiredImage {
        VkImage image{};
        VkImageView view{};
        VkDeviceMemory mem{};
    };

    struct FrameSlot {
        VkCommandPool cmd_pool{};
        VkCommandBuffer cmd{};
        VkFence fence{};
        VkSemaphore acquire{};
        VkBuf upload;
        VkDeviceSize upload_used{};
        bool recording{};
        bool submitted{};

        // Per-frame descriptor pool + persistent (image_id, sampler_idx) -> VkDescriptorSet cache (fallback when no push descriptors).
        std::vector<VkDescriptorPool> draw_pools;
        std::size_t draw_pool_at{};
        std::unordered_map<std::uint64_t, VkDescriptorSet> draw_sets;
        std::uint64_t view_gen{};

        // Pre-allocated descriptor sets for vk::Presenter (game image + optional overlay) and GPU HW T&L dynamic UBO.
        VkDescriptorSet present_set{};
        VkDescriptorSet overlay_set{};
        VkDescriptorSet hw_ubo_set{};

        // Deferred destruction lists freed once this frame's fence completes.
        std::vector<RetiredImage> retire_images;
        std::vector<VkFramebuffer> retire_fbs;
        std::vector<VkBuf> retire_bufs;
    };

    struct Alloc {
        VkBuffer buf{};
        VkDeviceSize off{};
        std::uint8_t *cpu{};
    };

    struct PendingDraw {
        DrawSetup setup;
        std::uint32_t first{}, count{};
        std::uint64_t hw_ubo_gen{0};
        std::uint32_t hw_vfirst{}, hw_vcount{};
        std::uint32_t hw_ifirst{}, hw_icount{};
        std::uint32_t hw_ubo_idx{};
        bool is_hw{false};
        bool hw_fast{false};
    };

    // ---- Vulkan helpers

    void shutdown();
    FrameSlot &cur() { return frames_[frame_slot_]; }
    VkCommandBuffer cb() {
        ensure_recording();
        return cur().cmd;
    }
    void ensure_recording();
    void reset_slot(FrameSlot &f);
    void flush_retire(FrameSlot &f);
    void retire_image(VkImg &im);
    void retire_fb(VkFramebuffer &fb);
    void retire_target(RenderTarget &rt);
    void register_image(VkImg &im);
    void unregister_image(VkImg &im);
    VkImg *find_image(std::uint64_t id);

    bool create_buffer(VkBuf &out, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible, bool cached = false);
    void destroy_buffer(VkBuf &b);
    bool create_image(VkImg &out, VkFormat format, std::uint32_t w, std::uint32_t h, VkImageUsageFlags usage,
                      VkImageAspectFlags aspect);
    bool create_framebuffer(RenderTarget &rt);
    Alloc alloc_upload(VkDeviceSize bytes, VkDeviceSize alignment = 16);
    void transition(VkImg &im, VkImageLayout to);
    void begin_render_pass(RenderTarget &rt);
    void end_render_pass();
    bool submit_frame(bool wait_idle, bool present, std::uint32_t swap_index = 0);

    // Pipelines & descriptors
    std::uint64_t make_pipeline_key(const DrawSetup &setup, float blend_constants[4], std::uint32_t &stencil_ref,
                                    std::uint32_t &stencil_cmp_mask, std::uint32_t &stencil_write_mask) const;
    VkPipeline get_pipeline(std::uint64_t key);
    void bind_draw_texture(VkCommandBuffer cmd, VkImg &img, int sampler_idx, VkPipelineLayout layout);
    VkSampler sampler_for(bool linear, bool clamp_s, bool clamp_t) const {
        return samplers_[(linear ? 4 : 0) | (clamp_s ? 2 : 0) | (clamp_t ? 1 : 0)];
    }

    // GE targets, textures, state, batching
    void allocate_target(RenderTarget &rt, std::uint32_t height);
    RenderTarget &target_for(std::uint32_t address, std::uint32_t stride, std::uint32_t format, std::uint32_t needed_height);
    RenderTarget *find_target(std::uint32_t vram_offset, bool drawn_only);
    std::uint64_t texture_for(const gpu::Ge &ge, float uv_xform[4]);
    void keep_palette(std::uint64_t texture, std::uint64_t key);
    void enforce_texture_budget();
    void apply_state(const gpu::Ge &ge);
    void draw_batch();
    void submit_pending();
    void emit_draw(VkCommandBuffer cmd, const DrawSetup &setup, RenderTarget &rt, VkBuffer vb, VkDeviceSize vb_off,
                   std::uint32_t first, std::uint32_t count);
    void emit_hw_draw(VkCommandBuffer cmd, const DrawSetup &setup, RenderTarget &rt, VkBuffer vb, VkDeviceSize vb_off,
                      std::uint32_t vfirst, std::uint32_t vcount, VkBuffer ib, VkDeviceSize ib_off,
                      std::uint32_t ifirst, std::uint32_t icount, std::uint32_t ubo_dyn_off, bool hw_fast);
    void update_stretch();
    void apply_live_scale();
    void apply_live_fps();

    // Transfers & presentation
    void upload_rect(RenderTarget &rt, std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h);
    void copy_to_ram(RenderTarget &from, std::uint32_t src, std::uint32_t sx, std::uint32_t sy, std::uint32_t dst,
                     std::uint32_t dst_stride, std::uint32_t dx, std::uint32_t dy, std::uint32_t width,
                     std::uint32_t height);
    void copy_shown_to_vram(RenderTarget *shown);
    void update_overlay_image(bool &visible, float &aspect, float &alpha);
    void show_image(VkImg *img, float uv_max_x, float uv_max_y, bool interpolated = false);
    void finish_flip();

    // Frame interpolation & pacing
    void prepare(const gpu::Ge &ge) {
        if (have_state_ && prepared_serial_ == draw_serial_) return;
        prepared_serial_ = draw_serial_;
        DrawKey key{};
        for (std::size_t i = 0; i < kStateRegs.size(); ++i) key[i] = ge.reg(kStateRegs[i]);
        key[kStateRegs.size()] = static_cast<std::uint32_t>(ge.clut_generation());
        key[kStateRegs.size() + 1] = ge.reg(kMaskAlpha);
        if (have_state_ && key == state_key_) return;
        draw_batch();
        if (pacing_.active && mid_list_ < mid_list_most_) tick_mid_list();
        state_key_ = key;
        apply_state(ge);
        have_state_ = true;
    }

    void push(const gpu::Vertex &v, const gpu::Vertex *color_from) {
        const gpu::Vertex &c = color_from != nullptr ? *color_from : v;
        GpuVertex g{};
        g.x = v.x;
        g.y = v.y;
        g.z = v.z;
        g.inv_w = through_ ? 1.0f : (v.w > 0.0f ? v.w : 1.0f);
        g.u = through_ ? v.u / tex_width_ : v.u;
        g.v = through_ ? v.v / tex_height_ : v.v;
        g.color[0] = to_byte(c.r);
        g.color[1] = to_byte(c.g);
        g.color[2] = to_byte(c.b);
        g.color[3] = to_byte(c.a);
        g.spec[0] = to_byte(c.sr);
        g.spec[1] = to_byte(c.sg);
        g.spec[2] = to_byte(c.sb);
        g.spec[3] = 0;
        g.fog = v.fog;
        if (batch_.empty()) batch_layer_ = draw_layer_;
        batch_.push_back(g);
    }

    std::uint16_t camera_for(const gpu::Ge &ge) {
        if (camera_ != kNoCamera && camera_generation_ == ge.camera_generation()) return camera_;
        camera_generation_ = ge.camera_generation();
        Camera c;
        std::copy(ge.view_matrix().m.begin(), ge.view_matrix().m.end(), c.view.begin());
        std::copy(ge.proj_matrix().m.begin(), ge.proj_matrix().m.end(), c.proj.begin());
        c.viewport = {gpu::float24(ge.reg(kViewportXScale)), gpu::float24(ge.reg(kViewportYScale)),
                      gpu::float24(ge.reg(kViewportZScale)), gpu::float24(ge.reg(kViewportXCenter)),
                      gpu::float24(ge.reg(kViewportYCenter)), gpu::float24(ge.reg(kViewportZCenter)),
                      static_cast<float>(ge.reg(kOffsetX) & 0xFFFFu) / 16.0f,
                      static_cast<float>(ge.reg(kOffsetY) & 0xFFFFu) / 16.0f};
        if (camera_ < cameras_.size() && cameras_[camera_] == c) return camera_;
        for (std::size_t i = 0; i < cameras_.size(); ++i) {
            if (cameras_[i] == c) return camera_ = static_cast<std::uint16_t>(i);
        }
        if (cameras_.size() >= kNoCamera) return kNoCamera;
        cameras_.push_back(c);
        return camera_ = static_cast<std::uint16_t>(cameras_.size() - 1);
    }

    [[nodiscard]] std::uint64_t key_of(const gpu::Vertex &v) const {
        return v.source == 0 ? 0 : (static_cast<std::uint64_t>(draw_use_) << 32u) | v.source;
    }

    void record_origin(const gpu::Vertex &x_from, const gpu::Vertex &y_from, std::uint16_t camera, bool sprite) {
        Origin o;
        std::copy(x_from.world, x_from.world + 3, o.x_world);
        std::copy(y_from.world, y_from.world + 3, o.y_world);
        o.x_key = key_of(x_from);
        o.y_key = key_of(y_from);
        o.camera = camera;
        o.sprite = sprite;
        batch_origins_.push_back(o);
    }

    bool needs_origins() const { return interpolate_ && (!v2_enabled_ || through_ || !raw_complete_); }
    void raw_incomplete() {
        if (!raw_complete_) return;
        raw_complete_ = false;
        if (interpolate_ && v2_enabled_) batch_origins_.resize(batch_.size());
    }

    void match_v2(std::uint32_t shown);
    void prepare_v2(const std::vector<TapeEntry> &now, const std::vector<TapeEntry> &before);
    void prepare_v2_draw(std::uint32_t n);
    [[nodiscard]] bool same_points(std::size_t old_first, std::size_t new_first,
                                   const interpolation::Matrix &back, const interpolation::Matrix &back_old,
                                   std::size_t count) const;
    void place_v2(std::size_t batch, const TapeEntry &entry, std::size_t from, std::size_t to,
                  std::vector<GpuVertex> &out) const;
    void place_again(const TapeEntry &entry, const std::vector<Camera> &cameras, std::span<GpuVertex> vertices,
                     float t) const;
    bool ensure_slot_image(VkImg &slot, std::uint32_t w, std::uint32_t h);
    bool present_interpolated(RenderTarget &shown, const float uv_max[2]);
    void render_between(const RenderTarget &shown, const std::vector<TapeEntry> &now,
                        const std::vector<TapeEntry> &before_batches, VkImg &before_slot, float t);
    [[nodiscard]] float phase_at(std::chrono::steady_clock::time_point when) const;
    void show_between(float phase);
    void show_final();
    void flush_pictures();
    void tick_mid_list();
    void pace_mid_list();
    [[nodiscard]] bool shown_target(std::uint32_t address) const {
        return std::find(shown_targets_.begin(), shown_targets_.end(), address) != shown_targets_.end();
    }

    // ---- members

    vk::Context &c_;
    const vk::Api &api_;
    VkDevice dev_;
    vk::Presenter &presenter_;
    int scale_{2};
    psprecomp::GuestMemory &memory_;
    LiveSettings own_live_;
    LiveSettings *live_{};
    OverlayImage *overlay_{};
    int factor_{2};
    bool interpolate_{true};
    std::filesystem::path pipeline_cache_path_;

    // Vulkan core objects
    VkRenderPass ge_render_pass_{};
    VkRenderPass scratch_clear_pass_{}; // TBDR tile-memory pass: CLEAR color+depth, DONT_CARE depth store
    VkRenderPass scratch_load_pass_{};  // TBDR tile-memory pass: LOAD color, CLEAR/DONT_CARE depth
    VkRenderPass pending_rp_override_{};
    VkDescriptorSetLayout draw_set_layout_{};
    VkDescriptorSetLayout hw_ubo_set_layout_{};
    VkPipelineLayout draw_pipeline_layout_{};
    VkPipelineLayout hw_pipeline_layout_{};
    VkShaderModule draw_vs_{}, draw_hw_vs_{}, draw_hw_fast_vs_{}, draw_fs_{}, draw_fs_opaque_{};
    std::unique_ptr<vk::PipelineCache> pipeline_cache_;
    std::unordered_map<std::uint64_t, VkPipeline> pipelines_;
    std::array<VkSampler, 8> samplers_{}; // (linear<<2)|(clamp_s<<1)|clamp_t
    VkDescriptorPool present_desc_pool_{};
    VkDescriptorPool hw_ubo_desc_pool_{};
    std::array<FrameSlot, kFrames> frames_{};
    int frame_slot_{0};
    bool use_push_descriptors_{false};
    VkDeviceSize ubo_align_{256};
    VkDeviceSize ubo_stride_{1280};
    const bool hw_cull_enabled_{[] {
        const char *e = std::getenv("CARMEN_HW_CULL");
        return e == nullptr || e[0] != '0';
    }()};
    const bool hw_tl_enabled_{[] {
        const char *e = std::getenv("CARMEN_HW_TL");
        return e == nullptr || e[0] != '0';
    }()};
    const bool vram_readback_enabled_{[] {
        const char *e = std::getenv("CARMEN_VRAM_READBACK");
#if defined(__ANDROID__)
        return e != nullptr && e[0] == '1';
#else
        return e == nullptr || e[0] != '0';
#endif
    }()};
    const bool lazy_tex_enabled_{[] {
        const char *e = std::getenv("CARMEN_LAZY_TEX");
        return e == nullptr || e[0] != '0';
    }()};
    float active_aniso_{1.0f};

    // Active render pass & Vulkan state deduplication tracking
    bool in_render_pass_{false};
    RenderTarget *active_rt_{nullptr};
    VkPipeline bound_pipe_{VK_NULL_HANDLE};
    VkPipelineLayout bound_tex_layout_{VK_NULL_HANDLE};
    std::uint64_t bound_tex_key_{0};
    VkBuffer bound_vb_{VK_NULL_HANDLE};
    VkDeviceSize bound_vb_off_{UINT64_MAX};
    VkBuffer bound_ib_{VK_NULL_HANDLE};
    VkDeviceSize bound_ib_off_{UINT64_MAX};
    void reset_bound_state() {
        bound_pipe_ = VK_NULL_HANDLE;
        bound_tex_layout_ = VK_NULL_HANDLE;
        bound_tex_key_ = 0;
        bound_vb_ = VK_NULL_HANDLE;
        bound_vb_off_ = UINT64_MAX;
        bound_ib_ = VK_NULL_HANDLE;
        bound_ib_off_ = UINT64_MAX;
    }

    // Image registry & special images
    std::uint64_t next_img_id_{1};
    std::uint64_t view_gen_{1};
    std::unordered_map<std::uint64_t, VkImg *> live_images_;
    VkImg dummy_white_;
    VkImg display_img_;
    VkImg copy_img_;
    VkImg upload_img_;
    VkImg overlay_img_;
    std::uint64_t overlay_gen_{0};

    // Async VRAM readback
    VkImg readback_img_;
    VkBuf readback_buf_;
    struct PendingReadback {
        bool active{};
        int slot{};
        std::uint64_t submitted_flip{};
        std::uint32_t address{}, stride{}, format{}, width{}, height{};
    } pending_readback_;

    // Render targets & texture cache
    std::unordered_map<std::uint32_t, RenderTarget> targets_;
    std::unordered_map<std::uint64_t, CachedTexture> textures_;
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t>> palettes_;
    std::uint64_t texture_budget_bytes_{0};
    std::uint64_t last_tex_vram_bytes_{0};
    std::uint32_t report_tex_evictions_{0};
    std::chrono::steady_clock::time_point report_start_{};
    std::uint64_t report_presented_{0};
    std::uint32_t report_stalls_{0};
    std::chrono::steady_clock::time_point last_stall_log_{};
    RenderTarget *current_{nullptr};
    std::array<std::uint32_t, 4> shown_targets_{~0u, ~0u, ~0u, ~0u};
    std::size_t shown_next_{0};

    // Batching & state
    DrawKey state_key_{};
    DrawSetup setup_{};
    bool have_state_{false};
    bool through_{false};
    bool draw_cullable_{false};
    float tex_width_{1.0f}, tex_height_{1.0f};
    std::uint32_t draw_layer_{gpu::DrawInfo::kNoLayer};
    std::uint32_t batch_layer_{gpu::DrawInfo::kNoLayer};
    std::uint64_t draw_serial_{0}, prepared_serial_{~0ull};
    std::vector<GpuVertex> batch_;
    std::vector<Origin> batch_origins_;
    std::vector<PendingDraw> pending_;
    std::vector<GpuVertex> pending_vertices_;
    HwArena pending_hw_arena_; // used only when !interpolate_
    std::size_t pending_hw_vstart_{0}, pending_hw_istart_{0}, pending_hw_ustart_{0};
    std::uint32_t frame_hw_draws_{0}, frame_hw_fast_{0}, frame_hw_merged_{0}, frame_hw_verts_{0};
    double last_interp_ms_{0.0};
    std::vector<std::uint32_t> pixels_;

    // Widescreen
    float frame_stretch_{1.0f};
    float picture_aspect_{480.0f / 272.0f};
    bool frame_has_3d_{false};
    bool last_flip_had_3d_{false};

    // Frame interpolation & smoothed pacing
    std::uint64_t frame_{1};
    std::vector<TapeEntry> tape_;
    std::vector<TapeEntry> previous_;
    HwArena tape_hw_, prev_tape_hw_;
    std::vector<Camera> cameras_;
    std::vector<Camera> previous_cameras_;
    std::uint16_t camera_{kNoCamera};
    std::uint64_t camera_generation_{0};
    std::unordered_map<std::uint32_t, std::uint32_t> draw_uses_;
    std::uint32_t draw_use_{0};
    std::set<std::uint32_t> touched_;
    bool previous_valid_{false};
    VkImg slots_[2];
    int fill_slot_{0};
    RenderTarget scratch_;

    // v2 interpolation matcher
    const bool v2_enabled_{std::getenv("MHF_INTERP_V1") == nullptr};
    std::vector<interpolation::DrawSummary> recording_, summaries_before_;
    interpolation::Matcher matcher_;
    interpolation::CutThresholds cut_thresholds_{};
    std::vector<RawTriangle> raw_batch_;
    std::vector<RawRun> raw_runs_;
    bool raw_complete_{true};
    std::vector<std::array<float, 8>> recording_viewports_, viewports_now_;
    std::vector<interpolation::DrawSummary> v2_older_;
    std::vector<std::int32_t> v2_older_of_;
    interpolation::RigidMotion v2_camera_;
    bool v2_ready_{false};
    bool v2_prepared_{false};

    struct V2Draw {
        enum Kind : std::uint8_t { kFixed, kStill, kBlend, kFollow } kind{kFixed};
        interpolation::Matrix fixed, older_eye, own, back, projection_old, projection_new;
        bool deform{false};
        std::size_t old_first{0}, new_first{0};
        interpolation::Matrix back_old;
        bool rigid{false};
        interpolation::RigidMotion motion;
    };
    struct V2Chunk {
        std::size_t batch, from, to;
    };
    std::vector<V2Draw> v2_draws_;
    std::vector<std::uint32_t> v2_needed_;
    std::vector<std::uint64_t> v2_motion_key_;
    std::vector<std::uint64_t> v2_object_;
    KeyCounts v2_key_draws_[2];
    KeyCounts v2_objects_, v2_motion_count_;
    std::vector<V2Chunk> v2_chunks_;
    std::vector<std::size_t> v2_first_chunk_;
    std::vector<std::vector<GpuVertex>> v2_chunk_out_;
    std::vector<std::size_t> v2_chunk_at_;
    std::vector<interpolation::Matrix> v2_transforms_;
    std::vector<interpolation::Matrix> v2_view_t_;
    std::vector<const RawTriangle *> v2_old_tris_, v2_new_tris_;
    std::vector<std::size_t> v2_old_first_, v2_old_count_, v2_new_first_, v2_new_count_, v2_batch_ordinal_;
    float v2_t_{1.0f};
    Crew crew_;

    struct PointSlot {
        std::uint64_t key{};
        const float *position{};
    };
    std::vector<PointSlot> point_table_;

    struct {
        const std::vector<TapeEntry> *now{};
        std::vector<TapeEntry> before;
        std::vector<Camera> cameras;
        std::vector<Camera> cameras_before;
        std::vector<int> partner;
        std::vector<std::uint32_t> sampled;
        std::uint32_t address{}, width{}, height{}, stride{}, format{};
        int before_slot{};
        int final_slot{};
        float uv_max[2]{1, 1};
        float aspect{480.0f / 272.0f};
    } flip_;

    struct {
        bool active{};
        std::chrono::steady_clock::time_point start{}, next_due{};
        std::chrono::steady_clock::duration interval{}, step{};
    } pacing_;

    // Smoothed flip cadence (anchored to PSP 30 Hz = 33.366 ms to prevent 14/19 ms microstutter).
    double smoothed_interval_us_{33366.0};
    int mid_list_{0}, mid_list_most_{2};
    int mid_list_hold_{0}, mid_list_penalty_{30};
    int mid_list_calm_{0}, mid_list_late_{0};
    std::chrono::steady_clock::duration spare_usual_{}, spare_{}, mid_list_time_{};
    std::chrono::steady_clock::time_point mid_list_flip_{};
    std::chrono::steady_clock::time_point last_flip_{};
    std::chrono::steady_clock::time_point last_show_{};
    std::chrono::steady_clock::time_point last_presented_{};
    double smoothed_present_ms_{16.67};
    bool redraw_only_{false};
    std::uint64_t last_shown_img_id_{0};
    float last_uv_[2]{1.0f, 1.0f};
    FramePacingTotals pacing_totals_;

    std::vector<GpuVertex> staging_;
    std::vector<gpu::HwUniforms> interp_hw_ubos_;
    struct Range {
        std::size_t first{}, count{};
        std::uint32_t hw_ubo_idx{};
    };
    std::vector<Range> ranges_;
};

// ---------------------------------------------------------------- init & shutdown

bool VkBackend::init() {
    host::perf_thread(true);
    texture_budget_bytes_ = device_texture_budget_vk();
    use_push_descriptors_ = c_.has_push_descriptor && api_.vkCmdPushDescriptorSetKHR != nullptr;

    // 8 static samplers: (nearest | linear) x (repeat | clamp_s) x (repeat | clamp_t).
    // Enable 4x hardware anisotropic filtering on linear samplers when supported (CARMEN_ANISO=0..16, default 4).
    float want_aniso = 4.0f;
    if (const char *e = std::getenv("CARMEN_ANISO"); e != nullptr && e[0] != '\0') {
        want_aniso = static_cast<float>(std::atof(e));
    }
    const bool can_aniso = c_.features.samplerAnisotropy == VK_TRUE && want_aniso > 1.0f;
    active_aniso_ = can_aniso ? std::min(want_aniso, c_.properties.limits.maxSamplerAnisotropy) : 1.0f;
    for (int i = 0; i < 8; ++i) {
        const bool linear = (i & 4) != 0;
        const bool clamp_s = (i & 2) != 0;
        const bool clamp_t = (i & 1) != 0;
        auto si = vk::make<VkSamplerCreateInfo>(VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO);
        si.magFilter = si.minFilter = linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = clamp_s ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        si.addressModeV = clamp_t ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        si.anisotropyEnable = (linear && can_aniso) ? VK_TRUE : VK_FALSE;
        si.maxAnisotropy = (linear && can_aniso) ? active_aniso_ : 1.0f;
        si.maxLod = 1.0f;
        if (!vk::check(api_.vkCreateSampler(dev_, &si, nullptr, &samplers_[static_cast<std::size_t>(i)]), "vkCreateSampler (GE)")) {
            return false;
        }
    }

    // Query minUniformBufferOffsetAlignment for GPU Hardware T&L dynamic UBO ring.
    ubo_align_ = std::max<VkDeviceSize>(256u, c_.properties.limits.minUniformBufferOffsetAlignment);
    ubo_stride_ = (sizeof(gpu::HwUniforms) + ubo_align_ - 1u) & ~(ubo_align_ - 1u);

    // GE descriptor set layout: set 0 binding 0 = combined image sampler.
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    auto dsl = vk::make<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    dsl.bindingCount = 1;
    dsl.pBindings = &binding;
    if (use_push_descriptors_) dsl.flags |= VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    if (!vk::check(api_.vkCreateDescriptorSetLayout(dev_, &dsl, nullptr, &draw_set_layout_), "vkCreateDescriptorSetLayout (GE)")) {
        return false;
    }

    // GPU Hardware T&L dynamic UBO set layout: set 1 binding 0 = UNIFORM_BUFFER_DYNAMIC (vertex stage).
    VkDescriptorSetLayoutBinding ubo_binding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    auto ubo_dsl = vk::make<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
    ubo_dsl.bindingCount = 1;
    ubo_dsl.pBindings = &ubo_binding;
    if (!vk::check(api_.vkCreateDescriptorSetLayout(dev_, &ubo_dsl, nullptr, &hw_ubo_set_layout_), "vkCreateDescriptorSetLayout (HW UBO)")) {
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(DrawPushConstants)};
    auto pli = vk::make<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &draw_set_layout_;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (!vk::check(api_.vkCreatePipelineLayout(dev_, &pli, nullptr, &draw_pipeline_layout_), "vkCreatePipelineLayout (GE)")) {
        return false;
    }

    VkDescriptorSetLayout hw_set_layouts[2] = {draw_set_layout_, hw_ubo_set_layout_};
    auto hw_pli = vk::make<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    hw_pli.setLayoutCount = 2;
    hw_pli.pSetLayouts = hw_set_layouts;
    hw_pli.pushConstantRangeCount = 1;
    hw_pli.pPushConstantRanges = &pcr;
    if (!vk::check(api_.vkCreatePipelineLayout(dev_, &hw_pli, nullptr, &hw_pipeline_layout_), "vkCreatePipelineLayout (HW T&L)")) {
        return false;
    }

    const auto make_module = [&](const std::uint32_t *code, std::size_t bytes, VkShaderModule &out) {
        auto mi = vk::make<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
        mi.codeSize = bytes;
        mi.pCode = code;
        return vk::check(api_.vkCreateShaderModule(dev_, &mi, nullptr, &out), "vkCreateShaderModule (GE)");
    };
    if (!make_module(kDrawVertSpirv, sizeof kDrawVertSpirv, draw_vs_) ||
        !make_module(kDrawHwVertSpirv, sizeof kDrawHwVertSpirv, draw_hw_vs_) ||
        !make_module(kDrawHwFastVertSpirv, sizeof kDrawHwFastVertSpirv, draw_hw_fast_vs_) ||
        !make_module(kDrawFragSpirv, sizeof kDrawFragSpirv, draw_fs_) ||
        !make_module(kDrawOpaqueFragSpirv, sizeof kDrawOpaqueFragSpirv, draw_fs_opaque_)) {
        return false;
    }

    // Persistent VkPipelineCache on disk (eliminates shader/pipeline compile stutter on repeat launches).
    if (!pipeline_cache_path_.empty()) {
        pipeline_cache_ = std::make_unique<vk::PipelineCache>(c_, pipeline_cache_path_);
    }

    // GE RenderPass: color RGBA8 + depth/stencil (LOAD/STORE so targets preserve contents across passes).
    VkAttachmentDescription atts[2]{};
    atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[0].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    atts[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    atts[1].format = c_.depth_format;
    atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
    atts[1].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

    VkAttachmentReference color_ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkAttachmentReference depth_ref{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &color_ref;
    subpass.pDepthStencilAttachment = &depth_ref;

    auto rp = vk::make<VkRenderPassCreateInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO);
    rp.attachmentCount = 2;
    rp.pAttachments = atts;
    rp.subpassCount = 1;
    rp.pSubpasses = &subpass;
    if (!vk::check(api_.vkCreateRenderPass(dev_, &rp, nullptr, &ge_render_pass_), "vkCreateRenderPass (GE)")) {
        return false;
    }

    // Mali/Adreno TBDR tile-memory render passes for 60 FPS scratch_ replay (pipeline-compatible with ge_render_pass_):
    // Depth/stencil is cleared in on-chip tile SRAM and discarded (STORE_OP_DONT_CARE) instead of flushing 4+ MB to DRAM!
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    if (!vk::check(api_.vkCreateRenderPass(dev_, &rp, nullptr, &scratch_clear_pass_), "vkCreateRenderPass (TBDR clear)")) {
        return false;
    }
    atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    if (!vk::check(api_.vkCreateRenderPass(dev_, &rp, nullptr, &scratch_load_pass_), "vkCreateRenderPass (TBDR load)")) {
        return false;
    }

    // Descriptor pool for Presenter's per-frame game & overlay sets.
    VkDescriptorPoolSize psize{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, static_cast<std::uint32_t>(kFrames * 2)};
    auto pdp = vk::make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    pdp.maxSets = static_cast<std::uint32_t>(kFrames * 2);
    pdp.poolSizeCount = 1;
    pdp.pPoolSizes = &psize;
    if (!vk::check(api_.vkCreateDescriptorPool(dev_, &pdp, nullptr, &present_desc_pool_), "vkCreateDescriptorPool (present)")) {
        return false;
    }

    // Descriptor pool for per-frame GPU Hardware T&L dynamic UBO sets (bound once per frame slot).
    VkDescriptorPoolSize usize{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, static_cast<std::uint32_t>(kFrames)};
    auto udp = vk::make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
    udp.maxSets = static_cast<std::uint32_t>(kFrames);
    udp.poolSizeCount = 1;
    udp.pPoolSizes = &usize;
    if (!vk::check(api_.vkCreateDescriptorPool(dev_, &udp, nullptr, &hw_ubo_desc_pool_), "vkCreateDescriptorPool (HW UBO)")) {
        return false;
    }

    // 3 frames in flight: command pool/buffer, fence, acquire semaphore, 16 MB upload ring, presenter & HW UBO sets.
    for (int i = 0; i < kFrames; ++i) {
        FrameSlot &f = frames_[static_cast<std::size_t>(i)];
        auto cp = vk::make<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp.queueFamilyIndex = c_.queue_family;
        if (!vk::check(api_.vkCreateCommandPool(dev_, &cp, nullptr, &f.cmd_pool), "vkCreateCommandPool (GE)")) return false;

        auto cb_ai = vk::make<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        cb_ai.commandPool = f.cmd_pool;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (!vk::check(api_.vkAllocateCommandBuffers(dev_, &cb_ai, &f.cmd), "vkAllocateCommandBuffers (GE)")) return false;

        auto fi = vk::make<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        if (!vk::check(api_.vkCreateFence(dev_, &fi, nullptr, &f.fence), "vkCreateFence (GE)")) return false;

        auto si = vk::make<VkSemaphoreCreateInfo>(VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
        if (!vk::check(api_.vkCreateSemaphore(dev_, &si, nullptr, &f.acquire), "vkCreateSemaphore (GE)")) return false;

        if (!create_buffer(f.upload, kUploadSize,
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           true)) {
            return false;
        }

        VkDescriptorSetLayout layouts[2] = {presenter_.set_layout(), presenter_.set_layout()};
        VkDescriptorSet sets[2]{};
        auto ds_ai = vk::make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ds_ai.descriptorPool = present_desc_pool_;
        ds_ai.descriptorSetCount = 2;
        ds_ai.pSetLayouts = layouts;
        if (!vk::check(api_.vkAllocateDescriptorSets(dev_, &ds_ai, sets), "vkAllocateDescriptorSets (present)")) return false;
        f.present_set = sets[0];
        f.overlay_set = sets[1];

        auto ubo_ai = vk::make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        ubo_ai.descriptorPool = hw_ubo_desc_pool_;
        ubo_ai.descriptorSetCount = 1;
        ubo_ai.pSetLayouts = &hw_ubo_set_layout_;
        if (!vk::check(api_.vkAllocateDescriptorSets(dev_, &ubo_ai, &f.hw_ubo_set), "vkAllocateDescriptorSets (HW UBO)")) return false;
        VkDescriptorBufferInfo bi{f.upload.buf, 0, sizeof(gpu::HwUniforms)};
        auto uw = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        uw.dstSet = f.hw_ubo_set;
        uw.dstBinding = 0;
        uw.descriptorCount = 1;
        uw.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
        uw.pBufferInfo = &bi;
        api_.vkUpdateDescriptorSets(dev_, 1, &uw, 0, nullptr);
    }

    // 1x1 opaque white fallback texture for untextured draws.
    if (!create_image(dummy_white_, VK_FORMAT_R8G8B8A8_UNORM, 1, 1,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
        return false;
    }
    if (!create_image(display_img_, VK_FORMAT_R8G8B8A8_UNORM, 480, 272,
                      VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT)) {
        return false;
    }
    {
        Alloc a = alloc_upload(4, 4);
        const std::uint32_t white = 0xFFFFFFFFu;
        std::memcpy(a.cpu, &white, 4);
        transition(dummy_white_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy copy{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {1, 1, 1}};
        api_.vkCmdCopyBufferToImage(cb(), a.buf, dummy_white_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        transition(dummy_white_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        transition(display_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue black{};
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        api_.vkCmdClearColorImage(cb(), display_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        transition(display_img_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    std::fprintf(stderr,
                 "[carmenPSP/vulkan] GE backend ready: scale %dx, target %d fps, depth %s, pushDescriptors=%d, "
                 "EarlyZ-FP16=1, hwCull=%d, hwTL=%d (uboStride=%llu), aniso=%.0fx, vramReadback=%d, lazyTex=%d, "
                 "texBudget=%llu MB\n",
                 scale_, factor_ * 30, c_.depth_format == VK_FORMAT_D24_UNORM_S8_UINT ? "D24S8" : "D32S8",
                 use_push_descriptors_ ? 1 : 0, hw_cull_enabled_ ? 1 : 0, hw_tl_enabled_ ? 1 : 0,
                 static_cast<unsigned long long>(ubo_stride_), active_aniso_, vram_readback_enabled_ ? 1 : 0,
                 lazy_tex_enabled_ ? 1 : 0, static_cast<unsigned long long>(texture_budget_bytes_ >> 20));
    return true;
}

void VkBackend::shutdown() {
    if (dev_ == VK_NULL_HANDLE) return;
    api_.vkDeviceWaitIdle(dev_);
    for (auto &[addr, rt] : targets_) retire_target(rt);
    targets_.clear();
    retire_target(scratch_);
    for (auto &[k, t] : textures_) retire_image(t.img);
    textures_.clear();
    for (VkImg &s : slots_) retire_image(s);
    retire_image(dummy_white_);
    retire_image(display_img_);
    retire_image(copy_img_);
    retire_image(upload_img_);
    retire_image(overlay_img_);
    retire_image(readback_img_);
    destroy_buffer(readback_buf_);

    for (FrameSlot &f : frames_) {
        flush_retire(f);
        destroy_buffer(f.upload);
        for (VkDescriptorPool p : f.draw_pools) api_.vkDestroyDescriptorPool(dev_, p, nullptr);
        f.draw_pools.clear();
        if (f.acquire != VK_NULL_HANDLE) api_.vkDestroySemaphore(dev_, f.acquire, nullptr);
        if (f.fence != VK_NULL_HANDLE) api_.vkDestroyFence(dev_, f.fence, nullptr);
        if (f.cmd_pool != VK_NULL_HANDLE) api_.vkDestroyCommandPool(dev_, f.cmd_pool, nullptr);
    }
    if (present_desc_pool_ != VK_NULL_HANDLE) api_.vkDestroyDescriptorPool(dev_, present_desc_pool_, nullptr);
    if (hw_ubo_desc_pool_ != VK_NULL_HANDLE) api_.vkDestroyDescriptorPool(dev_, hw_ubo_desc_pool_, nullptr);
    for (auto &[k, p] : pipelines_) api_.vkDestroyPipeline(dev_, p, nullptr);
    pipelines_.clear();
    pipeline_cache_.reset();
    if (draw_vs_ != VK_NULL_HANDLE) api_.vkDestroyShaderModule(dev_, draw_vs_, nullptr);
    if (draw_hw_vs_ != VK_NULL_HANDLE) api_.vkDestroyShaderModule(dev_, draw_hw_vs_, nullptr);
    if (draw_hw_fast_vs_ != VK_NULL_HANDLE) api_.vkDestroyShaderModule(dev_, draw_hw_fast_vs_, nullptr);
    if (draw_fs_ != VK_NULL_HANDLE) api_.vkDestroyShaderModule(dev_, draw_fs_, nullptr);
    if (draw_fs_opaque_ != VK_NULL_HANDLE) api_.vkDestroyShaderModule(dev_, draw_fs_opaque_, nullptr);
    if (hw_pipeline_layout_ != VK_NULL_HANDLE) api_.vkDestroyPipelineLayout(dev_, hw_pipeline_layout_, nullptr);
    if (draw_pipeline_layout_ != VK_NULL_HANDLE) api_.vkDestroyPipelineLayout(dev_, draw_pipeline_layout_, nullptr);
    if (hw_ubo_set_layout_ != VK_NULL_HANDLE) api_.vkDestroyDescriptorSetLayout(dev_, hw_ubo_set_layout_, nullptr);
    if (draw_set_layout_ != VK_NULL_HANDLE) api_.vkDestroyDescriptorSetLayout(dev_, draw_set_layout_, nullptr);
    if (ge_render_pass_ != VK_NULL_HANDLE) api_.vkDestroyRenderPass(dev_, ge_render_pass_, nullptr);
    if (scratch_clear_pass_ != VK_NULL_HANDLE) api_.vkDestroyRenderPass(dev_, scratch_clear_pass_, nullptr);
    if (scratch_load_pass_ != VK_NULL_HANDLE) api_.vkDestroyRenderPass(dev_, scratch_load_pass_, nullptr);
    for (VkSampler s : samplers_) {
        if (s != VK_NULL_HANDLE) api_.vkDestroySampler(dev_, s, nullptr);
    }
}

// ---------------------------------------------------------------- Vulkan resource & frame helpers

void VkBackend::flush_retire(FrameSlot &f) {
    for (VkFramebuffer fb : f.retire_fbs) {
        if (fb != VK_NULL_HANDLE) api_.vkDestroyFramebuffer(dev_, fb, nullptr);
    }
    f.retire_fbs.clear();
    for (RetiredImage &ri : f.retire_images) {
        if (ri.view != VK_NULL_HANDLE) api_.vkDestroyImageView(dev_, ri.view, nullptr);
        if (ri.image != VK_NULL_HANDLE) api_.vkDestroyImage(dev_, ri.image, nullptr);
        if (ri.mem != VK_NULL_HANDLE) api_.vkFreeMemory(dev_, ri.mem, nullptr);
    }
    f.retire_images.clear();
    for (VkBuf &b : f.retire_bufs) destroy_buffer(b);
    f.retire_bufs.clear();
}

void VkBackend::reset_slot(FrameSlot &f) {
    if (f.submitted) {
        api_.vkWaitForFences(dev_, 1, &f.fence, VK_TRUE, UINT64_MAX);
        f.submitted = false;
    }
    api_.vkResetFences(dev_, 1, &f.fence);
    flush_retire(f);
    f.upload_used = 0;
    if (!use_push_descriptors_ && (f.view_gen != view_gen_ || f.draw_sets.size() >= 4096)) {
        for (VkDescriptorPool p : f.draw_pools) api_.vkResetDescriptorPool(dev_, p, 0);
        f.draw_pool_at = 0;
        f.draw_sets.clear();
        f.view_gen = view_gen_;
    }
}

void VkBackend::ensure_recording() {
    FrameSlot &f = cur();
    if (f.recording) return;
    reset_slot(f);
    api_.vkResetCommandPool(dev_, f.cmd_pool, 0);
    auto bi = vk::make<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api_.vkBeginCommandBuffer(f.cmd, &bi);
    f.recording = true;
}

void VkBackend::register_image(VkImg &im) {
    im.id = next_img_id_++;
    live_images_[im.id] = &im;
}

void VkBackend::unregister_image(VkImg &im) {
    if (im.id != 0) {
        live_images_.erase(im.id);
        im.id = 0;
        ++view_gen_;
    }
}

VkBackend::VkImg *VkBackend::find_image(std::uint64_t id) {
    if (id == 0) return nullptr;
    const auto it = live_images_.find(id);
    return it != live_images_.end() ? it->second : nullptr;
}

void VkBackend::retire_image(VkImg &im) {
    if (im.image == VK_NULL_HANDLE && im.view == VK_NULL_HANDLE && im.mem == VK_NULL_HANDLE) return;
    unregister_image(im);
    cur().retire_images.push_back({im.image, im.view, im.mem});
    im = VkImg{};
}

void VkBackend::retire_fb(VkFramebuffer &fb) {
    if (fb == VK_NULL_HANDLE) return;
    cur().retire_fbs.push_back(fb);
    fb = VK_NULL_HANDLE;
}

void VkBackend::retire_target(RenderTarget &rt) {
    if (active_rt_ == &rt) end_render_pass();
    retire_fb(rt.fb);
    retire_image(rt.color);
    retire_image(rt.depth);
}

bool VkBackend::create_buffer(VkBuf &out, VkDeviceSize size, VkBufferUsageFlags usage, bool host_visible, bool cached) {
    out = VkBuf{};
    auto bi = vk::make<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bi.size = size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!vk::check(api_.vkCreateBuffer(dev_, &bi, nullptr, &out.buf), "vkCreateBuffer")) return false;
    VkMemoryRequirements req{};
    api_.vkGetBufferMemoryRequirements(dev_, out.buf, &req);
    const VkMemoryPropertyFlags want =
        host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                     : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags pref =
        (host_visible && cached) ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : 0u;
    const std::uint32_t type = c_.memory_type(req.memoryTypeBits, want, pref);
    if (type == UINT32_MAX) {
        api_.vkDestroyBuffer(dev_, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        return false;
    }
    auto ai = vk::make<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (!vk::check(api_.vkAllocateMemory(dev_, &ai, nullptr, &out.mem), "vkAllocateMemory (buf)")) {
        api_.vkDestroyBuffer(dev_, out.buf, nullptr);
        out.buf = VK_NULL_HANDLE;
        return false;
    }
    api_.vkBindBufferMemory(dev_, out.buf, out.mem, 0);
    if (host_visible && !vk::check(api_.vkMapMemory(dev_, out.mem, 0, VK_WHOLE_SIZE, 0, &out.mapped), "vkMapMemory")) {
        destroy_buffer(out);
        return false;
    }
    out.size = size;
    return true;
}

void VkBackend::destroy_buffer(VkBuf &b) {
    if (b.mapped != nullptr && b.mem != VK_NULL_HANDLE) api_.vkUnmapMemory(dev_, b.mem);
    if (b.buf != VK_NULL_HANDLE) api_.vkDestroyBuffer(dev_, b.buf, nullptr);
    if (b.mem != VK_NULL_HANDLE) api_.vkFreeMemory(dev_, b.mem, nullptr);
    b = VkBuf{};
}

bool VkBackend::create_image(VkImg &out, VkFormat format, std::uint32_t w, std::uint32_t h, VkImageUsageFlags usage,
                             VkImageAspectFlags aspect) {
    out = VkImg{};
    auto ii = vk::make<VkImageCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO);
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = format;
    ii.extent = {std::max(1u, w), std::max(1u, h), 1u};
    ii.mipLevels = 1;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!vk::check(api_.vkCreateImage(dev_, &ii, nullptr, &out.image), "vkCreateImage")) return false;

    VkMemoryRequirements req{};
    api_.vkGetImageMemoryRequirements(dev_, out.image, &req);
    std::uint32_t type = c_.memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) type = c_.memory_type(req.memoryTypeBits, 0);
    if (type == UINT32_MAX) {
        api_.vkDestroyImage(dev_, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    auto ai = vk::make<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = type;
    if (!vk::check(api_.vkAllocateMemory(dev_, &ai, nullptr, &out.mem), "vkAllocateMemory (img)")) {
        api_.vkDestroyImage(dev_, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    api_.vkBindImageMemory(dev_, out.image, out.mem, 0);

    auto vi = vk::make<VkImageViewCreateInfo>(VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO);
    vi.image = out.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = format;
    vi.subresourceRange = {(aspect & VK_IMAGE_ASPECT_COLOR_BIT) != 0 ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT,
                           0, 1, 0, 1};
    if ((aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) ==
        (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    if (!vk::check(api_.vkCreateImageView(dev_, &vi, nullptr, &out.view), "vkCreateImageView")) {
        api_.vkFreeMemory(dev_, out.mem, nullptr);
        api_.vkDestroyImage(dev_, out.image, nullptr);
        out = VkImg{};
        return false;
    }
    out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    out.format = format;
    out.w = ii.extent.width;
    out.h = ii.extent.height;
    out.aspect = aspect;
    out.bytes = req.size;
    register_image(out);
    return true;
}

bool VkBackend::create_framebuffer(RenderTarget &rt) {
    VkImageView views[2] = {rt.color.view, rt.depth.view};
    auto fi = vk::make<VkFramebufferCreateInfo>(VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO);
    fi.renderPass = ge_render_pass_;
    fi.attachmentCount = 2;
    fi.pAttachments = views;
    fi.width = rt.color.w;
    fi.height = rt.color.h;
    fi.layers = 1;
    return vk::check(api_.vkCreateFramebuffer(dev_, &fi, nullptr, &rt.fb), "vkCreateFramebuffer (GE)");
}

VkBackend::Alloc VkBackend::alloc_upload(VkDeviceSize bytes, VkDeviceSize alignment) {
    ensure_recording();
    FrameSlot &f = cur();
    VkDeviceSize aligned = (f.upload_used + alignment - 1) & ~(alignment - 1);
    if (aligned + bytes > f.upload.size) {
        // Upload ring filled mid-frame: submit & wait so we can recycle safely.
        submit_frame(true, false);
        ensure_recording();
        aligned = 0;
        if (bytes > cur().upload.size) return {};
    }
    FrameSlot &slot = cur();
    slot.upload_used = aligned + bytes;
    return {slot.upload.buf, aligned, static_cast<std::uint8_t *>(slot.upload.mapped) + aligned};
}

void VkBackend::transition(VkImg &im, VkImageLayout to) {
    if (im.image == VK_NULL_HANDLE || im.layout == to) return;
    if (in_render_pass_) end_render_pass();
    auto b = vk::make<VkImageMemoryBarrier>(VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER);
    VkPipelineStageFlags src{}, dst{};
    layout_masks(im.layout, src, b.srcAccessMask);
    layout_masks(to, dst, b.dstAccessMask);
    b.oldLayout = im.layout;
    b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = im.image;
    b.subresourceRange = {im.aspect, 0, 1, 0, 1};
    api_.vkCmdPipelineBarrier(cb(), src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
    im.layout = to;
}

void VkBackend::begin_render_pass(RenderTarget &rt) {
    if (in_render_pass_ && active_rt_ == &rt) return;
    if (in_render_pass_) end_render_pass();
    transition(rt.color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    transition(rt.depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    VkRenderPass rp = ge_render_pass_;
    VkClearValue clears[2]{};
    clears[0].color = {{0.0f, 0.0f, 0.0f, 0.0f}};
    clears[1].depthStencil = {1.0f, 0u};
    auto bi = vk::make<VkRenderPassBeginInfo>(VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO);
    if (pending_rp_override_ != VK_NULL_HANDLE) {
        rp = pending_rp_override_;
        pending_rp_override_ = VK_NULL_HANDLE;
        bi.clearValueCount = 2;
        bi.pClearValues = clears;
    }
    bi.renderPass = rp;
    bi.framebuffer = rt.fb;
    bi.renderArea = {{0, 0}, {rt.color.w, rt.color.h}};
    api_.vkCmdBeginRenderPass(cb(), &bi, VK_SUBPASS_CONTENTS_INLINE);
    in_render_pass_ = true;
    active_rt_ = &rt;
    reset_bound_state();
}

void VkBackend::end_render_pass() {
    if (!in_render_pass_) return;
    api_.vkCmdEndRenderPass(cur().cmd);
    in_render_pass_ = false;
    active_rt_ = nullptr;
    reset_bound_state();
}

bool VkBackend::submit_frame(bool wait_idle, bool present, std::uint32_t swap_index) {
    end_render_pass();
    FrameSlot &f = cur();
    if (!f.recording) return true;
    api_.vkEndCommandBuffer(f.cmd);
    f.recording = false;

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore rendered = present ? presenter_.rendered(swap_index) : VK_NULL_HANDLE;
    auto si = vk::make<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
    if (present) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &f.acquire;
        si.pWaitDstStageMask = &wait_stage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &rendered;
    }
    si.commandBufferCount = 1;
    si.pCommandBuffers = &f.cmd;
    if (!vk::check(api_.vkQueueSubmit(c_.queue, 1, &si, f.fence), "vkQueueSubmit (GE)")) return false;
    f.submitted = true;
    if (wait_idle) {
        reset_slot(f);
    } else {
        frame_slot_ = (frame_slot_ + 1) % kFrames;
    }
    return true;
}

// ---------------------------------------------------------------- pipelines & descriptors

std::uint64_t VkBackend::make_pipeline_key(const DrawSetup &setup, float blend_constants[4], std::uint32_t &stencil_ref,
                                           std::uint32_t &stencil_cmp_mask, std::uint32_t &stencil_write_mask) const {
    const auto R = [&](std::uint32_t reg) { return key_reg(setup.key, reg); };
    blend_constants[0] = blend_constants[1] = blend_constants[2] = blend_constants[3] = 1.0f;
    stencil_ref = 0;
    stencil_cmp_mask = 0xFFu;
    stencil_write_mask = 0x00u;

    static constexpr VkCompareOp kCompareOps[8] = {
        VK_COMPARE_OP_NEVER,            // 0
        VK_COMPARE_OP_ALWAYS,           // 1
        VK_COMPARE_OP_EQUAL,            // 2
        VK_COMPARE_OP_NOT_EQUAL,        // 3
        VK_COMPARE_OP_LESS,             // 4
        VK_COMPARE_OP_LESS_OR_EQUAL,    // 5
        VK_COMPARE_OP_GREATER,          // 6
        VK_COMPARE_OP_GREATER_OR_EQUAL, // 7
    };
    static constexpr VkStencilOp kStencilOps[6] = {
        VK_STENCIL_OP_KEEP,
        VK_STENCIL_OP_ZERO,
        VK_STENCIL_OP_REPLACE,
        VK_STENCIL_OP_INVERT,
        VK_STENCIL_OP_INCREMENT_AND_CLAMP,
        VK_STENCIL_OP_DECREMENT_AND_CLAMP,
    };
    static constexpr VkBlendOp kBlendOps[6] = {
        VK_BLEND_OP_ADD,
        VK_BLEND_OP_SUBTRACT,
        VK_BLEND_OP_REVERSE_SUBTRACT,
        VK_BLEND_OP_MIN,
        VK_BLEND_OP_MAX,
        VK_BLEND_OP_MAX,
    };

    bool depth_test = false, depth_write = false;
    VkCompareOp depth_op = VK_COMPARE_OP_ALWAYS;
    bool stencil_test = false;
    VkCompareOp stencil_cmp = VK_COMPARE_OP_ALWAYS;
    VkStencilOp s_fail = VK_STENCIL_OP_KEEP, s_zfail = VK_STENCIL_OP_KEEP, s_zpass = VK_STENCIL_OP_KEEP;
    bool blend_enable = false;
    VkBlendFactor src_rgb = VK_BLEND_FACTOR_ONE, dst_rgb = VK_BLEND_FACTOR_ZERO;
    VkBlendFactor src_a = VK_BLEND_FACTOR_ONE, dst_a = VK_BLEND_FACTOR_ZERO;
    VkBlendOp eq_rgb = VK_BLEND_OP_ADD, eq_a = VK_BLEND_OP_ADD;
    std::uint32_t color_mask = 0xFu;

    const bool clear = (R(kClearMode) & 1u) != 0;
    if (clear) {
        const std::uint32_t cm = R(kClearMode);
        const bool rgb = (cm & 0x100u) != 0, alpha = (cm & 0x200u) != 0, depth = (cm & 0x400u) != 0;
        color_mask = (rgb ? 0x7u : 0u) | (alpha ? 0x8u : 0u);
        depth_test = true;
        depth_op = VK_COMPARE_OP_ALWAYS;
        depth_write = depth;
        if (alpha) {
            stencil_test = true;
            stencil_cmp = VK_COMPARE_OP_ALWAYS;
            s_fail = s_zfail = s_zpass = VK_STENCIL_OP_REPLACE;
            stencil_ref = setup.clear_stencil;
            stencil_cmp_mask = 0xFFu;
            stencil_write_mask = 0xFFu;
        }
    } else {
        if ((R(kZTestEnable) & 1u) != 0) {
            depth_test = true;
            depth_op = kCompareOps[R(kZTest) & 7u];
            depth_write = (R(kZWriteDisable) & 1u) == 0;
        }

        // Stencil (mirror zpass into color alpha channel for PSP stencil-in-alpha bloom like Gods Eater Burst).
        const bool stencil_on = (R(kStencilTestEnable) & 1u) != 0;
        const bool alpha_masked = (R(kMaskAlpha) & 0xFFu) == 0xFFu;
        bool alpha_write = !alpha_masked;
        if (stencil_on) {
            const std::uint32_t st = R(kStencilTest);
            const std::uint32_t op = R(kStencilOp);
            const std::uint32_t zpass = (op >> 16u) & 7u;
            stencil_test = true;
            stencil_cmp = kCompareOps[st & 7u];
            stencil_ref = (st >> 8u) & 0xFFu;
            stencil_cmp_mask = (st >> 16u) & 0xFFu;
            stencil_write_mask = ~R(kMaskAlpha) & 0xFFu;
            s_fail = kStencilOps[std::min<std::uint32_t>(op & 7u, 5u)];
            s_zfail = kStencilOps[std::min<std::uint32_t>((op >> 8u) & 7u, 5u)];
            s_zpass = kStencilOps[std::min<std::uint32_t>(zpass, 5u)];
            if (!alpha_masked) {
                switch (zpass) {
                case 0u:
                case 3u:
                    alpha_write = false;
                    break;
                case 1u:
                case 5u:
                    alpha_write = true;
                    src_a = VK_BLEND_FACTOR_ZERO;
                    dst_a = VK_BLEND_FACTOR_ZERO;
                    break;
                case 2u:
                    alpha_write = true;
                    if (stencil_ref == 0u) {
                        src_a = VK_BLEND_FACTOR_ZERO;
                        dst_a = VK_BLEND_FACTOR_ZERO;
                    } else {
                        src_a = VK_BLEND_FACTOR_ONE;
                        dst_a = VK_BLEND_FACTOR_ZERO;
                    }
                    break;
                case 4u:
                    alpha_write = true;
                    src_a = VK_BLEND_FACTOR_ONE;
                    dst_a = VK_BLEND_FACTOR_ONE;
                    break;
                default:
                    alpha_write = false;
                    break;
                }
            }
        }

        if ((R(kAlphaBlendEnable) & 1u) != 0) {
            const std::uint32_t mode = R(kBlendMode);
            bool constant_a = false, constant_b = false;
            const std::uint32_t fix_a = R(kBlendFixedA), fix_b = R(kBlendFixedB);
            src_rgb = vk_blend_factor(mode & 0xFu, true, fix_a, constant_a);
            dst_rgb = vk_blend_factor((mode >> 4u) & 0xFu, false, fix_b, constant_b);
            std::uint32_t constant = constant_a ? fix_a : fix_b;
            if (constant_a && constant_b && (fix_a & 0xFFFFFFu) != (fix_b & 0xFFFFFFu)) {
                auto near_one = [](std::uint32_t c) {
                    return (c & 0xFFu) >= 0xF8u && ((c >> 8u) & 0xFFu) >= 0xF8u && ((c >> 16u) & 0xFFu) >= 0xF8u;
                };
                auto near_zero = [](std::uint32_t c) {
                    return (c & 0xFFu) <= 0x07u && ((c >> 8u) & 0xFFu) <= 0x07u && ((c >> 16u) & 0xFFu) <= 0x07u;
                };
                if (near_one(fix_a)) {
                    src_rgb = VK_BLEND_FACTOR_ONE;
                    constant = fix_b;
                } else if (near_one(fix_b)) {
                    dst_rgb = VK_BLEND_FACTOR_ONE;
                    constant = fix_a;
                } else if (near_zero(fix_a)) {
                    src_rgb = VK_BLEND_FACTOR_ZERO;
                    constant = fix_b;
                } else if (near_zero(fix_b)) {
                    dst_rgb = VK_BLEND_FACTOR_ZERO;
                    constant = fix_a;
                } else {
                    const int ar = static_cast<int>(fix_a & 0xFFu), ag = static_cast<int>((fix_a >> 8u) & 0xFFu),
                              ab = static_cast<int>((fix_a >> 16u) & 0xFFu);
                    const int br = static_cast<int>(fix_b & 0xFFu), bg = static_cast<int>((fix_b >> 8u) & 0xFFu),
                              bb = static_cast<int>((fix_b >> 16u) & 0xFFu);
                    const int err_comp = std::abs(ar + br - 255) + std::abs(ag + bg - 255) + std::abs(ab + bb - 255);
                    const int err_same = std::abs(ar - br) + std::abs(ag - bg) + std::abs(ab - bb);
                    dst_rgb = err_comp <= err_same ? VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR : VK_BLEND_FACTOR_CONSTANT_COLOR;
                    constant = fix_a;
                }
            }
            if (constant_a || constant_b) {
                unpack_rgb(constant, blend_constants);
                blend_constants[3] = 1.0f;
            }
            eq_rgb = kBlendOps[std::min<std::uint32_t>((mode >> 8u) & 0xFu, 5u)];
            blend_enable = true;
        } else if (stencil_on && alpha_write && (src_a != VK_BLEND_FACTOR_ONE || dst_a != VK_BLEND_FACTOR_ZERO)) {
            blend_enable = true;
            src_rgb = VK_BLEND_FACTOR_ONE;
            dst_rgb = VK_BLEND_FACTOR_ZERO;
            eq_rgb = VK_BLEND_OP_ADD;
        }

        const std::uint32_t mask = R(kMaskRgb);
        color_mask = ((mask & 0xFFu) != 0xFFu ? 1u : 0u) |
                     (((mask >> 8u) & 0xFFu) != 0xFFu ? 2u : 0u) |
                     (((mask >> 16u) & 0xFFu) != 0xFFu ? 4u : 0u) |
                     (alpha_write ? 8u : 0u);
    }

    // carmenPSP Dual Early-Z FP16 shader selection (bit 49):
    // When alpha-test and z-range discard are both inactive, bind draw_opaque.frag (zero discard) so mobile TBDR
    // GPUs (Mali FPK / Adreno LRZ & Early-Z) reject occluded fragments before fragment execution.
    const std::uint32_t minz = R(kMinZ) & 0xFFFFu, maxz = R(kMaxZ) & 0xFFFFu;
    const bool zrange_active = !clear && !setup.through && maxz != 0 && (minz != 0 || maxz != 0xFFFFu);
    const std::uint32_t at = R(kAlphaTest);
    const bool alpha_test_active = !clear && (R(kAlphaTestEnable) & 1u) != 0 && (at & 7u) != 1u;
    const bool opaque_fs = clear || (!alpha_test_active && !zrange_active);

    // carmenPSP Hardware Backface Culling (bits 50..51):
    // PSP kCull=0 (GU_CCW front) culls CW (Vulkan BACK with CCW frontFace); kCull=1 (GU_CW front) culls CCW (FRONT).
    // Only active for 3D triangle primitives; never for 2D through, clear, sprites, lines, or points.
    std::uint32_t hw_cull = 0u;
    if (!clear && setup.cullable && (R(kCullFaceEnable) & 1u) != 0 && hw_cull_enabled_) {
        hw_cull = ((R(kCull) & 1u) == 0u) ? 1u : 2u;
    }

    std::uint64_t k = 0;
    k |= static_cast<std::uint64_t>(depth_test ? 1u : 0u) << 0u;
    k |= static_cast<std::uint64_t>(depth_write ? 1u : 0u) << 1u;
    k |= static_cast<std::uint64_t>(depth_op & 7u) << 2u;
    k |= static_cast<std::uint64_t>(stencil_test ? 1u : 0u) << 5u;
    k |= static_cast<std::uint64_t>(stencil_cmp & 7u) << 6u;
    k |= static_cast<std::uint64_t>(s_fail & 7u) << 9u;
    k |= static_cast<std::uint64_t>(s_zfail & 7u) << 12u;
    k |= static_cast<std::uint64_t>(s_zpass & 7u) << 15u;
    k |= static_cast<std::uint64_t>(blend_enable ? 1u : 0u) << 18u;
    k |= static_cast<std::uint64_t>(src_rgb & 31u) << 19u;
    k |= static_cast<std::uint64_t>(dst_rgb & 31u) << 24u;
    k |= static_cast<std::uint64_t>(eq_rgb & 7u) << 29u;
    k |= static_cast<std::uint64_t>(src_a & 31u) << 32u;
    k |= static_cast<std::uint64_t>(dst_a & 31u) << 37u;
    k |= static_cast<std::uint64_t>(eq_a & 7u) << 42u;
    k |= static_cast<std::uint64_t>(color_mask & 15u) << 45u;
    k |= static_cast<std::uint64_t>(opaque_fs ? 1u : 0u) << 49u;
    k |= static_cast<std::uint64_t>(hw_cull & 3u) << 50u;
    return k;
}

VkPipeline VkBackend::get_pipeline(std::uint64_t key) {
    if (const auto it = pipelines_.find(key); it != pipelines_.end()) return it->second;

    const bool use_opaque = ((key >> 49u) & 1u) != 0;
    const bool is_hw = ((key >> 52u) & 1u) != 0;
    const bool is_hw_fast = is_hw && (((key >> 53u) & 1u) != 0);
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
                 is_hw ? (is_hw_fast ? draw_hw_fast_vs_ : draw_hw_vs_) : draw_vs_, "main", nullptr};
    stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
                 use_opaque ? draw_fs_opaque_ : draw_fs_, "main", nullptr};

    VkVertexInputBindingDescription vbind{
        0, static_cast<std::uint32_t>(is_hw ? sizeof(gpu::HwVertex) : sizeof(GpuVertex)), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription vattrs_sw[5] = {
        {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(GpuVertex, x)},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(GpuVertex, u)},
        {2, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(GpuVertex, color)},
        {3, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(GpuVertex, spec)},
        {4, 0, VK_FORMAT_R32_SFLOAT, offsetof(GpuVertex, fog)},
    };
    VkVertexInputAttributeDescription vattrs_hw[6] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(gpu::HwVertex, pos)},
        {1, 0, VK_FORMAT_R8G8B8A8_SNORM, offsetof(gpu::HwVertex, normal)},
        {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(gpu::HwVertex, uv)},
        {3, 0, VK_FORMAT_R8G8B8A8_UNORM, offsetof(gpu::HwVertex, color)},
        {4, 0, VK_FORMAT_R16G16B16A16_UNORM, offsetof(gpu::HwVertex, weights0)},
        {5, 0, VK_FORMAT_R16G16B16A16_UNORM, offsetof(gpu::HwVertex, weights1)},
    };
    auto vi = vk::make<VkPipelineVertexInputStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO);
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &vbind;
    vi.vertexAttributeDescriptionCount = is_hw ? (is_hw_fast ? 4u : 6u) : 5u;
    vi.pVertexAttributeDescriptions = is_hw ? vattrs_hw : vattrs_sw;

    auto ia = vk::make<VkPipelineInputAssemblyStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO);
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    auto vp = vk::make<VkPipelineViewportStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO);
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    const std::uint32_t cull_bits = static_cast<std::uint32_t>((key >> 50u) & 3u);
    auto rs = vk::make<VkPipelineRasterizationStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO);
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = cull_bits == 1u ? VK_CULL_MODE_BACK_BIT
                : cull_bits == 2u ? VK_CULL_MODE_FRONT_BIT
                                  : VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;

    auto ms = vk::make<VkPipelineMultisampleStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO);
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    auto ds = vk::make<VkPipelineDepthStencilStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO);
    ds.depthTestEnable = ((key >> 0u) & 1u) != 0 ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = ((key >> 1u) & 1u) != 0 ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = static_cast<VkCompareOp>((key >> 2u) & 7u);
    ds.stencilTestEnable = ((key >> 5u) & 1u) != 0 ? VK_TRUE : VK_FALSE;
    VkStencilOpState sop{};
    sop.compareOp = static_cast<VkCompareOp>((key >> 6u) & 7u);
    sop.failOp = static_cast<VkStencilOp>((key >> 9u) & 7u);
    sop.depthFailOp = static_cast<VkStencilOp>((key >> 12u) & 7u);
    sop.passOp = static_cast<VkStencilOp>((key >> 15u) & 7u);
    ds.front = ds.back = sop;

    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = ((key >> 18u) & 1u) != 0 ? VK_TRUE : VK_FALSE;
    ba.srcColorBlendFactor = static_cast<VkBlendFactor>((key >> 19u) & 31u);
    ba.dstColorBlendFactor = static_cast<VkBlendFactor>((key >> 24u) & 31u);
    ba.colorBlendOp = static_cast<VkBlendOp>((key >> 29u) & 7u);
    ba.srcAlphaBlendFactor = static_cast<VkBlendFactor>((key >> 32u) & 31u);
    ba.dstAlphaBlendFactor = static_cast<VkBlendFactor>((key >> 37u) & 31u);
    ba.alphaBlendOp = static_cast<VkBlendOp>((key >> 42u) & 7u);
    ba.colorWriteMask = static_cast<VkColorComponentFlags>((key >> 45u) & 15u);
    auto cb_state = vk::make<VkPipelineColorBlendStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO);
    cb_state.attachmentCount = 1;
    cb_state.pAttachments = &ba;

    static constexpr VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_BLEND_CONSTANTS,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    };
    auto dyn = vk::make<VkPipelineDynamicStateCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO);
    dyn.dynamicStateCount = static_cast<std::uint32_t>(std::size(dyn_states));
    dyn.pDynamicStates = dyn_states;

    auto gp = vk::make<VkGraphicsPipelineCreateInfo>(VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO);
    gp.stageCount = 2;
    gp.pStages = stages;
    gp.pVertexInputState = &vi;
    gp.pInputAssemblyState = &ia;
    gp.pViewportState = &vp;
    gp.pRasterizationState = &rs;
    gp.pMultisampleState = &ms;
    gp.pDepthStencilState = &ds;
    gp.pColorBlendState = &cb_state;
    gp.pDynamicState = &dyn;
    gp.layout = is_hw ? hw_pipeline_layout_ : draw_pipeline_layout_;
    gp.renderPass = ge_render_pass_;

    VkPipeline pipe = VK_NULL_HANDLE;
    const VkPipelineCache cache = pipeline_cache_ ? pipeline_cache_->handle() : VK_NULL_HANDLE;
    vk::check(api_.vkCreateGraphicsPipelines(dev_, cache, 1, &gp, nullptr, &pipe), "vkCreateGraphicsPipelines (GE)");
    pipelines_[key] = pipe;
    return pipe;
}

void VkBackend::bind_draw_texture(VkCommandBuffer cmd, VkImg &img, int sampler_idx, VkPipelineLayout layout) {
    VkDescriptorImageInfo di{samplers_[static_cast<std::size_t>(sampler_idx & 7)], img.view,
                             VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    if (use_push_descriptors_) {
        auto w = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &di;
        api_.vkCmdPushDescriptorSetKHR(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &w);
        return;
    }

    FrameSlot &f = cur();
    const std::uint64_t cache_key = (img.id << 4u) | static_cast<std::uint64_t>(sampler_idx & 7);
    VkDescriptorSet set = VK_NULL_HANDLE;
    if (const auto it = f.draw_sets.find(cache_key); it != f.draw_sets.end()) {
        set = it->second;
    } else {
        auto alloc_from_pool = [&](VkDescriptorPool pool) -> VkDescriptorSet {
            VkDescriptorSet out = VK_NULL_HANDLE;
            auto ai = vk::make<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
            ai.descriptorPool = pool;
            ai.descriptorSetCount = 1;
            ai.pSetLayouts = &draw_set_layout_;
            return api_.vkAllocateDescriptorSets(dev_, &ai, &out) == VK_SUCCESS ? out : VK_NULL_HANDLE;
        };
        if (f.draw_pool_at < f.draw_pools.size()) set = alloc_from_pool(f.draw_pools[f.draw_pool_at]);
        if (set == VK_NULL_HANDLE) {
            if (f.draw_pool_at + 1 < f.draw_pools.size()) {
                ++f.draw_pool_at;
                set = alloc_from_pool(f.draw_pools[f.draw_pool_at]);
            } else {
                VkDescriptorPoolSize sz{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSetsPerPool};
                auto pi = vk::make<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
                pi.maxSets = kSetsPerPool;
                pi.poolSizeCount = 1;
                pi.pPoolSizes = &sz;
                VkDescriptorPool np = VK_NULL_HANDLE;
                if (vk::check(api_.vkCreateDescriptorPool(dev_, &pi, nullptr, &np), "vkCreateDescriptorPool (draw)")) {
                    f.draw_pools.push_back(np);
                    f.draw_pool_at = f.draw_pools.size() - 1;
                    set = alloc_from_pool(np);
                }
            }
        }
        if (set == VK_NULL_HANDLE) return;
        auto w = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
        w.dstSet = set;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &di;
        api_.vkUpdateDescriptorSets(dev_, 1, &w, 0, nullptr);
        f.draw_sets.emplace(cache_key, set);
    }
    api_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &set, 0, nullptr);
}

// ---------------------------------------------------------------- render targets & textures

void VkBackend::allocate_target(RenderTarget &rt, std::uint32_t height) {
    submit_pending();
    end_render_pass();
    const std::uint32_t w = rt.width * static_cast<std::uint32_t>(scale_);
    const std::uint32_t h = height * static_cast<std::uint32_t>(scale_);

    VkImg new_color, new_depth;
    if (!create_image(new_color, VK_FORMAT_R8G8B8A8_UNORM, w, h,
                      VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                          VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      VK_IMAGE_ASPECT_COLOR_BIT)) {
        return;
    }
    if (!create_image(new_depth, c_.depth_format, w, h,
                      VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                      VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) {
        retire_image(new_color);
        return;
    }

    // Clear new images cleanly before first use.
    transition(new_color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    transition(new_depth, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue c0{};
    VkImageSubresourceRange cr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    api_.vkCmdClearColorImage(cb(), new_color.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c0, 1, &cr);
    VkClearDepthStencilValue d0{1.0f, 0u};
    VkImageSubresourceRange dr{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    api_.vkCmdClearDepthStencilImage(cb(), new_depth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &d0, 1, &dr);

    if (rt.color.image != VK_NULL_HANDLE) {
        // Preserve previously drawn region when a target grows vertically.
        const std::uint32_t old_h = std::min(rt.color.h, h);
        const std::uint32_t old_w = std::min(rt.color.w, w);
        transition(rt.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkImageCopy cc{};
        cc.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cc.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cc.extent = {old_w, old_h, 1};
        api_.vkCmdCopyImage(cb(), rt.color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, new_color.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cc);
        transition(rt.depth, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkImageCopy dc{};
        dc.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
        dc.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1};
        dc.extent = {old_w, old_h, 1};
        api_.vkCmdCopyImage(cb(), rt.depth.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, new_depth.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dc);
        retire_fb(rt.fb);
        retire_image(rt.color);
        retire_image(rt.depth);
    }

    // Re-register moved images so live_images_ points to rt.color / rt.depth!
    unregister_image(new_color);
    unregister_image(new_depth);
    rt.color = new_color;
    rt.depth = new_depth;
    register_image(rt.color);
    register_image(rt.depth);
    rt.height = height;
    create_framebuffer(rt);
}

VkBackend::RenderTarget &VkBackend::target_for(std::uint32_t address, std::uint32_t stride, std::uint32_t format,
                                               std::uint32_t needed_height) {
    stride = std::clamp<std::uint32_t>(stride, 1u, 1024u);
    needed_height = std::clamp<std::uint32_t>(needed_height, 1u, 1024u);
    auto it = targets_.find(address);
    if (it != targets_.end() && (it->second.stride != stride || it->second.format != format)) {
        submit_pending();
        retire_target(it->second);
        targets_.erase(it);
        it = targets_.end();
    }
    if (it == targets_.end()) {
        auto [inserted, _] = targets_.emplace(address, RenderTarget{});
        RenderTarget &rt = inserted->second;
        rt.address = address;
        rt.stride = stride;
        rt.width = stride;
        rt.format = format;
        allocate_target(rt, stride >= 480u ? std::max(needed_height, 272u) : needed_height);
        it = inserted;
        while (targets_.size() > 48) {
            auto victim = targets_.end();
            for (auto i = targets_.begin(); i != targets_.end(); ++i) {
                if (i != it && (victim == targets_.end() || i->second.last_use < victim->second.last_use)) victim = i;
            }
            if (victim == targets_.end()) break;
            retire_target(victim->second);
            targets_.erase(victim);
        }
    } else if (needed_height > it->second.height) {
        allocate_target(it->second, needed_height);
    }
    it->second.last_use = frame_;
    return it->second;
}

VkBackend::RenderTarget *VkBackend::find_target(std::uint32_t vram_offset, bool drawn_only) {
    if (const auto exact = targets_.find(vram_offset);
        exact != targets_.end() && (!drawn_only || exact->second.last_draw != 0)) {
        return &exact->second;
    }
    RenderTarget *best = nullptr;
    for (auto &[address, rt] : targets_) {
        if (vram_offset >= rt.address && vram_offset < rt.end() && (!drawn_only || rt.last_draw != 0)) {
            if (best == nullptr || rt.last_draw > best->last_draw) best = &rt;
        }
    }
    return best;
}

void VkBackend::keep_palette(std::uint64_t texture, std::uint64_t key) {
    std::vector<std::uint64_t> &keys = palettes_[texture];
    std::erase_if(keys, [&](std::uint64_t k) { return textures_.count(k) == 0; });
    if (keys.size() >= kPalettesKept) {
        const auto oldest = std::min_element(keys.begin(), keys.end(), [&](std::uint64_t a, std::uint64_t b) {
            return textures_.at(a).last_use < textures_.at(b).last_use;
        });
        CachedTexture &old = textures_.at(*oldest);
        if (old.last_use + 1 < frame_) {
            submit_pending();
            retire_image(old.img);
            textures_.erase(*oldest);
            keys.erase(oldest);
        }
    }
    keys.push_back(key);
}

void VkBackend::enforce_texture_budget() {
    if (texture_budget_bytes_ == 0 || textures_.empty()) {
        last_tex_vram_bytes_ = 0;
        return;
    }
    std::uint64_t total = 0;
    for (const auto &[key, t] : textures_) {
        total += t.bytes;
    }
    last_tex_vram_bytes_ = total;
    if (total <= texture_budget_bytes_) return; // zero-alloc fast path!
    std::vector<std::uint64_t> candidates;
    candidates.reserve(textures_.size());
    for (const auto &[key, t] : textures_) {
        if (t.img.image != VK_NULL_HANDLE && t.last_use + 2 < frame_) candidates.push_back(key);
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](std::uint64_t a, std::uint64_t b) { return textures_.at(a).last_use < textures_.at(b).last_use; });
    const std::uint64_t reduce = std::min(total - texture_budget_bytes_, texture_budget_bytes_ / 8);
    const std::uint64_t target = total - reduce;
    for (std::uint64_t key : candidates) {
        if (total <= target) break;
        const auto it = textures_.find(key);
        if (it == textures_.end()) continue;
        total -= it->second.bytes;
        submit_pending();
        retire_image(it->second.img);
        textures_.erase(it);
        ++report_tex_evictions_;
    }
    last_tex_vram_bytes_ = total;
}

std::uint64_t VkBackend::texture_for(const gpu::Ge &ge, float uv_xform[4]) {
    const auto info = ge.texture_info();
    tex_width_ = static_cast<float>(std::max(1u, info.width));
    tex_height_ = static_cast<float>(std::max(1u, info.height));
    uv_xform[0] = 1.0f;
    uv_xform[1] = 1.0f;
    uv_xform[2] = 0.0f;
    uv_xform[3] = 0.0f;

    const bool indexed = info.format >= 4 && info.format <= 7;
    // Render-to-texture: sampling directly from a GE render target in VRAM.
    if ((info.address & 0x0F000000u) == 0x04000000u && !indexed) {
        if (RenderTarget *rt = find_target(info.address & 0x001FFFFFu, true)) {
            const std::uint32_t offset_pixels = ((info.address & 0x001FFFFFu) - rt->address) / rt->bytes_per_pixel();
            const float ox = static_cast<float>(offset_pixels % rt->stride);
            const float oy = static_cast<float>(offset_pixels / rt->stride);
            uv_xform[0] = tex_width_ / static_cast<float>(rt->width);
            uv_xform[1] = tex_height_ / static_cast<float>(rt->height);
            uv_xform[2] = ox / static_cast<float>(rt->width);
            uv_xform[3] = oy / static_cast<float>(rt->height);
            if (rt != current_) return rt->color.id;

            // Self-sampling feedback copy.
            submit_pending();
            end_render_pass();
            const std::uint32_t w = rt->color.w, h = rt->color.h;
            if (copy_img_.image == VK_NULL_HANDLE || copy_img_.w != w || copy_img_.h != h) {
                retire_image(copy_img_);
                create_image(copy_img_, VK_FORMAT_R8G8B8A8_UNORM, w, h,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            }
            transition(rt->color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            transition(copy_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {w, h, 1};
            api_.vkCmdCopyImage(cb(), rt->color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_img_.image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
            transition(copy_img_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            transition(rt->color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            return copy_img_.id;
        }
    }

    // Decoded guest texture cached by parameters + content hash.
    std::uint64_t key = info.address;
    key = key * 1315423911u ^ (static_cast<std::uint64_t>(info.format) << 40u) ^
          (static_cast<std::uint64_t>(info.width) << 20u) ^ info.height ^
          (static_cast<std::uint64_t>(info.stride) << 48u) ^ (info.swizzled ? 0x8000000000000000ull : 0u);
    if (indexed) key ^= static_cast<std::uint64_t>(ge.reg(kClutFormat)) * 0x9E3779B97F4A7C15ull;
    const std::uint64_t palette = ge.palette_hash();
    if (palette != 0) {
        const std::uint64_t base_key = key;
        key ^= palette * 0xC2B2AE3D27D4EB4Full;
        if (textures_.find(key) == textures_.end()) keep_palette(base_key, key);
    }

    CachedTexture &t = textures_[key];
    t.last_use = frame_;
    const bool in_vram = (info.address & 0x0F000000u) == 0x04000000u;
    const bool clut_changed = indexed && palette == 0 && t.checked_clut != ge.clut_generation();
    // Adaptive lazy texture verification: VRAM textures and recently-mutated textures verify every frame; static
    // main-RAM textures stable for >= 8 frames stagger verification every 4th frame (zero spike frames, ~4x less hash work).
    const bool due_recheck =
        !lazy_tex_enabled_ || in_vram || t.stable_frames < 8u || (((frame_ + (key >> 4u)) & 3u) == 0u);
    const bool stale = t.img.image == VK_NULL_HANDLE || clut_changed || (t.checked_frame != frame_ && due_recheck);
    if (stale) {
        std::uint64_t texels = 0;
        const std::uint64_t hash = ge.texture_hash(&texels, palette == 0);
        const bool changed = palette != 0 ? texels != t.texels : hash != t.hash;
        t.checked_frame = frame_;
        t.checked_clut = ge.clut_generation();
        t.hash = hash;
        t.texels = texels;
        if (t.img.image == VK_NULL_HANDLE || changed) {
            t.stable_frames = 0u;
            submit_pending();
            const std::uint32_t tw = std::max(1u, info.width), th = std::max(1u, info.height);
            pixels_.resize(static_cast<std::size_t>(tw) * th);
            ge.decode_texture(pixels_.data());
            // When interpolating or changing size, allocate a fresh image so in-flight / replay draws keep the old one.
            if (t.img.image == VK_NULL_HANDLE || t.img.w != tw || t.img.h != th || interpolate_) {
                retire_image(t.img);
                create_image(t.img, VK_FORMAT_R8G8B8A8_UNORM, tw, th,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            }
            const VkDeviceSize byte_count = static_cast<VkDeviceSize>(tw) * th * 4u;
            Alloc a = alloc_upload(byte_count, 16);
            if (a.cpu != nullptr && t.img.image != VK_NULL_HANDLE) {
                std::memcpy(a.cpu, pixels_.data(), static_cast<std::size_t>(byte_count));
                transition(t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {tw, th, 1}};
                api_.vkCmdCopyBufferToImage(cb(), a.buf, t.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
                transition(t.img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
            t.width = tw;
            t.height = th;
            t.bytes = byte_count;
        } else if (t.stable_frames < 1000u) {
            ++t.stable_frames;
        }
    }
    return t.img.id;
}

void VkBackend::apply_state(const gpu::Ge &ge) {
    DrawSetup setup;
    setup.key = state_key_;
    const std::uint32_t fb = ge.reg(kFramebufPtr) & 0x1FFFF0u;
    const std::uint32_t stride = ge.reg(kFramebufWidth) & 0x7FCu;
    const std::uint32_t format = ge.reg(kFramebufPixFormat) & 3u;
    const std::uint32_t sy2 = (ge.reg(kScissor2) >> 10u) & 0x3FFu;
    RenderTarget &rt = target_for(fb, stride == 0 ? 512u : stride, format, sy2 + 1u);
    current_ = &rt;
    rt.last_draw = frame_;
    through_ = (ge.reg(kVertexType) & (1u << 23u)) != 0;
    setup.through = through_;
    setup.cullable = draw_cullable_;
    setup.target = rt.address;

    const bool clear = (ge.reg(kClearMode) & 1u) != 0;
    const bool textured = !clear && (ge.reg(kTextureMapEnable) & 1u) != 0;
    tex_width_ = tex_height_ = 1.0f;
    if (textured) {
        setup.texture_id = texture_for(ge, setup.uv_xform);
        setup.self_sampled = setup.texture_id == copy_img_.id && copy_img_.id != 0;
        setup.tex_width = tex_width_;
        setup.tex_height = tex_height_;
    }
    setup_ = setup;
}

void VkBackend::update_stretch() {
    const float wide = live_->wide_aspect.load(std::memory_order_relaxed);
    frame_stretch_ = wide > 0.0f ? wide / (480.0f / 272.0f) : 1.0f;
}

void VkBackend::draw_batch() {
    if (batch_.empty() && raw_batch_.empty()) return;
    setup_.layer = batch_layer_;
    if (setup_.through && !batch_.empty()) {
        // Widescreen 2D narrowing over 3D scenes so HUD stays proportional.
        float x1 = 1e9f, y1 = 1e9f, x2 = -1e9f, y2 = -1e9f;
        for (const GpuVertex &v : batch_) {
            x1 = std::min(x1, v.x);
            y1 = std::min(y1, v.y);
            x2 = std::max(x2, v.x);
            y2 = std::max(y2, v.y);
        }
        const bool whole_screen =
            (key_reg(setup_.key, kClearMode) & 1u) != 0 || setup_.self_sampled || !shown_target(setup_.target) ||
            (x2 - x1 >= 448.0f && y2 - y1 >= 32.0f && (x1 < 8.0f || x2 > 472.0f)) || (y2 - y1 >= 256.0f) ||
            (x1 <= 0.5f && x2 >= 479.5f && (y1 <= 0.5f || y2 >= 271.5f));
        if (!whole_screen && (frame_has_3d_ || last_flip_had_3d_) && frame_stretch_ > 1.0f) {
            const float narrow = 1.0f / frame_stretch_;
            const float toward = x2 <= 220.0f ? 0.0f : (x1 >= 260.0f ? 480.0f : 240.0f);
            bool inside = true;
            for (GpuVertex &v : batch_) {
                v.x = toward + (v.x - toward) * narrow;
                inside = inside && v.u >= -1e-3f && v.u <= 1.001f && v.v >= -1e-3f && v.v <= 1.001f;
            }
            setup_.wide[0] = narrow;
            setup_.wide[1] = toward;
            setup_.wide_clamp = inside;
        }
    } else if (!batch_.empty() && shown_target(setup_.target)) {
        if ((key_reg(setup_.key, kClearMode) & 1u) == 0) frame_has_3d_ = true;
    }

    if (interpolate_) {
        if (tape_.size() >= 20000) {
            tape_.clear();
            touched_.insert(~0u);
        }
        TapeEntry te{};
        te.setup = setup_;
        te.vertices = batch_;
        te.origins = batch_origins_;
        te.raw = raw_batch_;
        te.runs = raw_runs_;
        te.raw_complete = raw_complete_;
        tape_.push_back(std::move(te));
    }

    if (!batch_.empty()) {
        if ((key_reg(setup_.key, kClearMode) & 1u) != 0) setup_.clear_stencil = batch_.front().color[3];
        pending_.push_back({setup_, static_cast<std::uint32_t>(pending_vertices_.size()),
                            static_cast<std::uint32_t>(batch_.size())});
        pending_vertices_.insert(pending_vertices_.end(), batch_.begin(), batch_.end());
        if (pending_vertices_.size() >= kPendingVertices) submit_pending();
    }

    batch_.clear();
    batch_origins_.clear();
    raw_batch_.clear();
    raw_runs_.clear();
    raw_complete_ = true;
}

void VkBackend::emit_draw(VkCommandBuffer cmd, const DrawSetup &setup, RenderTarget &rt, VkBuffer vb,
                          VkDeviceSize vb_off, std::uint32_t first, std::uint32_t count) {
    const auto R = [&](std::uint32_t reg) { return key_reg(setup.key, reg); };
    const bool clear = (R(kClearMode) & 1u) != 0;
    const bool textured = !clear && (R(kTextureMapEnable) & 1u) != 0;

    VkImg *tex_img = &dummy_white_;
    int sampler_idx = 3; // nearest + clamp_s + clamp_t
    if (textured) {
        if (VkImg *found = find_image(setup.texture_id)) tex_img = found;
        const bool resized = setup.wide[0] < 1.0f;
        const TextureSampling sampling = resolve_texture_sampling({
            live_->texture_filter.load(std::memory_order_relaxed),
            (R(kTexFilter) & 0x100u) != 0,
            setup.through,
            resized,
            false,
            false,
            0,
        });
        const bool clamp = resized && setup.wide_clamp;
        const bool cs = clamp || (R(kTexWrap) & 1u) != 0;
        const bool ct = clamp || (R(kTexWrap) & 0x100u) != 0;
        sampler_idx = (sampling.linear ? 4 : 0) | (cs ? 2 : 0) | (ct ? 1 : 0);
    }

    // Ensure sampled image is in SHADER_READ_ONLY_OPTIMAL before starting/continuing the render pass.
    if (tex_img->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        transition(*tex_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    begin_render_pass(rt);
    cmd = cur().cmd;

    float blend_constants[4];
    std::uint32_t stencil_ref = 0, stencil_cmp = 0xFFu, stencil_write = 0u;
    const std::uint64_t pkey = make_pipeline_key(setup, blend_constants, stencil_ref, stencil_cmp, stencil_write);
    VkPipeline pipe = get_pipeline(pkey);
    if (pipe == VK_NULL_HANDLE) return;

    if (pipe != bound_pipe_) {
        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        bound_pipe_ = pipe;
    }
    const std::uint64_t tex_key = (tex_img->id << 4u) | static_cast<std::uint64_t>(sampler_idx & 7);
    if (tex_key != bound_tex_key_ || draw_pipeline_layout_ != bound_tex_layout_) {
        bind_draw_texture(cmd, *tex_img, sampler_idx, draw_pipeline_layout_);
        bound_tex_key_ = tex_key;
        bound_tex_layout_ = draw_pipeline_layout_;
    }

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(rt.color.w), static_cast<float>(rt.color.h), 0.0f, 1.0f};
    api_.vkCmdSetViewport(cmd, 0, 1, &vp);

    const std::uint32_t sx1 = R(kScissor1) & 0x3FFu, sy1 = (R(kScissor1) >> 10u) & 0x3FFu;
    const std::uint32_t sx2 = R(kScissor2) & 0x3FFu, sy2 = (R(kScissor2) >> 10u) & 0x3FFu;
    const std::uint32_t x2 = std::min(sx2, rt.width - 1u), y2 = std::min(sy2, rt.height - 1u);
    VkRect2D sc{{0, 0}, {0, 0}};
    if (sx1 <= x2 && sy1 <= y2) {
        if (setup.wide[0] != 1.0f) {
            const auto across = [&](float p) {
                return static_cast<std::int32_t>(std::lround((setup.wide[1] + (p - setup.wide[1]) * setup.wide[0]) *
                                                             static_cast<float>(scale_)));
            };
            const std::int32_t left = std::clamp<std::int32_t>(across(static_cast<float>(sx1)), 0, static_cast<std::int32_t>(rt.color.w));
            const std::int32_t right = std::clamp<std::int32_t>(across(static_cast<float>(x2 + 1u)), left, static_cast<std::int32_t>(rt.color.w));
            const std::int32_t top = std::clamp<std::int32_t>(static_cast<std::int32_t>(sy1) * scale_, 0, static_cast<std::int32_t>(rt.color.h));
            const std::int32_t bottom = std::clamp<std::int32_t>(static_cast<std::int32_t>(y2 + 1u) * scale_, top, static_cast<std::int32_t>(rt.color.h));
            sc = {{left, top}, {static_cast<std::uint32_t>(right - left), static_cast<std::uint32_t>(bottom - top)}};
        } else {
            const std::int32_t left = std::clamp<std::int32_t>(static_cast<std::int32_t>(sx1) * scale_, 0, static_cast<std::int32_t>(rt.color.w));
            const std::int32_t top = std::clamp<std::int32_t>(static_cast<std::int32_t>(sy1) * scale_, 0, static_cast<std::int32_t>(rt.color.h));
            const std::uint32_t sw = std::min<std::uint32_t>((x2 - sx1 + 1u) * static_cast<std::uint32_t>(scale_),
                                                             rt.color.w - static_cast<std::uint32_t>(left));
            const std::uint32_t sh = std::min<std::uint32_t>((y2 - sy1 + 1u) * static_cast<std::uint32_t>(scale_),
                                                             rt.color.h - static_cast<std::uint32_t>(top));
            sc = {{left, top}, {sw, sh}};
        }
    }
    api_.vkCmdSetScissor(cmd, 0, 1, &sc);
    api_.vkCmdSetBlendConstants(cmd, blend_constants);
    api_.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_ref);
    api_.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_cmp);
    api_.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_write);

    DrawPushConstants pc{};
    std::copy(setup.uv_xform, setup.uv_xform + 4, pc.uv_xform);
    unpack_rgb(R(kTexEnvColor), pc.env_clear);
    pc.env_clear[3] = clear ? 1.0f : 0.0f;
    unpack_rgb(R(kFogColor), pc.fog_enable);
    pc.fog_enable[3] = (!clear && !setup.through && (R(kFogEnable) & 1u) != 0) ? 1.0f : 0.0f;
    pc.target_zrange[0] = static_cast<float>(rt.width);
    pc.target_zrange[1] = static_cast<float>(rt.height);
    const std::uint32_t minz = R(kMinZ) & 0xFFFFu, maxz = R(kMaxZ) & 0xFFFFu;
    const bool zrange = !clear && !setup.through && maxz != 0 && (minz != 0 || maxz != 0xFFFFu);
    pc.target_zrange[2] = static_cast<float>(minz);
    pc.target_zrange[3] = static_cast<float>(maxz);

    const std::uint32_t func = R(kTexFunc);
    pc.flags[0] = (textured ? 1u : 0u) | ((func & 7u) << 1u) | ((func & 0x100u) != 0 ? 16u : 0u) |
                  ((func & 0x10000u) != 0 ? 32u : 0u);
    pc.flags[1] = (!clear && (R(kAlphaTestEnable) & 1u) != 0) ? R(kAlphaTest) : 1u;
    pc.flags[2] = zrange ? 1u : 0u;
    pc.flags[3] = 0u;
    api_.vkCmdPushConstants(cmd, draw_pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                            sizeof pc, &pc);

    if (vb != bound_vb_ || vb_off != bound_vb_off_) {
        api_.vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
        bound_vb_ = vb;
        bound_vb_off_ = vb_off;
    }
    api_.vkCmdDraw(cmd, count, 1, first, 0);
}

void VkBackend::emit_hw_draw(VkCommandBuffer cmd, const DrawSetup &setup, RenderTarget &rt, VkBuffer vb,
                             VkDeviceSize vb_off, std::uint32_t vfirst, std::uint32_t vcount, VkBuffer ib,
                             VkDeviceSize ib_off, std::uint32_t ifirst, std::uint32_t icount,
                             std::uint32_t ubo_dyn_off, bool hw_fast) {
    const auto R = [&](std::uint32_t reg) { return key_reg(setup.key, reg); };
    const bool clear = (R(kClearMode) & 1u) != 0;
    const bool textured = !clear && (R(kTextureMapEnable) & 1u) != 0;

    VkImg *tex_img = &dummy_white_;
    int sampler_idx = 3;
    if (textured) {
        if (VkImg *found = find_image(setup.texture_id)) tex_img = found;
        const TextureSampling sampling = resolve_texture_sampling({
            live_->texture_filter.load(std::memory_order_relaxed),
            (R(kTexFilter) & 0x100u) != 0,
            false,
            false,
            false,
            false,
            0,
        });
        const bool cs = (R(kTexWrap) & 1u) != 0;
        const bool ct = (R(kTexWrap) & 0x100u) != 0;
        sampler_idx = (sampling.linear ? 4 : 0) | (cs ? 2 : 0) | (ct ? 1 : 0);
    }

    if (tex_img->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        transition(*tex_img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    begin_render_pass(rt);
    cmd = cur().cmd;

    float blend_constants[4];
    std::uint32_t stencil_ref = 0, stencil_cmp = 0xFFu, stencil_write = 0u;
    const std::uint64_t pkey =
        make_pipeline_key(setup, blend_constants, stencil_ref, stencil_cmp, stencil_write) | (1ull << 52u) |
        (hw_fast ? (1ull << 53u) : 0ull);
    VkPipeline pipe = get_pipeline(pkey);
    if (pipe == VK_NULL_HANDLE) return;

    if (pipe != bound_pipe_) {
        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        bound_pipe_ = pipe;
    }
    const std::uint64_t tex_key = (tex_img->id << 4u) | static_cast<std::uint64_t>(sampler_idx & 7);
    if (tex_key != bound_tex_key_ || hw_pipeline_layout_ != bound_tex_layout_) {
        bind_draw_texture(cmd, *tex_img, sampler_idx, hw_pipeline_layout_);
        bound_tex_key_ = tex_key;
        bound_tex_layout_ = hw_pipeline_layout_;
    }
    api_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, hw_pipeline_layout_, 1, 1, &cur().hw_ubo_set, 1,
                                 &ubo_dyn_off);

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(rt.color.w), static_cast<float>(rt.color.h), 0.0f, 1.0f};
    api_.vkCmdSetViewport(cmd, 0, 1, &vp);

    const std::uint32_t sx1 = R(kScissor1) & 0x3FFu, sy1 = (R(kScissor1) >> 10u) & 0x3FFu;
    const std::uint32_t sx2 = R(kScissor2) & 0x3FFu, sy2 = (R(kScissor2) >> 10u) & 0x3FFu;
    const std::uint32_t x2 = std::min(sx2, rt.width - 1u), y2 = std::min(sy2, rt.height - 1u);
    VkRect2D sc{{0, 0}, {0, 0}};
    if (sx1 <= x2 && sy1 <= y2) {
        const std::int32_t left = std::clamp<std::int32_t>(static_cast<std::int32_t>(sx1) * scale_, 0, static_cast<std::int32_t>(rt.color.w));
        const std::int32_t top = std::clamp<std::int32_t>(static_cast<std::int32_t>(sy1) * scale_, 0, static_cast<std::int32_t>(rt.color.h));
        const std::uint32_t sw = std::min<std::uint32_t>((x2 - sx1 + 1u) * static_cast<std::uint32_t>(scale_),
                                                         rt.color.w - static_cast<std::uint32_t>(left));
        const std::uint32_t sh = std::min<std::uint32_t>((y2 - sy1 + 1u) * static_cast<std::uint32_t>(scale_),
                                                         rt.color.h - static_cast<std::uint32_t>(top));
        sc = {{left, top}, {sw, sh}};
    }
    api_.vkCmdSetScissor(cmd, 0, 1, &sc);
    api_.vkCmdSetBlendConstants(cmd, blend_constants);
    api_.vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_ref);
    api_.vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_cmp);
    api_.vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, stencil_write);

    DrawPushConstants pc{};
    std::copy(setup.uv_xform, setup.uv_xform + 4, pc.uv_xform);
    unpack_rgb(R(kTexEnvColor), pc.env_clear);
    pc.env_clear[3] = 0.0f;
    unpack_rgb(R(kFogColor), pc.fog_enable);
    pc.fog_enable[3] = ((R(kFogEnable) & 1u) != 0) ? 1.0f : 0.0f;
    pc.target_zrange[0] = static_cast<float>(rt.width);
    pc.target_zrange[1] = static_cast<float>(rt.height);
    const std::uint32_t minz = R(kMinZ) & 0xFFFFu, maxz = R(kMaxZ) & 0xFFFFu;
    const bool zrange = maxz != 0 && (minz != 0 || maxz != 0xFFFFu);
    pc.target_zrange[2] = static_cast<float>(minz);
    pc.target_zrange[3] = static_cast<float>(maxz);

    const std::uint32_t func = R(kTexFunc);
    pc.flags[0] = (textured ? 1u : 0u) | ((func & 7u) << 1u) | ((func & 0x100u) != 0 ? 16u : 0u) |
                  ((func & 0x10000u) != 0 ? 32u : 0u);
    pc.flags[1] = ((R(kAlphaTestEnable) & 1u) != 0) ? R(kAlphaTest) : 1u;
    pc.flags[2] = zrange ? 1u : 0u;
    pc.flags[3] = 0u;
    api_.vkCmdPushConstants(cmd, hw_pipeline_layout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                            sizeof pc, &pc);

    if (vb != bound_vb_ || vb_off != bound_vb_off_) {
        api_.vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
        bound_vb_ = vb;
        bound_vb_off_ = vb_off;
    }
    if (icount > 0u) {
        if (ib != bound_ib_ || ib_off != bound_ib_off_) {
            api_.vkCmdBindIndexBuffer(cmd, ib, ib_off, VK_INDEX_TYPE_UINT32);
            bound_ib_ = ib;
            bound_ib_off_ = ib_off;
        }
        api_.vkCmdDrawIndexed(cmd, icount, 1, ifirst, static_cast<std::int32_t>(vfirst), 0);
    } else {
        api_.vkCmdDraw(cmd, vcount, 1, vfirst, 0);
    }
}

void VkBackend::submit_pending() {
    if (pending_.empty()) return;
    HwArena &arena = interpolate_ ? tape_hw_ : pending_hw_arena_;
    const std::size_t hv_count = arena.verts.size() - pending_hw_vstart_;
    const std::size_t hi_count = arena.indices.size() - pending_hw_istart_;
    const std::size_t hu_count = arena.ubos.size() - pending_hw_ustart_;

    const VkDeviceSize vbytes = static_cast<VkDeviceSize>(pending_vertices_.size()) * sizeof(GpuVertex);
    const VkDeviceSize hvbytes = static_cast<VkDeviceSize>(hv_count) * sizeof(gpu::HwVertex);
    const VkDeviceSize hibytes = static_cast<VkDeviceSize>(hi_count) * sizeof(std::uint32_t);
    const VkDeviceSize hubytes = static_cast<VkDeviceSize>(hu_count) * ubo_stride_;
    const VkDeviceSize total_need = vbytes + hvbytes + hibytes + hubytes + ubo_align_ * 4u;

    ensure_recording();
    if (cur().upload_used + total_need > cur().upload.size) {
        submit_frame(true, false);
        ensure_recording();
        if (total_need > cur().upload.size) {
            pending_.clear();
            pending_vertices_.clear();
            if (interpolate_) {
                pending_hw_vstart_ = tape_hw_.verts.size();
                pending_hw_istart_ = tape_hw_.indices.size();
                pending_hw_ustart_ = tape_hw_.ubos.size();
            } else {
                pending_hw_arena_.clear();
                pending_hw_vstart_ = pending_hw_istart_ = pending_hw_ustart_ = 0;
            }
            return;
        }
    }

    Alloc a_v{}, a_hv{}, a_hi{}, a_hu{};
    if (vbytes > 0) {
        a_v = alloc_upload(vbytes, 16);
        if (a_v.cpu != nullptr) std::memcpy(a_v.cpu, pending_vertices_.data(), static_cast<std::size_t>(vbytes));
    }
    if (hvbytes > 0) {
        a_hv = alloc_upload(hvbytes, 16);
        if (a_hv.cpu != nullptr) {
            std::memcpy(a_hv.cpu, arena.verts.data() + pending_hw_vstart_, static_cast<std::size_t>(hvbytes));
        }
    }
    if (hibytes > 0) {
        a_hi = alloc_upload(hibytes, 16);
        if (a_hi.cpu != nullptr) {
            std::memcpy(a_hi.cpu, arena.indices.data() + pending_hw_istart_, static_cast<std::size_t>(hibytes));
        }
    }
    if (hubytes > 0) {
        a_hu = alloc_upload(hubytes, ubo_align_);
        if (a_hu.cpu != nullptr) {
            for (std::size_t i = 0; i < hu_count; ++i) {
                std::memcpy(a_hu.cpu + static_cast<VkDeviceSize>(i) * ubo_stride_, &arena.ubos[pending_hw_ustart_ + i],
                            sizeof(gpu::HwUniforms));
            }
        }
    }

    // Pre-transition sampled textures before opening the render pass so Mali/Adreno TBDR stays in ONE unbroken pass!
    if (!in_render_pass_) {
        for (const PendingDraw &d : pending_) {
            if (d.setup.texture_id == 0) continue;
            if (VkImg *im = find_image(d.setup.texture_id);
                im != nullptr && im->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                const auto tgt = targets_.find(d.setup.target);
                if (tgt != targets_.end() && tgt->second.color.id == im->id) continue;
                transition(*im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
        }
    }

    VkCommandBuffer cmd = cb();
    for (const PendingDraw &d : pending_) {
        const auto it = targets_.find(d.setup.target);
        if (it == targets_.end()) continue;
        if (d.is_hw) {
            if (a_hv.cpu == nullptr || a_hu.cpu == nullptr) continue;
            const std::uint32_t ubo_off =
                static_cast<std::uint32_t>(a_hu.off + static_cast<VkDeviceSize>(d.hw_ubo_idx) * ubo_stride_);
            emit_hw_draw(cmd, d.setup, it->second, a_hv.buf, a_hv.off, d.hw_vfirst, d.hw_vcount, a_hi.buf, a_hi.off,
                         d.hw_ifirst, d.hw_icount, ubo_off, d.hw_fast);
        } else {
            if (a_v.cpu == nullptr) continue;
            emit_draw(cmd, d.setup, it->second, a_v.buf, a_v.off, d.first, d.count);
        }
    }
    pending_.clear();
    pending_vertices_.clear();
    if (interpolate_) {
        pending_hw_vstart_ = tape_hw_.verts.size();
        pending_hw_istart_ = tape_hw_.indices.size();
        pending_hw_ustart_ = tape_hw_.ubos.size();
    } else {
        pending_hw_arena_.clear();
        pending_hw_vstart_ = pending_hw_istart_ = pending_hw_ustart_ = 0;
    }
}

// ---------------------------------------------------------------- transfers & readback

void VkBackend::upload_rect(RenderTarget &rt, std::uint32_t x, std::uint32_t y, std::uint32_t w, std::uint32_t h) {
    if (w == 0 || h == 0) return;
    const std::uint32_t bpp = rt.bytes_per_pixel();
    pixels_.resize(static_cast<std::size_t>(w) * h);
    for (std::uint32_t row = 0; row < h; ++row) {
        const std::uint32_t address = 0x04000000u + rt.address + ((y + row) * rt.stride + x) * bpp;
        const std::uint8_t *p = memory_.raw_pointer(address, w * bpp);
        for (std::uint32_t col = 0; col < w; ++col) {
            pixels_[static_cast<std::size_t>(row) * w + col] = p != nullptr ? framebuffer_pixel(p + col * bpp, rt.format) : 0u;
        }
    }
    end_render_pass();
    if (upload_img_.image == VK_NULL_HANDLE || upload_img_.w < w || upload_img_.h < h) {
        retire_image(upload_img_);
        create_image(upload_img_, VK_FORMAT_R8G8B8A8_UNORM, std::max(w, 512u), std::max(h, 512u),
                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * h * 4u;
    Alloc a = alloc_upload(bytes, 16);
    if (a.cpu == nullptr || upload_img_.image == VK_NULL_HANDLE) return;
    std::memcpy(a.cpu, pixels_.data(), static_cast<std::size_t>(bytes));
    transition(upload_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy copy{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    api_.vkCmdCopyBufferToImage(cb(), a.buf, upload_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    transition(upload_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(rt.color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<std::int32_t>(w), static_cast<std::int32_t>(h), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[0] = {static_cast<std::int32_t>(x) * scale_, static_cast<std::int32_t>(y) * scale_, 0};
    blit.dstOffsets[1] = {static_cast<std::int32_t>(x + w) * scale_, static_cast<std::int32_t>(y + h) * scale_, 1};
    api_.vkCmdBlitImage(cb(), upload_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rt.color.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
}

void VkBackend::copy_to_ram(RenderTarget &from, std::uint32_t src, std::uint32_t sx, std::uint32_t sy, std::uint32_t dst,
                            std::uint32_t dst_stride, std::uint32_t dx, std::uint32_t dy, std::uint32_t width,
                            std::uint32_t height) {
    const std::uint32_t bpp = from.bytes_per_pixel();
    const std::uint32_t src_offset = ((src & 0x001FFFFFu) - from.address) / bpp;
    const std::uint32_t fx = src_offset % from.stride + sx, fy = src_offset / from.stride + sy;
    if (fx >= from.width || fy >= from.height) return;
    width = std::min(width, from.width - fx);
    height = std::min(height, from.height - fy);
    if (width == 0 || height == 0) return;

    end_render_pass();
    VkImg tmp;
    VkBuf buf;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(width) * height * 4u;
    if (!create_image(tmp, VK_FORMAT_R8G8B8A8_UNORM, width, height,
                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT) ||
        !create_buffer(buf, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, true)) {
        retire_image(tmp);
        destroy_buffer(buf);
        return;
    }
    transition(from.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(tmp, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {static_cast<std::int32_t>(fx) * scale_, static_cast<std::int32_t>(fy) * scale_, 0};
    blit.srcOffsets[1] = {static_cast<std::int32_t>(fx + width) * scale_, static_cast<std::int32_t>(fy + height) * scale_, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<std::int32_t>(width), static_cast<std::int32_t>(height), 1};
    api_.vkCmdBlitImage(cb(), from.color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmp.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    transition(tmp, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {width, height, 1}};
    api_.vkCmdCopyImageToBuffer(cb(), tmp.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf.buf, 1, &copy);
    auto mb = vk::make<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    api_.vkCmdPipelineBarrier(cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    submit_frame(true, false);

    const auto *rgba = static_cast<const std::uint8_t *>(buf.mapped);
    for (std::uint32_t y = 0; y < height; ++y) {
        std::uint8_t *row = memory_.raw_pointer(dst + ((dy + y) * dst_stride + dx) * bpp, width * bpp);
        if (row == nullptr) continue;
        const std::uint8_t *line = rgba + static_cast<std::size_t>(y) * width * 4u;
        if (from.format == 3) {
            std::memcpy(row, line, width * 4u);
        } else {
            for (std::uint32_t x = 0; x < width; ++x) pack_pixel(line + x * 4u, from.format, row + x * bpp);
        }
    }
    retire_image(tmp);
    destroy_buffer(buf);
}

void VkBackend::block_transfer(std::uint32_t src, std::uint32_t, std::uint32_t sx, std::uint32_t sy, std::uint32_t dst,
                               std::uint32_t dst_stride, std::uint32_t dx, std::uint32_t dy, std::uint32_t width,
                               std::uint32_t height, std::uint32_t bpp) {
    draw_batch();
    submit_pending();
    have_state_ = false;
    const bool src_vram = (src & 0x0F000000u) == 0x04000000u, dst_vram = (dst & 0x0F000000u) == 0x04000000u;
    RenderTarget *from = src_vram ? find_target(src & 0x001FFFFFu, true) : nullptr;
    if (!dst_vram) {
        if (from != nullptr && from->bytes_per_pixel() == bpp) {
            copy_to_ram(*from, src, sx, sy, dst, dst_stride, dx, dy, width, height);
        }
        return;
    }
    const std::uint32_t dst_off = dst & 0x001FFFF0u;
    std::uint32_t format = bpp == 4 ? 3u : 1u;
    if (const auto existing = targets_.find(dst_off); existing != targets_.end() && existing->second.bytes_per_pixel() == bpp) {
        format = existing->second.format;
    }
    if (from != nullptr && from->bytes_per_pixel() == bpp) {
        const std::uint32_t src_offset = ((src & 0x001FFFFFu) - from->address) / bpp;
        const std::uint32_t fx = src_offset % from->stride + sx, fy = src_offset / from->stride + sy;
        RenderTarget &to = target_for(dst_off, dst_stride, format, dy + height);
        to.last_draw = frame_;
        touched_.insert(to.address);
        end_render_pass();

        VkImg *src_img = &from->color;
        if (from == &to) {
            if (copy_img_.image == VK_NULL_HANDLE || copy_img_.w != from->color.w || copy_img_.h != from->color.h) {
                retire_image(copy_img_);
                create_image(copy_img_, VK_FORMAT_R8G8B8A8_UNORM, from->color.w, from->color.h,
                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_IMAGE_ASPECT_COLOR_BIT);
            }
            transition(from->color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            transition(copy_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.extent = {from->color.w, from->color.h, 1};
            api_.vkCmdCopyImage(cb(), from->color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, copy_img_.image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
            src_img = &copy_img_;
        }
        transition(*src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(to.color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {static_cast<std::int32_t>(fx) * scale_, static_cast<std::int32_t>(fy) * scale_, 0};
        blit.srcOffsets[1] = {static_cast<std::int32_t>(fx + width) * scale_, static_cast<std::int32_t>(fy + height) * scale_, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[0] = {static_cast<std::int32_t>(dx) * scale_, static_cast<std::int32_t>(dy) * scale_, 0};
        blit.dstOffsets[1] = {static_cast<std::int32_t>(dx + width) * scale_, static_cast<std::int32_t>(dy + height) * scale_, 1};
        api_.vkCmdBlitImage(cb(), src_img->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.color.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        return;
    }
    if (RenderTarget *to = find_target(dst & 0x001FFFFFu, true)) {
        touched_.insert(to->address);
        const std::uint32_t offset = ((dst & 0x001FFFFFu) - to->address) / to->bytes_per_pixel();
        upload_rect(*to, offset % to->stride + dx, offset / to->stride + dy, width, height);
    }
}

void VkBackend::copy_shown_to_vram(RenderTarget *shown) {
    if (!vram_readback_enabled_) return;
    constexpr std::uint32_t kW = 480, kH = 272;
    if (pending_readback_.active) {
        const FrameSlot &f = frames_[static_cast<std::size_t>(pending_readback_.slot)];
        if (frame_ >= pending_readback_.submitted_flip + kFrames ||
            !f.submitted || api_.vkGetFenceStatus(dev_, f.fence) == VK_SUCCESS) {
            const PendingReadback p = pending_readback_;
            pending_readback_.active = false;
            if (readback_buf_.mapped != nullptr) {
                const auto *rgba = static_cast<const std::uint8_t *>(readback_buf_.mapped);
                const std::uint32_t bpp = p.format == 3 ? 4u : 2u;
                for (std::uint32_t y = 0; y < p.height; ++y) {
                    std::uint8_t *row = memory_.raw_pointer(0x04000000u + p.address + y * p.stride * bpp, p.width * bpp);
                    if (row == nullptr) continue;
                    const std::uint8_t *line = rgba + static_cast<std::size_t>(y) * p.width * 4u;
                    if (p.format == 3) {
                        std::memcpy(row, line, p.width * 4u);
                        continue;
                    }
                    for (std::uint32_t x = 0; x < p.width; ++x) pack_pixel(line + x * 4u, p.format, row + x * bpp);
                }
            }
        } else {
            return;
        }
    }

#if defined(__ANDROID__)
    constexpr std::uint64_t kReadbackEveryFlips = 16;
#else
    constexpr std::uint64_t kReadbackEveryFlips = 4;
#endif
    if (shown == nullptr || (shown->copied != 0 && frame_ + 1 - shown->copied < kReadbackEveryFlips)) return;
    shown->copied = frame_ + 1;
    if (readback_img_.image == VK_NULL_HANDLE) {
        if (!create_image(readback_img_, VK_FORMAT_R8G8B8A8_UNORM, kW, kH,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT) ||
            !create_buffer(readback_buf_, static_cast<VkDeviceSize>(kW) * kH * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           true, true)) {
            return;
        }
    }
    const std::uint32_t w = std::min(kW, shown->width), h = std::min(kH, shown->height);
    end_render_pass();
    transition(shown->color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(readback_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<std::int32_t>(w) * scale_, static_cast<std::int32_t>(h) * scale_, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<std::int32_t>(w), static_cast<std::int32_t>(h), 1};
    api_.vkCmdBlitImage(cb(), shown->color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_img_.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    transition(readback_img_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copy{0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {w, h, 1}};
    api_.vkCmdCopyImageToBuffer(cb(), readback_img_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf_.buf, 1, &copy);
    auto mb = vk::make<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    api_.vkCmdPipelineBarrier(cb(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    pending_readback_ = {true, frame_slot_, frame_, shown->address, shown->stride, shown->format, w, h};
}

// ---------------------------------------------------------------- presentation & overlay

void VkBackend::update_overlay_image(bool &visible, float &aspect, float &alpha) {
    visible = false;
    aspect = 480.0f / 272.0f;
    alpha = 1.0f;
    if (overlay_ == nullptr) return;
    std::vector<std::uint32_t> copy;
    int w = 0, h = 0;
    bool upload = false;
    {
        std::lock_guard lock(overlay_->mutex);
        visible = overlay_->visible && overlay_->width > 0 && overlay_->height > 0 && !overlay_->pixels.empty();
        if (!visible) return;
        if (overlay_->aspect > 0.0f) aspect = overlay_->aspect;
        if (overlay_->generation != overlay_gen_) {
            overlay_gen_ = overlay_->generation;
            w = overlay_->width;
            h = overlay_->height;
            copy = overlay_->pixels;
            upload = true;
        }
    }
    if (upload) {
        end_render_pass();
        if (overlay_img_.image == VK_NULL_HANDLE || overlay_img_.w != static_cast<std::uint32_t>(w) ||
            overlay_img_.h != static_cast<std::uint32_t>(h)) {
            retire_image(overlay_img_);
            create_image(overlay_img_, VK_FORMAT_R8G8B8A8_UNORM, static_cast<std::uint32_t>(w),
                         static_cast<std::uint32_t>(h), VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT);
        }
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(w) * static_cast<VkDeviceSize>(h) * 4u;
        Alloc a = alloc_upload(bytes, 16);
        if (a.cpu != nullptr && overlay_img_.image != VK_NULL_HANDLE) {
            std::memcpy(a.cpu, copy.data(), static_cast<std::size_t>(bytes));
            transition(overlay_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0},
                                {static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 1}};
            api_.vkCmdCopyBufferToImage(cb(), a.buf, overlay_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
            transition(overlay_img_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
    }
    visible = overlay_img_.image != VK_NULL_HANDLE;
}

void VkBackend::show_image(VkImg *img, float uv_max_x, float uv_max_y, bool interpolated) {
    const auto show_start = std::chrono::steady_clock::now();
    last_shown_img_id_ = img != nullptr ? img->id : 0;
    last_uv_[0] = uv_max_x;
    last_uv_[1] = uv_max_y;
    last_show_ = show_start;

    bool overlay_visible = false;
    float overlay_aspect = 480.0f / 272.0f, overlay_alpha = 1.0f;
    update_overlay_image(overlay_visible, overlay_aspect, overlay_alpha);

    ensure_recording();
    end_render_pass();
    if (img != nullptr && img->image != VK_NULL_HANDLE) {
        transition(*img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    if (overlay_visible && overlay_img_.image != VK_NULL_HANDLE) {
        transition(overlay_img_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    FrameSlot &f = cur();
    std::uint32_t swap_index = 0;
    const auto swap_start = std::chrono::steady_clock::now();
    const bool acquired = presenter_.acquire(f.acquire, swap_index);
    bool presented = false;
    if (acquired) {
        vk::Presenter::Layer layers[2]{};
        std::size_t count = 0;
        if (img != nullptr && img->view != VK_NULL_HANDLE) {
            VkDescriptorImageInfo di{presenter_.sampler(true), img->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            auto w = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            w.dstSet = f.present_set;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &di;
            api_.vkUpdateDescriptorSets(dev_, 1, &w, 0, nullptr);
            layers[count].set = f.present_set;
            layers[count].uv_max[0] = uv_max_x;
            layers[count].uv_max[1] = uv_max_y;
            layers[count].aspect = picture_aspect_;
            layers[count].alpha = -1.0f;
            ++count;
        }
        if (overlay_visible && overlay_img_.view != VK_NULL_HANDLE) {
            VkDescriptorImageInfo di{presenter_.sampler(true), overlay_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            auto w = vk::make<VkWriteDescriptorSet>(VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET);
            w.dstSet = f.overlay_set;
            w.dstBinding = 0;
            w.descriptorCount = 1;
            w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w.pImageInfo = &di;
            api_.vkUpdateDescriptorSets(dev_, 1, &w, 0, nullptr);
            layers[count].set = f.overlay_set;
            layers[count].uv_max[0] = 1.0f;
            layers[count].uv_max[1] = 1.0f;
            layers[count].aspect = overlay_aspect;
            layers[count].alpha = overlay_alpha;
            ++count;
        }
        presenter_.record(f.cmd, swap_index, layers, count);
        if (submit_frame(false, true, swap_index)) {
            presented = presenter_.present(swap_index);
        }
    } else {
        // Window minimized or Android surface temporarily unavailable: submit GE work without presenting.
        submit_frame(false, false);
    }

    const auto swap_end = std::chrono::steady_clock::now();
    const double swap_us = std::chrono::duration<double, std::micro>(swap_end - swap_start).count();
    const double show_us = std::chrono::duration<double, std::micro>(swap_end - show_start).count();

    if (presented && !redraw_only_) {
        if (last_presented_ != std::chrono::steady_clock::time_point{}) {
            const auto dt_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(swap_end - last_presented_).count();
            const double dt_ms = static_cast<double>(dt_ns) / 1e6;
            if (dt_ms > 1.0 && dt_ms < 250.0) {
                smoothed_present_ms_ = smoothed_present_ms_ * 0.85 + dt_ms * 0.15;
                live_->presented_ms.store(static_cast<float>(smoothed_present_ms_), std::memory_order_relaxed);
                // Report actual frame pacing work duration to Android ADPF once per real presented frame.
                host::perf_frame(dt_ns);
                if (dt_ms >= 55.0) {
                    ++report_stalls_;
                    if (last_stall_log_ == std::chrono::steady_clock::time_point{} ||
                        std::chrono::duration<double>(swap_end - last_stall_log_).count() >= 2.0) {
                        last_stall_log_ = swap_end;
                        std::fprintf(stderr,
                                     "[carmenPSP/stall] dt=%.1fms frame=%llu tex=%zu vram=%.1fMB temp=%dC\n",
                                     dt_ms, static_cast<unsigned long long>(frame_), textures_.size(),
                                     static_cast<double>(last_tex_vram_bytes_) / (1024.0 * 1024.0),
                                     host::thermal_temp_c());
                    }
                }
            }
        }
        last_presented_ = swap_end;
        live_->presented_frames.fetch_add(1u, std::memory_order_relaxed);
    }

    if (!redraw_only_ && live_->frame_pacing.active()) {
        if (presented) {
            pacing_totals_.swap_us += swap_us;
            pacing_totals_.show_us += show_us;
            live_->frame_pacing.presented(swap_end, interpolated, pacing_totals_);
        } else {
            ++pacing_totals_[interpolated ? PacingEvent::InterpolatedSwapFailed : PacingEvent::NonInterpolatedSwapFailed];
        }
    }
}

void VkBackend::apply_live_scale() {
    const int wanted = live_->scale.exchange(0, std::memory_order_relaxed);
    if (wanted < 1 || wanted > 6 || wanted == scale_) return;
    submit_pending();
    end_render_pass();
    api_.vkDeviceWaitIdle(dev_);
    for (auto &[addr, rt] : targets_) retire_target(rt);
    targets_.clear();
    retire_target(scratch_);
    for (VkImg &s : slots_) retire_image(s);
    retire_image(copy_img_);
    current_ = nullptr;
    previous_valid_ = false;
    pacing_.active = false;
    scale_ = wanted;
    std::fprintf(stderr, "[vulkan] render scale -> %dx\n", scale_);
}

void VkBackend::apply_live_fps() {
    const int wanted = live_->fps.exchange(0, std::memory_order_relaxed);
    if (wanted <= 0) return;
    const int f = std::clamp((wanted + 15) / 30, 1, 6);
    if (f == factor_) return;
    factor_ = f;
    interpolate_ = factor_ > 1;
    mid_list_most_ = factor_;
    pacing_.active = false;
    previous_valid_ = false;
}

void VkBackend::present(std::uint32_t address, std::uint32_t stride, std::uint32_t pixel_format) {
    draw_batch();
    enforce_texture_budget();
    submit_pending();
    have_state_ = false;
    flush_pictures();
    pace_mid_list();
    apply_live_scale();

    const std::uint32_t offset = address & 0x001FFFFFu;
    VkImg *shown_img = nullptr;
    float uv_max[2] = {1.0f, 1.0f};
    RenderTarget *drawn = nullptr;
    const auto it = targets_.find(offset);
    if (it != targets_.end() && it->second.last_draw + 1 >= frame_) {
        drawn = &it->second;
        if (!shown_target(offset)) {
            shown_targets_[shown_next_] = offset;
            shown_next_ = (shown_next_ + 1) % shown_targets_.size();
        }
        shown_img = &drawn->color;
        uv_max[0] = 480.0f / static_cast<float>(drawn->width);
        uv_max[1] = 272.0f / static_cast<float>(drawn->height);
    } else {
        // CPU-rendered screen (PMF videos, loading screens).
        const std::uint32_t bpp = pixel_format == 3 ? 4u : 2u;
        const std::uint32_t min_stride =
            ((address & 0x0F000000u) == 0x04000000u || (address & 0x0F000000u) == 0x08000000u) ? 480u : 512u;
        stride = std::max(stride, min_stride);
        const std::size_t needed = static_cast<std::size_t>(stride) * 271u * bpp + 480u * bpp;
        if (memory_.contains(address, needed)) {
            pixels_.resize(480u * 272u);
            const std::uint8_t *base = memory_.raw_pointer(address, needed);
            for (std::uint32_t y = 0; y < 272u; ++y) {
                for (std::uint32_t x = 0; x < 480u; ++x) {
                    pixels_[y * 480u + x] = framebuffer_pixel(base + (y * stride + x) * bpp, pixel_format);
                }
            }
            const VkDeviceSize bytes = 480u * 272u * 4u;
            Alloc a = alloc_upload(bytes, 16);
            if (a.cpu != nullptr) {
                std::memcpy(a.cpu, pixels_.data(), static_cast<std::size_t>(bytes));
                transition(display_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy c{a.off, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {480, 272, 1}};
                api_.vkCmdCopyBufferToImage(cb(), a.buf, display_img_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
                transition(display_img_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            }
            shown_img = &display_img_;
        }
    }

    picture_aspect_ = (drawn != nullptr && frame_has_3d_) ? (480.0f / 272.0f * frame_stretch_) : (480.0f / 272.0f);
    if (interpolate_) {
        if (drawn == nullptr) ++pacing_totals_[PacingEvent::NoRenderTarget];
        if (drawn == nullptr || !present_interpolated(*drawn, uv_max)) show_image(shown_img, uv_max[0], uv_max[1]);
        if (drawn == nullptr) previous_valid_ = false;
    } else {
        ++pacing_totals_[PacingEvent::Disabled];
        show_image(shown_img, uv_max[0], uv_max[1]);
    }

    // At 2x (60 FPS from 30 FPS), emit the midpoint immediately on flip UNLESS we literally just burst a late
    // final frame from flush_pictures() (< 6 ms ago), in which case schedule it cleanly on the next 16.67 ms slot!
    if (factor_ == 2 && pacing_.active) {
        const auto now = std::chrono::steady_clock::now();
        const bool recent_burst =
            last_presented_ != std::chrono::steady_clock::time_point{} &&
            std::chrono::duration<double, std::milli>(now - last_presented_).count() < 6.0;
        if (!recent_burst && mid_list_most_ >= 1) {
            ++mid_list_;
            tick();
        } else if (recent_burst) {
            pacing_.next_due = last_presented_ + pacing_.step;
        }
    }

    copy_shown_to_vram(drawn);
    finish_flip();
    apply_live_fps();

    // Periodically persist pipeline cache so newly seen states survive app restarts.
    if (pipeline_cache_ && (frame_ == 120 || frame_ % 900 == 0)) {
        pipeline_cache_->save();
    }
}

void VkBackend::finish_flip() {
    if (report_start_ == std::chrono::steady_clock::time_point{}) {
        report_start_ = std::chrono::steady_clock::now();
        report_presented_ = live_->presented_frames.load(std::memory_order_relaxed);
    }
    if (frame_ > 0 && frame_ % 180 == 0) {
        const auto now = std::chrono::steady_clock::now();
        const double seconds = std::max(0.001, std::chrono::duration<double>(now - report_start_).count());
        const auto presented = live_->presented_frames.load(std::memory_order_relaxed);
        const double out_fps = static_cast<double>(presented - report_presented_) / seconds;
        std::fprintf(stderr,
                     "[carmenPSP/perf] f=%llu out=%.1ffps(%.1fms) D=%u(fast=%u,mrg=%u) V=%u "
                     "TC=%zu EV=%u VRAM=%.1fMB ST=%u THM=%dC(%d%%) asp=%.3f sw=%ux%u fac=%d\n",
                     static_cast<unsigned long long>(frame_), out_fps, smoothed_present_ms_,
                     frame_hw_draws_, frame_hw_fast_, frame_hw_merged_, frame_hw_verts_,
                     textures_.size(), report_tex_evictions_,
                     static_cast<double>(last_tex_vram_bytes_) / (1024.0 * 1024.0),
                     report_stalls_, host::thermal_temp_c(),
                     static_cast<int>(std::lround(host::thermal_headroom() * 100.0f)),
                     picture_aspect_, c_.swapchain_extent.width, c_.swapchain_extent.height, factor_);
        report_start_ = now;
        report_presented_ = presented;
        report_tex_evictions_ = 0;
        report_stalls_ = 0;
    }
    frame_hw_draws_ = frame_hw_fast_ = frame_hw_merged_ = frame_hw_verts_ = 0;
    ++frame_;
    last_flip_had_3d_ = frame_has_3d_;
    frame_has_3d_ = false;
    update_stretch();
    tape_.clear();
    tape_hw_.clear();
    pending_hw_vstart_ = pending_hw_istart_ = pending_hw_ustart_ = 0;
    touched_.clear();
    cameras_.clear();
    camera_ = kNoCamera;
    draw_uses_.clear();
    if (!interpolate_) {
        last_interp_ms_ = 0.0;
        previous_.clear();
        prev_tape_hw_.clear();
        previous_cameras_.clear();
        previous_valid_ = false;
        recording_.clear();
        recording_viewports_.clear();
        summaries_before_.clear();
        v2_older_.clear();
        v2_older_of_.clear();
        v2_ready_ = false;
        v2_prepared_ = false;
        matcher_.forget_motion();
    }
}

// ---------------------------------------------------------------- frame interpolation & smoothed pacing

bool VkBackend::ensure_slot_image(VkImg &slot, std::uint32_t w, std::uint32_t h) {
    if (slot.image != VK_NULL_HANDLE && slot.w == w && slot.h == h) return true;
    retire_image(slot);
    return create_image(slot, VK_FORMAT_R8G8B8A8_UNORM, w, h,
                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                        VK_IMAGE_ASPECT_COLOR_BIT);
}

void VkBackend::match_v2(std::uint32_t shown) {
    interpolation::mark_eligible(recording_, shown);
    v2_ready_ = false;
    v2_prepared_ = false;
    if (!summaries_before_.empty()) {
        const interpolation::Matching &m = matcher_.match(summaries_before_, recording_, cut_thresholds_);
        if (v2_enabled_) {
            v2_older_of_.assign(recording_.size(), -1);
            for (std::size_t i = 0; i < m.newer_of.size(); ++i) {
                if (m.newer_of[i] >= 0) v2_older_of_[static_cast<std::size_t>(m.newer_of[i])] = static_cast<std::int32_t>(i);
            }
            v2_camera_ = m.camera_found ? interpolation::rigid_motion(m.camera) : interpolation::RigidMotion{};
            v2_ready_ = m.cut == nullptr;
        }
    } else {
        matcher_.forget_motion();
    }
    if (v2_enabled_) {
        v2_older_ = std::move(summaries_before_);
        viewports_now_ = std::move(recording_viewports_);
        recording_viewports_.clear();
    }
    summaries_before_ = std::move(recording_);
    recording_.clear();
}

bool VkBackend::same_points(std::size_t old_first, std::size_t new_first, const interpolation::Matrix &back,
                            const interpolation::Matrix &back_old, std::size_t count) const {
    if (old_first + count > v2_old_tris_.size() || new_first + count > v2_new_tris_.size()) return false;
    float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
    float moved = 0.0f;
    for (std::size_t k = 0; k < count; ++k) {
        if (v2_new_tris_[new_first + k] == nullptr || v2_old_tris_[old_first + k] == nullptr) return false;
        const RawTriangle &now = *v2_new_tris_[new_first + k], &then = *v2_old_tris_[old_first + k];
        for (int i = 0; i < 3; ++i) {
            const float *a = now.v[i].world, *b = then.v[i].world;
            float dist = 0.0f;
            for (int row = 0; row < 3; ++row) {
                const float now_at = back[row] * a[0] + back[4 + row] * a[1] + back[8 + row] * a[2] + back[12 + row];
                const float then_at = back_old[row] * b[0] + back_old[4 + row] * b[1] + back_old[8 + row] * b[2] + back_old[12 + row];
                lo[row] = std::min(lo[row], now_at);
                hi[row] = std::max(hi[row], now_at);
                dist += (now_at - then_at) * (now_at - then_at);
            }
            moved = std::max(moved, dist);
        }
    }
    float size = 0.0f;
    for (int row = 0; row < 3; ++row) size += (hi[row] - lo[row]) * (hi[row] - lo[row]);
    return moved <= std::max(0.25f * size, 1.0f);
}

void VkBackend::prepare_v2_draw(std::uint32_t n) {
    const interpolation::DrawSummary &d = summaries_before_[n];
    V2Draw &out = v2_draws_[n];
    out = V2Draw{};
    out.fixed = interpolation::multiply(d.projection, d.view);
    const interpolation::Matrix eye = interpolation::multiply(d.view, d.world);
    interpolation::Matrix eye_inverse{};
    if (!interpolation::affine_inverse(eye, eye_inverse)) return;
    out.back = interpolation::multiply(eye_inverse, d.view);
    out.projection_new = d.projection;
    const std::int32_t o = n < v2_older_of_.size() ? v2_older_of_[n] : -1;
    if (o >= 0 && static_cast<std::size_t>(o) < v2_older_.size()) {
        const interpolation::DrawSummary &from = v2_older_[static_cast<std::size_t>(o)];
        out.older_eye = interpolation::multiply(from.view, from.world);
        out.projection_old = from.projection;
        const std::size_t oi = static_cast<std::size_t>(o);
        interpolation::Matrix older_inverse{};
        if (d.skinned && v2_new_count_[n] > 0 && v2_new_count_[n] == v2_old_count_[oi] &&
            interpolation::affine_inverse(out.older_eye, older_inverse)) {
            out.deform = true;
            out.old_first = v2_old_first_[oi];
            out.new_first = v2_new_first_[n];
            out.back_old = interpolation::multiply(older_inverse, from.view);
            if (v2_key_draws_[0].count(d.key_hash) > 1u || v2_key_draws_[1].count(d.key_hash) > 1u) {
                out.deform = same_points(out.old_first, out.new_first, out.back, out.back_old, v2_new_count_[n]);
            }
        }
        if (out.older_eye == eye) {
            if (from.projection == d.projection && !out.deform) return;
            out.kind = V2Draw::kStill;
            out.own = eye;
            return;
        }
        out.kind = V2Draw::kBlend;
        constexpr std::uint32_t kScenery = 6;
        out.rigid = v2_motion_count_.count(v2_motion_key_[n]) >= kScenery &&
                    interpolation::rigid_between(out.older_eye, eye, out.motion);
        out.own = v2_camera_.valid ? interpolation::multiply(v2_camera_.inverse, eye) : eye;
    } else if (v2_camera_.valid && d.eligible) {
        out.kind = V2Draw::kFollow;
        out.own = interpolation::multiply(v2_camera_.inverse, eye);
    }
}

void VkBackend::prepare_v2(const std::vector<TapeEntry> &now, const std::vector<TapeEntry> &before) {
    v2_prepared_ = true;
    const std::vector<interpolation::DrawSummary> &newer = summaries_before_;
    const auto triangles_of = [](const std::vector<TapeEntry> &batches) {
        std::size_t count = 0;
        for (const TapeEntry &e : batches) count += e.setup.through ? 0u : e.raw.size();
        return count;
    };
    v2_old_tris_.assign(triangles_of(before), nullptr);
    v2_old_first_.assign(v2_older_.size(), 0);
    v2_old_count_.assign(v2_older_.size(), 0);
    std::size_t ordinal = 0;
    for (const TapeEntry &e : before) {
        if (e.setup.through) continue;
        const RawTriangle *tri = e.raw.data();
        for (const RawRun &run : e.runs) {
            if (run.draw < v2_older_.size()) {
                if (v2_old_count_[run.draw] == 0) v2_old_first_[run.draw] = ordinal;
                v2_old_count_[run.draw] += run.count;
                if (v2_older_[run.draw].skinned) {
                    for (std::uint32_t k = 0; k < run.count; ++k) v2_old_tris_[ordinal + k] = tri + k;
                }
                ordinal += run.count;
            }
            tri += run.count;
        }
    }
    v2_new_first_.assign(newer.size(), 0);
    v2_new_count_.assign(newer.size(), 0);
    v2_batch_ordinal_.assign(now.size(), 0);
    v2_new_tris_.assign(triangles_of(now), nullptr);
    ordinal = 0;
    for (std::size_t i = 0; i < now.size(); ++i) {
        v2_batch_ordinal_[i] = ordinal;
        if (now[i].setup.through) continue;
        const RawTriangle *tri = now[i].raw.data();
        for (const RawRun &run : now[i].runs) {
            if (run.draw < newer.size()) {
                if (v2_new_count_[run.draw] == 0) v2_new_first_[run.draw] = ordinal;
                v2_new_count_[run.draw] += run.count;
                if (newer[run.draw].skinned) {
                    for (std::uint32_t k = 0; k < run.count; ++k) v2_new_tris_[ordinal + k] = tri + k;
                }
            }
            ordinal += run.count;
            tri += run.count;
        }
    }
    v2_draws_.resize(newer.size());
    std::vector<std::uint8_t> needed(newer.size(), 0);
    v2_chunks_.clear();
    v2_first_chunk_.assign(now.size(), 0);
    constexpr std::size_t kChunk = 768;
    for (std::size_t i = 0; i < now.size(); ++i) {
        const TapeEntry &e = now[i];
        v2_first_chunk_[i] = v2_chunks_.size();
        if (e.is_hw) {
            if (e.hw_draw_index < needed.size()) needed[e.hw_draw_index] = 1;
            continue;
        }
        if (e.setup.through || !e.raw_complete) continue;
        for (const RawRun &run : e.runs) {
            if (run.draw < needed.size()) needed[run.draw] = 1;
        }
        for (std::size_t from = 0; from < e.raw.size(); from += kChunk) {
            v2_chunks_.push_back({i, from, std::min(e.raw.size(), from + kChunk)});
        }
    }
    v2_chunk_out_.resize(v2_chunks_.size());
    v2_needed_.clear();
    for (std::size_t n = 0; n < newer.size(); ++n) {
        if (needed[n] != 0) v2_needed_.push_back(static_cast<std::uint32_t>(n));
    }
    const std::vector<interpolation::DrawSummary> *flips[2] = {&newer, &v2_older_};
    for (std::size_t f = 0; f < 2; ++f) {
        v2_key_draws_[f].reset(flips[f]->size());
        for (const interpolation::DrawSummary &d : *flips[f]) {
            if (d.eligible && d.skinned) ++v2_key_draws_[f][d.key_hash];
        }
    }
    v2_motion_key_.assign(newer.size(), 0);
    v2_object_.assign(newer.size(), 0);
    crew_.run(v2_needed_.size(), 64, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) {
            const std::uint32_t n = v2_needed_[k];
            const std::int32_t o = n < v2_older_of_.size() ? v2_older_of_[n] : -1;
            if (o < 0 || static_cast<std::size_t>(o) >= v2_older_.size()) continue;
            const interpolation::DrawSummary &from = v2_older_[static_cast<std::size_t>(o)], &to = summaries_before_[n];
            const interpolation::Matrix before_m = interpolation::multiply(from.view, from.world);
            const interpolation::Matrix after_m = interpolation::multiply(to.view, to.world);
            interpolation::Matrix before_inv{};
            if (!interpolation::affine_inverse(before_m, before_inv)) continue;
            const interpolation::Matrix m = interpolation::multiply(after_m, before_inv);
            std::uint64_t key = 1469598103934665603ull;
            for (const std::array<float, 3> &p : {std::array<float, 3>{0, 0, -150}, std::array<float, 3>{0, 150, -800}}) {
                for (std::size_t r = 0; r < 3u; ++r) {
                    const float v = m[r] * p[0] + m[4u + r] * p[1] + m[8u + r] * p[2] + m[12u + r];
                    key = (key ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(std::lround(v)))) * 1099511628211ull;
                }
            }
            v2_motion_key_[n] = key;
            std::uint64_t object = 1469598103934665603ull;
            for (const interpolation::Matrix *e : {&before_m, &after_m}) {
                for (const float f : *e) object = (object ^ std::bit_cast<std::uint32_t>(f)) * 1099511628211ull;
            }
            v2_object_[n] = object;
        }
    });
    v2_objects_.reset(v2_needed_.size());
    v2_motion_count_.reset(v2_needed_.size());
    for (const std::uint32_t n : v2_needed_) {
        if (v2_object_[n] != 0 && v2_objects_[v2_object_[n]]++ == 0) ++v2_motion_count_[v2_motion_key_[n]];
    }
    crew_.run(v2_needed_.size(), 64, [&](std::size_t first, std::size_t last) {
        for (std::size_t k = first; k < last; ++k) prepare_v2_draw(v2_needed_[k]);
    });
}

void VkBackend::place_v2(std::size_t batch, const TapeEntry &entry, std::size_t from, std::size_t to,
                         std::vector<GpuVertex> &out) const {
    struct Clip {
        float x, y, z, w;
        float u, v, fog, color[4], spec[3];
    };
    const auto lerp = [](const Clip &p, const Clip &q, float s) {
        Clip c = p;
        const auto l = [s](float a, float b) { return a + (b - a) * s; };
        c.x = l(p.x, q.x); c.y = l(p.y, q.y); c.z = l(p.z, q.z); c.w = l(p.w, q.w);
        c.u = l(p.u, q.u); c.v = l(p.v, q.v); c.fog = l(p.fog, q.fog);
        for (int k = 0; k < 4; ++k) c.color[k] = l(p.color[k], q.color[k]);
        for (int k = 0; k < 3; ++k) c.spec[k] = l(p.spec[k], q.spec[k]);
        return c;
    };
    out.reserve((to - from) * 3);
    for (std::size_t k = from; k < to; ++k) {
        const RawTriangle &tri = entry.raw[k];
        if (tri.draw >= v2_transforms_.size() || tri.draw >= viewports_now_.size()) continue;
        const interpolation::Matrix &m = v2_transforms_[tri.draw];
        const std::array<float, 8> &vp = viewports_now_[tri.draw];
        float cx[3], cy[3], cz[3], cw[3];
        bool all_in = true;
        const V2Draw &draw = v2_draws_[tri.draw];
        const RawTriangle *was = nullptr;
        if (draw.deform) {
            const std::size_t index = v2_batch_ordinal_[batch] + k - draw.new_first;
            if (draw.old_first + index < v2_old_tris_.size()) was = v2_old_tris_[draw.old_first + index];
        }
        for (int i = 0; i < 3; ++i) {
            const RawVertex &r = tri.v[i];
            const float x = r.world[0], y = r.world[1], z = r.world[2];
            if (was != nullptr) {
                const interpolation::Matrix &bn = draw.back, &bo = draw.back_old;
                const float *w = was->v[i].world;
                float model[3];
                for (int row = 0; row < 3; ++row) {
                    const float now_at = bn[row] * x + bn[4 + row] * y + bn[8 + row] * z + bn[12 + row];
                    const float then_at = bo[row] * w[0] + bo[4 + row] * w[1] + bo[8 + row] * w[2] + bo[12 + row];
                    model[row] = then_at + (now_at - then_at) * v2_t_;
                }
                const interpolation::Matrix &vt = v2_view_t_[tri.draw];
                cx[i] = vt[0] * model[0] + vt[4] * model[1] + vt[8] * model[2] + vt[12];
                cy[i] = vt[1] * model[0] + vt[5] * model[1] + vt[9] * model[2] + vt[13];
                cz[i] = vt[2] * model[0] + vt[6] * model[1] + vt[10] * model[2] + vt[14];
                cw[i] = vt[3] * model[0] + vt[7] * model[1] + vt[11] * model[2] + vt[15];
                all_in = all_in && cz[i] > -cw[i] && cw[i] > 0.0f;
                continue;
            }
            cx[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
            cy[i] = m[1] * x + m[5] * y + m[9] * z + m[13];
            cz[i] = m[2] * x + m[6] * y + m[10] * z + m[14];
            cw[i] = m[3] * x + m[7] * y + m[11] * z + m[15];
            all_in = all_in && cz[i] > -cw[i] && cw[i] > 0.0f;
        }
        if (all_in) {
            GpuVertex g[3];
            bool outside = false;
            for (int i = 0; i < 3 && !outside; ++i) {
                const RawVertex &r = tri.v[i];
                const float inv_w = 1.0f / cw[i];
                const float sx = cx[i] * inv_w * vp[0] + vp[3], sy = cy[i] * inv_w * vp[1] + vp[4];
                outside = !(sx >= 0.0f && sx < 4096.0f && sy >= 0.0f && sy < 4096.0f);
                g[i].x = sx - vp[6];
                g[i].y = sy - vp[7];
                g[i].z = cz[i] * inv_w * vp[2] + vp[5];
                g[i].inv_w = inv_w;
                g[i].u = r.u;
                g[i].v = r.v;
                std::memcpy(g[i].color, r.color, 4);
                std::memcpy(g[i].spec, r.spec, 4);
                g[i].fog = r.fog;
            }
            if (!outside) out.insert(out.end(), g, g + 3);
            continue;
        }
        Clip in[3];
        for (int i = 0; i < 3; ++i) {
            const RawVertex &r = tri.v[i];
            Clip &c = in[i];
            c.x = cx[i]; c.y = cy[i]; c.z = cz[i]; c.w = cw[i];
            c.u = r.u; c.v = r.v; c.fog = r.fog;
            for (int j = 0; j < 4; ++j) c.color[j] = r.color[j];
            for (int j = 0; j < 3; ++j) c.spec[j] = r.spec[j];
        }
        const auto to_screen = [&](const Clip &c, GpuVertex &g) {
            const float inv_w = c.w != 0.0f ? 1.0f / c.w : 1.0f;
            g.x = c.x * inv_w * vp[0] + vp[3] - vp[6];
            g.y = c.y * inv_w * vp[1] + vp[4] - vp[7];
            g.z = c.z * inv_w * vp[2] + vp[5];
            g.inv_w = inv_w > 0.0f ? inv_w : 1.0f;
            g.u = c.u; g.v = c.v;
            for (int j = 0; j < 4; ++j) g.color[j] = to_byte(c.color[j]);
            for (int j = 0; j < 3; ++j) g.spec[j] = to_byte(c.spec[j]);
            g.spec[3] = 0;
            g.fog = c.fog;
        };
        bool any_clipped = false, outside = false;
        for (const Clip &c : in) {
            if (!(c.z > -c.w && c.w > 0.0f)) {
                any_clipped = true;
                continue;
            }
            const float inv_w = 1.0f / c.w;
            const float sx = c.x * inv_w * vp[0] + vp[3], sy = c.y * inv_w * vp[1] + vp[4];
            if (!(sx >= 0.0f && sx < 4096.0f && sy >= 0.0f && sy < 4096.0f)) {
                outside = true;
                break;
            }
        }
        if (outside) continue;
        if (!any_clipped) {
            for (const Clip &c : in) {
                GpuVertex g{};
                to_screen(c, g);
                out.push_back(g);
            }
            continue;
        }
        Clip poly[4];
        int n = 0;
        for (int i = 0; i < 3; ++i) {
            const Clip &p = in[i], &q = in[(i + 1) % 3];
            const float dp = p.z + p.w, dq = q.z + q.w;
            const bool pin = dp > 0.0f && p.w > 0.0f, qin = dq > 0.0f && q.w > 0.0f;
            if (pin) poly[n++] = p;
            if (pin != qin && dp != dq) {
                const Clip c = lerp(p, q, dp / (dp - dq));
                if (c.w <= 0.0f) continue;
                poly[n++] = c;
            }
        }
        if (n < 3) continue;
        GpuVertex s[4]{};
        for (int i = 0; i < n; ++i) to_screen(poly[i], s[i]);
        out.push_back(s[0]); out.push_back(s[1]); out.push_back(s[2]);
        if (n == 4) {
            out.push_back(s[0]); out.push_back(s[2]); out.push_back(s[3]);
        }
    }
}

void VkBackend::place_again(const TapeEntry &entry, const std::vector<Camera> &cameras, std::span<GpuVertex> vertices,
                            float t) const {
    if (entry.origins.size() != vertices.size()) return;
    for (std::size_t i = 0; i + 2 < vertices.size(); i += 3) {
        GpuVertex placed[3];
        bool ok = true;
        for (std::size_t k = 0; k < 3 && ok; ++k) {
            const Origin &o = entry.origins[i + k];
            placed[k] = vertices[i + k];
            if (o.camera >= cameras.size()) {
                ok = false;
                break;
            }
            const Camera &camera = cameras[o.camera];
            float sx[4];
            ok = place_point(o.x_world, o.x_moved ? o.x_before : nullptr, camera, t, sx);
            if (!ok) break;
            placed[k].x = sx[0];
            if (o.sprite) {
                float sy[4];
                ok = place_point(o.y_world, o.y_moved ? o.y_before : nullptr, camera, t, sy);
                placed[k].y = sy[1];
            } else {
                placed[k].y = sx[1];
                placed[k].z = sx[2];
                placed[k].inv_w = sx[3];
            }
        }
        if (ok) std::copy(placed, placed + 3, vertices.begin() + static_cast<std::ptrdiff_t>(i));
    }
}

void VkBackend::render_between(const RenderTarget &shown, const std::vector<TapeEntry> &now,
                               const std::vector<TapeEntry> &before_batches, VkImg &before_slot, float t) {
    if (scratch_.fb == VK_NULL_HANDLE || scratch_.width != shown.width || scratch_.height != shown.height) {
        retire_target(scratch_);
        scratch_ = RenderTarget{};
        scratch_.address = shown.address;
        scratch_.stride = shown.stride;
        scratch_.width = shown.width;
        scratch_.format = shown.format;
        allocate_target(scratch_, shown.height);
    }

    // Mali/Adreno TBDR optimization:
    // - Never vkCmdClearDepthStencilImage(scratch_.depth): hardware tile SRAM LOAD_OP_CLEAR + STORE_OP_DONT_CARE
    //   keeps depth/stencil completely on-chip with ZERO external DRAM read/write (~6-10 MB/frame saved)!
    // - When the first draw is a full RGB clear, also skip vkCmdCopyImage(before_slot -> scratch_.color)!
    end_render_pass();
    const bool first_is_rgb_clear = !now.empty() && ((key_reg(now.front().setup.key, kClearMode) & 0x101u) == 0x101u);
    if (!first_is_rgb_clear) {
        transition(before_slot, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        transition(scratch_.color, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.extent = {scratch_.color.w, scratch_.color.h, 1};
        api_.vkCmdCopyImage(cb(), before_slot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, scratch_.color.image,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    }
    // Pre-transition every texture referenced by `now` BEFORE starting the single TBDR render pass.
    for (const TapeEntry &entry : now) {
        if (entry.setup.texture_id == 0) continue;
        if (VkImg *im = find_image(entry.setup.texture_id);
            im != nullptr && im->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            transition(*im, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
    }
    pending_rp_override_ = first_is_rgb_clear ? scratch_clear_pass_ : scratch_load_pass_;

    std::vector<Camera> cameras(flip_.cameras.size());
    for (std::size_t i = 0; i < cameras.size(); ++i) cameras[i] = between(flip_.cameras_before[i], flip_.cameras[i], t);

    const auto t_calc = std::chrono::steady_clock::now();
    const bool v2 = v2_enabled_ && v2_ready_ && !summaries_before_.empty();
    if (v2) {
        if (!v2_prepared_) prepare_v2(now, before_batches);
        v2_t_ = t;
        const interpolation::Matrix camera_t = interpolation::rigid_at(v2_camera_, t);
        v2_transforms_.resize(v2_draws_.size());
        v2_view_t_.resize(v2_draws_.size());
        crew_.run(v2_needed_.size(), 128, [&](std::size_t from, std::size_t to) {
            for (std::size_t k = from; k < to; ++k) {
                const std::uint32_t n = v2_needed_[k];
                const V2Draw &d = v2_draws_[n];
                if (d.kind == V2Draw::kFixed) {
                    v2_transforms_[n] = d.fixed;
                    continue;
                }
                interpolation::Matrix eye_t;
                switch (d.kind) {
                case V2Draw::kStill: eye_t = d.own; break;
                case V2Draw::kFollow: eye_t = interpolation::multiply(camera_t, d.own); break;
                default:
                    if (d.rigid) {
                        eye_t = interpolation::follow_rigid(d.older_eye, d.motion, t);
                        break;
                    }
                    eye_t = interpolation::blend_affine(d.older_eye, d.own, t);
                    if (v2_camera_.valid) eye_t = interpolation::multiply(camera_t, eye_t);
                    break;
                }
                const interpolation::Matrix projection_t =
                    d.kind == V2Draw::kFollow ? d.projection_new
                                              : interpolation::blend_linear(d.projection_old, d.projection_new, t);
                const interpolation::Matrix view_t = interpolation::multiply(projection_t, eye_t);
                if (d.deform) v2_view_t_[n] = view_t;
                v2_transforms_[n] = interpolation::multiply(view_t, d.back);
            }
        });
        crew_.run(v2_chunks_.size(), 1, [&](std::size_t from, std::size_t to) {
            for (std::size_t k = from; k < to; ++k) {
                const V2Chunk &c = v2_chunks_[k];
                v2_chunk_out_[k].clear();
                place_v2(c.batch, now[c.batch], c.from, c.to, v2_chunk_out_[k]);
            }
        });
    }

    ranges_.assign(now.size(), Range{});
    v2_chunk_at_.resize(v2_chunks_.size());
    interp_hw_ubos_.clear();
    bool has_hw_draws = false;
    std::size_t total = 0;
    for (std::size_t i = 0; i < now.size(); ++i) {
        const TapeEntry &entry = now[i];
        ranges_[i].first = total;
        if (entry.is_hw) {
            if (entry.hw_ubo_idx < prev_tape_hw_.ubos.size()) {
                ranges_[i].hw_ubo_idx = static_cast<std::uint32_t>(interp_hw_ubos_.size());
                gpu::HwUniforms ubo = prev_tape_hw_.ubos[entry.hw_ubo_idx];
                if (v2 && entry.hw_draw_index < v2_transforms_.size()) {
                    std::memcpy(ubo.clip_from_world, v2_transforms_[entry.hw_draw_index].data(), 64);
                }
                interp_hw_ubos_.push_back(ubo);
                has_hw_draws = true;
            }
            ranges_[i].count = 0;
            continue;
        }
        if (v2 && !entry.setup.through && entry.raw_complete) {
            for (std::size_t k = v2_first_chunk_[i]; k < v2_chunks_.size() && v2_chunks_[k].batch == i; ++k) {
                v2_chunk_at_[k] = total;
                total += v2_chunk_out_[k].size();
            }
        } else {
            total += entry.vertices.size();
        }
        ranges_[i].count = total - ranges_[i].first;
    }
    staging_.resize(total);
    crew_.run(now.size(), 8, [&](std::size_t from, std::size_t to) {
        for (std::size_t i = from; i < to; ++i) {
            const TapeEntry &entry = now[i];
            if (entry.is_hw) continue;
            const std::span<GpuVertex> verts(staging_.data() + ranges_[i].first, ranges_[i].count);
            if (v2 && !entry.setup.through && entry.raw_complete) {
                for (std::size_t k = v2_first_chunk_[i]; k < v2_chunks_.size() && v2_chunks_[k].batch == i; ++k) {
                    std::copy(v2_chunk_out_[k].begin(), v2_chunk_out_[k].end(),
                              staging_.begin() + static_cast<std::ptrdiff_t>(v2_chunk_at_[k]));
                }
            } else {
                std::copy(entry.vertices.begin(), entry.vertices.end(), verts.begin());
            }
            if (entry.setup.through) {
                const int partner = i < flip_.partner.size() ? flip_.partner[i] : -1;
                if (partner >= 0 && !clearing(entry.setup)) {
                    blend_vertices(before_batches[static_cast<std::size_t>(partner)].vertices, verts, t);
                }
            } else if (!(v2 && entry.raw_complete)) {
                place_again(entry, cameras, verts, t);
            }
        }
    });
    const double interp_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_calc).count();
    last_interp_ms_ = interp_us * 0.001;
    if (live_->frame_pacing.active()) {
        pacing_totals_.interpolation_vertices_us += interp_us;
    }

    if (!staging_.empty() || has_hw_draws) {
        const VkDeviceSize vbytes = static_cast<VkDeviceSize>(staging_.size()) * sizeof(GpuVertex);
        const VkDeviceSize hvbytes =
            has_hw_draws ? static_cast<VkDeviceSize>(prev_tape_hw_.verts.size()) * sizeof(gpu::HwVertex) : 0u;
        const VkDeviceSize hibytes =
            has_hw_draws ? static_cast<VkDeviceSize>(prev_tape_hw_.indices.size()) * sizeof(std::uint32_t) : 0u;
        const VkDeviceSize hubytes = static_cast<VkDeviceSize>(interp_hw_ubos_.size()) * ubo_stride_;
        const VkDeviceSize total_need = vbytes + hvbytes + hibytes + hubytes + ubo_align_ * 4u;

        ensure_recording();
        if (cur().upload_used + total_need > cur().upload.size) {
            submit_frame(true, false);
            ensure_recording();
        }
        if (total_need <= cur().upload.size) {
            Alloc a_v{}, a_hv{}, a_hi{}, a_hu{};
            if (vbytes > 0) {
                a_v = alloc_upload(vbytes, 16);
                if (a_v.cpu != nullptr) std::memcpy(a_v.cpu, staging_.data(), static_cast<std::size_t>(vbytes));
            }
            if (hvbytes > 0) {
                a_hv = alloc_upload(hvbytes, 16);
                if (a_hv.cpu != nullptr) std::memcpy(a_hv.cpu, prev_tape_hw_.verts.data(), static_cast<std::size_t>(hvbytes));
            }
            if (hibytes > 0) {
                a_hi = alloc_upload(hibytes, 16);
                if (a_hi.cpu != nullptr) std::memcpy(a_hi.cpu, prev_tape_hw_.indices.data(), static_cast<std::size_t>(hibytes));
            }
            if (hubytes > 0) {
                a_hu = alloc_upload(hubytes, ubo_align_);
                if (a_hu.cpu != nullptr) {
                    for (std::size_t i = 0; i < interp_hw_ubos_.size(); ++i) {
                        std::memcpy(a_hu.cpu + static_cast<VkDeviceSize>(i) * ubo_stride_, &interp_hw_ubos_[i],
                                    sizeof(gpu::HwUniforms));
                    }
                }
            }
            VkCommandBuffer cmd = cb();
            for (std::size_t i = 0; i < now.size(); ++i) {
                const TapeEntry &entry = now[i];
                if (entry.is_hw) {
                    if (a_hv.cpu == nullptr || a_hu.cpu == nullptr || entry.hw_vcount == 0u || entry.hw_icount == 0u) continue;
                    const std::uint32_t ubo_off =
                        static_cast<std::uint32_t>(a_hu.off + static_cast<VkDeviceSize>(ranges_[i].hw_ubo_idx) * ubo_stride_);
                    emit_hw_draw(cmd, entry.setup, scratch_, a_hv.buf, a_hv.off, entry.hw_vfirst,
                                 entry.hw_vcount, a_hi.buf, a_hi.off, entry.hw_ifirst, entry.hw_icount, ubo_off,
                                 entry.hw_fast);
                } else if (ranges_[i].count > 0 && a_v.cpu != nullptr) {
                    emit_draw(cmd, entry.setup, scratch_, a_v.buf, a_v.off, static_cast<std::uint32_t>(ranges_[i].first),
                              static_cast<std::uint32_t>(ranges_[i].count));
                }
            }
        }
    }
    pending_rp_override_ = VK_NULL_HANDLE;
    ++pacing_totals_[PacingEvent::Generated];
    have_state_ = false;
}

bool VkBackend::present_interpolated(RenderTarget &shown, const float uv_max[2]) {
    const auto now = std::chrono::steady_clock::now();
    const auto raw_interval = now - last_flip_;
    last_flip_ = now;

    const std::uint32_t w = shown.color.w, h = shown.color.h;
    ensure_slot_image(slots_[0], w, h);
    ensure_slot_image(slots_[1], w, h);

    match_v2(shown.address);

    std::vector<TapeEntry> mine;
    bool self_sampled = false;
    for (TapeEntry &e : tape_) {
        if (e.setup.target != shown.address) continue;
        self_sampled = self_sampled || e.setup.self_sampled;
        mine.push_back(std::move(e));
    }
    const bool copied = touched_.count(shown.address) != 0 || touched_.count(~0u) != 0;

    // Copy finished render target into the snapshot slot on the GPU.
    end_render_pass();
    transition(shown.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    transition(slots_[fill_slot_], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy ic{};
    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.extent = {w, h, 1};
    api_.vkCmdCopyImage(cb(), shown.color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, slots_[fill_slot_].image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);

    const double ms = std::chrono::duration<double, std::milli>(raw_interval).count();
    bool done = false;
    std::vector<int> partner;
    if (!previous_valid_) {
        ++pacing_totals_[PacingEvent::NoPrevious];
    } else if (copied || self_sampled) {
        ++pacing_totals_[PacingEvent::CopyOrSelfSample];
    } else if (ms < 22.0 || ms > 150.0) {
        ++pacing_totals_[ms < 22.0 ? PacingEvent::TooFast : PacingEvent::LongGap];
    } else if (mine.empty() || previous_.empty()) {
        ++pacing_totals_[PacingEvent::EmptyTape];
    } else if (analyze_2d(mine, previous_, partner) > kMaxChangedSprites && !clears_screen(mine)) {
        ++pacing_totals_[PacingEvent::ChangedSprites];
    } else {
        // Smooth flip interval toward PSP's exact 30 Hz cadence (33.366 ms) so single-frame timer jitter never
        // produces alternating 14 ms / 19 ms microstutter.
        const double raw_us = ms * 1000.0;
        if (ms <= 42.0) {
            smoothed_interval_us_ = smoothed_interval_us_ * 0.85 + raw_us * 0.15;
            smoothed_interval_us_ = std::clamp(smoothed_interval_us_, 32000.0, 34800.0);
        } else {
            smoothed_interval_us_ = smoothed_interval_us_ * 0.75 + raw_us * 0.25;
            smoothed_interval_us_ = std::clamp(smoothed_interval_us_, 32000.0, 100000.0);
        }
        const auto paced_interval =
            std::chrono::microseconds(static_cast<std::int64_t>(std::llround(smoothed_interval_us_)));

        flip_.partner = std::move(partner);
        flip_.before = std::move(previous_);
        flip_.cameras = cameras_;
        flip_.cameras_before.clear();
        for (const Camera &c : cameras_) {
            const Camera *before = continued_camera(c, previous_cameras_);
            flip_.cameras_before.push_back(before != nullptr ? *before : c);
        }

        // Open-addressed point table for v1 fallback / particle unpairing.
        std::size_t points = 0;
        for (const TapeEntry &e : flip_.before) points += e.origins.size() * 2;
        std::size_t capacity = 1024;
        while (capacity < points * 2) capacity <<= 1;
        point_table_.assign(capacity, PointSlot{});
        const std::size_t mask = capacity - 1;
        const auto slot_of = [mask](std::uint64_t key) {
            return static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ull) >> 20u) & mask;
        };
        const auto insert_point = [&](std::uint64_t key, const float *position) {
            for (std::size_t i = slot_of(key);; i = (i + 1) & mask) {
                if (point_table_[i].key == 0) {
                    point_table_[i] = PointSlot{key, position};
                    return;
                }
                if (point_table_[i].key == key) return;
            }
        };
        const auto find_point = [&](std::uint64_t key) -> const float * {
            for (std::size_t i = slot_of(key);; i = (i + 1) & mask) {
                if (point_table_[i].key == key) return point_table_[i].position;
                if (point_table_[i].key == 0) return nullptr;
            }
        };
        for (const TapeEntry &e : flip_.before) {
            for (const Origin &o : e.origins) {
                if (o.x_key != 0) insert_point(o.x_key, o.x_world);
                if (o.y_key != 0 && o.y_key != o.x_key) insert_point(o.y_key, o.y_world);
            }
        }
        for (TapeEntry &e : mine) {
            for (Origin &o : e.origins) {
                if (o.x_key != 0) {
                    const float *was = find_point(o.x_key);
                    o.x_moved = was != nullptr;
                    if (o.x_moved) std::copy(was, was + 3, o.x_before);
                }
                if (o.y_key != 0) {
                    const float *was = find_point(o.y_key);
                    o.y_moved = was != nullptr;
                    if (o.y_moved) std::copy(was, was + 3, o.y_before);
                }
            }
            if (is_effect(e.setup.key)) unpair_jumping_particles(e.origins);
        }

        flip_.sampled.clear();
        for (const auto &[addr, rt] : targets_) {
            const std::uint64_t cid = rt.color.id;
            if (cid != 0 &&
                std::any_of(mine.begin(), mine.end(), [cid](const TapeEntry &e) { return e.setup.texture_id == cid; })) {
                flip_.sampled.push_back(addr);
            }
        }
        flip_.address = shown.address;
        flip_.width = shown.width;
        flip_.height = shown.height;
        flip_.stride = shown.stride;
        flip_.format = shown.format;
        flip_.before_slot = 1 - fill_slot_;
        flip_.final_slot = fill_slot_;
        flip_.uv_max[0] = uv_max[0];
        flip_.uv_max[1] = uv_max[1];
        flip_.aspect = picture_aspect_;

        pacing_.active = true;
        pacing_.start = now;
        pacing_.interval = paced_interval;
        pacing_.step = std::chrono::duration_cast<std::chrono::steady_clock::duration>(paced_interval / factor_);
        pacing_.next_due = now;
        ++pacing_totals_[PacingEvent::Scheduled];
        done = true;
    }

    previous_ = std::move(mine);
    std::swap(prev_tape_hw_, tape_hw_);
    tape_hw_.clear();
    pending_hw_vstart_ = pending_hw_istart_ = pending_hw_ustart_ = 0;
    if (done) flip_.now = &previous_;
    previous_cameras_ = cameras_;
    previous_valid_ = !copied && !self_sampled && !previous_.empty();
    fill_slot_ = 1 - fill_slot_;
    return done;
}

float VkBackend::phase_at(std::chrono::steady_clock::time_point when) const {
    double elapsed = std::chrono::duration<double>(when - pacing_.start).count();
    const double interval = std::chrono::duration<double>(pacing_.interval).count();
    const double step = std::chrono::duration<double>(pacing_.step).count();
    if (interval <= 0.0 || step <= 0.0) return 1.0f;
    elapsed = std::round(elapsed / step) * step;
    return static_cast<float>(std::clamp((elapsed + step) / interval, 0.0, 1.0));
}

void VkBackend::show_final() {
    pacing_.active = false;
    picture_aspect_ = flip_.aspect;
    show_image(&slots_[flip_.final_slot], flip_.uv_max[0], flip_.uv_max[1], false);
}

void VkBackend::show_between(float phase) {
    RenderTarget shown;
    shown.address = flip_.address;
    shown.width = flip_.width;
    shown.height = flip_.height;
    shown.stride = flip_.stride;
    shown.format = flip_.format;
    render_between(shown, *flip_.now, flip_.before, slots_[flip_.before_slot], phase);
    picture_aspect_ = flip_.aspect;
    show_image(&scratch_.color, flip_.uv_max[0], flip_.uv_max[1], true);
}

void VkBackend::tick() {
    submit_pending();
    if (!pacing_.active) {
        redraw_only_ = true;
        show_image(find_image(last_shown_img_id_), last_uv_[0], last_uv_[1], false);
        redraw_only_ = false;
        have_state_ = false;
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const float phase = phase_at(now);
    if (live_->frame_pacing.active() && now > pacing_.next_due) {
        ++pacing_totals_[PacingEvent::TickPastDue];
        const float due_phase = phase_at(pacing_.next_due);
        if (due_phase < 0.999f && phase > due_phase) {
            ++pacing_totals_[phase >= 0.999f ? PacingEvent::IntermediateReplacedByFinal : PacingEvent::IntermediateAdvanced];
        }
    }
    if (phase >= 0.999f) {
        show_final();
        return;
    }
    show_between(phase);
    const auto final_due = pacing_.start + pacing_.interval - pacing_.step;
    const double slots = std::chrono::duration<double>(now - pacing_.start).count() /
                         std::chrono::duration<double>(pacing_.step).count();
    const auto next_slot =
        pacing_.start + pacing_.step * static_cast<std::chrono::steady_clock::rep>(std::floor(slots + 0.5) + 1.0);
    pacing_.next_due = std::min(std::max(next_slot, now), final_due);
}

void VkBackend::tick_mid_list() {
    const auto now = std::chrono::steady_clock::now();
    if (now < pacing_.next_due) return;
    for (const std::uint32_t address : flip_.sampled) {
        if (const auto it = targets_.find(address); it != targets_.end() && it->second.last_draw == frame_) return;
    }
    ++mid_list_;
    tick();
    mid_list_time_ += std::chrono::steady_clock::now() - now;
}

void VkBackend::pace_mid_list() {
    using namespace std::chrono_literals;
    const auto now = std::chrono::steady_clock::now();
    const auto took = now - mid_list_flip_;
    mid_list_flip_ = now;
    if (factor_ > 1 && took < 200ms) {
        spare_usual_ += (spare_ - spare_usual_) / 8;
        if (took > 42ms) mid_list_late_ += 4;
        else if (mid_list_late_ > 0) --mid_list_late_;
        if (mid_list_most_ > 1 && (mid_list_late_ > 20 || spare_usual_ < 300us)) {
            mid_list_late_ = 0;
            --mid_list_most_;
            mid_list_hold_ = mid_list_penalty_;
            mid_list_penalty_ = std::min(mid_list_penalty_ * 2, 120);
            mid_list_calm_ = 0;
        } else if (++mid_list_calm_ == 600) {
            mid_list_penalty_ = 30;
        } else if (mid_list_hold_ > 0) {
            --mid_list_hold_;
        } else if (mid_list_ >= mid_list_most_ && mid_list_most_ < factor_ && spare_usual_ > 2ms) {
            ++mid_list_most_;
            mid_list_hold_ = 8;
        }
    }
    mid_list_ = 0;
    spare_ = {};
}

void VkBackend::flush_pictures() {
    if (pacing_.active) {
        if (live_->frame_pacing.active() && phase_at(pacing_.next_due) < 0.999f) {
            ++pacing_totals_[PacingEvent::IntermediatePreemptedByFlip];
        }
        show_final();
    }
}

} // namespace

std::unique_ptr<gpu::Backend> make_vk_backend(vk::Context &context, vk::Presenter &presenter, int scale,
                                              psprecomp::GuestMemory &memory, TextureFilter texture_filter,
                                              OverlayImage *overlay, int target_fps, LiveSettings *live,
                                              std::filesystem::path pipeline_cache_path) {
    const int factor = std::clamp((target_fps + 15) / 30, 1, 6);
    auto backend = std::make_unique<VkBackend>(context, presenter, scale, memory, texture_filter, overlay, factor, live,
                                               std::move(pipeline_cache_path));
    if (!backend->init()) return nullptr;
    return backend;
}

} // namespace mhf::psp
