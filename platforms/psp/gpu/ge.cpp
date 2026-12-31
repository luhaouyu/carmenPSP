#include "ge.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define CARMEN_GE_NEON 1
#else
#define CARMEN_GE_NEON 0
#endif

namespace mhf::psp::gpu {

namespace {

enum : std::uint32_t {
    kNop = 0x00, kVaddr = 0x01, kIaddr = 0x02, kPrim = 0x04, kBezier = 0x05, kSpline = 0x06, kBoundingBox = 0x07,
    kJump = 0x08, kBJump = 0x09, kCall = 0x0A, kRet = 0x0B, kEnd = 0x0C, kSignal = 0x0E, kFinish = 0x0F,
    kBase = 0x10, kVertexType = 0x12, kOffsetAddr = 0x13, kOrigin = 0x14,
    kLightingEnable = 0x17, kLightEnable0 = 0x18, kCullFaceEnable = 0x1D, kTextureMapEnable = 0x1E,
    kFogEnable = 0x1F, kAlphaBlendEnable = 0x21, kAlphaTestEnable = 0x22, kZTestEnable = 0x23,
    kStencilTestEnable = 0x24, kColorTestEnable = 0x27, kLogicOpEnable = 0x28,
    kBoneMatrixNumber = 0x2A, kBoneMatrixData = 0x2B, kMorphWeight0 = 0x2C,
    kWorldMatrixNumber = 0x3A, kWorldMatrixData = 0x3B, kViewMatrixNumber = 0x3C, kViewMatrixData = 0x3D,
    kProjMatrixNumber = 0x3E, kProjMatrixData = 0x3F, kTgenMatrixNumber = 0x40, kTgenMatrixData = 0x41,
    kViewportXScale = 0x42, kViewportYScale = 0x43, kViewportZScale = 0x44,
    kViewportXCenter = 0x45, kViewportYCenter = 0x46, kViewportZCenter = 0x47,
    kTexScaleU = 0x48, kTexScaleV = 0x49, kTexOffsetU = 0x4A, kTexOffsetV = 0x4B, kOffsetX = 0x4C, kOffsetY = 0x4D,
    kShadeMode = 0x50, kReverseNormal = 0x51, kMaterialUpdate = 0x53, kMaterialEmissive = 0x54,
    kMaterialAmbient = 0x55, kMaterialDiffuse = 0x56, kMaterialSpecular = 0x57, kMaterialAlpha = 0x58,
    kMaterialSpecularCoef = 0x5B, kAmbientColor = 0x5C, kAmbientAlpha = 0x5D, kLightMode = 0x5E,
    kLightType0 = 0x5F, kLightPos0 = 0x63, kLightDir0 = 0x6F, kLightAtt0 = 0x7B, kLightSpotExp0 = 0x87,
    kLightSpotCutoff0 = 0x8B, kLightColor0 = 0x8F,
    kCull = 0x9B, kFramebufPtr = 0x9C, kFramebufWidth = 0x9D, kZbufPtr = 0x9E, kZbufWidth = 0x9F,
    kTexAddr0 = 0xA0, kTexBufWidth0 = 0xA8, kClutAddr = 0xB0, kClutAddrUpper = 0xB1,
    kTransferSrc = 0xB2, kTransferSrcW = 0xB3, kTransferDst = 0xB4, kTransferDstW = 0xB5, kTexSize0 = 0xB8,
    kTexMapMode = 0xC0, kTexShadeLs = 0xC1, kTexMode = 0xC2, kTexFormat = 0xC3, kLoadClut = 0xC4,
    kClutFormat = 0xC5, kTexFilter = 0xC6, kTexWrap = 0xC7, kTexFunc = 0xC9, kTexEnvColor = 0xCA,
    kFog1 = 0xCD, kFog2 = 0xCE, kFogColor = 0xCF, kFramebufPixFormat = 0xD2, kClearMode = 0xD3,
    kScissor1 = 0xD4, kScissor2 = 0xD5, kMinZ = 0xD6, kMaxZ = 0xD7, kColorTest = 0xD8, kColorRef = 0xD9,
    kColorTestMask = 0xDA, kAlphaTest = 0xDB, kStencilTest = 0xDC, kStencilOp = 0xDD, kZTest = 0xDE,
    kBlendMode = 0xDF, kBlendFixedA = 0xE0, kBlendFixedB = 0xE1, kLogicOp = 0xE6, kZWriteDisable = 0xE7,
    kMaskRgb = 0xE8, kMaskAlpha = 0xE9, kTransferStart = 0xEA, kTransferSrcPos = 0xEB, kTransferDstPos = 0xEC,
    kTransferSize = 0xEE,
};

constexpr std::uint32_t kVram = 0x04000000u;

std::uint32_t pack(float r, float g, float b, float a) {
    auto c = [](float v) { return static_cast<std::uint32_t>(std::clamp(v, 0.0f, 255.0f) + 0.5f) & 0xFFu; };
    return c(r) | (c(g) << 8u) | (c(b) << 16u) | (c(a) << 24u);
}

void unpack(std::uint32_t abgr, float out[4]) {
    out[0] = static_cast<float>(abgr & 0xFFu);
    out[1] = static_cast<float>((abgr >> 8u) & 0xFFu);
    out[2] = static_cast<float>((abgr >> 16u) & 0xFFu);
    out[3] = static_cast<float>(abgr >> 24u);
}

std::uint32_t expand5(std::uint32_t v) { return (v << 3u) | (v >> 2u); }
std::uint32_t expand6(std::uint32_t v) { return (v << 2u) | (v >> 4u); }
std::uint32_t expand4(std::uint32_t v) { return v | (v << 4u); }

// 16-bit color in one of the PSP formats → ABGR8888.
std::uint32_t decode16(std::uint32_t p, std::uint32_t format) {
    switch (format) {
    case 0: return expand5(p & 31u) | (expand6((p >> 5u) & 63u) << 8u) | (expand5((p >> 11u) & 31u) << 16u) | 0xFF000000u;
    case 1: return expand5(p & 31u) | (expand5((p >> 5u) & 31u) << 8u) | (expand5((p >> 10u) & 31u) << 16u) |
                   ((p & 0x8000u) != 0 ? 0xFF000000u : 0u);
    default: return expand4(p & 15u) | (expand4((p >> 4u) & 15u) << 8u) | (expand4((p >> 8u) & 15u) << 16u) |
                    (expand4((p >> 12u) & 15u) << 24u);
    }
}

std::uint32_t encode16(std::uint32_t c, std::uint32_t format) {
    const std::uint32_t r = c & 0xFFu, g = (c >> 8u) & 0xFFu, b = (c >> 16u) & 0xFFu, a = c >> 24u;
    switch (format) {
    case 0: return (r >> 3u) | ((g >> 2u) << 5u) | ((b >> 3u) << 11u);
    case 1: return (r >> 3u) | ((g >> 3u) << 5u) | ((b >> 3u) << 10u) | ((a >= 0x80u) ? 0x8000u : 0u);
    default: return (r >> 4u) | ((g >> 4u) << 4u) | ((b >> 4u) << 8u) | ((a >> 4u) << 12u);
    }
}

inline void mul43(const Matrix43 &m, const float in[3], float out[3], float w = 1.0f) {
#if CARMEN_GE_NEON
    // Safe 12-float loads (indices 0..11 only, never reads past Matrix43::m[11]).
    const float32x4_t c0 = vld1q_f32(&m.m[0]);
    const float32x4_t c1 = vld1q_f32(&m.m[3]);
    const float32x4_t c2 = vld1q_f32(&m.m[6]);
    float32x4_t r = vmulq_n_f32(c0, in[0]);
    r = vfmaq_n_f32(r, c1, in[1]);
    r = vfmaq_n_f32(r, c2, in[2]);
    if (w != 0.0f) {
        const float32x4_t c3 = vcombine_f32(vld1_f32(&m.m[9]), vdup_n_f32(m.m[11]));
        r = vfmaq_n_f32(r, c3, w);
    }
    out[0] = vgetq_lane_f32(r, 0);
    out[1] = vgetq_lane_f32(r, 1);
    out[2] = vgetq_lane_f32(r, 2);
#else
    for (int i = 0; i < 3; ++i) {
        out[i] = in[0] * m.m[static_cast<std::size_t>(i)] + in[1] * m.m[static_cast<std::size_t>(3 + i)] +
                 in[2] * m.m[static_cast<std::size_t>(6 + i)] + w * m.m[static_cast<std::size_t>(9 + i)];
    }
#endif
}

inline void mul44(const Matrix44 &m, const float in[4], float out[4]) {
#if CARMEN_GE_NEON
    float32x4_t r = vmulq_n_f32(vld1q_f32(&m.m[0]), in[0]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[4]), in[1]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[8]), in[2]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[12]), in[3]);
    vst1q_f32(out, r);
#else
    for (int i = 0; i < 4; ++i) {
        out[i] = in[0] * m.m[static_cast<std::size_t>(i)] + in[1] * m.m[static_cast<std::size_t>(4 + i)] +
                 in[2] * m.m[static_cast<std::size_t>(8 + i)] + in[3] * m.m[static_cast<std::size_t>(12 + i)];
    }
#endif
}

inline void mul44_m43(const Matrix44 &p, const Matrix43 &v, Matrix44 &out) {
#if CARMEN_GE_NEON
    const float32x4_t p0 = vld1q_f32(&p.m[0]);
    const float32x4_t p1 = vld1q_f32(&p.m[4]);
    const float32x4_t p2 = vld1q_f32(&p.m[8]);
    const float32x4_t p3 = vld1q_f32(&p.m[12]);
    for (int c = 0; c < 3; ++c) {
        float32x4_t r = vmulq_n_f32(p0, v.m[static_cast<std::size_t>(c * 3 + 0)]);
        r = vfmaq_n_f32(r, p1, v.m[static_cast<std::size_t>(c * 3 + 1)]);
        r = vfmaq_n_f32(r, p2, v.m[static_cast<std::size_t>(c * 3 + 2)]);
        vst1q_f32(&out.m[static_cast<std::size_t>(c * 4)], r);
    }
    float32x4_t t = vfmaq_n_f32(p3, p0, v.m[9]);
    t = vfmaq_n_f32(t, p1, v.m[10]);
    t = vfmaq_n_f32(t, p2, v.m[11]);
    vst1q_f32(&out.m[12], t);
#else
    for (int c = 0; c < 3; ++c) {
        const float v0 = v.m[static_cast<std::size_t>(c * 3 + 0)];
        const float v1 = v.m[static_cast<std::size_t>(c * 3 + 1)];
        const float v2 = v.m[static_cast<std::size_t>(c * 3 + 2)];
        for (int r = 0; r < 4; ++r) {
            out.m[static_cast<std::size_t>(c * 4 + r)] =
                p.m[static_cast<std::size_t>(0 + r)] * v0 +
                p.m[static_cast<std::size_t>(4 + r)] * v1 +
                p.m[static_cast<std::size_t>(8 + r)] * v2;
        }
    }
    const float t0 = v.m[9], t1 = v.m[10], t2 = v.m[11];
    for (int r = 0; r < 4; ++r) {
        out.m[static_cast<std::size_t>(12 + r)] =
            p.m[static_cast<std::size_t>(0 + r)] * t0 +
            p.m[static_cast<std::size_t>(4 + r)] * t1 +
            p.m[static_cast<std::size_t>(8 + r)] * t2 +
            p.m[static_cast<std::size_t>(12 + r)];
    }
#endif
}

inline void mul44_p3(const Matrix44 &m, const float in[3], float out[4]) {
#if CARMEN_GE_NEON
    float32x4_t r = vld1q_f32(&m.m[12]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[0]), in[0]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[4]), in[1]);
    r = vfmaq_n_f32(r, vld1q_f32(&m.m[8]), in[2]);
    vst1q_f32(out, r);
#else
    const float x = in[0], y = in[1], z = in[2];
    for (int i = 0; i < 4; ++i) {
        out[i] = x * m.m[static_cast<std::size_t>(i)] + y * m.m[static_cast<std::size_t>(4 + i)] +
                 z * m.m[static_cast<std::size_t>(8 + i)] + m.m[static_cast<std::size_t>(12 + i)];
    }
#endif
}

inline std::uint16_t load_u16_raw(const std::uint8_t *p) noexcept {
    std::uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline std::uint32_t load_u32_raw(const std::uint8_t *p) noexcept {
    std::uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float load_f32_raw(const std::uint8_t *p) noexcept {
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

inline std::uint64_t fast_hash64(const std::uint8_t *p, std::size_t n, std::uint64_t seed = 0x9E3779B97F4A7C15ull) noexcept {
    std::uint64_t h = seed ^ (static_cast<std::uint64_t>(n) * 0xBF58476D1CE4E5B9ull);
    std::size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        std::uint64_t w;
        std::memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x94D049BB133111EBull;
        h ^= h >> 31u;
    }
    if (i < n) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, p + i, n - i);
        h = (h ^ tail) * 0x94D049BB133111EBull;
        h ^= h >> 31u;
    }
    return h;
}

bool compare(std::uint32_t func, int value, int ref) {
    switch (func & 7u) {
    case 0: return false;
    case 1: return true;
    case 2: return value == ref;
    case 3: return value != ref;
    case 4: return value < ref;
    case 5: return value <= ref;
    case 6: return value > ref;
    default: return value >= ref;
    }
}

Vertex lerp(const Vertex &a, const Vertex &b, float t) {
    auto l = [t](float x, float y) { return x + (y - x) * t; };
    Vertex v;
    v.x = l(a.x, b.x); v.y = l(a.y, b.y); v.z = l(a.z, b.z); v.w = l(a.w, b.w);
    v.u = l(a.u, b.u); v.v = l(a.v, b.v);
    v.r = l(a.r, b.r); v.g = l(a.g, b.g); v.b = l(a.b, b.b); v.a = l(a.a, b.a);
    v.sr = l(a.sr, b.sr); v.sg = l(a.sg, b.sg); v.sb = l(a.sb, b.sb);
    v.fog = l(a.fog, b.fog);
    for (int i = 0; i < 3; ++i) v.world[i] = l(a.world[i], b.world[i]);
    v.has_world = a.has_world && b.has_world;
    return v;
}

} // namespace

float float24(std::uint32_t data) { return std::bit_cast<float>(data << 8u); }

Ge::Ge(psprecomp::GuestMemory &memory) {
    ram_size_ = memory.size();
    ram_ = memory.raw_pointer(psprecomp::GuestMemory::kPhysicalBase, ram_size_);
    vram_ = memory.raw_pointer(psprecomp::GuestMemory::kVramPhysicalBase, psprecomp::GuestMemory::kVramSize);
}

// ---------------------------------------------------------------- display lists

Ge::ListResult Ge::run(std::uint32_t pc, std::uint32_t stall, const ListEvent &on_event) {
    // A list that starts with a table of layers (how Monster Hunter sorts its 2D, DrawInfo::layer): entries of two
    // words, a BASE and the JUMP to what the layer holds, which jumps back to the next entry. The game keeps two such
    // lists, one per flip, and what a layer holds may lie right after the table, so the table is measured: it lasts as
    // long as the words are a BASE and a JUMP.
    layers_start_ = pc;
    layers_end_ = pc;
    while (layers_end_ - pc < kMaxLayers * 8u && (rd32(layers_end_) >> 24u) == kBase && (rd32(layers_end_ + 4u) >> 24u) == kJump) {
        layers_end_ += 8u;
    }
    layer_ = DrawInfo::kNoLayer;
    last_hw_raster_gen_ = 0;
    const ListResult result = run_commands(pc, stall, on_event);
    if (backend_ != nullptr) backend_->flush();
    return result;
}

Ge::ListResult Ge::run_commands(std::uint32_t pc, std::uint32_t stall, const ListEvent &on_event) {
    constexpr std::uint64_t kMaxCommands = 20'000'000u;
    for (std::uint64_t n = 0; n < kMaxCommands; ++n) {
        if (stall != 0 && (pc & 0x0FFFFFFFu) == (stall & 0x0FFFFFFFu)) {
            return {pc, false, true};
        }
        const std::uint32_t word = rd32(pc);
        const std::uint32_t cmd = word >> 24u;
        const std::uint32_t data = word & 0x00FFFFFFu;
        const std::uint32_t here = pc;
        pc += 4u;
        ++stats_.commands;
        auto relative = [&](std::uint32_t d) { return (offset_ + (((base_ & 0x000F0000u) << 8u) | d)) & 0x0FFFFFFFu; };
        switch (cmd) {
        case kJump:
            // The JUMP of an entry of the list's table of layers: what follows is in that layer.
            if (here >= layers_start_ && here < layers_end_ && ((here - layers_start_) & 7u) == 4u) layer_ = (here - layers_start_) / 8u;
            pc = relative(data & 0x00FFFFFCu);
            continue;
        case kBJump:
            if (!bbox_visible_) pc = relative(data & 0x00FFFFFCu);
            continue;
        case kCall:
            call_stack_.push_back(pc);
            call_stack_.push_back(offset_);
            pc = relative(data & 0x00FFFFFCu);
            continue;
        case kRet:
            if (call_stack_.size() >= 2) {
                offset_ = call_stack_.back();
                call_stack_.pop_back();
                pc = call_stack_.back();
                call_stack_.pop_back();
            }
            continue;
        case kSignal: {
            const std::uint32_t next = rd32(pc);
            if ((next >> 24u) == kEnd) pc += 4u; // SIGNAL is paired with the END that follows it
            if (on_event) on_event(false, data & 0xFFFFu);
            continue;
        }
        case kFinish:
            if (on_event) on_event(true, data & 0xFFFFu);
            continue;
        case kEnd:
            call_stack_.clear();
            return {pc, true, false};
        case kBase: base_ = data; regs_[cmd] = data; continue;
        case kOffsetAddr: offset_ = data << 8u; continue;
        case kOrigin: offset_ = here & 0x0FFFFFFFu; continue;
        case kVaddr: regs_[cmd] = relative(data); continue;
        case kIaddr: regs_[cmd] = relative(data); continue;
        default: execute(word, here); continue;
        }
    }
    std::fprintf(stderr, "[ge] display list did not end within the command limit at %08X\n", pc);
    return {pc, true, false};
}

void Ge::execute(std::uint32_t word, std::uint32_t) {
    const std::uint32_t cmd = word >> 24u;
    const std::uint32_t data = word & 0x00FFFFFFu;
    switch (cmd) {
    case kPrim: regs_[cmd] = data; draw_primitive(data); return;
    case kBezier: case kSpline: draw_bezier_or_spline(cmd, data); return;
    case kBoundingBox: test_bounding_box(data & 0xFFFFu); return;
    case kWorldMatrixNumber: world_i_ = data & 15u; return;
    case kWorldMatrixData: if (world_i_ < 12) world_.m[world_i_++] = float24(data); ++tl_state_gen_; return;
    case kViewMatrixNumber: view_i_ = data & 15u; return;
    case kViewMatrixData: if (view_i_ < 12) view_.m[view_i_++] = float24(data); ++camera_generation_; ++tl_state_gen_; return;
    case kProjMatrixNumber: proj_i_ = data & 15u; return;
    case kProjMatrixData: if (proj_i_ < 16) proj_.m[proj_i_++] = float24(data); ++camera_generation_; ++tl_state_gen_; return;
    case kTgenMatrixNumber: texgen_i_ = data & 15u; return;
    case kTgenMatrixData: if (texgen_i_ < 12) texgen_.m[texgen_i_++] = float24(data); ++tl_state_gen_; return;
    case kBoneMatrixNumber: bone_i_ = data & 0x7Fu; return;
    case kBoneMatrixData:
        if (bone_i_ < 96) {
            bones_[bone_i_ / 12].m[bone_i_ % 12] = float24(data);
            ++bone_i_;
        }
        ++tl_state_gen_;
        return;
    case kLoadClut: load_clut(data); ++raster_state_gen_; return;
    case kTransferStart: block_transfer(data); ++raster_state_gen_; return;
    default:
        if (cmd >= kMorphWeight0 && cmd < kMorphWeight0 + 8) morph_[cmd - kMorphWeight0] = float24(data);
        if ((cmd >= kViewportXScale && cmd <= kViewportZCenter) || cmd == kOffsetX || cmd == kOffsetY) ++camera_generation_;
        if (regs_[cmd] != data) {
            regs_[cmd] = data;
            ++raster_state_gen_;
            if ((cmd >= kLightingEnable && cmd <= kFogEnable) ||
                (cmd >= kViewportXScale && cmd <= kOffsetY) ||
                (cmd >= kReverseNormal && cmd <= 0x9Au) ||
                cmd == kTexMapMode || cmd == kFog1 || cmd == kFog2) {
                ++tl_state_gen_;
            }
        }
        return;
    }
}

// ---------------------------------------------------------------- vertex decoding

namespace {
struct Layout {
    unsigned weight_offset{}, tc_offset{}, color_offset{}, normal_offset{}, pos_offset{}, size{};
};
unsigned type_size(unsigned format, unsigned base) { return format == 0 ? 0 : (format == 3 ? 4u : format) * base; }
unsigned align_of(unsigned format) { return format == 3 ? 4u : format; }

Layout layout_for(std::uint32_t vt) {
    const unsigned tc = vt & 3u, color = (vt >> 2u) & 7u, normal = (vt >> 5u) & 3u, pos = (vt >> 7u) & 3u;
    const unsigned weight = (vt >> 9u) & 3u, weights = ((vt >> 14u) & 7u) + 1u;
    Layout l;
    unsigned offset = 0, biggest = 1;
    auto place = [&](unsigned bytes, unsigned alignment) {
        offset = (offset + alignment - 1u) & ~(alignment - 1u);
        const unsigned at = offset;
        offset += bytes;
        biggest = std::max(biggest, alignment);
        return at;
    };
    if (weight != 0) l.weight_offset = place(type_size(weight, 1) * weights, align_of(weight));
    if (tc != 0) l.tc_offset = place(type_size(tc, 1) * 2u, align_of(tc));
    if (color != 0) {
        const unsigned bytes = color == 7 ? 4u : 2u;
        l.color_offset = place(bytes, bytes);
    }
    if (normal != 0) l.normal_offset = place(type_size(normal, 1) * 3u, align_of(normal));
    l.pos_offset = place(type_size(pos != 0 ? pos : 3u, 1) * 3u, align_of(pos != 0 ? pos : 3u));
    l.size = (offset + biggest - 1u) & ~(biggest - 1u);
    return l;
}
} // namespace

std::uint32_t Ge::vertex_size() const {
    const std::uint32_t vt = regs_[kVertexType];
    const unsigned morphs = ((vt >> 18u) & 7u) + 1u;
    return layout_for(vt).size * morphs;
}

Ge::DecodedVertex Ge::decode_vertex(std::uint32_t address) const {
    const std::uint32_t vt = regs_[kVertexType];
    const bool through = (vt & (1u << 23u)) != 0;
    const unsigned tc = vt & 3u, color = (vt >> 2u) & 7u, normal = (vt >> 5u) & 3u, pos = (vt >> 7u) & 3u;
    const unsigned weight = (vt >> 9u) & 3u, weights = ((vt >> 14u) & 7u) + 1u;
    const unsigned morphs = ((vt >> 18u) & 7u) + 1u;
    const Layout l = layout_for(vt);
    auto s8 = [&](std::uint32_t a) { return static_cast<float>(static_cast<std::int8_t>(rd8(a))); };
    auto u8 = [&](std::uint32_t a) { return static_cast<float>(rd8(a)); };
    auto s16 = [&](std::uint32_t a) { return static_cast<float>(static_cast<std::int16_t>(rd16(a))); };
    auto u16 = [&](std::uint32_t a) { return static_cast<float>(rd16(a)); };
    auto f32 = [&](std::uint32_t a) { return std::bit_cast<float>(rd32(a)); };

    DecodedVertex out{};
    for (unsigned m = 0; m < morphs; ++m) {
        const std::uint32_t v = address + m * l.size;
        const float mw = morphs > 1 ? morph_[m] : 1.0f;
        if (weight != 0) {
            for (unsigned i = 0; i < weights && i < 8; ++i) {
                const std::uint32_t a = v + l.weight_offset + i * type_size(weight, 1);
                out.weights[i] += mw * (weight == 1 ? u8(a) / 128.0f : weight == 2 ? u16(a) / 32768.0f : f32(a));
            }
        }
        if (tc != 0) {
            for (unsigned i = 0; i < 2; ++i) {
                const std::uint32_t a = v + l.tc_offset + i * type_size(tc, 1);
                float t = tc == 1 ? u8(a) : tc == 2 ? u16(a) : f32(a);
                if (!through) t = tc == 1 ? t / 128.0f : tc == 2 ? t / 32768.0f : t;
                out.uv[i] += mw * t;
            }
        }
        if (color != 0) {
            float c[4];
            const std::uint32_t a = v + l.color_offset;
            if (color == 7) unpack(rd32(a), c);
            else unpack(decode16(rd16(a), color - 4u), c);
            for (int i = 0; i < 4; ++i) out.color[i] = (m == 0 ? 0.0f : out.color[i]) + mw * c[i];
            out.has_color = true;
        }
        if (normal != 0) {
            for (unsigned i = 0; i < 3; ++i) {
                const std::uint32_t a = v + l.normal_offset + i * type_size(normal, 1);
                out.normal[i] += mw * (normal == 1 ? s8(a) / 128.0f : normal == 2 ? s16(a) / 32768.0f : f32(a));
            }
            out.has_normal = true;
        }
        const unsigned pf = pos != 0 ? pos : 3u;
        for (unsigned i = 0; i < 3; ++i) {
            const std::uint32_t a = v + l.pos_offset + i * type_size(pf, 1);
            float p;
            if (through) {
                p = pf == 1 ? s8(a) : pf == 2 ? (i == 2 ? u16(a) : s16(a)) : f32(a);
            } else {
                p = pf == 1 ? s8(a) / 128.0f : pf == 2 ? s16(a) / 32768.0f : f32(a);
            }
            out.pos[i] += mw * p;
        }
    }
    return out;
}

// ---------------------------------------------------------------- transform and lighting

void Ge::prepare_lighting() {
    LightSetup &s = light_setup_;
    unpack(regs_[kMaterialAmbient] | (regs_[kMaterialAlpha] << 24u), s.ambient);
    unpack(regs_[kMaterialDiffuse], s.diffuse);
    unpack(regs_[kMaterialSpecular], s.specular);
    unpack(regs_[kMaterialEmissive], s.emissive);
    unpack(regs_[kAmbientColor] | (regs_[kAmbientAlpha] << 24u), s.global);
    s.update = regs_[kMaterialUpdate];
    s.reverse_normal = (regs_[kReverseNormal] & 1u) != 0;
    s.shininess = float24(regs_[kMaterialSpecularCoef]);
    s.separate = (regs_[kLightMode] & 1u) != 0;
    s.any_light_on = false;
    for (unsigned i = 0; i < 4; ++i) {
        LightSetup::Light &l = s.lights[i];
        l.on = (regs_[kLightEnable0 + i] & 1u) != 0;
        if (!l.on) continue;
        s.any_light_on = true;
        const std::uint32_t type = regs_[kLightType0 + i];
        l.kind = (type >> 8u) & 3u; // 0 directional, 1 point, 2 spot
        l.comp = type & 3u;         // 0 diffuse, 1 diffuse+specular, 2 powered diffuse
        for (unsigned c = 0; c < 3; ++c) {
            l.lp[c] = float24(regs_[kLightPos0 + i * 3 + c]);
            l.ld[c] = float24(regs_[kLightDir0 + i * 3 + c]);
            l.att[c] = float24(regs_[kLightAtt0 + i * 3 + c]);
        }
        const float dl = std::sqrt(l.ld[0] * l.ld[0] + l.ld[1] * l.ld[1] + l.ld[2] * l.ld[2]);
        if (dl > 0.0f) {
            const float inv_dl = 1.0f / dl;
            l.ld_norm[0] = l.ld[0] * inv_dl;
            l.ld_norm[1] = l.ld[1] * inv_dl;
            l.ld_norm[2] = l.ld[2] * inv_dl;
        } else {
            l.ld_norm[0] = l.ld_norm[1] = l.ld_norm[2] = 0.0f;
        }
        l.cutoff = float24(regs_[kLightSpotCutoff0 + i]);
        l.spot_exp = float24(regs_[kLightSpotExp0 + i]);
        unpack(regs_[kLightColor0 + i * 3 + 0], l.lac);
        unpack(regs_[kLightColor0 + i * 3 + 1], l.ldc);
        unpack(regs_[kLightColor0 + i * 3 + 2], l.lsc);
        std::copy(l.lp, l.lp + 3, l.direction);
        const float ll = std::sqrt(l.direction[0] * l.direction[0] + l.direction[1] * l.direction[1] + l.direction[2] * l.direction[2]);
        if (ll > 0) for (float &c : l.direction) c /= ll;
    }
}

void Ge::light(const float wp[3], const float wn[3], Vertex &out, const DecodedVertex &in) const {
    constexpr float kInv255 = 1.0f / 255.0f;
    const LightSetup &s = light_setup_;
    const std::uint32_t update = in.has_color ? s.update : 0u;
    const float *ambient = (update & 1u) != 0 ? in.color : s.ambient;
    const float *diffuse = (update & 2u) != 0 ? in.color : s.diffuse;
    const float *specular = (update & 4u) != 0 ? in.color : s.specular;
    const float *emissive = s.emissive, *global = s.global;

    float r = emissive[0] + global[0] * ambient[0] * kInv255;
    float g = emissive[1] + global[1] * ambient[1] * kInv255;
    float b = emissive[2] + global[2] * ambient[2] * kInv255;
    float sr = 0, sg = 0, sb = 0;
    const float a = global[3] * ambient[3] * kInv255;
    if (s.any_light_on) {
        float n[3] = {wn[0], wn[1], wn[2]};
        const float nl2 = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        if (nl2 > 0.0f) {
            const float inv_nl = (s.reverse_normal ? -1.0f : 1.0f) / std::sqrt(nl2);
            n[0] *= inv_nl; n[1] *= inv_nl; n[2] *= inv_nl;
        }
        const float shininess = s.shininess;

        for (unsigned i = 0; i < 4; ++i) {
            const LightSetup::Light &l = s.lights[i];
            if (!l.on) continue;
            float L[3];
            float attenuation = 1.0f;
            if (l.kind == 0) {
                L[0] = l.direction[0]; L[1] = l.direction[1]; L[2] = l.direction[2];
            } else {
                L[0] = l.lp[0] - wp[0];
                L[1] = l.lp[1] - wp[1];
                L[2] = l.lp[2] - wp[2];
                const float d = std::sqrt(L[0] * L[0] + L[1] * L[1] + L[2] * L[2]);
                const float denom = l.att[0] + l.att[1] * d + l.att[2] * d * d;
                attenuation = denom > 0.0f ? std::min(1.0f, 1.0f / denom) : 1.0f;
                if (d > 0.0f) {
                    const float inv_d = 1.0f / d;
                    L[0] *= inv_d; L[1] *= inv_d; L[2] *= inv_d;
                }
            }
            if (l.kind == 2) {
                const float *ld = l.ld_norm;
                float spot = -(L[0] * ld[0] + L[1] * ld[1] + L[2] * ld[2]);
                spot = spot >= l.cutoff ? std::pow(std::max(spot, 0.0f), l.spot_exp) : 0.0f;
                attenuation *= spot;
            }
            const float *lac = l.lac, *ldc = l.ldc, *lsc = l.lsc;
            float dot = std::max(0.0f, n[0] * L[0] + n[1] * L[1] + n[2] * L[2]);
            if (l.comp == 2) dot = std::pow(dot, shininess);
            const float att_scale = attenuation * kInv255;
            r += att_scale * (lac[0] * ambient[0] + ldc[0] * diffuse[0] * dot);
            g += att_scale * (lac[1] * ambient[1] + ldc[1] * diffuse[1] * dot);
            b += att_scale * (lac[2] * ambient[2] + ldc[2] * diffuse[2] * dot);
            if (l.comp == 1 && dot > 0.0f) {
                const float hx = L[0], hy = L[1], hz = L[2] + 1.0f;
                const float hl = std::sqrt(hx * hx + hy * hy + hz * hz);
                const float sp = hl > 0.0f ? std::pow(std::max(0.0f, (n[0] * hx + n[1] * hy + n[2] * hz) / hl), shininess)
                                           : 0.0f;
                const float sp_scale = att_scale * sp;
                sr += sp_scale * lsc[0] * specular[0];
                sg += sp_scale * lsc[1] * specular[1];
                sb += sp_scale * lsc[2] * specular[2];
            }
        }
    }
    if (!s.separate) {
        r += sr; g += sg; b += sb;
        sr = sg = sb = 0;
    }
    out.r = std::min(r, 255.0f);
    out.g = std::min(g, 255.0f);
    out.b = std::min(b, 255.0f);
    out.a = std::min(a, 255.0f);
    out.sr = std::min(sr, 255.0f);
    out.sg = std::min(sg, 255.0f);
    out.sb = std::min(sb, 255.0f);
}

Vertex Ge::transform(const DecodedVertex &in) const {
    const std::uint32_t vt = regs_[kVertexType];
    Vertex out;
    const bool through = (vt & (1u << 23u)) != 0;
    if (through) {
        out.x = in.pos[0];
        out.y = in.pos[1];
        out.z = in.pos[2];
        out.w = 1.0f;
        out.u = in.uv[0];
        out.v = in.uv[1];
        if (in.has_color) {
            out.r = in.color[0]; out.g = in.color[1]; out.b = in.color[2]; out.a = in.color[3];
        } else {
            float m[4];
            unpack(regs_[kMaterialAmbient] | (regs_[kMaterialAlpha] << 24u), m);
            out.r = m[0]; out.g = m[1]; out.b = m[2]; out.a = m[3];
        }
        return out;
    }
    // Skinning.
    float model[3] = {in.pos[0], in.pos[1], in.pos[2]};
    float normal[3] = {in.normal[0], in.normal[1], in.normal[2]};
    if (((vt >> 9u) & 3u) != 0) {
        const unsigned count = ((vt >> 14u) & 7u) + 1u;
        float p[3] = {0, 0, 0}, nn[3] = {0, 0, 0};
        for (unsigned i = 0; i < count; ++i) {
            float tp[3], tn[3];
            mul43(bones_[i], in.pos, tp);
            mul43(bones_[i], in.normal, tn, 0.0f);
            for (int c = 0; c < 3; ++c) {
                p[c] += tp[c] * in.weights[i];
                nn[c] += tn[c] * in.weights[i];
            }
        }
        std::copy(p, p + 3, model);
        std::copy(nn, nn + 3, normal);
    }
    float world[3], view[3], wn[3];
    mul43(world_, model, world);
    mul43(world_, normal, wn, 0.0f);
    mul43(view_, world, view);
    const float v4[4] = {view[0], view[1], view[2], 1.0f};
    float clip[4];
    mul44(proj_, v4, clip);
    out.x = clip[0]; out.y = clip[1]; out.z = clip[2]; out.w = clip[3];
    std::copy(world, world + 3, out.world);
    out.has_world = true;

    // Texture coordinates.
    const std::uint32_t map = regs_[kTexMapMode] & 3u;
    if (map == 1) {
        const std::uint32_t source = (regs_[kTexMapMode] >> 8u) & 3u; // 0 position, 1 uv, 2 normalized normal, 3 normal
        float src[3] = {model[0], model[1], model[2]};
        if (source == 1) { src[0] = in.uv[0]; src[1] = in.uv[1]; src[2] = 0; }
        if (source >= 2) std::copy(in.normal, in.normal + 3, src);
        float t[3];
        mul43(texgen_, src, t);
        out.u = t[2] != 0 ? t[0] / t[2] : t[0];
        out.v = t[2] != 0 ? t[1] / t[2] : t[1];
    } else {
        out.u = in.uv[0] * float24(regs_[kTexScaleU]) + float24(regs_[kTexOffsetU]);
        out.v = in.uv[1] * float24(regs_[kTexScaleV]) + float24(regs_[kTexOffsetV]);
    }

    // Color.
    if ((regs_[kLightingEnable] & 1u) != 0) {
        light(world, wn, out, in);
    } else if (in.has_color) {
        out.r = in.color[0]; out.g = in.color[1]; out.b = in.color[2]; out.a = in.color[3];
    } else {
        float m[4];
        unpack(regs_[kMaterialAmbient] | (regs_[kMaterialAlpha] << 24u), m);
        out.r = m[0]; out.g = m[1]; out.b = m[2]; out.a = m[3];
    }
    // Fog factor from view-space depth.
    if ((regs_[kFogEnable] & 1u) != 0) {
        out.fog = std::clamp((view[2] + float24(regs_[kFog1])) * float24(regs_[kFog2]), 0.0f, 1.0f);
    }
    return out;
}

Vertex Ge::to_screen(const Vertex &c) const {
    Vertex s = c;
    const float inv_w = c.w != 0 ? 1.0f / c.w : 1.0f;
    const float offset_x = static_cast<float>(regs_[kOffsetX] & 0xFFFFu) / 16.0f;
    const float offset_y = static_cast<float>(regs_[kOffsetY] & 0xFFFFu) / 16.0f;
    s.x = c.x * inv_w * float24(regs_[kViewportXScale]) + float24(regs_[kViewportXCenter]) - offset_x;
    s.y = c.y * inv_w * float24(regs_[kViewportYScale]) + float24(regs_[kViewportYCenter]) - offset_y;
    s.z = c.z * inv_w * float24(regs_[kViewportZScale]) + float24(regs_[kViewportZCenter]);
    s.w = inv_w; // keep 1/w for perspective-correct interpolation
    return s;
}

// ---------------------------------------------------------------- primitives

void Ge::draw_primitive(std::uint32_t data) {
    const unsigned type = (data >> 16u) & 7u;
    const unsigned count = data & 0xFFFFu;
    const std::uint32_t vt = regs_[kVertexType];
    const unsigned index_format = (vt >> 11u) & 3u;
    const bool through = (vt & (1u << 23u)) != 0;
    const std::uint32_t vsize = vertex_size();
    std::uint32_t vaddr = regs_[kVaddr];
    std::uint32_t iaddr = regs_[kIaddr];
    ++stats_.primitives;
    stats_.vertices += count;

    const unsigned morphs = ((vt >> 18u) & 7u) + 1u;
    const std::uint32_t tex_map = regs_[kTexMapMode] & 3u;
    const bool clear_mode = (regs_[kClearMode] & 1u) != 0;
    const bool flat_shade = (regs_[kShadeMode] & 1u) == 0;
    const bool use_hw_tl = backend_ != nullptr && backend_->supports_hw_tl() && !through && !clear_mode &&
                           !flat_shade && morphs == 1u && tex_map != 2u && count >= 3u &&
                           (type == 3u || type == 4u || type == 5u);
    const bool hw_continuation = use_hw_tl && (raster_state_gen_ == last_hw_raster_gen_) &&
                                 (tl_state_gen_ == cached_hw_ubo_gen_) && (vt == cached_hw_ubo_vt_) &&
                                 (layer_ == last_hw_layer_);

    if (backend_ != nullptr && !hw_continuation) {
        DrawInfo draw;
        draw.vertex_address = vaddr;
        draw.index_address = index_format != 0 ? iaddr : 0u;
        draw.vertex_type = vt;
        draw.texture_address = (regs_[kTextureMapEnable] & 1u) != 0
                                   ? (regs_[kTexAddr0] & 0xFFFFF0u) | ((regs_[kTexBufWidth0] & 0x0F0000u) << 8u)
                                   : 0u;
        draw.count = count;
        draw.layer = layer_;
        draw.primitive = static_cast<std::uint8_t>(type);
        draw.through = through;
        draw.clear = clear_mode;
        draw.target = regs_[kFramebufPtr] & 0x1FFFF0u;
        draw.world = world_.m;
        draw.view = view_.m;
        draw.projection = proj_.m;
        draw.viewport = {float24(regs_[kViewportXScale]), float24(regs_[kViewportYScale]), float24(regs_[kViewportZScale]),
                         float24(regs_[kViewportXCenter]), float24(regs_[kViewportYCenter]), float24(regs_[kViewportZCenter]),
                         static_cast<float>(regs_[kOffsetX] & 0xFFFFu) / 16.0f, static_cast<float>(regs_[kOffsetY] & 0xFFFFu) / 16.0f};
        backend_->draw_started(draw);
    }
    // Timing the drawing commands costs a clock read each; only when the interpolation log is on.
    static const bool timed = std::getenv("MHF_INTERP_LOG") != nullptr;
    const auto t_start = timed ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const Layout layout = layout_for(vt);
    const unsigned tc_fmt = vt & 3u, color_fmt = (vt >> 2u) & 7u, normal_fmt = (vt >> 5u) & 3u, pos_fmt = (vt >> 7u) & 3u;
    const unsigned weight_fmt = (vt >> 9u) & 3u, weight_count = ((vt >> 14u) & 7u) + 1u;
    const unsigned pf = pos_fmt != 0 ? pos_fmt : 3u;
    const bool lighting = !through && (regs_[kLightingEnable] & 1u) != 0;
    const bool fog_enable = !through && (regs_[kFogEnable] & 1u) != 0;
    const std::uint32_t tex_src = (regs_[kTexMapMode] >> 8u) & 3u;
    const bool need_normal = lighting || (tex_map == 1u && tex_src >= 2u);

    // carmenPSP Full GPU Hardware T&L fast path: offloads 8-bone skinning, World/View/Proj transform,
    // PSP 4-light Phong/Blinn-Phong lighting, TexGen, fog, and hardware clipping to Vulkan draw_hw.vert.
    if (use_hw_tl) {
        const unsigned active_bones = (weight_fmt != 0u) ? std::min(weight_count, 8u) : 0u;
        // Dirty-tracked UBO cache: consecutive strips sharing transforms/bones/lights skip prepare_lighting(),
        // mul44_m43(), and 1.1 KB UBO packing, and merge into ONE vkCmdDrawIndexed call in VkBackend!
        if (cached_hw_ubo_gen_ != tl_state_gen_ || cached_hw_ubo_vt_ != vt) {
            constexpr float kInv255 = 1.0f / 255.0f;
            if (lighting) prepare_lighting();
            Matrix44 vp{};
            mul44_m43(proj_, view_, vp);
            float mat_col[4];
            unpack(regs_[kMaterialAmbient] | (regs_[kMaterialAlpha] << 24u), mat_col);
            const float vp_sx = float24(regs_[kViewportXScale]), vp_sy = float24(regs_[kViewportYScale]), vp_sz = float24(regs_[kViewportZScale]);
            const float vp_cx = float24(regs_[kViewportXCenter]), vp_cy = float24(regs_[kViewportYCenter]), vp_cz = float24(regs_[kViewportZCenter]);
            const float off_x = static_cast<float>(regs_[kOffsetX] & 0xFFFFu) / 16.0f;
            const float off_y = static_cast<float>(regs_[kOffsetY] & 0xFFFFu) / 16.0f;
            const float tex_su = float24(regs_[kTexScaleU]), tex_sv = float24(regs_[kTexScaleV]);
            const float tex_ou = float24(regs_[kTexOffsetU]), tex_ov = float24(regs_[kTexOffsetV]);
            const float fog1 = fog_enable ? float24(regs_[kFog1]) : 0.0f;
            const float fog2 = fog_enable ? float24(regs_[kFog2]) : 0.0f;

            HwUniforms &ubo = cached_hw_ubo_;
            ubo = HwUniforms{};
            auto pack_mat43 = [](const Matrix43 &m, float out[16]) {
                out[0] = m.m[0];  out[1] = m.m[1];  out[2] = m.m[2];   out[3] = 0.0f;
                out[4] = m.m[3];  out[5] = m.m[4];  out[6] = m.m[5];   out[7] = 0.0f;
                out[8] = m.m[6];  out[9] = m.m[7];  out[10] = m.m[8];  out[11] = 0.0f;
                out[12] = m.m[9]; out[13] = m.m[10]; out[14] = m.m[11]; out[15] = 1.0f;
            };
            pack_mat43(world_, ubo.world);
            std::memcpy(ubo.clip_from_world, vp.m.data(), 64);
            if (tex_map == 1u) pack_mat43(texgen_, ubo.texgen);

            for (unsigned b = 0; b < active_bones; ++b) {
                const Matrix43 &bm = bones_[b];
                float *dst = ubo.bones + b * 12u;
                dst[0] = bm.m[0]; dst[1] = bm.m[3]; dst[2] = bm.m[6]; dst[3] = bm.m[9];
                dst[4] = bm.m[1]; dst[5] = bm.m[4]; dst[6] = bm.m[7]; dst[7] = bm.m[10];
                dst[8] = bm.m[2]; dst[9] = bm.m[5]; dst[10] = bm.m[8]; dst[11] = bm.m[11];
            }
            ubo.view_z_row[0] = view_.m[2]; ubo.view_z_row[1] = view_.m[5];
            ubo.view_z_row[2] = view_.m[8]; ubo.view_z_row[3] = view_.m[11];
            ubo.vp_scale_off[0] = vp_sx; ubo.vp_scale_off[1] = vp_sy;
            ubo.vp_scale_off[2] = vp_cx - off_x; ubo.vp_scale_off[3] = vp_cy - off_y;
            ubo.vp_z_fog[0] = vp_sz; ubo.vp_z_fog[1] = vp_cz;
            ubo.vp_z_fog[2] = fog1; ubo.vp_z_fog[3] = fog2;
            ubo.tex_xform[0] = tex_su; ubo.tex_xform[1] = tex_sv;
            ubo.tex_xform[2] = tex_ou; ubo.tex_xform[3] = tex_ov;
            for (int i = 0; i < 4; ++i) ubo.mat_ambient[i] = mat_col[i] * kInv255;

            if (lighting) {
                const LightSetup &s = light_setup_;
                for (int i = 0; i < 4; ++i) {
                    ubo.mat_ambient[i] = s.ambient[i] * kInv255;
                    ubo.global_ambient[i] = s.global[i] * kInv255;
                }
                for (int i = 0; i < 3; ++i) {
                    ubo.mat_diffuse[i] = s.diffuse[i] * kInv255;
                    ubo.mat_specular[i] = s.specular[i] * kInv255;
                    ubo.mat_emissive[i] = s.emissive[i] * kInv255;
                }
                ubo.mat_diffuse[3] = s.shininess;
                for (unsigned i = 0; i < 4; ++i) {
                    const LightSetup::Light &l = s.lights[i];
                    if (!l.on) continue;
                    const float *p = (l.kind == 0u) ? l.direction : l.lp;
                    ubo.light_pos[i][0] = p[0]; ubo.light_pos[i][1] = p[1]; ubo.light_pos[i][2] = p[2];
                    ubo.light_pos[i][3] = static_cast<float>(l.kind);
                    ubo.light_dir[i][0] = l.ld_norm[0]; ubo.light_dir[i][1] = l.ld_norm[1]; ubo.light_dir[i][2] = l.ld_norm[2];
                    ubo.light_dir[i][3] = static_cast<float>(l.comp);
                    ubo.light_att[i][0] = l.att[0]; ubo.light_att[i][1] = l.att[1]; ubo.light_att[i][2] = l.att[2];
                    ubo.light_att[i][3] = l.cutoff;
                    for (int c = 0; c < 3; ++c) {
                        ubo.light_amb[i][c] = l.lac[c] * kInv255;
                        ubo.light_dif[i][c] = l.ldc[c] * kInv255;
                        ubo.light_spc[i][c] = l.lsc[c] * kInv255;
                    }
                    ubo.light_amb[i][3] = l.spot_exp;
                    ubo.light_dif[i][3] = 1.0f;
                }
            }
            ubo.hw_flags[0] = active_bones;
            ubo.hw_flags[1] = (lighting ? 1u : 0u) |
                              (color_fmt != 0u ? 2u : 0u) |
                              ((lighting && light_setup_.reverse_normal) ? 4u : 0u) |
                              ((lighting && light_setup_.separate) ? 8u : 0u) |
                              (fog_enable ? 16u : 0u) |
                              ((lighting ? (light_setup_.update & 7u) : 0u) << 5u) |
                              ((tex_map & 3u) << 8u) |
                              ((tex_src & 3u) << 10u) |
                              ((lighting && light_setup_.any_light_on) ? 4096u : 0u);
            cached_hw_ubo_gen_ = tl_state_gen_;
            cached_hw_ubo_vt_ = vt;
        }
        const std::uint64_t ubo_key = (cached_hw_ubo_gen_ << 24u) ^ static_cast<std::uint64_t>(vt);

        auto decode_hw = [&](const std::uint8_t *raw_v, HwVertex &hv) {
            if (raw_v == nullptr) {
                hv = HwVertex{};
                return;
            }
            const std::uint8_t *pp = raw_v + layout.pos_offset;
            if (pf == 1u) {
                for (unsigned k = 0; k < 3; ++k) hv.pos[k] = static_cast<float>(static_cast<std::int8_t>(pp[k])) * (1.0f / 128.0f);
            } else if (pf == 2u) {
                for (unsigned k = 0; k < 3; ++k) hv.pos[k] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(pp + k * 2u))) * (1.0f / 32768.0f);
            } else {
                for (unsigned k = 0; k < 3; ++k) hv.pos[k] = load_f32_raw(pp + k * 4u);
            }
            if (normal_fmt != 0u && need_normal) {
                const std::uint8_t *np = raw_v + layout.normal_offset;
                if (normal_fmt == 1u) {
                    hv.normal[0] = static_cast<std::int8_t>(np[0]);
                    hv.normal[1] = static_cast<std::int8_t>(np[1]);
                    hv.normal[2] = static_cast<std::int8_t>(np[2]);
                } else if (normal_fmt == 2u) {
                    hv.normal[0] = static_cast<std::int8_t>(static_cast<std::int16_t>(load_u16_raw(np)) >> 8);
                    hv.normal[1] = static_cast<std::int8_t>(static_cast<std::int16_t>(load_u16_raw(np + 2u)) >> 8);
                    hv.normal[2] = static_cast<std::int8_t>(static_cast<std::int16_t>(load_u16_raw(np + 4u)) >> 8);
                } else {
                    for (unsigned k = 0; k < 3; ++k) {
                        hv.normal[k] = static_cast<std::int8_t>(std::clamp(load_f32_raw(np + k * 4u) * 127.0f, -127.0f, 127.0f));
                    }
                }
                hv.normal[3] = 0;
            }
            if (tc_fmt != 0u) {
                const std::uint8_t *tp = raw_v + layout.tc_offset;
                if (tc_fmt == 1u) {
                    hv.uv[0] = static_cast<float>(tp[0]) * (1.0f / 128.0f);
                    hv.uv[1] = static_cast<float>(tp[1]) * (1.0f / 128.0f);
                } else if (tc_fmt == 2u) {
                    hv.uv[0] = static_cast<float>(load_u16_raw(tp)) * (1.0f / 32768.0f);
                    hv.uv[1] = static_cast<float>(load_u16_raw(tp + 2u)) * (1.0f / 32768.0f);
                } else {
                    hv.uv[0] = load_f32_raw(tp);
                    hv.uv[1] = load_f32_raw(tp + 4u);
                }
            } else {
                hv.uv[0] = hv.uv[1] = 0.0f;
            }
            if (color_fmt != 0u) {
                const std::uint8_t *cp = raw_v + layout.color_offset;
                const std::uint32_t abgr = (color_fmt == 7u) ? load_u32_raw(cp) : decode16(load_u16_raw(cp), color_fmt - 4u);
                std::memcpy(hv.color, &abgr, 4);
            } else {
                hv.color[0] = hv.color[1] = hv.color[2] = hv.color[3] = 255u;
            }
            if (active_bones > 0u) {
                const std::uint8_t *wp = raw_v + layout.weight_offset;
                std::uint16_t w[8] = {};
                if (weight_fmt == 1u) {
                    for (unsigned k = 0; k < active_bones; ++k) w[k] = static_cast<std::uint16_t>(wp[k]) << 8u;
                } else if (weight_fmt == 2u) {
                    for (unsigned k = 0; k < active_bones; ++k) w[k] = load_u16_raw(wp + k * 2u);
                } else {
                    for (unsigned k = 0; k < active_bones; ++k) {
                        w[k] = static_cast<std::uint16_t>(std::clamp(load_f32_raw(wp + k * 4u) * 32767.5f, 0.0f, 65535.0f));
                    }
                }
                std::memcpy(hv.weights0, w, 8);
                std::memcpy(hv.weights1, w + 4, 8);
            }
        };

        auto emit_tri_indices = [&](const auto &get_idx) {
            hw_indices_.clear();
            if (type == 3u) {
                hw_indices_.reserve((count / 3u) * 3u);
                for (unsigned i = 0; i + 2 < count; i += 3) {
                    const std::uint32_t i0 = get_idx(i), i1 = get_idx(i + 1), i2 = get_idx(i + 2);
                    if (i0 == i1 || i1 == i2 || i0 == i2) continue;
                    hw_indices_.push_back(i0); hw_indices_.push_back(i1); hw_indices_.push_back(i2);
                }
            } else if (type == 4u) {
                hw_indices_.reserve((count - 2u) * 3u);
                for (unsigned i = 0; i + 2 < count; ++i) {
                    const std::uint32_t i0 = get_idx(i), i1 = get_idx(i + 1), i2 = get_idx(i + 2);
                    if (i0 == i1 || i1 == i2 || i0 == i2) continue;
                    if ((i & 1u) == 0u) {
                        hw_indices_.push_back(i0); hw_indices_.push_back(i1); hw_indices_.push_back(i2);
                    } else {
                        hw_indices_.push_back(i1); hw_indices_.push_back(i0); hw_indices_.push_back(i2);
                    }
                }
            } else {
                hw_indices_.reserve((count - 2u) * 3u);
                const std::uint32_t i0 = get_idx(0);
                for (unsigned i = 1; i + 1 < count; ++i) {
                    const std::uint32_t i1 = get_idx(i), i2 = get_idx(i + 1);
                    if (i0 == i1 || i1 == i2 || i0 == i2) continue;
                    hw_indices_.push_back(i0); hw_indices_.push_back(i1); hw_indices_.push_back(i2);
                }
            }
        };

        // carmenPSP Static Decoded Mesh Cache (ala PC Engine Static VBO):
        // 85-95% of PSP 3D map/character vertex buffers are static in guest RAM across frames.
        // Direct-mapped 8192-slot O(1) cache skips vertex decoding, format conversion, and strip indexing!
        static const bool mesh_cache_enabled = [] {
            const char *e = std::getenv("CARMEN_MESH_CACHE");
            return e == nullptr || e[0] != '0';
        }();
        if (mesh_cache_enabled && mesh_cache_.empty()) mesh_cache_.resize(kMeshCacheSlots);

        const std::uint32_t idx_bytes = (index_format == 0u) ? 0u : (index_format == 1u ? 1u : (index_format == 2u ? 2u : 4u));
        const std::uint8_t *vbase_direct = (index_format == 0u) ? host(vaddr, count * vsize) : nullptr;
        const std::uint8_t *ibase_direct = (index_format != 0u) ? host(iaddr, count * idx_bytes) : nullptr;

        DecodedMeshEntry *cache_slot = nullptr;
        std::uint64_t data_hash = 0;
        bool cache_eligible = false;
        if (mesh_cache_enabled && count <= 4096u) {
            if (index_format == 0u && vbase_direct != nullptr) {
                data_hash = fast_hash64(vbase_direct, static_cast<std::size_t>(count) * vsize);
                cache_eligible = true;
            } else if (index_format != 0u && ibase_direct != nullptr) {
                data_hash = fast_hash64(ibase_direct, static_cast<std::size_t>(count) * idx_bytes);
                cache_eligible = true;
            }
        }
        if (cache_eligible) {
            const std::size_t slot_idx =
                ((vaddr >> 4u) ^ (iaddr * 0x9E3779B1u) ^ (count * 0x85EBCA77u) ^ (vt * 0xC2B2AE3Du) ^
                 static_cast<std::uint32_t>(type)) &
                (kMeshCacheSlots - 1u);
            cache_slot = &mesh_cache_[slot_idx];
            if (index_format == 0u && cache_slot->vaddr == vaddr && cache_slot->iaddr == 0u &&
                cache_slot->vt == vt && cache_slot->count == count && cache_slot->type == type &&
                cache_slot->data_hash == data_hash && !cache_slot->verts.empty()) {
                regs_[kVaddr] = vaddr + count * vsize;
                float wsum[3] = {0.0f, 0.0f, 0.0f};
                std::uint32_t samples = 0u;
                if (!hw_continuation) {
                    samples = cache_slot->sample_count;
                    for (std::uint32_t s = 0; s < samples; ++s) {
                        float wp[3];
                        mul43(world_, cache_slot->local_samples[s], wp);
                        wsum[0] += wp[0]; wsum[1] += wp[1]; wsum[2] += wp[2];
                    }
                }
                backend_->draw_hw(*this, cached_hw_ubo_, ubo_key, hw_continuation, cache_slot->verts.data(),
                                  cache_slot->verts.size(), cache_slot->indices.data(), cache_slot->indices.size(),
                                  wsum, samples);
                last_hw_raster_gen_ = raster_state_gen_;
                last_hw_layer_ = layer_;
                return;
            }
        }

        std::size_t draw_vcount = 0;
        if (index_format == 0u) {
            const std::uint8_t *vbase = vbase_direct;
            hw_verts_.resize(count);
            for (unsigned i = 0; i < count; ++i) {
                const std::uint8_t *rv = (vbase != nullptr) ? (vbase + i * vsize) : host(vaddr + i * vsize, vsize);
                decode_hw(rv, hw_verts_[i]);
            }
            // Always emit indices so consecutive LIST/STRIP/FAN draws sharing state+UBO merge into ONE draw call!
            emit_tri_indices([](unsigned i) { return i; });
            draw_vcount = hw_verts_.size();
            regs_[kVaddr] = vaddr + count * vsize;
        } else {
            const std::uint8_t *ibase = ibase_direct;
            hw_raw_idx_.resize(count);
            std::uint32_t min_idx = 0xFFFFFFFFu, max_idx = 0u;
            for (unsigned i = 0; i < count; ++i) {
                std::uint32_t idx = 0u;
                if (ibase != nullptr) {
                    idx = index_format == 1u ? ibase[i]
                        : index_format == 2u ? load_u16_raw(ibase + i * 2u)
                                             : load_u32_raw(ibase + i * 4u);
                } else {
                    idx = index_format == 1u ? rd8(iaddr + i)
                        : index_format == 2u ? rd16(iaddr + i * 2u)
                                             : rd32(iaddr + i * 4u);
                }
                hw_raw_idx_[i] = idx;
                min_idx = std::min(min_idx, idx);
                max_idx = std::max(max_idx, idx);
            }
            const std::uint32_t span = (max_idx >= min_idx) ? (max_idx - min_idx + 1u) : 0u;
            if (span > 0u && span <= 4096u && span <= count * 2u) {
                const std::uint8_t *vbase = host(vaddr + min_idx * vsize, span * vsize);
                if (cache_slot != nullptr && vbase != nullptr) {
                    data_hash = fast_hash64(vbase, static_cast<std::size_t>(span) * vsize, data_hash);
                    if (cache_slot->vaddr == vaddr && cache_slot->iaddr == iaddr && cache_slot->vt == vt &&
                        cache_slot->count == count && cache_slot->type == type &&
                        cache_slot->data_hash == data_hash && !cache_slot->verts.empty()) {
                        regs_[kIaddr] = iaddr + count * idx_bytes;
                        float wsum[3] = {0.0f, 0.0f, 0.0f};
                        std::uint32_t samples = 0u;
                        if (!hw_continuation) {
                            samples = cache_slot->sample_count;
                            for (std::uint32_t s = 0; s < samples; ++s) {
                                float wp[3];
                                mul43(world_, cache_slot->local_samples[s], wp);
                                wsum[0] += wp[0]; wsum[1] += wp[1]; wsum[2] += wp[2];
                            }
                        }
                        backend_->draw_hw(*this, cached_hw_ubo_, ubo_key, hw_continuation, cache_slot->verts.data(),
                                          cache_slot->verts.size(), cache_slot->indices.data(),
                                          cache_slot->indices.size(), wsum, samples);
                        last_hw_raster_gen_ = raster_state_gen_;
                        last_hw_layer_ = layer_;
                        return;
                    }
                } else {
                    cache_slot = nullptr;
                }
                hw_verts_.resize(span);
                for (std::uint32_t k = 0; k < span; ++k) {
                    const std::uint8_t *rv = (vbase != nullptr) ? (vbase + k * vsize) : host(vaddr + (min_idx + k) * vsize, vsize);
                    decode_hw(rv, hw_verts_[k]);
                }
                emit_tri_indices([&](unsigned i) { return hw_raw_idx_[i] - min_idx; });
            } else {
                cache_slot = nullptr;
                hw_verts_.resize(count);
                for (unsigned i = 0; i < count; ++i) {
                    decode_hw(host(vaddr + hw_raw_idx_[i] * vsize, vsize), hw_verts_[i]);
                }
                emit_tri_indices([](unsigned i) { return i; });
            }
            draw_vcount = hw_verts_.size();
            regs_[kIaddr] = iaddr + count * idx_bytes;
        }

        if (draw_vcount > 0u && !hw_indices_.empty()) {
            const std::uint32_t samples = static_cast<std::uint32_t>(std::min<std::size_t>(4u, draw_vcount));
            if (cache_slot != nullptr) {
                const std::size_t old_bytes =
                    cache_slot->verts.size() * sizeof(HwVertex) + cache_slot->indices.size() * sizeof(std::uint32_t);
                const std::size_t new_bytes =
                    draw_vcount * sizeof(HwVertex) + hw_indices_.size() * sizeof(std::uint32_t);
                if (mesh_cache_bytes_ - old_bytes + new_bytes <= (24u << 20)) {
                    mesh_cache_bytes_ = mesh_cache_bytes_ - old_bytes + new_bytes;
                    cache_slot->vaddr = vaddr;
                    cache_slot->iaddr = (index_format != 0u) ? iaddr : 0u;
                    cache_slot->vt = vt;
                    cache_slot->count = count;
                    cache_slot->type = static_cast<std::uint8_t>(type);
                    cache_slot->data_hash = data_hash;
                    cache_slot->verts.assign(hw_verts_.begin(), hw_verts_.begin() + static_cast<std::ptrdiff_t>(draw_vcount));
                    cache_slot->indices = hw_indices_;
                    cache_slot->sample_count = samples;
                    for (std::uint32_t s = 0; s < samples; ++s) {
                        const std::size_t idx = (samples > 1u) ? (s * (draw_vcount - 1u)) / (samples - 1u) : 0u;
                        std::memcpy(cache_slot->local_samples[s], hw_verts_[idx].pos, 12);
                    }
                }
            }
            // Fast 4-sample world-space centroid for 60 FPS frame matching (skipped on merged continuations).
            float wsum[3] = {0.0f, 0.0f, 0.0f};
            std::uint32_t out_samples = 0u;
            if (!hw_continuation) {
                out_samples = samples;
                for (std::uint32_t s = 0; s < samples; ++s) {
                    const std::size_t idx = (samples > 1u) ? (s * (draw_vcount - 1u)) / (samples - 1u) : 0u;
                    float wp[3];
                    mul43(world_, hw_verts_[idx].pos, wp);
                    wsum[0] += wp[0]; wsum[1] += wp[1]; wsum[2] += wp[2];
                }
            }
            backend_->draw_hw(*this, cached_hw_ubo_, ubo_key, hw_continuation, hw_verts_.data(), draw_vcount,
                              hw_indices_.data(), hw_indices_.size(), wsum, out_samples);
            last_hw_raster_gen_ = raster_state_gen_;
            last_hw_layer_ = layer_;
        } else {
            last_hw_raster_gen_ = 0;
        }
        return;
    }
    last_hw_raster_gen_ = 0;

    if (lighting) prepare_lighting(); // once per draw (see LightSetup)
    const float tex_su = float24(regs_[kTexScaleU]), tex_sv = float24(regs_[kTexScaleV]);
    const float tex_ou = float24(regs_[kTexOffsetU]), tex_ov = float24(regs_[kTexOffsetV]);
    const float fog1 = fog_enable ? float24(regs_[kFog1]) : 0.0f;
    const float fog2 = fog_enable ? float24(regs_[kFog2]) : 0.0f;
    float mat_col[4];
    unpack(regs_[kMaterialAmbient] | (regs_[kMaterialAlpha] << 24u), mat_col);
    Matrix44 vp{};
    if (!through) mul44_m43(proj_, view_, vp);

    const float vp_sx = float24(regs_[kViewportXScale]), vp_sy = float24(regs_[kViewportYScale]), vp_sz = float24(regs_[kViewportZScale]);
    const float vp_cx = float24(regs_[kViewportXCenter]), vp_cy = float24(regs_[kViewportYCenter]), vp_cz = float24(regs_[kViewportZCenter]);
    const float off_x = static_cast<float>(regs_[kOffsetX] & 0xFFFFu) / 16.0f;
    const float off_y = static_cast<float>(regs_[kOffsetY] & 0xFFFFu) / 16.0f;
    const float vp_cx_off = vp_cx - off_x;
    const float vp_cy_off = vp_cy - off_y;

    auto decode_and_transform = [&](std::uint32_t addr, const std::uint8_t *raw_v) -> Vertex {
        DecodedVertex in{};
        if (morphs == 1u && raw_v != nullptr) {
            if (weight_fmt != 0u) {
                const std::uint8_t *wp = raw_v + layout.weight_offset;
                const unsigned n = std::min(weight_count, 8u);
                if (weight_fmt == 1u) {
                    for (unsigned k = 0; k < n; ++k) in.weights[k] = static_cast<float>(wp[k]) * (1.0f / 128.0f);
                } else if (weight_fmt == 2u) {
                    for (unsigned k = 0; k < n; ++k) in.weights[k] = static_cast<float>(load_u16_raw(wp + k * 2u)) * (1.0f / 32768.0f);
                } else {
                    for (unsigned k = 0; k < n; ++k) in.weights[k] = load_f32_raw(wp + k * 4u);
                }
            }
            if (tc_fmt != 0u) {
                const std::uint8_t *tp = raw_v + layout.tc_offset;
                if (tc_fmt == 1u) {
                    const float s = through ? 1.0f : (1.0f / 128.0f);
                    in.uv[0] = static_cast<float>(tp[0]) * s;
                    in.uv[1] = static_cast<float>(tp[1]) * s;
                } else if (tc_fmt == 2u) {
                    const float s = through ? 1.0f : (1.0f / 32768.0f);
                    in.uv[0] = static_cast<float>(load_u16_raw(tp)) * s;
                    in.uv[1] = static_cast<float>(load_u16_raw(tp + 2u)) * s;
                } else {
                    in.uv[0] = load_f32_raw(tp);
                    in.uv[1] = load_f32_raw(tp + 4u);
                }
            }
            if (color_fmt != 0u) {
                const std::uint8_t *cp = raw_v + layout.color_offset;
                if (color_fmt == 7u) unpack(load_u32_raw(cp), in.color);
                else unpack(decode16(load_u16_raw(cp), color_fmt - 4u), in.color);
                in.has_color = true;
            }
            if (normal_fmt != 0u && need_normal) {
                const std::uint8_t *np = raw_v + layout.normal_offset;
                if (normal_fmt == 1u) {
                    for (unsigned k = 0; k < 3; ++k) in.normal[k] = static_cast<float>(static_cast<std::int8_t>(np[k])) * (1.0f / 128.0f);
                } else if (normal_fmt == 2u) {
                    for (unsigned k = 0; k < 3; ++k) in.normal[k] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(np + k * 2u))) * (1.0f / 32768.0f);
                } else {
                    for (unsigned k = 0; k < 3; ++k) in.normal[k] = load_f32_raw(np + k * 4u);
                }
                in.has_normal = true;
            }
            const std::uint8_t *pp = raw_v + layout.pos_offset;
            if (pf == 1u) {
                const float s = through ? 1.0f : (1.0f / 128.0f);
                for (unsigned k = 0; k < 3; ++k) in.pos[k] = static_cast<float>(static_cast<std::int8_t>(pp[k])) * s;
            } else if (pf == 2u) {
                if (through) {
                    in.pos[0] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(pp)));
                    in.pos[1] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(pp + 2u)));
                    in.pos[2] = static_cast<float>(load_u16_raw(pp + 4u));
                } else {
                    for (unsigned k = 0; k < 3; ++k) in.pos[k] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(pp + k * 2u))) * (1.0f / 32768.0f);
                }
            } else {
                for (unsigned k = 0; k < 3; ++k) in.pos[k] = load_f32_raw(pp + k * 4u);
            }
        } else {
            in = decode_vertex(addr);
        }

        Vertex out;
        if (through) {
            out.x = in.pos[0]; out.y = in.pos[1]; out.z = in.pos[2]; out.w = 1.0f;
            out.u = in.uv[0]; out.v = in.uv[1];
            if (in.has_color) {
                out.r = in.color[0]; out.g = in.color[1]; out.b = in.color[2]; out.a = in.color[3];
            } else {
                out.r = mat_col[0]; out.g = mat_col[1]; out.b = mat_col[2]; out.a = mat_col[3];
            }
            out.source = addr;
            return out;
        }

        float model[3] = {in.pos[0], in.pos[1], in.pos[2]};
        float normal[3] = {in.normal[0], in.normal[1], in.normal[2]};
        if (weight_fmt != 0u) {
#if CARMEN_GE_NEON
            float32x4_t acc_p = vdupq_n_f32(0.0f);
            float32x4_t acc_n = vdupq_n_f32(0.0f);
            for (unsigned b = 0; b < weight_count; ++b) {
                const float w = in.weights[b];
                if (w == 0.0f) continue;
                const Matrix43 &bm = bones_[b];
                const float32x4_t c0 = vld1q_f32(&bm.m[0]);
                const float32x4_t c1 = vld1q_f32(&bm.m[3]);
                const float32x4_t c2 = vld1q_f32(&bm.m[6]);
                const float32x4_t c3 = vcombine_f32(vld1_f32(&bm.m[9]), vdup_n_f32(bm.m[11]));
                float32x4_t tp = vfmaq_n_f32(c3, c0, in.pos[0]);
                tp = vfmaq_n_f32(tp, c1, in.pos[1]);
                tp = vfmaq_n_f32(tp, c2, in.pos[2]);
                acc_p = vfmaq_n_f32(acc_p, tp, w);
                if (need_normal) {
                    float32x4_t tn = vmulq_n_f32(c0, in.normal[0]);
                    tn = vfmaq_n_f32(tn, c1, in.normal[1]);
                    tn = vfmaq_n_f32(tn, c2, in.normal[2]);
                    acc_n = vfmaq_n_f32(acc_n, tn, w);
                }
            }
            model[0] = vgetq_lane_f32(acc_p, 0);
            model[1] = vgetq_lane_f32(acc_p, 1);
            model[2] = vgetq_lane_f32(acc_p, 2);
            if (need_normal) {
                normal[0] = vgetq_lane_f32(acc_n, 0);
                normal[1] = vgetq_lane_f32(acc_n, 1);
                normal[2] = vgetq_lane_f32(acc_n, 2);
            }
#else
            float p[3] = {0.0f, 0.0f, 0.0f}, nn[3] = {0.0f, 0.0f, 0.0f};
            for (unsigned b = 0; b < weight_count; ++b) {
                const float w = in.weights[b];
                if (w == 0.0f) continue;
                float tp[3];
                mul43(bones_[b], in.pos, tp);
                p[0] += tp[0] * w; p[1] += tp[1] * w; p[2] += tp[2] * w;
                if (need_normal) {
                    float tn[3];
                    mul43(bones_[b], in.normal, tn, 0.0f);
                    nn[0] += tn[0] * w; nn[1] += tn[1] * w; nn[2] += tn[2] * w;
                }
            }
            model[0] = p[0]; model[1] = p[1]; model[2] = p[2];
            if (need_normal) { normal[0] = nn[0]; normal[1] = nn[1]; normal[2] = nn[2]; }
#endif
        }

        float world[3], clip[4];
        mul43(world_, model, world);
        mul44_p3(vp, world, clip);
        out.x = clip[0]; out.y = clip[1]; out.z = clip[2]; out.w = clip[3];
        out.world[0] = world[0]; out.world[1] = world[1]; out.world[2] = world[2];
        out.has_world = true;

        if (tex_map == 1u) {
            float src[3] = {model[0], model[1], model[2]};
            if (tex_src == 1u) { src[0] = in.uv[0]; src[1] = in.uv[1]; src[2] = 0.0f; }
            else if (tex_src >= 2u) { src[0] = in.normal[0]; src[1] = in.normal[1]; src[2] = in.normal[2]; }
            float t[3];
            mul43(texgen_, src, t);
            out.u = t[2] != 0.0f ? t[0] / t[2] : t[0];
            out.v = t[2] != 0.0f ? t[1] / t[2] : t[1];
        } else {
            out.u = in.uv[0] * tex_su + tex_ou;
            out.v = in.uv[1] * tex_sv + tex_ov;
        }

        if (lighting) {
            float wn[3];
            mul43(world_, normal, wn, 0.0f);
            light(world, wn, out, in);
        } else if (in.has_color) {
            out.r = in.color[0]; out.g = in.color[1]; out.b = in.color[2]; out.a = in.color[3];
        } else {
            out.r = mat_col[0]; out.g = mat_col[1]; out.b = mat_col[2]; out.a = mat_col[3];
        }
        if (fog_enable) {
            const float vz = world[0] * view_.m[2] + world[1] * view_.m[5] + world[2] * view_.m[8] + view_.m[11];
            out.fog = std::clamp((vz + fog1) * fog2, 0.0f, 1.0f);
        }
        out.source = addr;
        return out;
    };

    std::vector<Vertex> &verts = verts_;
    verts.resize(count);
    if (index_format == 0u) {
        const std::uint8_t *vbase = (morphs == 1u && count > 0u) ? host(vaddr, count * vsize) : nullptr;
        for (unsigned i = 0; i < count; ++i) {
            const std::uint32_t va = vaddr + i * vsize;
            verts[i] = decode_and_transform(va, vbase != nullptr ? vbase + i * vsize : nullptr);
        }
    } else {
        const std::uint32_t idx_bytes = index_format == 1u ? 1u : (index_format == 2u ? 2u : 4u);
        const std::uint8_t *ibase = count > 0u ? host(iaddr, count * idx_bytes) : nullptr;
        if (count >= 6u) {
            struct VCacheEntry { std::uint32_t idx{0xFFFFFFFFu}; Vertex v; };
            std::array<VCacheEntry, 128> vcache{};
            for (unsigned i = 0; i < count; ++i) {
                std::uint32_t index = 0u;
                if (ibase != nullptr) {
                    if (index_format == 1u) index = ibase[i];
                    else if (index_format == 2u) index = load_u16_raw(ibase + i * 2u);
                    else index = load_u32_raw(ibase + i * 4u);
                } else {
                    if (index_format == 1u) index = rd8(iaddr + i);
                    else if (index_format == 2u) index = rd16(iaddr + i * 2u);
                    else index = rd32(iaddr + i * 4u);
                }
                VCacheEntry &ce = vcache[index & 127u];
                if (ce.idx == index) {
                    verts[i] = ce.v;
                } else {
                    const std::uint32_t va = vaddr + index * vsize;
                    const std::uint8_t *vp_ptr = morphs == 1u ? host(va, vsize) : nullptr;
                    ce.v = decode_and_transform(va, vp_ptr);
                    ce.idx = index;
                    verts[i] = ce.v;
                }
            }
        } else {
            for (unsigned i = 0; i < count; ++i) {
                std::uint32_t index = 0u;
                if (ibase != nullptr) {
                    if (index_format == 1u) index = ibase[i];
                    else if (index_format == 2u) index = load_u16_raw(ibase + i * 2u);
                    else index = load_u32_raw(ibase + i * 4u);
                } else {
                    if (index_format == 1u) index = rd8(iaddr + i);
                    else if (index_format == 2u) index = rd16(iaddr + i * 2u);
                    else index = rd32(iaddr + i * 4u);
                }
                const std::uint32_t va = vaddr + index * vsize;
                const std::uint8_t *vp_ptr = morphs == 1u ? host(va, vsize) : nullptr;
                verts[i] = decode_and_transform(va, vp_ptr);
            }
        }
    }
    const auto t_vertices = timed ? std::chrono::steady_clock::now() : t_start;
    // The vertex (or index) pointer advances past what was consumed.
    if (index_format == 0) regs_[kVaddr] = vaddr + count * vsize;
    else regs_[kIaddr] = iaddr + count * (index_format == 1 ? 1u : index_format == 2 ? 2u : 4u);

    auto fast_to_screen = [&](const Vertex &c) -> Vertex {
        Vertex s = c;
        const float inv_w = c.w != 0.0f ? 1.0f / c.w : 1.0f;
        s.x = c.x * inv_w * vp_sx + vp_cx_off;
        s.y = c.y * inv_w * vp_sy + vp_cy_off;
        s.z = c.z * inv_w * vp_sz + vp_cz;
        s.w = inv_w;
        return s;
    };

    const bool tri_prim = !through && (type == 3u || type == 4u || type == 5u);
    if (tri_prim) {
        screen_verts_.resize(count);
        screen_flags_.resize(count);
        for (unsigned i = 0; i < count; ++i) {
            const Vertex &v = verts[i];
            if (v.z > -v.w && v.w > 0.0f) {
                Vertex sv = fast_to_screen(v);
                const float sx = sv.x + off_x, sy = sv.y + off_y;
                if (sx >= 0.0f && sx < 4096.0f && sy >= 0.0f && sy < 4096.0f) {
                    screen_verts_[i] = sv;
                    screen_flags_[i] = 1u;
                } else {
                    screen_flags_[i] = 2u;
                }
            } else {
                screen_flags_[i] = 0u;
            }
        }
    }

    auto emit_tri_idx = [&](unsigned i0, unsigned i1, unsigned i2) {
        if (through) {
            draw_triangle_screen(verts[i0], verts[i1], verts[i2]);
            return;
        }
        const std::uint8_t f0 = screen_flags_[i0], f1 = screen_flags_[i1], f2 = screen_flags_[i2];
        if ((f0 & f1 & f2) == 1u) {
            if (backend_ != nullptr) backend_->triangle_unclipped(*this, verts[i0], verts[i1], verts[i2]);
            draw_triangle_screen(screen_verts_[i0], screen_verts_[i1], screen_verts_[i2]);
        } else if (f0 == 2u || f1 == 2u || f2 == 2u) {
            if (backend_ != nullptr) backend_->triangle_unclipped(*this, verts[i0], verts[i1], verts[i2]);
        } else {
            draw_triangle(verts[i0], verts[i1], verts[i2]);
        }
    };

    switch (type) {
    case 0:
        for (const auto &v : verts) draw_point(through ? v : fast_to_screen(v));
        break;
    case 1:
        for (unsigned i = 0; i + 1 < count; i += 2)
            draw_line(through ? verts[i] : fast_to_screen(verts[i]), through ? verts[i + 1] : fast_to_screen(verts[i + 1]));
        break;
    case 2:
        for (unsigned i = 0; i + 1 < count; ++i)
            draw_line(through ? verts[i] : fast_to_screen(verts[i]), through ? verts[i + 1] : fast_to_screen(verts[i + 1]));
        break;
    case 3:
        for (unsigned i = 0; i + 2 < count; i += 3) emit_tri_idx(i, i + 1, i + 2);
        break;
    case 4:
        for (unsigned i = 0; i + 2 < count; ++i) {
            if ((i & 1u) == 0) emit_tri_idx(i, i + 1, i + 2);
            else emit_tri_idx(i + 1, i, i + 2);
        }
        break;
    case 5:
        for (unsigned i = 1; i + 1 < count; ++i) emit_tri_idx(0, i, i + 1);
        break;
    case 6:
        for (unsigned i = 0; i + 1 < count; i += 2)
            draw_sprite(through ? verts[i] : fast_to_screen(verts[i]), through ? verts[i + 1] : fast_to_screen(verts[i + 1]));
        break;
    default:
        break;
    }
    if (!timed) return;
    const auto t_end = std::chrono::steady_clock::now();
    stats_.transform_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t_vertices - t_start).count());
    stats_.assemble_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_vertices).count());
}

void Ge::test_bounding_box(std::uint32_t count) {
    static const bool enabled = [] {
        const char *e = std::getenv("CARMEN_BBOX_CULL");
        return e == nullptr || e[0] != '0';
    }();
    bbox_visible_ = true;
    if (!enabled || count == 0u || (count & 7u) != 0u || count > 256u) return;

    const std::uint32_t vt = regs_[kVertexType];
    const bool through = (vt & (1u << 23u)) != 0;
    const unsigned index_format = (vt >> 11u) & 3u;
    const unsigned morphs = ((vt >> 18u) & 7u) + 1u;
    if (through || index_format != 0u || morphs > 1u) return;

    const std::uint32_t vsize = vertex_size();
    const std::uint32_t vaddr = regs_[kVaddr];
    const std::uint8_t *vbase = host(vaddr, count * vsize);
    if (vbase == nullptr) return;

    ++stats_.bbox_tested;
    const Layout layout = layout_for(vt);
    const unsigned pos_fmt = (vt >> 7u) & 3u;
    const unsigned pf = pos_fmt != 0u ? pos_fmt : 3u;
    const unsigned weight_fmt = (vt >> 9u) & 3u;
    const unsigned weight_count = ((vt >> 14u) & 7u) + 1u;

    Matrix44 vp{}, mvp{};
    mul44_m43(proj_, view_, vp);
    mul44_m43(vp, world_, mvp);

    // Generous 1.25x X/Y margin prevents any pop-in on ultra-wide (20:9) mobile displays.
    constexpr float kWideMargin = 1.25f;
    bool any_box_visible = false;
    for (std::uint32_t box = 0; box < count && !any_box_visible; box += 8u) {
        unsigned all_out = 0x3Fu;
        bool any_nonpos_w = false;
        bool all_behind_near = true;
        for (std::uint32_t k = 0; k < 8u; ++k) {
            const std::uint8_t *raw_v = vbase + (box + k) * vsize;
            float pos[3];
            const std::uint8_t *pp = raw_v + layout.pos_offset;
            if (pf == 1u) {
                for (unsigned j = 0; j < 3; ++j) pos[j] = static_cast<float>(static_cast<std::int8_t>(pp[j])) * (1.0f / 128.0f);
            } else if (pf == 2u) {
                for (unsigned j = 0; j < 3; ++j) pos[j] = static_cast<float>(static_cast<std::int16_t>(load_u16_raw(pp + j * 2u))) * (1.0f / 32768.0f);
            } else {
                for (unsigned j = 0; j < 3; ++j) pos[j] = load_f32_raw(pp + j * 4u);
            }
            if (weight_fmt != 0u) {
                const std::uint8_t *wp = raw_v + layout.weight_offset;
                const unsigned n = std::min(weight_count, 8u);
                float sp[3] = {0.0f, 0.0f, 0.0f};
                for (unsigned b = 0; b < n; ++b) {
                    const float w = weight_fmt == 1u ? static_cast<float>(wp[b]) * (1.0f / 128.0f)
                                  : weight_fmt == 2u ? static_cast<float>(load_u16_raw(wp + b * 2u)) * (1.0f / 32768.0f)
                                                     : load_f32_raw(wp + b * 4u);
                    if (w == 0.0f) continue;
                    float tp[3];
                    mul43(bones_[b], pos, tp);
                    sp[0] += tp[0] * w; sp[1] += tp[1] * w; sp[2] += tp[2] * w;
                }
                pos[0] = sp[0]; pos[1] = sp[1]; pos[2] = sp[2];
            }
            float clip[4];
            mul44_p3(mvp, pos, clip);
            const float w = clip[3];
            if (clip[2] + w >= 0.0f) all_behind_near = false;
            if (w <= 0.0f) {
                any_nonpos_w = true;
                continue;
            }
            const float mw = kWideMargin * w;
            unsigned out = 0u;
            if (clip[0] < -mw) out |= 1u;
            if (clip[0] >  mw) out |= 2u;
            if (clip[1] < -mw) out |= 4u;
            if (clip[1] >  mw) out |= 8u;
            if (clip[2] < -w)  out |= 16u;
            if (clip[2] >  w)  out |= 32u;
            all_out &= out;
        }
        if (all_behind_near) continue; // completely behind near plane -> culled
        if (any_nonpos_w || all_out == 0u) any_box_visible = true;
    }
    bbox_visible_ = any_box_visible;
    if (!bbox_visible_) ++stats_.bbox_culled;
}

void Ge::draw_bezier_or_spline(std::uint32_t cmd, std::uint32_t) {
    static bool said = false;
    if (!said) {
        said = true;
        std::fprintf(stderr, "[ge] %s patches are not drawn yet\n", cmd == kBezier ? "Bezier" : "spline");
    }
}

// Like the PSP: a triangle is clipped only against the near plane (clip-space z = -w); any other vertex must land
// inside the GE's 4096x4096 screen coordinate space (before the screen offset), or the whole triangle is dropped.
// Games rely on this culling: the alternative (clipping at w ~ 0) produces huge stretched triangles.
void Ge::draw_triangle(const Vertex &a, const Vertex &b, const Vertex &c) {
    if (backend_ != nullptr) backend_->triangle_unclipped(*this, a, b, c);
    const Vertex *const in[3] = {&a, &b, &c};
    const float offset_x = static_cast<float>(regs_[kOffsetX] & 0xFFFFu) / 16.0f;
    const float offset_y = static_cast<float>(regs_[kOffsetY] & 0xFFFFu) / 16.0f;
    bool any_clipped = false;
    Vertex screen[3]; // each vertex is taken to the screen once: for the guard band test and, unclipped, for drawing
    for (int i = 0; i < 3; ++i) {
        const Vertex &v = *in[i];
        const bool inside = v.z > -v.w && v.w > 0.0f;
        if (!inside) {
            any_clipped = true;
            continue;
        }
        screen[i] = to_screen(v);
        const float sx = screen[i].x + offset_x, sy = screen[i].y + offset_y;
        if (!(sx >= 0.0f && sx < 4096.0f && sy >= 0.0f && sy < 4096.0f)) return; // outside the guard band
    }
    if (!any_clipped) {
        draw_triangle_screen(screen[0], screen[1], screen[2]);
        return;
    }
    Vertex out[4];
    int n = 0;
    for (int i = 0; i < 3; ++i) {
        const Vertex &p = *in[i];
        const Vertex &q = *in[(i + 1) % 3];
        const float dp = p.z + p.w, dq = q.z + q.w; // signed distance to the near plane
        const bool pin = dp > 0.0f && p.w > 0.0f, qin = dq > 0.0f && q.w > 0.0f;
        if (pin) out[n++] = p;
        if (pin != qin && dp != dq) {
            Vertex v = lerp(p, q, dp / (dp - dq));
            if (v.w <= 0.0f) continue;
            out[n++] = v;
        }
    }
    if (n < 3) return;
    Vertex s[4];
    for (int i = 0; i < n; ++i) s[i] = to_screen(out[i]);
    draw_triangle_screen(s[0], s[1], s[2]);
    if (n == 4) draw_triangle_screen(s[0], s[2], s[3]);
}

void Ge::draw_triangle_screen(const Vertex &a, const Vertex &b, const Vertex &c) {
    if (backend_ != nullptr) {
        backend_->triangle(*this, a, b, c);
        return;
    }
    const float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (area == 0.0f || !std::isfinite(area)) return;
    // Culling is left to depth testing for now; the PSP's face orientation rule needs checking on hardware.
    const int sx1 = static_cast<int>(regs_[kScissor1] & 0x3FFu), sy1 = static_cast<int>((regs_[kScissor1] >> 10u) & 0x3FFu);
    const int sx2 = static_cast<int>(regs_[kScissor2] & 0x3FFu), sy2 = static_cast<int>((regs_[kScissor2] >> 10u) & 0x3FFu);
    const int minx = std::max(sx1, static_cast<int>(std::floor(std::min({a.x, b.x, c.x}))));
    const int maxx = std::min(sx2, static_cast<int>(std::ceil(std::max({a.x, b.x, c.x}))));
    const int miny = std::max(sy1, static_cast<int>(std::floor(std::min({a.y, b.y, c.y}))));
    const int maxy = std::min(sy2, static_cast<int>(std::ceil(std::max({a.y, b.y, c.y}))));
    if (minx > maxx || miny > maxy) return;
    const bool flat = (regs_[kShadeMode] & 1u) == 0;
    const bool through = (regs_[kVertexType] & (1u << 23u)) != 0;
    const float inv_area = 1.0f / area;
    for (int y = miny; y <= maxy; ++y) {
        for (int x = minx; x <= maxx; ++x) {
            const float px = static_cast<float>(x) + 0.5f, py = static_cast<float>(y) + 0.5f;
            float w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv_area;
            float w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 < 0 || w1 < 0 || w2 < 0) continue;
            const float z = w0 * a.z + w1 * b.z + w2 * c.z;
            // Perspective-correct attributes (w holds 1/w; through mode has w = 1).
            float p0 = w0, p1 = w1, p2 = w2;
            if (!through) {
                const float q = w0 * a.w + w1 * b.w + w2 * c.w;
                if (q != 0) {
                    p0 = w0 * a.w / q;
                    p1 = w1 * b.w / q;
                    p2 = w2 * c.w / q;
                }
            }
            const float u = p0 * a.u + p1 * b.u + p2 * c.u;
            const float v = p0 * a.v + p1 * b.v + p2 * c.v;
            float color[4], secondary[3];
            if (flat) {
                color[0] = c.r; color[1] = c.g; color[2] = c.b; color[3] = c.a;
                secondary[0] = c.sr; secondary[1] = c.sg; secondary[2] = c.sb;
            } else {
                color[0] = p0 * a.r + p1 * b.r + p2 * c.r;
                color[1] = p0 * a.g + p1 * b.g + p2 * c.g;
                color[2] = p0 * a.b + p1 * b.b + p2 * c.b;
                color[3] = p0 * a.a + p1 * b.a + p2 * c.a;
                secondary[0] = p0 * a.sr + p1 * b.sr + p2 * c.sr;
                secondary[1] = p0 * a.sg + p1 * b.sg + p2 * c.sg;
                secondary[2] = p0 * a.sb + p1 * b.sb + p2 * c.sb;
            }
            const float fog = p0 * a.fog + p1 * b.fog + p2 * c.fog;
            shade_pixel(x, y, z, u, v, color, secondary, fog);
        }
    }
}

void Ge::draw_sprite(const Vertex &a, const Vertex &b) {
    if (backend_ != nullptr) {
        backend_->sprite(*this, a, b);
        return;
    }
    // Rectangle from the top-left vertex to the bottom-right one, with b's color; texture coordinates
    // interpolate linearly across it.
    const int sx1 = static_cast<int>(regs_[kScissor1] & 0x3FFu), sy1 = static_cast<int>((regs_[kScissor1] >> 10u) & 0x3FFu);
    const int sx2 = static_cast<int>(regs_[kScissor2] & 0x3FFu), sy2 = static_cast<int>((regs_[kScissor2] >> 10u) & 0x3FFu);
    const float x0 = std::min(a.x, b.x), x1 = std::max(a.x, b.x);
    const float y0 = std::min(a.y, b.y), y1 = std::max(a.y, b.y);
    const float u0 = a.x <= b.x ? a.u : b.u, u1 = a.x <= b.x ? b.u : a.u;
    const float v0 = a.y <= b.y ? a.v : b.v, v1 = a.y <= b.y ? b.v : a.v;
    const int ix0 = std::max(sx1, static_cast<int>(std::floor(x0))), ix1 = std::min(sx2, static_cast<int>(std::ceil(x1)) - 1);
    const int iy0 = std::max(sy1, static_cast<int>(std::floor(y0))), iy1 = std::min(sy2, static_cast<int>(std::ceil(y1)) - 1);
    const float color[4] = {b.r, b.g, b.b, b.a};
    const float secondary[3] = {b.sr, b.sg, b.sb};
    const float dx = x1 - x0 != 0 ? x1 - x0 : 1.0f, dy = y1 - y0 != 0 ? y1 - y0 : 1.0f;
    for (int y = iy0; y <= iy1; ++y) {
        const float ty = (static_cast<float>(y) + 0.5f - y0) / dy;
        for (int x = ix0; x <= ix1; ++x) {
            const float tx = (static_cast<float>(x) + 0.5f - x0) / dx;
            shade_pixel(x, y, b.z, u0 + (u1 - u0) * tx, v0 + (v1 - v0) * ty, color, secondary, b.fog);
        }
    }
}

void Ge::draw_line(const Vertex &a, const Vertex &b) {
    if (backend_ != nullptr) {
        // A one-pixel-wide quad along the line.
        const float dx = b.x - a.x, dy = b.y - a.y;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len <= 0.0f) return;
        const float nx = -dy / len * 0.5f, ny = dx / len * 0.5f;
        Vertex p0 = a, p1 = a, p2 = b, p3 = b;
        for (Vertex *v : {&p0, &p1, &p2, &p3}) v->has_world = false; // offset on screen: cannot be placed again
        p0.x += nx; p0.y += ny; p1.x -= nx; p1.y -= ny;
        p2.x += nx; p2.y += ny; p3.x -= nx; p3.y -= ny;
        backend_->triangle(*this, p0, p1, p2);
        backend_->triangle(*this, p1, p3, p2);
        return;
    }
    const float dx = b.x - a.x, dy = b.y - a.y;
    const int steps = static_cast<int>(std::max(std::fabs(dx), std::fabs(dy)));
    for (int i = 0; i <= steps; ++i) {
        const float t = steps > 0 ? static_cast<float>(i) / static_cast<float>(steps) : 0.0f;
        Vertex p = lerp(a, b, t);
        draw_point(p);
    }
}

void Ge::draw_point(const Vertex &p) {
    if (backend_ != nullptr) {
        Vertex a = p, b = p;
        a.has_world = b.has_world = false;
        b.x += 1.0f;
        b.y += 1.0f;
        backend_->sprite(*this, a, b);
        return;
    }
    const int x = static_cast<int>(p.x), y = static_cast<int>(p.y);
    const int sx1 = static_cast<int>(regs_[kScissor1] & 0x3FFu), sy1 = static_cast<int>((regs_[kScissor1] >> 10u) & 0x3FFu);
    const int sx2 = static_cast<int>(regs_[kScissor2] & 0x3FFu), sy2 = static_cast<int>((regs_[kScissor2] >> 10u) & 0x3FFu);
    if (x < sx1 || x > sx2 || y < sy1 || y > sy2) return;
    const float color[4] = {p.r, p.g, p.b, p.a};
    const float secondary[3] = {p.sr, p.sg, p.sb};
    shade_pixel(x, y, p.z, p.u, p.v, color, secondary, p.fog);
}

// ---------------------------------------------------------------- per-pixel pipeline

void Ge::shade_pixel(int x, int y, float zf, float u, float v, const float color_in[4], const float secondary[3],
                     float fog) {
    if (x < 0 || y < 0 || x >= 1024 || y >= 1024) return;
    ++stats_.pixels;
    const int z = static_cast<int>(std::clamp(zf, 0.0f, 65535.0f));
    const std::uint32_t zbuf = kVram | (regs_[kZbufPtr] & 0x1FFFF0u);
    const std::uint32_t zstride = regs_[kZbufWidth] & 0x7FCu;
    const std::uint32_t zaddr = zbuf + (static_cast<std::uint32_t>(y) * zstride + static_cast<std::uint32_t>(x)) * 2u;
    const bool clear = (regs_[kClearMode] & 1u) != 0;

    if (clear) {
        const std::uint32_t c = pack(color_in[0], color_in[1], color_in[2], color_in[3]);
        std::uint32_t mask = 0;
        if ((regs_[kClearMode] & 0x100u) != 0) mask |= 0x00FFFFFFu;
        if ((regs_[kClearMode] & 0x200u) != 0) mask |= 0xFF000000u;
        if (mask != 0) write_pixel(x, y, c, mask);
        if ((regs_[kClearMode] & 0x400u) != 0 && zstride != 0) wr16(zaddr, static_cast<std::uint16_t>(z));
        return;
    }

    // Depth range.
    const int minz = static_cast<int>(regs_[kMinZ] & 0xFFFFu), maxz = static_cast<int>(regs_[kMaxZ] & 0xFFFFu);
    const bool through = (regs_[kVertexType] & (1u << 23u)) != 0;
    if (!through && maxz != 0 && (z < minz || z > maxz)) return;

    float c[4] = {color_in[0], color_in[1], color_in[2], color_in[3]};
    if ((regs_[kTextureMapEnable] & 1u) != 0) {
        float t[4];
        if (through) {
            const std::uint32_t size = regs_[kTexSize0];
            const float w = static_cast<float>(1u << (size & 0xFu)), h = static_cast<float>(1u << ((size >> 8u) & 0xFu));
            sample_texture(u / w, v / h, t);
        } else {
            sample_texture(u, v, t);
        }
        const std::uint32_t func = regs_[kTexFunc];
        const bool rgba = (func & 0x100u) != 0;
        float env[4];
        unpack(regs_[kTexEnvColor], env);
        switch (func & 7u) {
        case 0: // modulate
            for (int i = 0; i < 3; ++i) c[i] = c[i] * t[i] / 255.0f;
            if (rgba) c[3] = c[3] * t[3] / 255.0f;
            break;
        case 1: // decal
            for (int i = 0; i < 3; ++i) c[i] = rgba ? (c[i] * (255.0f - t[3]) + t[i] * t[3]) / 255.0f : t[i];
            break;
        case 2: // blend with the environment color
            for (int i = 0; i < 3; ++i) c[i] = (c[i] * (255.0f - t[i]) + env[i] * t[i]) / 255.0f;
            if (rgba) c[3] = c[3] * t[3] / 255.0f;
            break;
        case 3: // replace
            for (int i = 0; i < 3; ++i) c[i] = t[i];
            if (rgba) c[3] = t[3];
            break;
        default: // add
            for (int i = 0; i < 3; ++i) c[i] = c[i] + t[i];
            if (rgba) c[3] = c[3] * t[3] / 255.0f;
            break;
        }
        if ((func & 0x10000u) != 0) for (int i = 0; i < 3; ++i) c[i] *= 2.0f;
    }
    for (int i = 0; i < 3; ++i) c[i] = std::min(255.0f, c[i] + secondary[i]);
    if ((regs_[kFogEnable] & 1u) != 0 && !through) {
        float fc[4];
        unpack(regs_[kFogColor], fc);
        for (int i = 0; i < 3; ++i) c[i] = c[i] * fog + fc[i] * (1.0f - fog);
    }

    // Alpha test.
    if ((regs_[kAlphaTestEnable] & 1u) != 0) {
        const std::uint32_t at = regs_[kAlphaTest];
        const int mask = static_cast<int>((at >> 16u) & 0xFFu);
        const int ref = static_cast<int>((at >> 8u) & 0xFFu) & mask;
        const int a = static_cast<int>(std::clamp(c[3], 0.0f, 255.0f)) & mask;
        if (!compare(at, a, ref)) return;
    }
    // Depth test.
    if ((regs_[kZTestEnable] & 1u) != 0 && zstride != 0) {
        const int stored = rd16(zaddr);
        if (!compare(regs_[kZTest], z, stored)) return;
        if ((regs_[kZWriteDisable] & 1u) == 0) wr16(zaddr, static_cast<std::uint16_t>(z));
    }

    // Blending.
    if ((regs_[kAlphaBlendEnable] & 1u) != 0) {
        float d[4];
        unpack(read_pixel(x, y), d);
        const std::uint32_t mode = regs_[kBlendMode];
        const float sa = c[3] / 255.0f, da = d[3] / 255.0f;
        auto factor = [&](unsigned f, bool is_a, float out[3]) {
            float fix[4];
            unpack(is_a ? regs_[kBlendFixedA] : regs_[kBlendFixedB], fix);
            const float *other = is_a ? d : c; // "color" factors use the other side's color
            switch (f) {
            case 0: for (int i = 0; i < 3; ++i) out[i] = other[i] / 255.0f; break;
            case 1: for (int i = 0; i < 3; ++i) out[i] = 1.0f - other[i] / 255.0f; break;
            case 2: out[0] = out[1] = out[2] = sa; break;
            case 3: out[0] = out[1] = out[2] = 1.0f - sa; break;
            case 4: out[0] = out[1] = out[2] = da; break;
            case 5: out[0] = out[1] = out[2] = 1.0f - da; break;
            case 6: out[0] = out[1] = out[2] = 2.0f * sa; break;
            case 7: out[0] = out[1] = out[2] = 1.0f - 2.0f * sa; break;
            case 8: out[0] = out[1] = out[2] = 2.0f * da; break;
            case 9: out[0] = out[1] = out[2] = 1.0f - 2.0f * da; break;
            default: for (int i = 0; i < 3; ++i) out[i] = fix[i] / 255.0f; break;
            }
        };
        float fa[3], fb[3];
        factor(mode & 0xFu, true, fa);
        factor((mode >> 4u) & 0xFu, false, fb);
        for (int i = 0; i < 3; ++i) {
            const float s = c[i] * fa[i], dd = d[i] * fb[i];
            switch ((mode >> 8u) & 0xFu) {
            case 0: c[i] = s + dd; break;
            case 1: c[i] = s - dd; break;
            case 2: c[i] = dd - s; break;
            case 3: c[i] = std::min(c[i], d[i]); break;
            case 4: c[i] = std::max(c[i], d[i]); break;
            default: c[i] = std::fabs(c[i] - d[i]); break;
            }
        }
    }
    // The alpha channel holds stencil on the PSP; without stencil emulation keep what the fragment says.
    const std::uint32_t rgb_mask = ~regs_[kMaskRgb] & 0x00FFFFFFu;
    const std::uint32_t a_mask = ((~regs_[kMaskAlpha] & 0xFFu) << 24u);
    const std::uint32_t write_mask = rgb_mask | ((regs_[kStencilTestEnable] & 1u) != 0 ? 0u : a_mask);
    write_pixel(x, y, pack(c[0], c[1], c[2], c[3]), write_mask);
}

// ---------------------------------------------------------------- framebuffer

std::uint32_t Ge::read_pixel(int x, int y) const {
    const std::uint32_t fb = kVram | (regs_[kFramebufPtr] & 0x1FFFF0u);
    const std::uint32_t stride = regs_[kFramebufWidth] & 0x7FCu;
    const std::uint32_t format = regs_[kFramebufPixFormat] & 3u;
    const std::uint32_t index = static_cast<std::uint32_t>(y) * stride + static_cast<std::uint32_t>(x);
    if (format == 3) return rd32(fb + index * 4u);
    return decode16(rd16(fb + index * 2u), format);
}

void Ge::write_pixel(int x, int y, std::uint32_t abgr, std::uint32_t write_mask) {
    const std::uint32_t fb = kVram | (regs_[kFramebufPtr] & 0x1FFFF0u);
    const std::uint32_t stride = regs_[kFramebufWidth] & 0x7FCu;
    if (stride == 0 || static_cast<std::uint32_t>(x) >= stride) return;
    const std::uint32_t format = regs_[kFramebufPixFormat] & 3u;
    const std::uint32_t index = static_cast<std::uint32_t>(y) * stride + static_cast<std::uint32_t>(x);
    if (format == 3) {
        const std::uint32_t a = fb + index * 4u;
        const std::uint32_t old = write_mask == 0xFFFFFFFFu ? 0u : rd32(a);
        wr32(a, (abgr & write_mask) | (old & ~write_mask));
    } else {
        const std::uint32_t a = fb + index * 2u;
        std::uint32_t value = abgr;
        if (write_mask != 0xFFFFFFFFu) {
            const std::uint32_t old = decode16(rd16(a), format);
            value = (abgr & write_mask) | (old & ~write_mask);
        }
        wr16(a, static_cast<std::uint16_t>(encode16(value, format)));
    }
}

void Ge::block_transfer(std::uint32_t data) {
    ++stats_.transfers;
    const std::uint32_t bpp = (data & 1u) != 0 ? 4u : 2u;
    const std::uint32_t src = (regs_[kTransferSrc] & 0xFFFFF0u) | ((regs_[kTransferSrcW] & 0xFF0000u) << 8u);
    const std::uint32_t dst = (regs_[kTransferDst] & 0xFFFFF0u) | ((regs_[kTransferDstW] & 0xFF0000u) << 8u);
    const std::uint32_t src_stride = regs_[kTransferSrcW] & 0x7F8u;
    const std::uint32_t dst_stride = regs_[kTransferDstW] & 0x7F8u;
    const std::uint32_t sx = regs_[kTransferSrcPos] & 0x3FFu, sy = (regs_[kTransferSrcPos] >> 10u) & 0x3FFu;
    const std::uint32_t dx = regs_[kTransferDstPos] & 0x3FFu, dy = (regs_[kTransferDstPos] >> 10u) & 0x3FFu;
    const std::uint32_t w = (regs_[kTransferSize] & 0x3FFu) + 1u, h = ((regs_[kTransferSize] >> 10u) & 0x3FFu) + 1u;
    for (std::uint32_t y = 0; y < h; ++y) {
        const std::uint8_t *from = host(src + ((sy + y) * src_stride + sx) * bpp, w * bpp);
        std::uint8_t *to = host(dst + ((dy + y) * dst_stride + dx) * bpp, w * bpp);
        if (from != nullptr && to != nullptr) std::memmove(to, from, w * bpp);
    }
    if (backend_ != nullptr) backend_->block_transfer(src, src_stride, sx, sy, dst, dst_stride, dx, dy, w, h, bpp);
}

// ---------------------------------------------------------------- textures

void Ge::load_clut(std::uint32_t data) {
    ++clut_generation_;
    const std::uint32_t address = (regs_[kClutAddr] & 0xFFFFF0u) | ((regs_[kClutAddrUpper] & 0x0F0000u) << 8u);
    const std::uint32_t bytes = std::min<std::uint32_t>((data & 0x3Fu) * 32u, 1024u);
    clut_last_bytes_ = bytes;
    clut_max_bytes_ = std::max(clut_max_bytes_, bytes);
    for (std::uint32_t i = 0; i < bytes / 4u; ++i) {
        clut_[i] = rd32(address + i * 4u);
    }
}

std::uint32_t Ge::clut_lookup(std::uint32_t index) const {
    const std::uint32_t cf = regs_[kClutFormat];
    const std::uint32_t format = cf & 3u;
    const std::uint32_t shift = (cf >> 2u) & 0x1Fu;
    const std::uint32_t mask = (cf >> 8u) & 0xFFu;
    const std::uint32_t start = ((cf >> 16u) & 0x1Fu) * 16u;
    const std::uint32_t i = (((index >> shift) & mask) | start) & 0x1FFu;
    if (format == 3) return clut_[i & 0xFFu];
    const std::uint32_t word = clut_[(i >> 1u) & 0xFFu];
    return decode16((i & 1u) != 0 ? word >> 16u : word & 0xFFFFu, format);
}

std::uint32_t Ge::fetch_texel(int level, int x, int y) const {
    const auto lv = static_cast<std::uint32_t>(level);
    const std::uint32_t addr = (regs_[kTexAddr0 + lv] & 0xFFFFF0u) | ((regs_[kTexBufWidth0 + lv] & 0x0F0000u) << 8u);
    const std::uint32_t stride = regs_[kTexBufWidth0 + lv] & 0x7FFu;
    const std::uint32_t format = regs_[kTexFormat] & 0xFu;
    const bool swizzled = (regs_[kTexMode] & 1u) != 0;
    const auto ux = static_cast<std::uint32_t>(x), uy = static_cast<std::uint32_t>(y);

    // DXT formats: 4x4 blocks, colors first then indices in PSP order.
    if (format >= 8 && format <= 10) {
        const std::uint32_t block_bytes = format == 8 ? 8u : 16u;
        const std::uint32_t blocks_per_row = std::max(1u, stride / 4u);
        const std::uint32_t block = addr + ((uy / 4u) * blocks_per_row + ux / 4u) * block_bytes;
        const std::uint32_t color_block = block + (format == 8 ? 0u : 8u);
        const std::uint32_t lines = rd32(color_block);
        const std::uint32_t c0 = rd16(color_block + 4), c1 = rd16(color_block + 6);
        const std::uint32_t sel = (lines >> (((uy & 3u) * 4u + (ux & 3u)) * 2u)) & 3u;
        float a[4], b[4];
        unpack(decode16(c0, 0), a);
        unpack(decode16(c1, 0), b);
        std::uint32_t out;
        if (sel == 0) out = pack(a[0], a[1], a[2], 255);
        else if (sel == 1) out = pack(b[0], b[1], b[2], 255);
        else if (c0 > c1 || format != 8) {
            const float t = sel == 2 ? 1.0f / 3.0f : 2.0f / 3.0f;
            out = pack(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, 255);
        } else {
            out = sel == 2 ? pack((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2, 255) : 0u;
        }
        if (format == 9) {
            const std::uint32_t alpha = (rd16(block + (uy & 3u) * 2u) >> ((ux & 3u) * 4u)) & 0xFu;
            out = (out & 0x00FFFFFFu) | (expand4(alpha) << 24u);
        } else if (format == 10) {
            const std::uint32_t a0 = rd8(block + 6), a1 = rd8(block + 7);
            const std::uint64_t bits = rd32(block) | (static_cast<std::uint64_t>(rd16(block + 4)) << 32u);
            const std::uint32_t code = static_cast<std::uint32_t>(bits >> (((uy & 3u) * 4u + (ux & 3u)) * 3u)) & 7u;
            std::uint32_t alpha;
            if (code == 0) alpha = a0;
            else if (code == 1) alpha = a1;
            else if (a0 > a1) alpha = ((8u - code) * a0 + (code - 1u) * a1) / 7u;
            else alpha = code == 6 ? 0u : code == 7 ? 255u : ((6u - code) * a0 + (code - 1u) * a1) / 5u;
            out = (out & 0x00FFFFFFu) | (alpha << 24u);
        }
        return out;
    }

    // Bits per texel.
    static constexpr std::uint32_t bits_for[8] = {16, 16, 16, 32, 4, 8, 16, 32};
    const std::uint32_t bits = bits_for[format & 7u];
    const std::uint32_t row_bytes = stride * bits / 8u;
    const std::uint32_t xbyte = ux * bits / 8u;
    std::uint32_t offset;
    if (swizzled) {
        const std::uint32_t blocks_per_row = std::max(1u, row_bytes / 16u);
        offset = ((uy / 8u) * blocks_per_row + xbyte / 16u) * 128u + (uy % 8u) * 16u + (xbyte % 16u);
    } else {
        offset = uy * row_bytes + xbyte;
    }
    const std::uint32_t a = addr + offset;
    switch (format) {
    case 0: case 1: case 2: return decode16(rd16(a), format);
    case 3: return rd32(a);
    case 4: return clut_lookup((rd8(a) >> ((ux & 1u) * 4u)) & 0xFu);
    case 5: return clut_lookup(rd8(a));
    case 6: return clut_lookup(rd16(a));
    default: return clut_lookup(rd32(a));
    }
}

void Ge::sample_texture(float u, float v, float out[4]) const {
    const std::uint32_t size = regs_[kTexSize0];
    const int w = 1 << (size & 0xFu), h = 1 << ((size >> 8u) & 0xFu);
    const bool clamp_u = (regs_[kTexWrap] & 1u) != 0, clamp_v = (regs_[kTexWrap] & 0x100u) != 0;
    auto wrap = [](int c, int n, bool clampit) {
        if (clampit) return std::clamp(c, 0, n - 1);
        return c & (n - 1);
    };
    const bool linear = (regs_[kTexFilter] & 0x100u) != 0; // magnification filter
    const float fx = u * static_cast<float>(w) - (linear ? 0.5f : 0.0f);
    const float fy = v * static_cast<float>(h) - (linear ? 0.5f : 0.0f);
    if (!linear) {
        unpack(fetch_texel(0, wrap(static_cast<int>(std::floor(fx)), w, clamp_u),
                           wrap(static_cast<int>(std::floor(fy)), h, clamp_v)), out);
        return;
    }
    const int x0 = static_cast<int>(std::floor(fx)), y0 = static_cast<int>(std::floor(fy));
    const float tx = fx - static_cast<float>(x0), ty = fy - static_cast<float>(y0);
    float c00[4], c10[4], c01[4], c11[4];
    unpack(fetch_texel(0, wrap(x0, w, clamp_u), wrap(y0, h, clamp_v)), c00);
    unpack(fetch_texel(0, wrap(x0 + 1, w, clamp_u), wrap(y0, h, clamp_v)), c10);
    unpack(fetch_texel(0, wrap(x0, w, clamp_u), wrap(y0 + 1, h, clamp_v)), c01);
    unpack(fetch_texel(0, wrap(x0 + 1, w, clamp_u), wrap(y0 + 1, h, clamp_v)), c11);
    for (int i = 0; i < 4; ++i) {
        const float top = c00[i] + (c10[i] - c00[i]) * tx;
        const float bottom = c01[i] + (c11[i] - c01[i]) * tx;
        out[i] = top + (bottom - top) * ty;
    }
}

} // namespace mhf::psp::gpu

namespace mhf::psp::gpu {

// ---------------------------------------------------------------- texture access for backends

Ge::TextureInfo Ge::texture_info() const {
    TextureInfo t;
    t.address = (regs_[kTexAddr0] & 0xFFFFF0u) | ((regs_[kTexBufWidth0] & 0x0F0000u) << 8u);
    t.stride = regs_[kTexBufWidth0] & 0x7FFu;
    t.format = regs_[kTexFormat] & 0xFu;
    t.width = 1u << (regs_[kTexSize0] & 0xFu);
    t.height = 1u << ((regs_[kTexSize0] >> 8u) & 0xFu);
    t.swizzled = (regs_[kTexMode] & 1u) != 0;
    static constexpr std::uint32_t bits_for[11] = {16, 16, 16, 32, 4, 8, 16, 32, 4, 8, 8};
    const std::uint32_t bits = bits_for[std::min<std::uint32_t>(t.format, 10u)];
    const std::uint32_t rows = t.swizzled ? (t.height + 7u) & ~7u : t.height;
    t.bytes = std::max(t.stride, t.width) * rows * bits / 8u;
    return t;
}

void Ge::decode_texture(std::uint32_t *out) const {
    const TextureInfo t = texture_info();
    const std::uint8_t *base = host(t.address, t.bytes);
    static constexpr std::uint32_t bits_for[6] = {16, 16, 16, 32, 4, 8};
    const std::uint32_t bits = t.format <= 5u ? bits_for[t.format] : 0u;
    const std::uint32_t row_bytes = t.stride * bits / 8u;
    const bool swizzle_ok = !t.swizzled || (row_bytes >= 16u && (row_bytes & 15u) == 0u);
    if (base != nullptr && t.stride >= t.width && t.format <= 5u && swizzle_ok) {
        const std::uint32_t blocks_per_row = std::max(1u, row_bytes / 16u);

        if (t.format == 4u) {
            std::uint32_t lut[16];
            for (std::uint32_t i = 0; i < 16u; ++i) lut[i] = clut_lookup(i);
            const std::uint32_t width_bytes = (t.width + 1u) / 2u;
            if (!t.swizzled) {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    const std::uint8_t *src = base + y * row_bytes;
                    std::uint32_t *dst = out + y * t.width;
                    std::uint32_t x = 0;
                    for (std::uint32_t xb = 0; xb < width_bytes; ++xb) {
                        const std::uint8_t b = src[xb];
                        dst[x++] = lut[b & 0xFu];
                        if (x < t.width) dst[x++] = lut[b >> 4u];
                    }
                }
            } else {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    const std::uint32_t tile_row = (y >> 3u) * blocks_per_row * 128u + (y & 7u) * 16u;
                    std::uint32_t *dst = out + y * t.width;
                    std::uint32_t x = 0;
                    for (std::uint32_t xb = 0; xb < width_bytes; ) {
                        const std::uint8_t *tile = base + tile_row + (xb >> 4u) * 128u;
                        const std::uint32_t chunk = std::min(16u, width_bytes - xb);
                        for (std::uint32_t k = 0; k < chunk; ++k) {
                            const std::uint8_t b = tile[k];
                            dst[x++] = lut[b & 0xFu];
                            if (x < t.width) dst[x++] = lut[b >> 4u];
                        }
                        xb += chunk;
                    }
                }
            }
            return;
        }
        if (t.format == 5u) {
            std::uint32_t lut[256];
            for (std::uint32_t i = 0; i < 256u; ++i) lut[i] = clut_lookup(i);
            if (!t.swizzled) {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    const std::uint8_t *src = base + y * row_bytes;
                    std::uint32_t *dst = out + y * t.width;
                    for (std::uint32_t x = 0; x < t.width; ++x) dst[x] = lut[src[x]];
                }
            } else {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    const std::uint32_t tile_row = (y >> 3u) * blocks_per_row * 128u + (y & 7u) * 16u;
                    std::uint32_t *dst = out + y * t.width;
                    for (std::uint32_t x = 0; x < t.width; ) {
                        const std::uint8_t *tile = base + tile_row + (x >> 4u) * 128u;
                        const std::uint32_t chunk = std::min(16u, t.width - x);
                        for (std::uint32_t k = 0; k < chunk; ++k) dst[x + k] = lut[tile[k]];
                        x += chunk;
                    }
                }
            }
            return;
        }
        if (t.format == 3u) {
            if (!t.swizzled) {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    std::memcpy(out + y * t.width, base + y * row_bytes, t.width * 4u);
                }
            } else {
                for (std::uint32_t y = 0; y < t.height; ++y) {
                    const std::uint32_t tile_row = (y >> 3u) * blocks_per_row * 128u + (y & 7u) * 16u;
                    std::uint32_t *dst = out + y * t.width;
                    for (std::uint32_t x = 0; x < t.width; ) {
                        const std::uint8_t *tile = base + tile_row + ((x * 4u) >> 4u) * 128u;
                        const std::uint32_t chunk = std::min(4u, t.width - x);
                        std::memcpy(dst + x, tile, chunk * 4u);
                        x += chunk;
                    }
                }
            }
            return;
        }
        // Formats 0, 1, 2 (16-bit 5650, 5551, 4444).
        if (!t.swizzled) {
            for (std::uint32_t y = 0; y < t.height; ++y) {
                const std::uint8_t *src = base + y * row_bytes;
                std::uint32_t *dst = out + y * t.width;
                for (std::uint32_t x = 0; x < t.width; ++x) dst[x] = decode16(load_u16_raw(src + x * 2u), t.format);
            }
        } else {
            for (std::uint32_t y = 0; y < t.height; ++y) {
                const std::uint32_t tile_row = (y >> 3u) * blocks_per_row * 128u + (y & 7u) * 16u;
                std::uint32_t *dst = out + y * t.width;
                for (std::uint32_t x = 0; x < t.width; ) {
                    const std::uint8_t *tile = base + tile_row + ((x * 2u) >> 4u) * 128u;
                    const std::uint32_t chunk = std::min(8u, t.width - x);
                    for (std::uint32_t k = 0; k < chunk; ++k) dst[x + k] = decode16(load_u16_raw(tile + k * 2u), t.format);
                    x += chunk;
                }
            }
        }
        return;
    }
    for (std::uint32_t y = 0; y < t.height; ++y) {
        for (std::uint32_t x = 0; x < t.width; ++x) {
            out[y * t.width + x] = fetch_texel(0, static_cast<int>(x), static_cast<int>(y));
        }
    }
}

std::uint64_t Ge::palette_hash() const {
    const std::uint32_t format = regs_[kTexFormat] & 0xFu;
    if (format != 4u && format != 5u) return 0;
    if (palette_hash_[0] != 0 && palette_hash_[1] == clut_generation_ && palette_hash_[2] == regs_[kClutFormat] && palette_hash_[3] == format) {
        return palette_hash_[0];
    }
    std::uint64_t h = 0xCBF29CE484222325ull;
    const std::uint32_t count = format == 4u ? 16u : 256u;
    for (std::uint32_t i = 0; i < count; ++i) h = (h ^ clut_lookup(i)) * 0x100000001B3ull;
    palette_hash_ = {h | 1u, clut_generation_, regs_[kClutFormat], format};
    return palette_hash_[0];
}

std::uint64_t Ge::texture_hash(std::uint64_t *texels, bool include_clut) const {
    const TextureInfo t = texture_info();
    // FNV-1a over 64-bit words: fast and good enough to tell textures apart.
    std::uint64_t h = 0xCBF29CE484222325ull;
    auto mix = [&h](std::uint64_t v) {
        h ^= v;
        h *= 0x100000001B3ull;
    };
    mix(t.address);
    mix((static_cast<std::uint64_t>(t.format) << 32u) | (t.width << 16u) | t.height);
    mix(t.stride | (t.swizzled ? 0x10000u : 0u));
    if (const std::uint8_t *p = host(t.address, t.bytes)) {
        std::uint32_t i = 0;
        for (; i + 8u <= t.bytes; i += 8u) {
            std::uint64_t v;
            std::memcpy(&v, p + i, 8);
            mix(v);
        }
        for (; i < t.bytes; ++i) mix(p[i]);
    }
    if (texels != nullptr) *texels = h;
    if (include_clut && t.format >= 4u && t.format <= 7u) {
        mix(regs_[kClutFormat]);
        for (const std::uint32_t c : clut_) mix(c);
    }
    return h;
}

} // namespace mhf::psp::gpu
