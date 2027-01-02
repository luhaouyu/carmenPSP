#pragma once

// Hardware drawing behind the GE (docs/05-runtime-hle.md §6).
//
// The Ge class keeps doing everything the PSP does before rasterization (list processing, vertex decoding,
// transform, lighting, near-plane clipping, viewport mapping). With a backend installed, the resulting screen-space
// primitives go to the backend instead of the software rasterizer; the backend reads the rest of the draw state
// (textures, blending, tests, framebuffer) from the GE registers through the Ge it is given.

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>

namespace mhf::psp::gpu {

class Ge;
struct Vertex;

// What a drawing command is, for frame interpolation: what it reads (its identity from one frame to the next) and the
// matrices it is drawn with (column-major, as the GE holds them: world and view 4x3, the projection 4x4).
struct DrawInfo {
    std::uint32_t vertex_address{}, index_address{}, vertex_type{}, texture_address{}, count{};
    // The layer the draw is in, for a display list that starts with a table of layers (how Monster Hunter sorts its
    // 2D, see Ge::run): the entry it was reached from. kNoLayer before the first of them, or without a table.
    std::uint32_t layer{kNoLayer};
    static constexpr std::uint32_t kNoLayer = 0xFFFFu;
    std::uint8_t primitive{};
    bool through{}; // 2D: screen coordinates, no matrices
    bool clear{};   // clear mode
    std::uint32_t target{}; // the framebuffer drawn into (its offset in VRAM)
    std::array<float, 12> world{}, view{};
    std::array<float, 16> projection{};
    std::array<float, 8> viewport{}; // x, y, z scale; x, y, z centre; the screen offset x, y
};

// carmenPSP Full GPU Hardware T&L compact 44-byte vertex (matches draw_hw.vert / draw_hw_fast.vert).
struct HwVertex {
    float pos[3]{};                    // 12 B (R32G32B32_SFLOAT)
    std::int8_t normal[4]{0, 0, 0, 0}; //  4 B (R8G8B8A8_SNORM)
    float uv[2]{};                     //  8 B (R32G32_SFLOAT)
    std::uint8_t color[4]{255, 255, 255, 255}; // 4 B (R8G8B8A8_UNORM)
    std::uint16_t weights0[4]{};       //  8 B (R16G16B16A16_UNORM * 2.0)
    std::uint16_t weights1[4]{};       //  8 B (R16G16B16A16_UNORM * 2.0)
};
static_assert(sizeof(HwVertex) == 44);

struct HwUniforms {
    float world[16]{};           // 64
    float clip_from_world[16]{}; // 64
    float texgen[16]{};          // 64
    float bones[24 * 4]{};       // 384 (8 bones x 3 rows)
    float view_z_row[4]{};       // 16
    float vp_scale_off[4]{};     // 16
    float vp_z_fog[4]{};         // 16
    float tex_xform[4]{};        // 16
    float mat_ambient[4]{};      // 16
    float mat_diffuse[4]{};      // 16 (w = shininess)
    float mat_specular[4]{};     // 16
    float mat_emissive[4]{};     // 16
    float global_ambient[4]{};   // 16
    float light_pos[4][4]{};     // 64 (w = kind)
    float light_dir[4][4]{};     // 64 (w = comp)
    float light_att[4][4]{};     // 64 (w = cutoff)
    float light_amb[4][4]{};     // 64 (w = spot_exp)
    float light_dif[4][4]{};     // 64 (w = enabled)
    float light_spc[4][4]{};     // 64
    std::uint32_t hw_flags[4]{}; // 16
};
static_assert(sizeof(HwUniforms) == 1120);

class Backend {
public:
    virtual ~Backend() = default;

    // Screen-space vertices: x, y in framebuffer pixels, z in 0..65535, w = 1/w for perspective correction (1 in
    // through mode), u, v normalized (through mode: texels), colors 0..255, fog 0..1.
    virtual void triangle(const Ge &ge, const Vertex &a, const Vertex &b, const Vertex &c) = 0;
    // A 3D triangle as the GE has it before clipping and culling (clip-space vertices, with their world positions),
    // for frame interpolation; triangle() follows for what of it reaches the screen.
    virtual void triangle_unclipped(const Ge &ge, const Vertex &a, const Vertex &b, const Vertex &c) {
        (void)ge;
        (void)a;
        (void)b;
        (void)c;
    }
    // A drawing command starts (called even when nothing of it reaches the screen).
    virtual void draw_started(const DrawInfo &draw) { (void)draw; }
    // Horizontal scale of the perspective projection for the given framebuffer target (Hor+ widescreen).
    [[nodiscard]] virtual float perspective_scale_x(std::uint32_t target) const noexcept {
        (void)target;
        return 1.0f;
    }
    // carmenPSP Full GPU Hardware T&L: backend accepts model-space vertices, triangle-list indices (may be empty for
    // direct TRIANGLE_LIST draws), uniform transform/skinning/lighting block, and a world-space centroid sample for
    // 60 FPS frame matching.
    [[nodiscard]] virtual bool supports_hw_tl() const noexcept { return false; }
    virtual void draw_hw(const Ge &ge, const HwUniforms &ubo, std::uint64_t ubo_gen, bool continuation,
                         const HwVertex *verts, std::size_t vert_count, const std::uint32_t *indices,
                         std::size_t index_count, const float world_centroid[3], std::uint32_t centroid_weight) {
        (void)ge; (void)ubo; (void)ubo_gen; (void)continuation; (void)verts; (void)vert_count; (void)indices;
        (void)index_count; (void)world_centroid; (void)centroid_weight;
    }
    // Axis-aligned rectangle between two corners; color, depth and fog come from `b`.
    virtual void sprite(const Ge &ge, const Vertex &a, const Vertex &b) = 0;
    // A block transfer (GE copy between memory rectangles) has been performed in guest memory.
    virtual void block_transfer(std::uint32_t src, std::uint32_t src_stride, std::uint32_t sx, std::uint32_t sy,
                                std::uint32_t dst, std::uint32_t dst_stride, std::uint32_t dx, std::uint32_t dy,
                                std::uint32_t width, std::uint32_t height, std::uint32_t bytes_per_pixel) = 0;
    // The current display list has ended (or stalled): submit pending work.
    virtual void flush() = 0;
    // The game asked to show the framebuffer at `address` (VRAM, as given to sceDisplaySetFrameBuf).
    virtual void present(std::uint32_t address, std::uint32_t stride, std::uint32_t pixel_format) = 0;

    // For backends that show more than one picture per flip (frame interpolation): when `tick` should be called next
    // (on the steady clock), or nothing. Called on the thread that owns the backend, between display lists. `waited`: how
    // long that thread has just had nothing to do. `tick_time`: how long the pictures drawn on the backend's own account
    // inside a display list have taken, in total.
    [[nodiscard]] virtual std::optional<std::chrono::steady_clock::time_point> next_wakeup() const { return std::nullopt; }
    virtual void tick() {}
    virtual void waited(std::chrono::steady_clock::duration time) { (void)time; }
    [[nodiscard]] virtual std::chrono::steady_clock::duration tick_time() const { return {}; }
};

} // namespace mhf::psp::gpu
