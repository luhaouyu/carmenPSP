#version 450
// carmenPSP Ultra-Light GPU Hardware T&L Vertex Shader (Vulkan 1.1)
// Fast path for rigid (0-bone), unlit, standard-UV 3D geometry (~50-70% of PSP scene vertices):
// minimal register pressure for maximum Mali-G57 Valhall / Adreno shader core occupancy.

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;   // unused in fast path (keeps shared VBO stride)
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;    // UNORM8 -> 0..1

layout(push_constant) uniform DrawPush {
    vec4 uv_xform;       // xy = scale, zw = offset
    vec4 env_clear;      // xyz = tex env color, w = clear mode (> 0.5)
    vec4 fog_enable;     // xyz = fog color, w = fog enable (> 0.5)
    vec4 target_zrange;  // xy = target size in PSP pixels, zw = min_z, max_z
    uvec4 flags;         // x = tex_flags, y = alpha_test, z = zrange_enable, w = reserved
} pc;

layout(set = 1, binding = 0, std140) uniform HwTransform {
    mat4 u_world;
    mat4 u_clip_from_world;
    mat4 u_texgen;
    vec4 u_bones[24];
    vec4 u_view_z_row;
    vec4 u_vp_scale_off;
    vec4 u_vp_z_fog;
    vec4 u_tex_xform;
    vec4 u_mat_ambient;
    vec4 u_mat_diffuse;
    vec4 u_mat_specular;
    vec4 u_mat_emissive;
    vec4 u_global_ambient;
    vec4 u_light_pos[4];
    vec4 u_light_dir[4];
    vec4 u_light_att[4];
    vec4 u_light_amb[4];
    vec4 u_light_dif[4];
    vec4 u_light_spc[4];
    uvec4 u_hw_flags;
} hw;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) out vec3 v_spec;
layout(location = 3) out float v_fog;

void main() {
    uint f = hw.u_hw_flags.y;
    vec4 world_pos = hw.u_world * vec4(a_pos, 1.0);
    vec4 clip = hw.u_clip_from_world * world_pos;

    vec2 inv_tgt = 2.0 / pc.target_zrange.xy;
    float vx = (clip.x * hw.u_vp_scale_off.x + clip.w * hw.u_vp_scale_off.z) * inv_tgt.x - clip.w;
    float vy = (clip.y * hw.u_vp_scale_off.y + clip.w * hw.u_vp_scale_off.w) * inv_tgt.y - clip.w;
    float vz = (clip.z * hw.u_vp_z_fog.x + clip.w * hw.u_vp_z_fog.y) * (1.0 / 65535.0);
    gl_Position = vec4(vx, vy, vz, clip.w);

    vec2 uv = a_uv * hw.u_tex_xform.xy + hw.u_tex_xform.zw;
    v_uv = uv * pc.uv_xform.xy + pc.uv_xform.zw;
    v_color = ((f & 2u) != 0u) ? a_color : hw.u_mat_ambient;
    v_spec = vec3(0.0);

    if ((f & 16u) != 0u) {
        float vz_fog = dot(vec4(world_pos.xyz, 1.0), hw.u_view_z_row);
        v_fog = clamp((vz_fog + hw.u_vp_z_fog.z) * hw.u_vp_z_fog.w, 0.0, 1.0);
    } else {
        v_fog = 1.0;
    }
}
