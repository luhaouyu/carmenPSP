#version 450
// carmenPSP Full GPU Hardware T&L Vertex Shader (Vulkan 1.1)
// Performs 8-bone hardware skinning, World/View/Proj transform, PSP 4-light Phong/Blinn-Phong
// lighting, TexGen, view-space fog, and linear clip-space viewport mapping directly on the GPU.

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;   // SNORM8x4 -> -1..1
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;    // UNORM8x4 -> 0..1
layout(location = 4) in vec4 a_weights0; // UNORM16x4 -> 0..1 (scaled by 2.0 for PSP 0..2 range)
layout(location = 5) in vec4 a_weights1; // UNORM16x4 -> 0..1 (scaled by 2.0 for PSP 0..2 range)

layout(push_constant) uniform DrawPush {
    vec4 uv_xform;       // xy = scale, zw = offset
    vec4 env_clear;      // xyz = tex env color, w = clear mode (> 0.5)
    vec4 fog_enable;     // xyz = fog color, w = fog enable (> 0.5)
    vec4 target_zrange;  // xy = target size in PSP pixels, zw = min_z, max_z
    uvec4 flags;         // x = tex_flags, y = alpha_test, z = zrange_enable, w = reserved
} pc;

layout(set = 1, binding = 0, std140) uniform HwTransform {
    mat4 u_world;            // 4x3 world matrix padded to 4x4
    mat4 u_clip_from_world;  // proj * view (or interpolated v2_transform for 60 FPS GPU replay)
    mat4 u_texgen;           // 4x3 texgen matrix padded to 4x4
    vec4 u_bones[24];        // 8 bones x 3 rows (row0, row1, row2)
    vec4 u_view_z_row;       // row 2 of view matrix for view-space fog depth
    vec4 u_vp_scale_off;     // x = vp_sx, y = vp_sy, z = vp_cx - off_x, w = vp_cy - off_y
    vec4 u_vp_z_fog;         // x = vp_sz, y = vp_cz, z = fog1, w = fog2
    vec4 u_tex_xform;        // x = tex_su, y = tex_sv, z = tex_ou, w = tex_ov
    vec4 u_mat_ambient;      // rgba 0..1
    vec4 u_mat_diffuse;      // rgb 0..1, w = shininess
    vec4 u_mat_specular;     // rgb 0..1, w = 0
    vec4 u_mat_emissive;     // rgb 0..1, w = 0
    vec4 u_global_ambient;   // rgba 0..1
    vec4 u_light_pos[4];     // xyz = pos (or normalized dir for directional), w = kind (0=dir, 1=point, 2=spot)
    vec4 u_light_dir[4];     // xyz = normalized spot dir, w = comp (0=diff, 1=diff+spec, 2=pow_diff)
    vec4 u_light_att[4];     // xyz = att0..2, w = spot cutoff
    vec4 u_light_amb[4];     // rgb 0..1, w = spot_exp
    vec4 u_light_dif[4];     // rgb 0..1, w = enabled (> 0.5)
    vec4 u_light_spc[4];     // rgb 0..1, w = 0
    uvec4 u_hw_flags;        // x = bone_count (0..8), y = bitmask, z = reserved, w = reserved
} hw;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) out vec3 v_spec;
layout(location = 3) out float v_fog;

float safe_pow(float b, float e) {
    return (b > 0.0) ? pow(b, e) : ((e == 0.0) ? 1.0 : 0.0);
}

void main() {
    uint bone_count = hw.u_hw_flags.x;
    uint f = hw.u_hw_flags.y;
    bool lighting      = (f & 1u) != 0u;
    bool has_vcol      = (f & 2u) != 0u;
    bool reverse_norm  = (f & 4u) != 0u;
    bool separate_spec = (f & 8u) != 0u;
    bool fog_en        = (f & 16u) != 0u;
    uint mat_update    = (f >> 5u) & 7u;
    uint tex_map       = (f >> 8u) & 3u;
    uint tex_src       = (f >> 10u) & 3u;
    bool any_light_on  = (f & 4096u) != 0u;
    bool need_normal   = lighting || (tex_map == 1u && tex_src >= 2u);

    vec3 model_pos = a_pos;
    vec3 model_norm = a_normal;

    if (bone_count > 0u) {
        vec4 p4 = vec4(a_pos, 1.0);
        vec3 sp = vec3(0.0);
        vec3 sn = vec3(0.0);
        // Unrolled bone weights (avoids local float[8] array spills on Mali Valhall / Adreno).
        // Weights are encoded as UNORM16 representing [0..2.0], so multiply by 2.0 here.
        vec4 w0 = a_weights0 * 2.0;
        vec4 w1 = a_weights1 * 2.0;
        #define APPLY_BONE(IDX, W)                                                               \
            if ((IDX) < bone_count && (W) != 0.0) {                                              \
                uint base = (IDX) * 3u;                                                          \
                vec4 r0 = hw.u_bones[base + 0u];                                                 \
                vec4 r1 = hw.u_bones[base + 1u];                                                 \
                vec4 r2 = hw.u_bones[base + 2u];                                                 \
                sp += vec3(dot(r0, p4), dot(r1, p4), dot(r2, p4)) * (W);                         \
                if (need_normal) {                                                               \
                    sn += vec3(dot(r0.xyz, a_normal), dot(r1.xyz, a_normal), dot(r2.xyz, a_normal)) * (W); \
                }                                                                                \
            }
        APPLY_BONE(0u, w0.x)
        APPLY_BONE(1u, w0.y)
        APPLY_BONE(2u, w0.z)
        APPLY_BONE(3u, w0.w)
        if (bone_count > 4u) {
            APPLY_BONE(4u, w1.x)
            APPLY_BONE(5u, w1.y)
            APPLY_BONE(6u, w1.z)
            APPLY_BONE(7u, w1.w)
        }
        #undef APPLY_BONE
        model_pos = sp;
        if (need_normal) model_norm = sn;
    }

    vec4 world_pos = hw.u_world * vec4(model_pos, 1.0);
    vec4 clip = hw.u_clip_from_world * world_pos;

    // Linear homogeneous PSP viewport -> Vulkan NDC mapping (exact perspective & hardware clipping).
    vec2 inv_tgt = 2.0 / pc.target_zrange.xy;
    float vx = (clip.x * hw.u_vp_scale_off.x + clip.w * hw.u_vp_scale_off.z) * inv_tgt.x - clip.w;
    float vy = (clip.y * hw.u_vp_scale_off.y + clip.w * hw.u_vp_scale_off.w) * inv_tgt.y - clip.w;
    float vz = (clip.z * hw.u_vp_z_fog.x + clip.w * hw.u_vp_z_fog.y) * (1.0 / 65535.0);
    gl_Position = vec4(vx, vy, vz, clip.w);

    // Texture coordinates (UV scale/offset or TexGen matrix).
    vec2 uv;
    if (tex_map == 1u) {
        vec3 src = model_pos;
        if (tex_src == 1u) src = vec3(a_uv, 0.0);
        else if (tex_src >= 2u) src = a_normal;
        vec3 t = (hw.u_texgen * vec4(src, 1.0)).xyz;
        uv = (t.z != 0.0) ? (t.xy / t.z) : t.xy;
    } else {
        uv = a_uv * hw.u_tex_xform.xy + hw.u_tex_xform.zw;
    }
    v_uv = uv * pc.uv_xform.xy + pc.uv_xform.zw;

    // PSP 4-light hardware lighting.
    if (lighting) {
        uint upd = has_vcol ? mat_update : 0u;
        vec4 amb = ((upd & 1u) != 0u) ? a_color : hw.u_mat_ambient;
        vec3 dif = ((upd & 2u) != 0u) ? a_color.rgb : hw.u_mat_diffuse.rgb;
        vec3 spc = ((upd & 4u) != 0u) ? a_color.rgb : hw.u_mat_specular.rgb;

        vec3 col_rgb = hw.u_mat_emissive.rgb + hw.u_global_ambient.rgb * amb.rgb;
        float col_a = hw.u_global_ambient.a * amb.a;
        vec3 spec_rgb = vec3(0.0);

        if (any_light_on) {
            vec3 wn = mat3(hw.u_world) * model_norm;
            float nl2 = dot(wn, wn);
            vec3 n = (nl2 > 0.0) ? (wn * ((reverse_norm ? -1.0 : 1.0) * inversesqrt(nl2))) : vec3(0.0);
            float shininess = hw.u_mat_diffuse.w;

            for (int i = 0; i < 4; ++i) {
                if (hw.u_light_dif[i].w < 0.5) continue;
                int kind = int(hw.u_light_pos[i].w + 0.5);
                int comp = int(hw.u_light_dir[i].w + 0.5);
                vec3 L;
                float att = 1.0;
                if (kind == 0) {
                    L = hw.u_light_pos[i].xyz;
                } else {
                    L = hw.u_light_pos[i].xyz - world_pos.xyz;
                    float d = length(L);
                    vec3 a = hw.u_light_att[i].xyz;
                    float denom = a.x + a.y * d + a.z * d * d;
                    att = (denom > 0.0) ? min(1.0, 1.0 / denom) : 1.0;
                    if (d > 0.0) L /= d;
                }
                if (kind == 2) {
                    float spot = -dot(L, hw.u_light_dir[i].xyz);
                    spot = (spot >= hw.u_light_att[i].w) ? safe_pow(max(spot, 0.0), hw.u_light_amb[i].w) : 0.0;
                    att *= spot;
                }
                float ndotl = max(0.0, dot(n, L));
                if (comp == 2) ndotl = safe_pow(ndotl, shininess);
                col_rgb += att * (hw.u_light_amb[i].rgb * amb.rgb + hw.u_light_dif[i].rgb * dif * ndotl);
                if (comp == 1 && ndotl > 0.0) {
                    vec3 H = L + vec3(0.0, 0.0, 1.0);
                    float hl = length(H);
                    float sp = (hl > 0.0) ? safe_pow(max(0.0, dot(n, H) / hl), shininess) : 0.0;
                    spec_rgb += (att * sp) * hw.u_light_spc[i].rgb * spc;
                }
            }
        }
        if (!separate_spec) {
            col_rgb += spec_rgb;
            spec_rgb = vec3(0.0);
        }
        v_color = vec4(min(col_rgb, vec3(1.0)), min(col_a, 1.0));
        v_spec = min(spec_rgb, vec3(1.0));
    } else {
        v_color = has_vcol ? a_color : hw.u_mat_ambient;
        v_spec = vec3(0.0);
    }

    // View-space fog factor.
    if (fog_en) {
        float vz_fog = dot(vec4(world_pos.xyz, 1.0), hw.u_view_z_row);
        v_fog = clamp((vz_fog + hw.u_vp_z_fog.z) * hw.u_vp_z_fog.w, 0.0, 1.0);
    } else {
        v_fog = 1.0;
    }
}
