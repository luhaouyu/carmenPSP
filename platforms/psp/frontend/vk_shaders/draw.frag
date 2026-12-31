#version 450
precision mediump float;

layout(location = 0) in mediump vec2 v_uv;
layout(location = 1) in mediump vec4 v_color;
layout(location = 2) in mediump vec3 v_spec;
layout(location = 3) in mediump float v_fog;

layout(set = 0, binding = 0) uniform mediump sampler2D u_tex;

layout(push_constant) uniform DrawPush {
    highp vec4 uv_xform;
    mediump vec4 env_clear;
    mediump vec4 fog_enable;
    highp vec4 target_zrange;
    uvec4 flags;
} pc;

layout(location = 0) out mediump vec4 o_color;

bool compare(uint f, uint a, uint b) {
    if (f == 0u) return false;
    if (f == 1u) return true;
    if (f == 2u) return a == b;
    if (f == 3u) return a != b;
    if (f == 4u) return a < b;
    if (f == 5u) return a <= b;
    if (f == 6u) return a > b;
    return a >= b;
}

void main() {
    mediump vec4 c = v_color;
    if (pc.env_clear.w < 0.5) {
        uint tf = pc.flags.x;
        if ((tf & 1u) != 0u) {
            mediump vec4 t = texture(u_tex, v_uv);
            uint func = (tf >> 1u) & 7u;
            bool rgba = (tf & 16u) != 0u;
            if (func == 0u) { c.rgb *= t.rgb; if (rgba) c.a *= t.a; }
            else if (func == 1u) { c.rgb = rgba ? mix(c.rgb, t.rgb, t.a) : t.rgb; }
            else if (func == 2u) { c.rgb = mix(c.rgb, pc.env_clear.xyz, t.rgb); if (rgba) c.a *= t.a; }
            else if (func == 3u) { c.rgb = t.rgb; if (rgba) c.a = t.a; }
            else { c.rgb += t.rgb; if (rgba) c.a *= t.a; }
            if ((tf & 32u) != 0u) c.rgb *= 2.0;
        }
        c.rgb = min(c.rgb + v_spec, vec3(1.0));
        if (pc.fog_enable.w > 0.5) {
            c.rgb = mix(pc.fog_enable.xyz, c.rgb, clamp(v_fog, 0.0, 1.0));
        }
        uint alpha_func = pc.flags.y & 7u;
        if (alpha_func != 1u) {
            uint alpha_ref = (pc.flags.y >> 8u) & 255u;
            uint alpha_mask = (pc.flags.y >> 16u) & 255u;
            uint a = uint(clamp(c.a, 0.0, 1.0) * 255.0 + 0.5) & alpha_mask;
            if (!compare(alpha_func, a, alpha_ref & alpha_mask)) discard;
        }
        if (pc.flags.z != 0u) {
            highp float z = gl_FragCoord.z * 65535.0;
            if (z < pc.target_zrange.z || z > pc.target_zrange.w + 0.5) discard;
        }
    }
    o_color = clamp(c, 0.0, 1.0);
}
