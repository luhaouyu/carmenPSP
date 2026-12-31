#version 450
layout(location = 0) in vec4 a_pos;   // x, y in PSP pixels, z 0..65535, 1/w
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_color;
layout(location = 3) in vec4 a_spec;
layout(location = 4) in float a_fog;

layout(push_constant) uniform DrawPush {
    vec4 uv_xform;       // xy = scale, zw = offset
    vec4 env_clear;      // xyz = tex env color, w = clear mode (> 0.5)
    vec4 fog_enable;     // xyz = fog color, w = fog enable (> 0.5)
    vec4 target_zrange;  // xy = target size in PSP pixels, zw = min_z, max_z
    uvec4 flags;         // x = tex_flags, y = alpha_test, z = zrange_enable, w = reserved
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) out vec3 v_spec;
layout(location = 3) out float v_fog;

void main() {
    float w = 1.0 / a_pos.w;
    vec2 ndc = a_pos.xy / pc.target_zrange.xy * 2.0 - 1.0;
    float z = clamp(a_pos.z / 65535.0, 0.0, 1.0);
    gl_Position = vec4(ndc * w, z * w, w);
    v_uv = a_uv * pc.uv_xform.xy + pc.uv_xform.zw;
    v_color = a_color;
    v_spec = a_spec.rgb;
    v_fog = a_fog;
}
