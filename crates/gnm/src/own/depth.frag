// What compute programs wrote beside a depth texture becomes its depth (`Textures::settle_depth`).
#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 1, r32f) uniform readonly image2D stored[];
layout(push_constant) uniform Told { uint slot; } t;

void main() {
    gl_FragDepth = imageLoad(stored[t.slot], ivec2(gl_FragCoord.xy)).r;
}
