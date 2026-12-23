#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(early_fragment_tests) in;
layout(set = 0, binding = 1, r32ui) uniform uimage2D stored[];
layout(push_constant) uniform Told { vec4 rect; float depth; uint slot; uint never; } t;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    if (t.never != 0u) return;
    uvec4 a = imageLoad(stored[t.slot], at), b = imageLoad(stored[t.slot + 1], at), c = imageLoad(stored[t.slot + 2], at);
    imageStore(stored[t.slot], at, a * 3u + 1u);
    imageStore(stored[t.slot + 1], at, b * 5u + 1u);
    imageStore(stored[t.slot + 2], at, c ^ a);
}
