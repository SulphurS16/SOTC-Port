#version 460
#extension GL_EXT_nonuniform_qualifier : require
layout(early_fragment_tests) in;
layout(set = 0, binding = 1, r32ui) uniform uimage2D stored[];
layout(push_constant) uniform Told { vec4 rect; float depth; uint slot; uint never; } t;
void main() {
    if (t.never != 0u) imageStore(stored[t.slot], ivec2(gl_FragCoord.xy), uvec4(0));
}
