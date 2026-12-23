#version 460
layout(push_constant) uniform Told { vec4 rect; float depth; uint slot; uint never; } t;

void main() {
    vec2 c = vec2[](vec2(0, 0), vec2(0, 1), vec2(1, 0), vec2(1, 0), vec2(0, 1), vec2(1, 1))[gl_VertexIndex];
    gl_Position = vec4(mix(t.rect.xy, t.rect.zw, c), t.depth, 1.0);
}
