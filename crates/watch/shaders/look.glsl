// What the watch's programs share: the pictures by their places in the card's table, as the eye takes them.
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_scalar_block_layout : require
layout(set = 0, binding = 0) uniform texture2D images[];
layout(set = 0, binding = 1) uniform writeonly image2D stores[];
// A cell of the grid, in points of the picture.
const int CELL = 32;

// (Linear light, 80 nits the unit: by its square root, 1000 nits at one.)
vec3 seen(vec3 c, bool linear) {
    return linear ? sqrt(clamp(c * 0.08, 0.0, 1.0)) : c;
}
float bright(vec3 c) {
    return dot(c, vec3(0.3, 0.6, 0.1));
}
