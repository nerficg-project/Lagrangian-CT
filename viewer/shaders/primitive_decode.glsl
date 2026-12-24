// Per-primitive attributes: one range-coded RGBA32UI texel per primitive,
// 2048 primitives per row (TEXTURE_WIDTH in utils.js; layout in
// export_lagrangianct.py). Spliced into both primitive vertex shaders.

uniform highp usampler2D primData;
uniform vec3 uMeanScale, uMeanOffset; // mean = code16 * scale + offset
uniform vec2 uDensityRange;           // x = scale, y = offset: log density = code16 * scale + offset
uniform vec2 uScaleRange;             // x = scale, y = offset: log scale = code10 * scale + offset

// Local-space extent of a primitive in units of its scales (CUTOFF_SQ, set by
// the preamble from main.js): the ellipsoid itself for constant density,
// sqrt(2 ln 255) standard deviations for Gaussians (the 1/255 truncation), and
// sqrt(7) for the Epanechnikov kernel (its support). Everything is bounded,
// culled, and evaluated in the frame where this cutoff ellipsoid is the unit
// sphere.
const float CUTOFF = sqrt(CUTOFF_SQ);

struct Primitive {
    vec3 mean;
    float density;  // before the anti-aliasing filter
    vec3 scale;     // semi-axes (constant) or standard deviations (other falloffs)
    mat3 R;         // local -> world rotation
};

// Smallest three (3 x 10 bit in x, y, z, w order + 2-bit index of the largest,
// positive component)  ->  unit quaternion (x, y, z, w = real part)
vec4 decodeQuaternion(uint word) {
    const float BOUND = 0.70710678;
    vec3 rest = vec3(uvec3(word, word >> 10u, word >> 20u) & 0x3FFu) * (2.0 * BOUND / 1023.0) - BOUND;
    float largest = sqrt(max(1.0 - dot(rest, rest), 0.0));
    uint index = word >> 30u;
    if (index == 0u) return vec4(largest, rest);
    if (index == 1u) return vec4(rest.x, largest, rest.yz);
    if (index == 2u) return vec4(rest.xy, largest, rest.z);
    return vec4(rest, largest);
}

Primitive fetchPrimitive(int id) {
    uvec4 t = texelFetch(primData, ivec2(id % 2048, id / 2048), 0);
    vec3 mean = vec3(t.x & 0xFFFFu, t.x >> 16u, t.y & 0xFFFFu) * uMeanScale + uMeanOffset;
    float density = exp(float(t.y >> 16u) * uDensityRange.x + uDensityRange.y);
    vec3 s = exp(vec3(uvec3(t.z, t.z >> 10u, t.z >> 20u) & 0x3FFu) * uScaleRange.x + uScaleRange.y);
    vec4 q = decodeQuaternion(t.w);
    float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
    float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2;
    float xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
    float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
    mat3 R = mat3(
        vec3(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3(xz + wy, yz - wx, 1.0 - (xx + yy))
    );
    return Primitive(mean, density, s, R);
}
