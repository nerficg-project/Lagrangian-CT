precision highp float;

// Slice pass: the density field on a plane. planeToWorld (H) maps plane
// coordinates [u, v, 0, 1] (u, v in NDC) to world along orthogonal axes, and
// each primitive's parameter space is x = diag(1 / radii) R^T (X - mean),
// where its cutoff ellipsoid is the unit sphere. On the plane, x is affine in
// (u, v): x = x0 + u * xu + v * xv, which the fragment stage evaluates per
// pixel (the expanded conic coefficients of the cut would cancel in fp32 for
// needle-thin primitives). The quad is the ellipsoid's orthographic extent
// along the plane axes, a conservative bound of the cut.

uniform mat4 planeToWorld;
uniform float uScaleModifier;

in vec3 position;

flat out vec3 x0, xu, xv;  // plane (u, v) -> parameter space: x0 + u xu + v xv
flat out float density;

// @inject primitive_decode

void main () {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);

    Primitive p = fetchPrimitive(gl_InstanceID);
    density = p.density;
    if (!(density > 0.0))
        return;
    vec3 radii = CUTOFF * max(p.scale * uScaleModifier, vec3(1e-7));

    vec3 axis_u = planeToWorld[0].xyz;
    vec3 axis_v = planeToWorld[1].xyz;
    vec3 offset = p.mean - planeToWorld[3].xyz;
    mat3 A = transpose(p.R);

    // support of the ellipsoid mean + R diag(radii) S^2 along a direction g:
    // |diag(radii) R^T g|; cull if the plane misses the ellipsoid
    vec3 normal = normalize(cross(axis_u, axis_v));
    if (abs(dot(offset, normal)) >= length(radii * (A * normal)))
        return;
    float inv_uu = 1.0 / dot(axis_u, axis_u);
    float inv_vv = 1.0 / dot(axis_v, axis_v);
    vec2 center = vec2(dot(offset, axis_u) * inv_uu, dot(offset, axis_v) * inv_vv);
    vec2 extent = vec2(length(radii * (A * axis_u)) * inv_uu, length(radii * (A * axis_v)) * inv_vv);
    gl_Position = vec4(center + extent * position.xy, 0.0, 1.0);

    x0 = (A * -offset) / radii;
    xu = (A * axis_u) / radii;
    xv = (A * axis_v) / radii;
}
