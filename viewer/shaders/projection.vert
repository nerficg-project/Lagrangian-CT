precision highp float;

// Projection pass, one instanced quad per primitive. The quad is the square
// circumscribing the silhouette circle of the cutoff ellipsoid (Gumhold,
// "Splatting Illuminated Ellipsoids with Depth Correction", VMV 2003), built
// in the primitive's parameter space where that ellipsoid is the unit sphere.
// It is emitted as a real 3D primitive, so perspective-correct interpolation
// hands each fragment its camera ray in parameter space (vT) and in world
// space (vD), from which the fragment stage evaluates the exact line integral.
// Unlike a screen-space bounding box, this stays exact for primitives that
// cross the camera plane. Primitives containing the camera have no silhouette
// and cover the whole image, so their quad fills the viewport on the near plane.

uniform mat4 projectionMatrix, viewMatrix;
uniform vec3 cameraPos;
uniform vec4 M3;               // view depth of a world point: dot(M3, vec4(x, 1))
uniform float near, far;
uniform float uScaleModifier;  // global scale multiplier
uniform float uFilterScale;    // 1 / max focal length in pixels; 0 disables the anti-aliasing filter
#ifdef CLIP_BOX
uniform vec3 uClipMin, uClipMax;
#endif

in vec3 position;

out vec3 vT;        // ray direction in parameter space
out vec3 vD;        // ray direction in world space (same ray parameter)
flat out vec3 eT;   // camera position in parameter space
flat out float density;

// @inject primitive_decode

void main () {
    gl_Position = vec4(0.0, 0.0, 2.0, 1.0);

    Primitive p = fetchPrimitive(gl_InstanceID);
    vec3 scale = p.scale * uScaleModifier;
    density = p.density;
    if (!(density > 0.0))
        return;

    // anti-aliasing filter: dilate by the pixel footprint at the primitive's
    // depth and preserve the total mass; the filter's cutoff has a radius of
    // one pixel, so its variance is 1 / CUTOFF_SQ squared pixels
    float z = dot(M3, vec4(p.mean, 1.0));
    float filter_scale = z * uFilterScale;
    vec3 filtered = sqrt(scale * scale + filter_scale * filter_scale / CUTOFF_SQ);
    density *= (scale.x * scale.y * scale.z) / (filtered.x * filtered.y * filtered.z);

    // depth cull: the cutoff ellipsoid lies entirely before near or beyond far
    // (this also removes everything behind the camera)
    vec3 radii = CUTOFF * max(filtered, vec3(1e-7));
    float depth_extent = length((transpose(p.R) * M3.xyz) * radii);
    if (z + depth_extent <= near || z - depth_extent >= far)
        return;
#ifdef CLIP_BOX
    // clip box cull: the cutoff ellipsoid's bounding box lies outside the clip box
    mat3 Rt = transpose(p.R);
    vec3 world_extent = vec3(length(Rt[0] * radii), length(Rt[1] * radii), length(Rt[2] * radii));
    if (any(lessThanEqual(p.mean + world_extent, uClipMin)) || any(greaterThanEqual(p.mean - world_extent, uClipMax)))
        return;
#endif

    // camera in parameter space
    vec3 e = (transpose(p.R) * (cameraPos - p.mean)) / radii;
    float e2 = dot(e, e);
    vec3 corner_t, corner;
    if (e2 <= 1.0) {
        // the camera is inside the cutoff ellipsoid: fill the viewport on the near plane
        vec4 corner_view = inverse(projectionMatrix) * vec4(position.xy, -1.0, 1.0);
        corner = cameraPos + transpose(mat3(viewMatrix)) * (corner_view.xyz / corner_view.w);
        corner_t = (transpose(p.R) * (corner - p.mean)) / radii;
    }
    else {
        // silhouette circle: center e / e2, radius sqrt(1 - 1 / e2), in the plane
        // perpendicular to e; the quad is its circumscribing square
        vec3 ez = e * inversesqrt(e2);
        vec3 ref = abs(ez.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 xh = normalize(cross(ref, ez));
        vec3 yh = cross(ez, xh);
        corner_t = e / e2 + sqrt(1.0 - 1.0 / e2) * (position.x * xh + position.y * yh);
        corner = p.R * (radii * corner_t) + p.mean;
    }

    gl_Position = projectionMatrix * (viewMatrix * vec4(corner, 1.0));
    // flat z: only the camera plane may clip the quad, never near/far
    gl_Position.z = 0.0;
    vT = corner_t - e;
    vD = corner - cameraPos;
    eT = e;
}
