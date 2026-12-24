precision highp float;

// Optical depth of one primitive along this pixel's ray between the near and
// far plane and, with CLIP_BOX, inside the clip box, accumulated additively
// (the total is order independent). The ray x(t) = o + t * vD maps to
// e + t * vT in parameter space, where the cutoff
// ellipsoid is the unit sphere. With vv = |vT|^2 and cc = |e x vT|^2, the
// ray's squared distance to the center is cc / vv (the ray misses iff
// cc >= vv), and its closest point to the center is at t_mid = -dot(e, vT) / vv.
// In units of the scales the ray is CUTOFF * (e + t * vT), at squared distance
// rho^2 = CUTOFF^2 cc / vv, with arc length s = CUTOFF sqrt(vv) (t - t_mid)
// from the closest point. The clip range maps to s_near and s_far, and
// the optical depth is density * F / (CUTOFF sqrt(vv)) * |vD|, where F is the
// integral of the falloff over s in [s_near, s_far] within the half chord
// h = sqrt(CUTOFF^2 - rho^2):
//   constant:     s1 - s0
//   Gaussian:     sqrt(pi / 2) exp(-rho^2 / 2) (erf(s1 / sqrt(2)) - erf(s0 / sqrt(2)))
//   Epanechnikov: ((CUTOFF^2 - rho^2) (s1 - s0) - (s1^3 - s0^3) / 3) / CUTOFF^2
// with [s0, s1] the clipped interval, as in the reference renderer.

uniform vec3 cameraPos;
uniform vec4 M3;
uniform float near, far;
#ifdef CLIP_BOX
uniform vec3 uClipMin, uClipMax;
#endif

in vec3 vT;
in vec3 vD;
flat in vec3 eT;
flat in float density;

out vec4 fragColor;

#ifdef GAUSSIAN
const float SQRT_HALF_PI = 1.25331413732;
const float SQRT_HALF = 0.707106781187;

// erf (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7), as GLSL
// ES has none
float erf_approx (float x) {
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    return sign(x) * (1.0 - poly * exp(-a * a));
}
#endif

// integral of the falloff over the arc lengths [s_min, s_max] of a line at
// squared distance rho_sq from the center (see the comment above)
float segment_integral (float rho_sq, float s_min, float s_max) {
    float half_length = sqrt(max(CUTOFF_SQ - rho_sq, 0.0));
    float s0 = max(s_min, -half_length), s1 = min(s_max, half_length);
    if (s0 >= s1)
        return 0.0;
#if defined(CONSTANT)
    return s1 - s0;
#elif defined(EPANECHNIKOV)
    return ((CUTOFF_SQ - rho_sq) * (s1 - s0) - (s1 * s1 * s1 - s0 * s0 * s0) / 3.0) / CUTOFF_SQ;
#else
    return SQRT_HALF_PI * exp(-0.5 * rho_sq) * (erf_approx(s1 * SQRT_HALF) - erf_approx(s0 * SQRT_HALF));
#endif
}

void main () {
    vec3 c = cross(eT, vT);
    float vv = dot(vT, vT);
    float cc = dot(c, c);
    if (cc >= vv)
        discard;

    float ds_dt = sqrt(CUTOFF_SQ * vv);
    float t_mid = -dot(eT, vT) / vv;
    float dz = dot(M3.xyz, vD);  // view depth per unit t (the camera's own depth is 0)
    float t_near = near / dz, t_far = far / dz;
#ifdef CLIP_BOX
    // slab test against the clip box, with near-zero direction components
    // replaced by +-1e-6 as in the reference renderer
    vec3 d_rcp = (1.0 - 2.0 * vec3(lessThan(vD, vec3(0.0)))) / max(abs(vD), vec3(1e-6));
    vec3 t0 = (uClipMin - cameraPos) * d_rcp, t1 = (uClipMax - cameraPos) * d_rcp;
    vec3 t_min = min(t0, t1), t_max = max(t0, t1);
    t_near = max(t_near, max(t_min.x, max(t_min.y, t_min.z)));
    t_far = min(t_far, min(t_max.x, min(t_max.y, t_max.z)));
#endif
    float s_near = ds_dt * (t_near - t_mid);
    float s_far = ds_dt * (t_far - t_mid);
    float integral = segment_integral(CUTOFF_SQ * cc / vv, s_near, s_far) / ds_dt;
    fragColor = vec4(density * integral * length(vD), 0.0, 0.0, 1.0);
}
