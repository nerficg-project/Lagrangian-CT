precision highp float;

// Density of one primitive at this plane point, accumulated additively:
// constant inside the ellipsoid, rho0 * exp(-r^2 / 2) for Gaussians, or
// rho0 * (1 - r^2 / CUTOFF^2) for the Epanechnikov kernel, with r the distance
// in standard deviations (r^2 = CUTOFF^2 |x|^2). With CLIP_BOX, the density
// is zero outside the clip box.

uniform vec2 uViewport;  // framebuffer size in pixels
#ifdef CLIP_BOX
uniform mat4 planeToWorld;
uniform vec3 uClipMin, uClipMax;
#endif

flat in vec3 x0, xu, xv;
flat in float density;

out vec4 fragColor;

void main () {
    vec2 uv = gl_FragCoord.xy / uViewport * 2.0 - 1.0;
#ifdef CLIP_BOX
    vec3 world = (planeToWorld * vec4(uv, 0.0, 1.0)).xyz;
    if (any(lessThan(world, uClipMin)) || any(greaterThan(world, uClipMax)))
        discard;
#endif
    vec3 x = x0 + uv.x * xu + uv.y * xv;
    float x2 = dot(x, x);
    if (x2 >= 1.0)
        discard;
#ifdef GAUSSIAN
    fragColor = vec4(density * exp(-0.5 * CUTOFF_SQ * x2), 0.0, 0.0, 1.0);
#elif defined(EPANECHNIKOV)
    fragColor = vec4(density * (1.0 - x2), 0.0, 0.0, 1.0);
#else
    fragColor = vec4(density, 0.0, 0.0, 1.0);
#endif
}
