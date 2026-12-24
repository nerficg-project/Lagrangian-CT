precision highp float;

// Maps the accumulated quantity (optical depth, or density in slice mode) to
// the screen. Projections first pass through the photometric calibration of
// the reference renderer (uCalibration), which maps the rendered optical depth
// x to the measured one:
//   CT-PPISP: -log(sum_k w_k exp(-c_k x)) + offset + flat field, with the flat
//             field a0 u + a1 v + a2 u^2 + a3 uv + a4 v^2 in the centered
//             detector coordinates (u, v) in [-0.5, 0.5] along the longer side
//   NeAT:     response(x + offset + sensor bias), with the response piecewise
//             linear over 25 samples on [0, uResponseRange] (clamped) and the
//             sensor bias resampled with align_corners semantics
// The value is then scaled by uIntensity, shown as clamped optical depth /
// density, transmittance exp(-x), or absorption 1 - exp(-x), and looked up in
// the color map. With intensity 1 and the gray map this reproduces the
// reference renderer's saved optical depth images.

uniform highp sampler2D tAccum;
uniform float uAccumScale;          // accumulation pixels per framebuffer pixel (0.5 while the camera moves)
uniform highp sampler2D tColorMap;  // 256 x 1 RGBA8 lookup table
uniform float uIntensity;
uniform int uOutput;                // 0 value | 1 transmittance | 2 absorption

uniform int uCalibration;           // 0 none | 1 NeAT | 2 CT-PPISP
uniform float uOffset;              // projection offset (CT-PPISP) or exposure (NeAT)
// detector pixel coordinates (from the top left) of this fragment:
// (gl_FragCoord.x - uDetectorOrigin.x, uDetectorOrigin.y - gl_FragCoord.y) / uDetectorScale
uniform vec2 uDetectorOrigin;
uniform float uDetectorScale;       // framebuffer pixels per detector pixel
uniform vec2 uDetectorSize;         // detector width and height in pixels
// CT-PPISP
uniform vec4 uWeights, uAttenuations;
uniform bool uFlatField;            // views without a detector have no flat field
uniform float uFlatFieldCoefficients[5];
// NeAT tone mapper
uniform float uResponse[25];
uniform float uResponseRange;
uniform highp sampler2D tSensorBias; // R32F at the training resolution

out vec4 fragColor;

// bilinear sensor bias at the image pixel `pixel` of an image of `size` pixels
// spanning the bias (grid_sample with align_corners = True, border padding)
float sensor_bias (vec2 pixel, vec2 size) {
    vec2 bias_size = vec2(textureSize(tSensorBias, 0));
    vec2 p = clamp(pixel * (bias_size - 1.0) / max(size - 1.0, 1.0), vec2(0.0), bias_size - 1.0);
    ivec2 p0 = ivec2(floor(p));
    ivec2 p1 = min(p0 + 1, ivec2(bias_size) - 1);
    vec2 f = p - vec2(p0);
    float top = mix(texelFetch(tSensorBias, p0, 0).r, texelFetch(tSensorBias, ivec2(p1.x, p0.y), 0).r, f.x);
    float bottom = mix(texelFetch(tSensorBias, ivec2(p0.x, p1.y), 0).r, texelFetch(tSensorBias, p1, 0).r, f.x);
    return mix(top, bottom, f.y);
}

float calibrate (float x) {
    vec2 detector = vec2(gl_FragCoord.x - uDetectorOrigin.x, uDetectorOrigin.y - gl_FragCoord.y) / uDetectorScale;
    if (uCalibration == 2) {
        float transmittance = dot(uWeights, exp(-uAttenuations * x));
        float flat_field = 0.0;
        if (uFlatField) {
            vec2 uv = (detector - 0.5 * uDetectorSize) / max(uDetectorSize.x, uDetectorSize.y);
            flat_field = uFlatFieldCoefficients[0] * uv.x + uFlatFieldCoefficients[1] * uv.y
                + uFlatFieldCoefficients[2] * uv.x * uv.x + uFlatFieldCoefficients[3] * uv.x * uv.y
                + uFlatFieldCoefficients[4] * uv.y * uv.y;
        }
        return -log(transmittance) + uOffset + flat_field;
    }
    // the rendered image spans the detector at uDetectorScale framebuffer pixels per detector pixel
    vec2 image_size = uDetectorSize * uDetectorScale;
    x += uOffset + sensor_bias(detector * uDetectorScale - 0.5, image_size);
    float s = clamp(x / uResponseRange, 0.0, 1.0) * 24.0;
    int i = min(int(s), 23);
    return mix(uResponse[i], uResponse[i + 1], s - float(i));
}

void main () {
    float x = texelFetch(tAccum, ivec2(gl_FragCoord.xy * uAccumScale), 0).r;
    if (uCalibration != 0)
        x = calibrate(x);
    x *= uIntensity;
    float t = uOutput == 1 ? exp(-x) : (uOutput == 2 ? 1.0 - exp(-x) : x);
    t = clamp(t, 0.0, 1.0);
    // texel-center coordinates of the 256-entry table
    fragColor = vec4(texture(tColorMap, vec2(t * (255.0 / 256.0) + 0.5 / 256.0, 0.5)).rgb, 1.0);
}
