import {
    fetchFile, readUrlWithProgress, chooseModel, loadLct, colorMapRgba,
    FALLOFF_NAMES, FALLOFF_CUTOFF_SQ, TEXTURE_WIDTH,
} from "./utils.js";

// Three.js viewer for Lagrangian-CT reconstructions stored as .lct files
// (export_lagrangianct.py): primitives with constant, Gaussian, or
// Epanechnikov density, rendered as X-ray projections (the exact optical depth
// per pixel, additively accumulated, so no sorting) with the scanner geometry
// and calibration of the training run, or as planar slices through the density
// field. See README.md.

// Three.js and lil-gui are loaded on demand once a model is picked
let THREE, OrbitControls, GUI;
async function loadRenderingLibraries() {
    [THREE, { OrbitControls }, { default: GUI }] = await Promise.all([
        import("three"), import("three/addons/controls/OrbitControls.js"), import("lil-gui"),
    ]);
}

// benchmark settings (GUI folder "Benchmark"), snapshotted when a run starts
const BENCH_RESOLUTIONS = {
    "native": null, "720p": [1280, 720], "1080p": [1920, 1080],
    "1440p": [2560, 1440], "2160p": [3840, 2160],
};
const benchSettings = {
    resolution: "native",
    repeats: 10,         // timed renders per test view
};

const state = {
    view: "projection",       // "projection" | "slice"
    output: "optical_depth",  // projection: "optical_depth" | "transmittance" | "absorption"
    testView: 0,              // pinned test view (-1 = free camera)
    colorMap: "gray",         // "gray" | "viridis" | "inferno"
    intensity: 1.0,           // multiplier on the optical depth / density before the mapping
    sliceOffset: 0.0,         // slice plane offset from the orbit target along the view direction
    antialiasing: true,       // mass-preserving anti-aliasing filter of the reference renderer
    photometricCalibration: true,  // RENDERER.APPLY_PHOTOMETRIC_CALIBRATION of the reference renderer
    geometricCalibration: true,    // learned detector pose corrections
    scaleModifier: 1.0,       // global scale multiplier
    highRes: false,           // false: half native DPR on high-DPI; true: native capped at 2
    lowResWhileMoving: true,  // projections at half resolution while the camera moves
};
const OUTPUT_CODES = { optical_depth: 0, transmittance: 1, absorption: 2 };
const CALIBRATION_CODES = { neat: 1, ct_ppisp: 2 };
const CALIBRATION_NAMES = { neat: "NeAT", ct_ppisp: "CT-PPISP" };

// bottom-centered overlay stack for the benchmark panel and the error field
function overlayContainer() {
    let c = document.getElementById("overlays");
    if (!c) {
        c = document.createElement("div");
        c.id = "overlays";
        // full-width click-transparent strip: children center and shrink to fit
        c.style.cssText = "position:absolute;bottom:8px;left:0;right:0;" +
            "display:flex;flex-direction:column;align-items:center;gap:8px;" +
            "z-index:98;pointer-events:none;";
        document.body.append(c);
    }
    return c;
}
const OVERLAY_BASE_CSS = "border-radius:8px;padding:12px 14px;box-sizing:border-box;" +
    "font:12px ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:break-word;" +
    "max-width:calc(100vw - 16px);overflow:auto;pointer-events:auto;";

// visible error reporting (mobile browsers have no reachable console)
function showFatal(msg) {
    let el = document.getElementById("fatal");
    if (!el) {
        el = document.createElement("div");
        el.id = "fatal";
        el.style.cssText = OVERLAY_BASE_CSS +
            "background:#3a0d0d;color:#ffb4b4;border:1px solid #a33;order:2;max-height:45vh;";
        overlayContainer().append(el);
    }
    el.textContent += (el.textContent ? "\n" : "") + msg;
    console.error(msg);
}

async function main() {
    // --- gallery: pick a model (a manifest card, or ?model=URL) ---
    const gallery = document.getElementById("gallery");
    const sections = document.getElementById("gallery-sections");
    const loading = document.getElementById("loading");
    const progressFill = document.getElementById("progress-fill");
    const progressLabel = document.getElementById("progress-label");

    const manifest = await fetchFile("./models.json", "json").catch(() => ({ models: [] }));
    const params = new URLSearchParams(location.search);
    const urlModel = params.get("model");
    let model;
    let source;
    let sceneName;
    let librariesReady = null;
    while (true) {
        source = urlModel
            ? { url: urlModel }
            : await chooseModel(sections, manifest, manifest.defaultFalloff ?? "all");
        document.getElementById("fatal")?.remove(); // the error of a previous pick
        librariesReady ??= loadRenderingLibraries(); // in parallel with the model download
        const label = source.name ?? source.url;
        // gallery name, or the file's basename for direct ?model= links
        sceneName = source.name ?? source.url.split(/[?#]/)[0].split("/").pop().replace(/\.lct$/, "");
        loading.hidden = false;
        progressFill.style.width = "0%";
        const onProgress = (frac) => {
            const pct = Math.round(frac * 100);
            progressFill.style.width = pct + "%";
            progressLabel.innerText = `${label} — ${pct}%`;
        };
        try {
            const buffer = await readUrlWithProgress(source.url, onProgress);
            model = loadLct(buffer);
            break;
        } catch (err) {
            loading.hidden = true;
            if (urlModel) throw err; // no gallery to fall back to
            showFatal(err.message);
        }
    }
    loading.hidden = true;
    gallery.classList.add("hidden");
    await librariesReady;

    const { falloff, testCameras, near, far } = model;
    if (source.falloff && source.falloff !== falloff)
        console.warn(`lagrangian_ct: the file says ${falloff}, the manifest ${source.falloff}; using ${falloff}`);
    // shader preamble: the falloff's define and its cutoff (see primitive_decode.glsl), and CLIP_BOX if the density is clipped
    const shaderDefines = `#define ${falloff.toUpperCase()}\n#define CUTOFF_SQ ${FALLOFF_CUTOFF_SQ[falloff].toFixed(10)}\n`
        + (model.clipBox ? "#define CLIP_BOX\n" : "");
    if (params.get("slice") === "1") state.view = "slice";
    const urlView = parseInt(params.get("view"));
    if (urlView >= -1 && urlView < testCameras.length) state.testView = urlView;

    const canvas = document.getElementById("canvas");
    canvas.addEventListener("webglcontextlost", (e) => {
        e.preventDefault();
        // no restore path: the host payloads are gone
        renderer.setAnimationLoop(null);
        showFatal("WebGL context lost — the GPU workload is likely too heavy for this device.");
    });
    const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, depth: false });
    renderer.autoClear = false;
    renderer.debug.onShaderError = (gl, program, vs, fs) => {
        const log = (s) => (gl.getShaderInfoLog(s) || "").trim();
        showFatal(`Shader compile/link failed:\nprogram: ${(gl.getProgramInfoLog(program) || "").trim()}` +
            `\nvertex: ${log(vs)}\nfragment: ${log(fs)}`);
    };

    // accumulation target: fp32 where float blending exists, else fp16
    const gl = renderer.getContext();
    const floatBlend = Boolean(gl.getExtension("EXT_color_buffer_float") && gl.getExtension("EXT_float_blend"));
    const halfFloat = Boolean(gl.getExtension("EXT_color_buffer_half_float") || gl.getExtension("EXT_color_buffer_float"));
    if (!floatBlend && !halfFloat) throw new Error("this device cannot render to float targets");
    if (!floatBlend) console.warn("lagrangian_ct: no float blending, accumulating in half float");
    const accumType = floatBlend ? THREE.FloatType : THREE.HalfFloatType;

    const { numPrimitives, textureHeight } = model;
    const sceneInfo = {
        falloff: FALLOFF_NAMES[falloff],
        primitives: numPrimitives.toLocaleString(),
        fileSize: `${(model.fileBytes / 1024 / 1024).toFixed(1)} MB`,
        maxDensity: model.densityMax.toPrecision(4),
        scales: `${model.scaleMin.toPrecision(3)} – ${model.scaleMax.toPrecision(3)}`,
        testViews: `${testCameras.length} (${testCameras[0].width}×${testCameras[0].height})`,
        clipBox: model.clipBox ? "yes" : "no",
        calibration: [model.corrections && "geometric", CALIBRATION_NAMES[model.photometric]].filter(Boolean).join(" + ") || "none",
        accumulation: floatBlend ? "fp32" : "fp16",
    };
    const perf = { frameTime: "—" };
    let fpsCtrl = null;
    let benchCtrl = null;
    const BENCH_BUTTON_LABEL = "Benchmark";

    // --- camera + controls: the orbit target is the scene's bounding box
    //     center, the up axis the mean up axis of the test cameras (the
    //     projection matrix comes from setIntrinsics) ---
    const center = new THREE.Vector3(...model.bbMin).add(new THREE.Vector3(...model.bbMax)).multiplyScalar(0.5);
    const worldUp = new THREE.Vector3();
    for (const cam of testCameras) worldUp.sub(new THREE.Vector3(cam.c2w[1], cam.c2w[5], cam.c2w[9]));
    worldUp.normalize();
    const camera = new THREE.PerspectiveCamera();
    camera.up.copy(worldUp);
    const controls = new OrbitControls(camera, canvas);
    controls.target.copy(center);
    // the last pinned test camera; the free camera keeps its intrinsics
    let pinnedCamera = testCameras[Math.max(state.testView, 0)];
    // pin a test view: its pose, intrinsics, detector, and photometric offset;
    // the orbit target moves onto its optical axis, so orbiting starts without a jump
    const applyTestView = () => {
        if (state.testView < 0) return;
        pinnedCamera = testCameras[state.testView];
        // c2w columns right/down/forward (COLMAP) -> right/up/back (Three.js)
        const m = pinnedCamera.c2w;
        new THREE.Matrix4().set(
            m[0], -m[1], -m[2], m[3],
            m[4], -m[5], -m[6], m[7],
            m[8], -m[9], -m[10], m[11],
            0, 0, 0, 1,
        ).decompose(camera.position, camera.quaternion, new THREE.Vector3());
        const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
        controls.target.copy(camera.position).addScaledVector(forward, forward.dot(center.clone().sub(camera.position)));
    };
    if (state.testView < 0) {
        camera.position.set(testCameras[0].c2w[3], testCameras[0].c2w[7], testCameras[0].c2w[11]);
        controls.update();
    }
    applyTestView();

    // --- GPU textures (payloads uploaded exactly as stored in the file) ---
    // each host copy is dropped right after its upload
    const makeIntTex = (data) => {
        const tex = new THREE.DataTexture(data, TEXTURE_WIDTH, textureHeight, THREE.RGBAIntegerFormat, THREE.UnsignedIntType);
        tex.minFilter = THREE.NearestFilter;
        tex.magFilter = THREE.NearestFilter;
        tex.needsUpdate = true;
        renderer.initTexture(tex); // upload now
        tex.image.data = null;
        return tex;
    };
    const primitiveUniforms = {
        primData: { value: makeIntTex(model.primitives) },
        uMeanScale: { value: new THREE.Vector3(...model.meanScale) },
        uMeanOffset: { value: new THREE.Vector3(...model.meanOffset) },
        uDensityRange: { value: new THREE.Vector2(...model.densityRange) },
        uScaleRange: { value: new THREE.Vector2(...model.scaleRange) },
        uScaleModifier: { value: state.scaleModifier },
    };
    model.primitives = null;

    const colorMapTexture = new THREE.DataTexture(colorMapRgba(state.colorMap), 256, 1, THREE.RGBAFormat, THREE.UnsignedByteType);
    colorMapTexture.minFilter = THREE.LinearFilter;
    colorMapTexture.magFilter = THREE.LinearFilter;
    colorMapTexture.needsUpdate = true;

    // --- primitive passes: projection (optical depth) and slice (density),
    //     one instanced quad per primitive, additive blending ---
    const decodeGlsl = await fetchFile("./shaders/primitive_decode.glsl");
    const inject = (src) => src.replace("// @inject primitive_decode", decodeGlsl);
    const [projectionVert, projectionFrag, sliceVert, sliceFrag, resolveFrag] = await Promise.all([
        fetchFile("./shaders/projection.vert").then(inject),
        fetchFile("./shaders/projection.frag"),
        fetchFile("./shaders/slice.vert").then(inject),
        fetchFile("./shaders/slice.frag"),
        fetchFile("./shaders/resolve.frag"),
    ]);

    const additive = {
        glslVersion: THREE.GLSL3,
        depthTest: false, depthWrite: false, transparent: true,
        blending: THREE.CustomBlending,
        blendEquation: THREE.AddEquation,
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneFactor,
    };
    const clipUniforms = model.clipBox ? {
        uClipMin: { value: new THREE.Vector3(...model.clipBox.subarray(0, 3)) },
        uClipMax: { value: new THREE.Vector3(...model.clipBox.subarray(3, 6)) },
    } : {};
    const projectionUniforms = {
        ...primitiveUniforms,
        ...clipUniforms,
        cameraPos: { value: new THREE.Vector3() },
        M3: { value: new THREE.Vector4() },
        near: { value: near },
        far: { value: far },
        uFilterScale: { value: 0 },
    };
    const projectionMaterial = new THREE.RawShaderMaterial({
        ...additive, uniforms: projectionUniforms,
        vertexShader: shaderDefines + projectionVert,
        fragmentShader: shaderDefines + projectionFrag,
    });
    const sliceUniforms = {
        ...primitiveUniforms,
        ...clipUniforms,
        planeToWorld: { value: new THREE.Matrix4() },
        uViewport: { value: new THREE.Vector2(1, 1) },
    };
    const sliceMaterial = new THREE.RawShaderMaterial({
        ...additive, uniforms: sliceUniforms,
        vertexShader: shaderDefines + sliceVert,
        fragmentShader: shaderDefines + sliceFrag,
    });

    const quad = new THREE.PlaneGeometry(2, 2);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position", quad.attributes.position);
    geometry.setIndex(quad.index);
    geometry.instanceCount = numPrimitives;
    const mesh = new THREE.Mesh(geometry, projectionMaterial);
    mesh.frustumCulled = false;
    const scene = new THREE.Scene();
    scene.add(mesh);

    const accumOptions = {
        type: accumType, format: THREE.RedFormat, depthBuffer: false,
        minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
    };
    const accumRT = new THREE.WebGLRenderTarget(1, 1, accumOptions);
    // half resolution per axis, a quarter of the fragments: every pixel shades
    // thousands of overlapping primitives, so the cost scales with the pixel count
    const accumMovingRT = new THREE.WebGLRenderTarget(1, 1, accumOptions);

    // --- resolve pass: accumulated value -> output quantity -> color map ---
    const orthoCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const fsVert = `precision highp float;
in vec3 position;
void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }`;
    // photometric calibration (see resolve.frag); the per-view uniforms are set by updateCameraUniforms
    const sensorBias = model.neat ? new THREE.DataTexture(
        model.neat.sensorBias, model.neat.biasWidth, model.neat.biasHeight, THREE.RedFormat, THREE.FloatType) : null;
    if (sensorBias) sensorBias.needsUpdate = true;
    const resolveUniforms = {
        tAccum: { value: accumRT.texture },
        uAccumScale: { value: 1 },
        tColorMap: { value: colorMapTexture },
        uIntensity: { value: state.intensity },
        uOutput: { value: OUTPUT_CODES[state.output] },
        uCalibration: { value: 0 },
        uOffset: { value: 0 },
        uDetectorOrigin: { value: new THREE.Vector2() },
        uDetectorScale: { value: 1 },
        uDetectorSize: { value: new THREE.Vector2(1, 1) },
        uWeights: { value: new THREE.Vector4() },
        uAttenuations: { value: new THREE.Vector4() },
        uFlatField: { value: false },
        uFlatFieldCoefficients: { value: new Float32Array(5) },
        uResponse: { value: model.neat?.response ?? new Float32Array(25) },
        uResponseRange: { value: model.neat?.responseRange ?? 1 },
        tSensorBias: { value: sensorBias ?? colorMapTexture },
    };
    const resolveScene = new THREE.Scene();
    resolveScene.add(new THREE.Mesh(quad, new THREE.RawShaderMaterial({
        glslVersion: THREE.GLSL3, uniforms: resolveUniforms,
        vertexShader: fsVert, fragmentShader: resolveFrag,
        depthTest: false, depthWrite: false, blending: THREE.NoBlending,
    })));

    // slice planes may move this far from the orbit target (the scene's
    // bounding sphere, plus a margin)
    const sliceRange = 1.1 * center.distanceTo(new THREE.Vector3(...model.bbMax));

    // auto: half native DPR on high-DPI (>= 2); High res forces native, capped at 2
    const effectiveDpr = () => {
        const dpr = window.devicePixelRatio || 1;
        return state.highRes ? Math.min(dpr, 2) : (dpr >= 2 ? dpr * 0.5 : dpr);
    };
    const fbSize = new THREE.Vector2();
    const resize = () => {
        const w = window.innerWidth, h = window.innerHeight;
        renderer.setPixelRatio(effectiveDpr());
        renderer.setSize(w, h);
        renderer.getDrawingBufferSize(fbSize);
        accumRT.setSize(fbSize.x, fbSize.y);
        accumMovingRT.setSize(Math.ceil(fbSize.x / 2), Math.ceil(fbSize.y / 2));
        fitIntrinsics(fbSize.x, fbSize.y);
    };
    window.addEventListener("resize", resize);
    // the scene is static: redraw only after the camera or a setting changed
    let redraw = true;
    window.addEventListener("resize", () => { redraw = true; });
    // camera changes from any input render at the moving resolution until the
    // controls have been idle for a moment (wheel zooms send start and end
    // within one event, so `end` cannot tell when an interaction stops)
    let moving = false;
    let idleTimer = 0;
    controls.addEventListener("change", () => {
        redraw = true;
        moving = true;
        clearTimeout(idleTimer);
        idleTimer = setTimeout(() => { moving = false; redraw = true; }, 150);
    });
    let testViewCtrl = null;
    controls.addEventListener("start", () => {
        // manual navigation leaves the pinned test view
        if (state.testView !== -1) {
            state.testView = -1;
            testViewCtrl?.updateDisplay();
            redraw = true; // free views have their own calibration
        }
    });

    // the slice view scrubs its plane with the wheel instead of zooming
    let sliceCtrl = null;
    canvas.addEventListener("wheel", (ev) => {
        if (state.view !== "slice") return;
        ev.preventDefault();
        const SCROLL_SENS = 0.001; // fraction of the slice's half height per wheel unit
        state.sliceOffset = THREE.MathUtils.clamp(
            state.sliceOffset - ev.deltaY * SCROLL_SENS * sliceHalfHeight(), -sliceRange, sliceRange);
        sliceCtrl?.updateDisplay();
        redraw = true;
    }, { passive: false });

    // Pinhole intrinsics of the rendered image in framebuffer pixels (u = cx +
    // fx X / Z, v from the top), its test camera, and the placement of that
    // camera's detector in the framebuffer (origin of its top left corner,
    // framebuffer pixels per detector pixel). The interactive view fits the
    // detector of `pinnedCamera` into the framebuffer; the benchmark renders at
    // the native intrinsics.
    const pinhole = { fx: 1, fy: 1, cx: 0, cy: 0, width: 1, height: 1, camera: null, originX: 0, originY: 0, scale: 1 };
    function setIntrinsics(cam, scale, originX, originY, width, height) {
        Object.assign(pinhole, {
            fx: cam.fx * scale, fy: cam.fy * scale, cx: cam.cx * scale + originX, cy: cam.cy * scale + originY,
            width, height, camera: cam, originX, originY, scale,
        });
        // off-axis projection; near/far only matter for primitives containing the camera (projection.vert)
        const p = new THREE.Matrix4().set(
            2 * pinhole.fx / width, 0, 1 - 2 * pinhole.cx / width, 0,
            0, 2 * pinhole.fy / height, 2 * pinhole.cy / height - 1, 0,
            0, 0, -(far + near) / (far - near), -2 * far * near / (far - near),
            0, 0, -1, 0
        );
        camera.projectionMatrix.copy(p);
        camera.projectionMatrixInverse.copy(p).invert();
        // OrbitControls pans by the vertical field of view
        camera.fov = 2 * Math.atan(height / (2 * pinhole.fy)) * 180 / Math.PI;
    }
    function fitIntrinsics(width, height) {
        const cam = pinnedCamera;
        const scale = Math.min(width / cam.width, height / cam.height);
        setIntrinsics(cam, scale, 0.5 * (width - scale * cam.width), 0.5 * (height - scale * cam.height), width, height);
    }

    // The rendering camera: the view camera with the pose correction of its
    // detector applied in camera space (c2w [R | t] in COLMAP convention, so
    // F [R | t] F with F = diag(1, -1, -1, 1) in Three.js convention). Free
    // views use the last detector, like the reference renderer.
    const corrections = model.corrections?.map((m) => new THREE.Matrix4().set(
        m[0], -m[1], -m[2], m[3],
        -m[4], m[5], m[6], -m[7],
        -m[8], m[9], m[10], -m[11],
        0, 0, 0, 1,
    ));
    // It is a camera of its own, as Three.js sets the projectionMatrix and
    // viewMatrix uniforms from the camera it renders with.
    const renderCamera = new THREE.PerspectiveCamera();
    renderCamera.matrixAutoUpdate = false;
    renderCamera.matrixWorldAutoUpdate = false;
    const renderC2w = renderCamera.matrixWorld;
    const renderW2c = renderCamera.matrixWorldInverse;
    const renderPosition = new THREE.Vector3();
    const detector = () => state.testView >= 0 ? pinhole.camera.detector : model.numDetectors - 1;
    function updateRenderCamera() {
        camera.updateMatrixWorld(true);
        renderC2w.copy(camera.matrixWorld);
        if (corrections && state.geometricCalibration) renderC2w.multiply(corrections[detector()]);
        renderW2c.copy(renderC2w).invert();
        renderPosition.setFromMatrixPosition(renderC2w);
        renderCamera.projectionMatrix.copy(camera.projectionMatrix);
        renderCamera.projectionMatrixInverse.copy(camera.projectionMatrixInverse);
    }

    // Slice: the plane perpendicular to the view direction through the orbit
    // target, shifted away from the camera by the slice offset. It is drawn at
    // the projection's scale at the target: plane coordinates [u, v, *, 1]
    // (NDC) map to the eye-space points that the pixel rays reach at the
    // target's depth, so the slice overlays the projection there and follows
    // the zoom.
    const _eyeMat = new THREE.Matrix4();
    const targetDepth = () => -controls.target.clone().applyMatrix4(renderW2c).z;
    const sliceHalfHeight = () => targetDepth() * pinhole.height / (2 * pinhole.fy);
    function updatePlaneToWorld() {
        const d = targetDepth();
        _eyeMat.set(
            d * pinhole.width / (2 * pinhole.fx), 0, 0, d * (0.5 * pinhole.width - pinhole.cx) / pinhole.fx,
            0, d * pinhole.height / (2 * pinhole.fy), 0, -d * (0.5 * pinhole.height - pinhole.cy) / pinhole.fy,
            0, 0, 0, -d - state.sliceOffset,
            0, 0, 0, 1,
        );
        sliceUniforms.planeToWorld.value.multiplyMatrices(renderC2w, _eyeMat);
    }

    // per-frame uniforms of the rendering camera and the photometric calibration
    // (`pixelScale`: rendered pixels per framebuffer pixel, for the anti-aliasing filter)
    const updateCameraUniforms = (pixelScale = 1) => {
        updateRenderCamera();
        projectionUniforms.cameraPos.value.copy(renderPosition);
        const e = renderW2c.elements;
        projectionUniforms.M3.value.set(-e[2], -e[6], -e[10], -e[14]);
        projectionUniforms.uFilterScale.value = state.antialiasing ? 1 / (pixelScale * Math.max(pinhole.fx, pinhole.fy)) : 0;

        // free views have no detector: the median projection offset, no flat field
        const pinned = state.testView >= 0;
        const calibrate = state.photometricCalibration && state.view === "projection";
        resolveUniforms.uCalibration.value = calibrate ? CALIBRATION_CODES[model.photometric] ?? 0 : 0;
        resolveUniforms.uOffset.value = pinned ? pinhole.camera.photometricOffset : model.novelOffset;
        resolveUniforms.uDetectorOrigin.value.set(pinhole.originX, pinhole.height - pinhole.originY);
        resolveUniforms.uDetectorScale.value = pinhole.scale;
        resolveUniforms.uDetectorSize.value.set(pinhole.camera.width, pinhole.camera.height);
        if (model.ctPpisp) {
            const p = model.ctPpisp[detector()];
            resolveUniforms.uWeights.value.fromArray(p, 0);
            resolveUniforms.uAttenuations.value.fromArray(p, 4);
            resolveUniforms.uFlatFieldCoefficients.value = p.subarray(8, 13);
            resolveUniforms.uFlatField.value = pinned;
        }
    };

    // accumulate the current view into `accum`, then resolve into `target` (null = screen);
    // `accum` may have a lower resolution than `target` (nearest upsampling in the resolve)
    const renderFrame = (accum, target) => {
        sliceUniforms.uViewport.value.set(accum.width, accum.height);
        resolveUniforms.uAccumScale.value = accum.width / (target?.width ?? fbSize.x);
        const slicing = state.view === "slice";
        mesh.material = slicing ? sliceMaterial : projectionMaterial;
        renderer.setRenderTarget(accum);
        renderer.setClearColor(0x000000, 0);
        renderer.clear(true, false, false);
        renderer.render(scene, renderCamera);
        resolveUniforms.tAccum.value = accum.texture;
        resolveUniforms.uOutput.value = slicing ? 0 : OUTPUT_CODES[state.output];
        renderer.setRenderTarget(target);
        renderer.render(resolveScene, orthoCamera);
    };

    setupGui();
    resize();

    const clock = new THREE.Clock();
    let avgMs = 0;
    const animationLoop = () => {
        const delta = clock.getDelta();
        if (state.testView < 0) controls.update();
        if (redraw) {
            const low = moving && state.lowResWhileMoving && state.view === "projection";
            updateCameraUniforms(low ? 0.5 : 1);
            if (state.view === "slice") updatePlaneToWorld();
            renderFrame(low ? accumMovingRT : accumRT, null);
            redraw = false;
        }

        const ms = delta * 1000;
        avgMs = avgMs * 0.9 + ms * 0.1;
        perf.frameTime = avgMs.toFixed(2) + " ms";
        if (fpsCtrl) fpsCtrl.updateDisplay();
    };
    renderer.setAnimationLoop(animationLoop);

    // ---- benchmark: projections of the baked test views ----
    // Every test view with its exact pose, detector, and native intrinsics,
    // at the native detector resolution or a fixed viewport (the other presets
    // crop / extend the field of view around the detector). An untimed warmup
    // pass over all views, then per view one warmup render and `repeats` timed
    // renders, each ending in a 1x1 readback (GPU completion, not vsync).
    // Always the projection view, including the photometric calibration if enabled.
    let benchmarkRunning = false;

    // the button doubles as progress bar
    function updateBenchButton(label, frac) {
        if (!benchCtrl) return;
        benchCtrl.name(label);
        const btn = benchCtrl.domElement.querySelector("button");
        if (btn) {
            const pct = frac == null ? null : Math.round(frac * 100);
            btn.style.background = pct == null ? "" :
                `linear-gradient(to right, rgba(78, 161, 255, 0.45) ${pct}%, transparent ${pct}%)`;
        }
    }

    async function runBenchmark() {
        if (benchmarkRunning) return;
        benchmarkRunning = true;
        renderer.setAnimationLoop(null); // pause the app loop
        benchCtrl?.disable();
        updateBenchButton("preparing…", 0);

        // settings snapshot: GUI changes during the run have no effect
        const [benchW, benchH] = BENCH_RESOLUTIONS[benchSettings.resolution] ?? [testCameras[0].width, testCameras[0].height];
        const repeats = Math.max(1, Math.round(benchSettings.repeats));
        const V = testCameras.length;

        const kv = (k, v) => `${k.padEnd(9)} ${v}`;
        const settings = [
            kv("prims", numPrimitives.toLocaleString()),
            kv("falloff", FALLOFF_NAMES[falloff]),
            kv("views", `${V} test views`),
            kv("res", `${benchW}×${benchH} (focal ${testCameras[0].fx.toFixed(1)} px)`),
            kv("calib", [state.geometricCalibration && model.corrections && "geometric",
                state.photometricCalibration && CALIBRATION_NAMES[model.photometric]].filter(Boolean).join(" + ") || "off"),
            kv("renders", `${repeats} timed + 1 warmup / view`),
            kv("accum", sceneInfo.accumulation),
            kv("aa", state.antialiasing ? "on" : "off"),
            kv("scale", state.scaleModifier.toFixed(2)),
        ].join("\n");

        const savedView = state.view;
        const savedTestView = state.testView;
        state.view = "projection";
        const savedPos = camera.position.clone();
        const savedQuat = camera.quaternion.clone();
        const savedTarget = controls.target.clone();
        const savedPinnedCamera = pinnedCamera;
        const accum = new THREE.WebGLRenderTarget(benchW, benchH, accumOptions);
        const rt = new THREE.WebGLRenderTarget(benchW, benchH, { depthBuffer: false, type: THREE.UnsignedByteType });
        const px = new Uint8Array(4);
        const applyPose = (v) => {
            state.testView = v;
            applyTestView();
            const cam = testCameras[v];
            setIntrinsics(cam, 1, 0.5 * (benchW - cam.width), 0.5 * (benchH - cam.height), benchW, benchH);
            updateCameraUniforms();
        };
        const frame = () => {
            renderFrame(accum, rt);
            renderer.readRenderTargetPixels(rt, 0, 0, 1, 1, px); // GPU sync
        };
        // setTimeout, not rAF: rAF is throttled to zero in hidden/headless tabs
        const yieldLoop = () => new Promise((resolve) => setTimeout(resolve, 0));

        const viewMeans = [];
        try {
            for (let v = 0; v < V; v++) {
                updateBenchButton(`warmup ${v + 1}/${V}`, v / (2 * V));
                applyPose(v);
                frame();
                await yieldLoop();
            }
            for (let v = 0; v < V; v++) {
                updateBenchButton(`${v + 1}/${V}`, (V + v) / (2 * V));
                applyPose(v);
                frame();
                const t0 = performance.now();
                for (let r = 0; r < repeats; r++) frame();
                viewMeans.push((performance.now() - t0) / repeats);
                await yieldLoop();
            }
        } finally {
            accum.dispose();
            rt.dispose();
            state.view = savedView;
            state.testView = savedTestView;
            updateBenchButton(BENCH_BUTTON_LABEL, null);
            benchCtrl?.enable();
            camera.position.copy(savedPos);
            camera.quaternion.copy(savedQuat);
            controls.target.copy(savedTarget);
            pinnedCamera = savedPinnedCamera;
            fitIntrinsics(fbSize.x, fbSize.y); // drop the benchmark projection
            redraw = true;
            renderer.setAnimationLoop(animationLoop);
            benchmarkRunning = false;
        }

        const sorted = [...viewMeans].sort((a, b) => a - b);
        const avg = sorted.reduce((s, v) => s + v, 0) / sorted.length;
        const cells = [
            ["avg", `${avg.toFixed(2)} ms`],
            ["med", `${sorted[sorted.length >> 1].toFixed(2)} ms`],
            ["min", `${sorted[0].toFixed(2)} ms`],
            ["max", `${sorted[sorted.length - 1].toFixed(2)} ms`],
            ["fps", (1000 / avg).toFixed(1)],
        ];
        const colW = cells.map(([k, v]) => Math.max(k.length, v.length));
        const statsText = [
            cells.map(([k], i) => k.padEnd(colW[i])).join("   ").trimEnd(),
            cells.map(([, v], i) => v.padEnd(colW[i])).join("   ").trimEnd(),
        ].join("\n");

        // results panel (tap to dismiss), above any error field in the overlay stack
        document.getElementById("bench-results")?.remove();
        const el = document.createElement("div");
        el.id = "bench-results";
        el.style.cssText = OVERLAY_BASE_CSS +
            "background:#101318;color:#cfd2da;border:1px solid rgba(255,255,255,0.2);" +
            "cursor:pointer;order:1;";
        el.textContent = `Benchmark — ${V} test views × ${repeats} renders, warmup pass\n\n` +
            `${settings}\n\n${statsText}\n\n(tap to dismiss)`;
        el.addEventListener("click", () => el.remove());
        overlayContainer().append(el);
    }

    function setupGui() {
        const gui = new GUI({ title: `${sceneName} (${FALLOFF_NAMES[falloff]})` });
        gui.onChange(() => { redraw = true; });
        gui.domElement.style.position = "absolute";
        gui.domElement.style.top = "8px";
        gui.domElement.style.right = "8px";
        gui.domElement.style.left = "auto";

        // lil-gui has no separator widget: a styled div in the children container
        const addSeparator = () => {
            const sep = document.createElement("div");
            sep.style.cssText = "border-top:1px solid rgba(255,255,255,0.18);margin:6px 8px;";
            gui.$children.appendChild(sep);
        };

        gui.add({ gallery: () => location.assign(location.pathname) }, "gallery").name("← Gallery");

        addSeparator();
        fpsCtrl = gui.add(perf, "frameTime").name("Frame time").disable();
        addSeparator();

        // controls that only apply to one of the two views
        const projectionOnly = [];
        const sliceOnly = [];
        const applyView = () => {
            const slicing = state.view === "slice";
            controls.enableZoom = !slicing; // the wheel scrubs the slice instead
            for (const c of projectionOnly) c.show(!slicing);
            for (const c of sliceOnly) c.show(slicing);
        };
        gui.add(state, "view", { "Projection": "projection", "Slice": "slice" }).name("View")
            .onChange(applyView);
        testViewCtrl = gui.add(state, "testView", -1, testCameras.length - 1, 1).name("Test view")
            .onChange(() => {
                applyTestView();
                fitIntrinsics(fbSize.x, fbSize.y);
            });
        projectionOnly.push(gui.add(state, "output", {
            "Optical depth": "optical_depth",
            "Transmittance": "transmittance",
            "Absorption": "absorption",
        }).name("Output"));
        sliceCtrl = gui.add(state, "sliceOffset", -sliceRange, sliceRange, 0.001).name("Slice offset");
        sliceOnly.push(sliceCtrl);
        gui.add(state, "colorMap", { "Gray": "gray", "Viridis": "viridis", "Inferno": "inferno" }).name("Color map")
            .onChange(() => {
                colorMapTexture.image.data = colorMapRgba(state.colorMap);
                colorMapTexture.needsUpdate = true;
            });
        gui.add(state, "intensity", 0.05, 5.0, 0.05).name("Intensity")
            .onChange(() => { resolveUniforms.uIntensity.value = state.intensity; });
        projectionOnly.push(gui.add(state, "antialiasing").name("Anti-aliasing filter"));
        if (model.photometric)
            projectionOnly.push(gui.add(state, "photometricCalibration").name("Photometric calibration"));
        if (model.corrections)
            gui.add(state, "geometricCalibration").name("Geometric calibration");
        gui.add(state, "scaleModifier", 0.05, 2.0, 0.05).name("Scale modifier")
            .onChange(() => { primitiveUniforms.uScaleModifier.value = state.scaleModifier; });

        // only meaningful on high-DPI displays
        if ((window.devicePixelRatio || 1) >= 2)
            gui.add(state, "highRes").name("High res").onChange(resize);
        projectionOnly.push(gui.add(state, "lowResWhileMoving").name("Low res while moving"));
        applyView();

        const modelFolder = gui.addFolder("Model info");
        modelFolder.add(sceneInfo, "falloff").name("Density falloff").disable();
        modelFolder.add(sceneInfo, "primitives").name("Primitives").disable();
        modelFolder.add(sceneInfo, "fileSize").name("File size").disable();
        modelFolder.add(sceneInfo, "maxDensity").name("Max density").disable();
        modelFolder.add(sceneInfo, "scales")
            .name(falloff === "constant" ? "Semi-axes" : "Std. deviations").disable();
        modelFolder.add(sceneInfo, "testViews").name("Test views").disable();
        modelFolder.add(sceneInfo, "clipBox").name("Clip box").disable();
        modelFolder.add(sceneInfo, "calibration").name("Calibration").disable();
        modelFolder.add(sceneInfo, "accumulation").name("Accumulation").disable();
        modelFolder.close();

        const benchFolder = gui.addFolder("Benchmark");
        benchFolder.add(benchSettings, "resolution", Object.keys(BENCH_RESOLUTIONS)).name("Resolution");
        benchFolder.add(benchSettings, "repeats", 1, 100, 1).name("Timed renders / view");
        benchCtrl = benchFolder.add({ benchmark: () => runBenchmark() }, "benchmark").name(BENCH_BUTTON_LABEL);
        benchFolder.close();
    }
}

main().catch((err) => showFatal(String(err?.stack ?? err)));
