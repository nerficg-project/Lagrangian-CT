// ============================================================================
// Fetch / file helpers
// ============================================================================

export async function fetchFile(path, type = "text") {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`Unable to load ${path} (Error ${response.status})`);
    if (type === "none") return response;
    return response[type]();
}

// Fetch a URL into an ArrayBuffer with progress reporting. Chunks go into one
// preallocated buffer (grown when the size is unknown); a Blob would double the
// peak memory and fails on very large files.
export async function readUrlWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Unable to load ${url} (Error ${res.status})`);
    const total = Number(res.headers.get("content-length")) || 0;
    const reader = res.body.getReader();
    let data = new Uint8Array(total || 1 << 24);
    let offset = 0;
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (offset + value.length > data.length) {
            const grown = new Uint8Array(Math.max(data.length * 2, offset + value.length));
            grown.set(data.subarray(0, offset));
            data = grown;
        }
        data.set(value, offset);
        offset += value.length;
        if (total) onProgress(offset / total);
    }
    if (!total) onProgress(1);
    return offset === data.length ? data.buffer : data.buffer.slice(0, offset);
}

// ============================================================================
// Gallery
// ============================================================================

// density falloffs in display order
export const FALLOFFS = ["constant", "epanechnikov", "gaussian"];
export const FALLOFF_NAMES = { constant: "Constant", gaussian: "Gaussian", epanechnikov: "Epanechnikov" };
// squared radius of a primitive's extent in units of its scales (ModeTraits<MODE>::max_cutoff_sq in the
// reference renderer): the ellipsoid itself, the 1/255 truncation of a Gaussian, or the Epanechnikov support
export const FALLOFF_CUTOFF_SQ = { constant: 1.0, gaussian: 11.0825270903, epanechnikov: 7.0 };

// Files of a manifest entry per density falloff as { falloff: { url, subtitle } }:
// a `variants` map (falloff -> url or such an object), `<baseUrl>/<falloff>/<id>.lct`
// per listed falloff, or a single `url`.
function entryVariants(manifest, entry) {
    let variants = { [entry.falloff ?? "unknown"]: entry };
    if (entry.variants) variants = entry.variants;
    else if (entry.id) {
        const falloffs = entry.falloffs ?? manifest.falloffs ?? FALLOFFS;
        variants = Object.fromEntries(falloffs.map((f) => [f, `${manifest.baseUrl}/${f}/${entry.id}.lct`]));
    }
    return Object.fromEntries(Object.entries(variants).map(([f, file]) => [f, typeof file === "string" ? { url: file } : file]));
}

// Segmented control: one button per [value, label] under a sliding highlight.
// layout() positions the highlight once the element is in the DOM.
function segmentedControl(options, initial, onChange) {
    const root = document.createElement("div");
    root.className = "segmented";
    const slider = document.createElement("div");
    slider.className = "segment-slider";
    root.append(slider);
    const segments = new Map();
    let value = initial;
    const select = (v, fire) => {
        value = v;
        for (const [k, seg] of segments) seg.classList.toggle("active", k === v);
        slider.style.left = `${segments.get(v).offsetLeft}px`;
        slider.style.width = `${segments.get(v).offsetWidth}px`;
        if (fire) onChange?.(v);
    };
    for (const [v, label] of options) {
        const seg = document.createElement("button");
        seg.type = "button";
        seg.className = "segment";
        seg.textContent = label;
        seg.addEventListener("click", () => select(v, true));
        root.append(seg);
        segments.set(v, seg);
    }
    window.addEventListener("resize", () => select(value, false));
    return { element: root, layout: () => select(value, false) };
}

// Render the model grid, one section per dataset with a density falloff filter
// next to its title ("All" = one card per file). Resolves with
// { name, url, falloff } of the clicked card.
export function chooseModel(sections, manifest, defaultFalloff) {
    return new Promise((resolve) => {
        const el = (tag, className, text) => {
            const node = document.createElement(tag);
            node.className = className;
            if (text != null) node.textContent = text;
            return node;
        };
        const groups = new Map();
        for (const entry of manifest.models ?? []) {
            const key = entry.group ?? "Models";
            if (!groups.has(key)) groups.set(key, []);
            groups.get(key).push(entry);
        }

        sections.replaceChildren();
        for (const [title, entries] of groups) {
            const grid = el("div", "gallery-grid");
            const render = (filter) => {
                grid.replaceChildren();
                for (const entry of entries) {
                    const variants = entryVariants(manifest, entry);
                    const name = entry.name ?? entry.id ?? entry.url;
                    const shown = filter === "all" ? Object.keys(variants) : (filter in variants ? [filter] : []);
                    for (const f of shown) {
                        const { url, subtitle } = variants[f];
                        const card = el("button", "card");
                        card.type = "button";
                        card.append(el("div", "card-title", name), el("div", "card-variants", FALLOFF_NAMES[f] ?? "as stored"));
                        if (subtitle) card.append(el("div", "card-variants", subtitle));
                        card.addEventListener("click", () => resolve({ name, url, falloff: FALLOFFS.includes(f) ? f : null }));
                        grid.append(card);
                    }
                }
                if (!grid.childElementCount)
                    grid.append(el("div", "grid-empty", `no ${FALLOFF_NAMES[filter]} files in this set`));
            };
            const header = el("div", "section-header");
            header.append(el("div", "section-title", title));
            const section = el("div", "gallery-section");
            section.append(header, grid);
            sections.append(section);
            const filterable = entries.some((e) => Object.keys(entryVariants(manifest, e)).length > 1);
            if (filterable) {
                const control = segmentedControl(
                    [...FALLOFFS.map((f) => [f, FALLOFF_NAMES[f]]), ["all", "All"]], defaultFalloff, render);
                header.append(control.element);
                control.layout();
            }
            render(filterable ? defaultFalloff : "all");
        }
    });
}

// ============================================================================
// .lct loading (see export_lagrangianct.py for the binary layout)
// ============================================================================

// primitives per texture row; mirrored by primitive_decode.glsl
export const TEXTURE_WIDTH = 2048;

const MAGIC = "LCT\0\0\0\0\0";
// density falloff codes of the file (DensityFalloff of the reference renderer)
const FALLOFF_CODES = ["constant", "gaussian", "epanechnikov"];
const PHOTOMETRIC_TYPES = [null, "neat", "ct_ppisp"];

export function loadLct(buffer) {
    if (new TextDecoder().decode(new Uint8Array(buffer, 0, 8)) !== MAGIC) throw new Error("Not a .lct file (bad magic)");
    const dv = new DataView(buffer);
    let offset = 8;
    const u32 = () => { offset += 4; return dv.getUint32(offset - 4, true); };
    const i32 = () => { offset += 4; return dv.getInt32(offset - 4, true); };
    const f32 = () => { offset += 4; return dv.getFloat32(offset - 4, true); };
    const floats = (count) => {
        const out = new Float32Array(buffer.slice(offset, offset + 4 * count));
        offset += 4 * count;
        return out;
    };

    const version = u32();
    if (version !== 1) throw new Error(`unsupported .lct version ${version}`);
    const numPrimitives = u32(), textureWidth = u32(), textureHeight = u32();
    if (textureWidth !== TEXTURE_WIDTH) throw new Error(`unsupported texture width ${textureWidth}`);
    const falloff = FALLOFF_CODES[u32()];
    const photometric = PHOTOMETRIC_TYPES[u32()];
    const geometric = u32() === 1;
    const numDetectors = u32();
    const clipped = u32() === 1;
    const near = f32(), far = f32();
    const bbMin = [f32(), f32(), f32()], bbMax = [f32(), f32(), f32()];
    // range coding of the primitives: value = code * scale + offset
    const meanScale = floats(3), meanOffset = floats(3);
    const densityRange = [f32(), f32()]; // log density: scale, offset
    const scaleRange = [f32(), f32()];   // log scales: scale, offset
    // the box the density is clipped to (min, max)
    const clipBox = clipped ? floats(6) : null;
    const testCameras = Array.from({ length: u32() }, () => {
        const c2w = floats(12);
        const [fx, fy, cx, cy, width, height, photometricOffset] = floats(7);
        return { c2w, fx, fy, cx, cy, width, height, photometricOffset, detector: i32() };
    });
    const novelOffset = f32();
    // per detector: pose correction [R | t] rows (3x4)
    const corrections = geometric ? Array.from({ length: numDetectors }, () => floats(12)) : null;
    let ctPpisp = null, neat = null;
    if (photometric === "ct_ppisp") {
        // per detector: weights (4), attenuations (4), flat field coefficients (5)
        ctPpisp = Array.from({ length: numDetectors }, () => floats(13));
    } else if (photometric === "neat") {
        const responseRange = f32();
        const response = floats(25);
        const biasWidth = u32(), biasHeight = u32();
        neat = { responseRange, response, biasWidth, biasHeight, sensorBias: floats(biasWidth * biasHeight) };
    }

    // one RGBA32UI texel per primitive (see primitive_decode.glsl)
    const texels = TEXTURE_WIDTH * textureHeight;
    if (offset + 16 * texels > buffer.byteLength) throw new Error("truncated .lct file");
    const primitives = new Uint32Array(buffer.slice(offset, offset + 16 * texels));
    // the ranges span the stored values, so their ends are the extremes
    const densityMax = Math.exp(65535 * densityRange[0] + densityRange[1]);
    const scaleMin = Math.exp(scaleRange[1]), scaleMax = Math.exp(1023 * scaleRange[0] + scaleRange[1]);

    return {
        numPrimitives, falloff, textureHeight,
        primitives, meanScale, meanOffset, densityRange, scaleRange,
        densityMax, scaleMin, scaleMax, bbMin, bbMax, clipBox,
        near, far, testCameras, numDetectors, novelOffset, corrections, photometric, ctPpisp, neat,
        fileBytes: buffer.byteLength,
    };
}

// ============================================================================
// Color maps: 256-entry RGB lookup tables (matplotlib's viridis and inferno)
// ============================================================================

const COLOR_MAP_LUTS = {
    viridis: "RAFURAJWRQRXRQVZRgdaRghcRgpdRgteRw1gRw5hRxBjRxFkRxNlSBRnSBZoSBdpSBhqSBpsSBttSBxuSB1vSB9wSCBxSCFzSCN0SCR1SCV2SCZ3SCh4SCl5Ryp6Ryx6Ry17Ry58Ry99RjB+RjJ+RjN/RjSARTWBRTeBRTiCRDmDRDqDRDuEQz2EQz6FQj+FQkCGQkGGQUKHQUSHQEWIQEaIP0eIP0iJPkmJPkqJPkyKPU2KPU6KPE+KPFCLO1GLO1KLOlOLOlSMOVWMOVaMOFiMOFmMN1qMN1uNNlyNNl2NNV6NNV+NNGCNNGGNM2KNM2ONMmSOMmWOMWaOMWeOMWiOMGmOMGqOL2uOL2yOLm2OLm6OLm+OLXCOLXGOLHGOLHKOLHOOK3SOK3WOKnaOKneOKniOKXmOKXqOKXuOKHyOKH2OJ36OJ3+OJ4COJoGOJoKOJoKOJYOOJYSOJYWOJIaOJIeOI4iOI4mOI4qNIouNIoyNIo2NIY6NIY+NIZCNIZGMIJKMIJKMIJOMH5SMH5WLH5aLH5eLH5iLH5mKH5qKHpuKHpyJHp2JH56JH5+IH6CIH6GIH6GHH6KHIKOGIKSGIaWFIaaFIqeFIqiEI6mDJKqDJauCJayCJq2BJ62BKK6AKa9/KrB/LLF+LbJ9LrN8L7R8MbV7MrZ6NLZ5Nbd5N7h4OLl3Orp2O7t1Pbx0P7xzQL1yQr5xRL9wRsBvSMFuSsFtTMJsTsNrUMRqUsVpVMVoVsZnWMdlWshkXMhjXsliYMpgY8tfZcteZ8xcac1bbM1abs5YcM9Xc9BWddBUd9FTetFRfNJQf9NOgdNNhNRLhtVJidVIi9ZGjtZFkNdDk9dBldhAmNg+m9k8ndk7oNo5oto3pds2qNs0qtwyrdwwsN0vst0ttd4ruN4put4ovd8mwN8lwt8jxeAhyOAgyuEfzeEd0OEc0uIb1eIa2OIZ2uMZ3eMY3+MY4uQY5eQZ5+QZ6uUa7OUb7+Uc8eUd9OYe9uYg+OYh++cj/ecl",
    inferno: "AAAEAQAFAQEGAQEIAgEKAgIMAgIOAwIQBAMSBAMUBQQXBgQZBwUbCAUdCQYfCgciCwckDAgmDQgpDgkrEAktEQowEgoyFAs0FQs3Fgs5GAw8GQw+GwxBHAxDHgxFHwxIIQxKIwxMJAxPJgxRKAtTKQtVKwtXLQtZLwpbMQpcMgpeNApfNglhOAliOQljOwlkPQllPglmQApnQgpoRApoRQppRwtqSQtqSgxrTAxrTQ1sTw1sUQ5sUg5tVA9tVQ9tVxBuWRBuWhFuXBJuXRJuXxNuYRNuYhRuZBVuZRVuZxZuaRZuahdubBhubRhubxlucRluchpudBpudRtudxxteBxteh1tfB1tfR5tfx5sgB9sgiBshCBrhSFrhyFriCJqiiJqjCNpjSNpjyRpkCVokiVokyZnlSZnlydmmCdmmihlmylknSlknypjoCpjoitioyxhpSxgpi1gqC5fqS5eqy9erTBdrjBcsDFbsTJaszJatDNZtjRYtzVXuTVWujZVvDdUvThTvzlSwDpRwTpQwztPxDxOxj1Nxz5MyD9LykBKy0FJzEJIzkNHz0RG0EVF0kZE00dD1EhC1UpB10s/2Ew+2U092k4821A73VE63lI431M34FU24VY14lc041kz5Fox5Vww5l0v514u6GAt6WEr6mMq62Qp62Yo7Gcm7Wkl7mok72wj724h8G8g8XEf8XMd8nQc83Yb83gZ9HkY9XsX9X0V9n4U9oAT94IS94QQ+IUP+IcO+IkM+YsL+YwK+Y4J+pAI+pIH+pQH+5YG+5cG+5kG+5sG+50H/J8H/KEI/KMJ/KUK/KYM/KgN/KoP/KwR/K4S/LAU/LIW/LQY+7Ya+7gd+7of+7wh+74j+sAm+sIo+sQq+sYt+ccv+cky+cs1+M03+M8699E999NA9tVD9tdG9dlJ9dtM9N1P9N9T9OFW8+Na8+Vd8uZh8uhl8upp8ext8e1x8e918fF58vJ98vSC8/WG8/aK9PiO9fmS9vqW+Pua+fyd+v2h/P+k",
};

// RGBA8 lookup table (256 x 1) of a color map; "gray" is the identity ramp
export function colorMapRgba(name) {
    const rgba = new Uint8Array(256 * 4);
    const rgb = name === "gray" ? null : Uint8Array.from(atob(COLOR_MAP_LUTS[name]), (c) => c.charCodeAt(0));
    for (let i = 0; i < 256; i++) {
        for (let c = 0; c < 3; c++) rgba[i * 4 + c] = rgb ? rgb[i * 3 + c] : i;
        rgba[i * 4 + 3] = 255;
    }
    return rgba;
}
