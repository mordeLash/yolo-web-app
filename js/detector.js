// =============================================================================
// detector.js — Loads a YOLO TF.js model and converts raw tensor output into
//               an array of plain Detection objects ready for the renderer.
//
// Detection object shape:
//   { x1, y1, x2, y2, score, classId }
//   — all coordinates in model space [0, MODEL_INPUT_SIZE]
// =============================================================================

class Detector {
    constructor() {
        this.model     = null;
        this.classNames = [];
        // Detected once after the first real inference so we don't re-probe every frame.
        this._coordScale = null; // 1 if already pixel-space, 640 if normalised
        this._isTransposed = null; // true ↔ shape [1, C, N], false ↔ shape [1, N, C]
    }

    // -------------------------------------------------------------------------
    // load(modelPath) — load model, warmup, log diagnostics
    // -------------------------------------------------------------------------
    async load(modelPath) {
        if (this.model) {
            this.model.dispose();
            this.model = null;
        }

        // Reset format cache whenever a new model is loaded
        this._coordScale   = null;
        this._isTransposed = null;

        const cfg = MODEL_CONFIGS[modelPath];
        this.classNames = cfg ? cfg.classNames : Array.from({ length: 80 }, (_, i) => `Class ${i}`);

        console.log(`[Detector] Loading model: ${modelPath}`);
        this.model = await tf.loadGraphModel(modelPath);

        // --- Warmup + format probe ---
        await this._warmup();
    }

    async _warmup() {
        const dummy = tf.zeros([1, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3]);
        let out;
        try {
            // Use executeAsync for safety; some saved models need it.
            out = await this.model.executeAsync(dummy);
        } finally {
            dummy.dispose();
        }

        // Unwrap array outputs (some models return [tensor, ...])
        const tensor = Array.isArray(out) ? out[0] : out;
        const extra  = Array.isArray(out) ? out.slice(1) : [];

        const shape = tensor.shape;
        const data  = tensor.dataSync();
        const minV  = Math.min(...data.slice(0, 1000)); // sample for speed
        const maxV  = Math.max(...data.slice(0, 1000));

        // Detect layout: YOLO TF.js exports come in two flavours:
        //   Transposed : [1, 4+C, N]  e.g. [1, 84, 8400]
        //   Row-major  : [1, N, 4+C]  e.g. [1, 8400, 84]
        // We distinguish them by which dimension equals the number of anchors.
        // Standard anchor counts: 8400 (640 input), 3549, 2100 etc.
        const ANCHOR_COUNTS = new Set([8400, 3549, 2100, 1029, 300]);
        let isTransposed;
        if (ANCHOR_COUNTS.has(shape[2])) {
            isTransposed = true;          // [1, feats, anchors]
        } else if (ANCHOR_COUNTS.has(shape[1])) {
            isTransposed = false;         // [1, anchors, feats]
        } else {
            // Fallback: whichever dim is larger is the anchor dimension
            isTransposed = shape[1] < shape[2];
        }

        // Detect coordinate scale: if any coordinate is > 2 the model outputs
        // absolute pixel coords (0–640); otherwise they're normalised (0–1).
        const coordSamples = [];
        const N = isTransposed ? shape[2] : shape[1];
        const stride = isTransposed ? N : (shape[1] < shape[2] ? shape[2] : shape[1]);
        for (let i = 0; i < Math.min(N, 200); i++) {
            const cx = isTransposed ? data[0 * N + i] : data[i * stride];
            coordSamples.push(Math.abs(cx));
        }
        const maxCoord = Math.max(...coordSamples);
        const coordScale = maxCoord > 2 ? 1 : MODEL_INPUT_SIZE;

        this._isTransposed = isTransposed;
        this._coordScale   = coordScale;

        const numAnchors = isTransposed ? shape[2] : shape[1];
        const numFeats   = isTransposed ? shape[1] : shape[2];
        console.log(
            `[Detector] output shape: [${shape.join(',')}]\n` +
            `           layout: ${isTransposed ? 'transposed [1,feats,anchors]' : 'row-major [1,anchors,feats]'}\n` +
            `           anchors: ${numAnchors}  classes: ${numFeats - 4}\n` +
            `           coord range (sample): ${minV.toFixed(2)}–${maxV.toFixed(2)}  → scale ×${coordScale}\n` +
            `           classNames loaded: ${this.classNames.length}`
        );

        tensor.dispose();
        extra.forEach(t => t.dispose());
    }

    // -------------------------------------------------------------------------
    // run(videoElement) → Detection[]
    // -------------------------------------------------------------------------
    run(videoElement) {
        if (!this.model) return [];

        // --- 1. Preprocess + 2. Infer (both sync, wrapped in tf.tidy) ---
        const rawOutput = tf.tidy(() => {
            const pixels     = tf.browser.fromPixels(videoElement);
            const resized    = tf.image.resizeBilinear(pixels, [MODEL_INPUT_SIZE, MODEL_INPUT_SIZE]);
            const normalised = resized.toFloat().div(255.0).expandDims(0);
            return this.model.execute(normalised);
        });

        // model.execute() may return a single tensor or an array
        const tensor = Array.isArray(rawOutput) ? rawOutput[0] : rawOutput;
        const extra  = Array.isArray(rawOutput) ? rawOutput.slice(1) : [];
        extra.forEach(t => t.dispose());

        // --- 3. Parse + NMS ---
        const detections = this._parseAndNMS(tensor);
        tensor.dispose();

        return detections;
    }

    // -------------------------------------------------------------------------
    // _parseAndNMS — convert raw float32 tensor → filtered Detection[]
    // -------------------------------------------------------------------------
    _parseAndNMS(tensor) {
        const shape = tensor.shape;          // [1, ?, ?]
        const data  = tensor.dataSync();     // flat Float32Array

        const isTransposed = this._isTransposed;
        const coordScale   = this._coordScale;

        const numAnchors = isTransposed ? shape[2] : shape[1];
        const numFeats   = isTransposed ? shape[1] : shape[2];
        const numClasses = numFeats - 4;

        const candidates = []; // { x1, y1, x2, y2, score, classId }

        for (let i = 0; i < numAnchors; i++) {
            // --- Find best class score ---
            let maxScore = 0;
            let classId  = -1;
            for (let c = 0; c < numClasses; c++) {
                const score = isTransposed
                    ? data[(4 + c) * numAnchors + i]
                    : data[i      * numFeats    + 4 + c];
                if (score > maxScore) { maxScore = score; classId = c; }
            }

            if (maxScore < DETECTION_THRESHOLD) continue;

            // --- Read box (cx, cy, w, h) ---
            let cx, cy, w, h;
            if (isTransposed) {
                cx = data[0 * numAnchors + i];
                cy = data[1 * numAnchors + i];
                w  = data[2 * numAnchors + i];
                h  = data[3 * numAnchors + i];
            } else {
                const base = i * numFeats;
                cx = data[base];
                cy = data[base + 1];
                w  = data[base + 2];
                h  = data[base + 3];
            }

            // Scale to model pixel space (0–640) if not already there
            cx *= coordScale;
            cy *= coordScale;
            w  *= coordScale;
            h  *= coordScale;

            candidates.push({
                x1: cx - w / 2,
                y1: cy - h / 2,
                x2: cx + w / 2,
                y2: cy + h / 2,
                score: maxScore,
                classId,
            });
        }

        console.log(`[Detector] ${candidates.length} candidates pre-NMS`);

        const kept = this._nms(candidates);

        console.log(`[Detector] ${kept.length} detections post-NMS`);

        return kept;
    }

    // -------------------------------------------------------------------------
    // _nms — greedy NMS, returns a filtered Detection[]
    // -------------------------------------------------------------------------
    _nms(candidates) {
        if (candidates.length === 0) return [];

        // Sort by score descending
        candidates.sort((a, b) => b.score - a.score);

        const kept = [];
        const suppressed = new Uint8Array(candidates.length); // 0 = alive

        for (let i = 0; i < candidates.length; i++) {
            if (suppressed[i]) continue;

            kept.push(candidates[i]);
            if (kept.length >= MAX_DETECTIONS) break;

            for (let j = i + 1; j < candidates.length; j++) {
                if (suppressed[j]) continue;
                if (this._iou(candidates[i], candidates[j]) > NMS_IOU_THRESHOLD) {
                    suppressed[j] = 1;
                }
            }
        }

        return kept;
    }

    // -------------------------------------------------------------------------
    // _iou — intersection-over-union of two Detection objects
    // -------------------------------------------------------------------------
    _iou(a, b) {
        const ix1 = Math.max(a.x1, b.x1);
        const iy1 = Math.max(a.y1, b.y1);
        const ix2 = Math.min(a.x2, b.x2);
        const iy2 = Math.min(a.y2, b.y2);

        const interW = Math.max(0, ix2 - ix1);
        const interH = Math.max(0, iy2 - iy1);
        const intersection = interW * interH;

        if (intersection === 0) return 0;

        const areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
        const areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
        return intersection / (areaA + areaB - intersection);
    }
}
