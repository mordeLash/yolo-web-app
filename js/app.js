// =============================================================================
// app.js — Slim orchestrator. Wires Camera + Detector + Renderer together.
//           All heavy logic lives in the individual modules.
// =============================================================================

class App {
    constructor() {
        const videoEl  = document.getElementById('webcam');
        const canvasEl = document.getElementById('overlay');

        this.camera   = new Camera(videoEl, canvasEl);
        this.detector = new Detector();
        this.renderer = new Renderer();
        this.ctx      = canvasEl.getContext('2d');

        // UI refs
        this.ui = {
            status:            document.getElementById('statusText'),
            modelSelect:       document.getElementById('modelSelect'),
            actualFps:         document.getElementById('actualFps'),
            detectionFps:      document.getElementById('detectionFps'),
            fpsSlider:         document.getElementById('fpsSlider'),
            targetFpsLabel:    document.getElementById('targetFpsLabel'),
            detectionFpsSlider:document.getElementById('detectionFpsSlider'),
            detectionFpsLabel: document.getElementById('detectionFpsLabel'),
            btnPlay:           document.getElementById('togglePlay'),
            btnCamera:         document.getElementById('cameraToggle'),
        };

        // Loop state
        this.isPlaying        = true;
        this.isLooping        = false;
        this.targetFPS        = 30;
        this.detectionFPS     = 3;
        this.lastFrameTime    = 0;
        this.lastDetectTime   = 0;
        this.lastFpsTime      = 0;
        this.fpsWindow        = [];
        this.detFpsWindow     = [];
        this.lastDetections   = [];

        this._bindUI();
    }

    // -------------------------------------------------------------------------
    _bindUI() {
        const { ui } = this;

        ui.fpsSlider.addEventListener('input', e => {
            this.targetFPS = parseInt(e.target.value);
            ui.targetFpsLabel.textContent = this.targetFPS;
        });

        ui.detectionFpsSlider.addEventListener('input', e => {
            this.detectionFPS = parseFloat(e.target.value);
            ui.detectionFpsLabel.textContent = this.detectionFPS;
        });

        ui.modelSelect.addEventListener('change', async e => {
            this.isPlaying = false;
            ui.modelSelect.disabled = true;
            ui.btnCamera.disabled   = true;
            ui.status.textContent   = 'Loading model…';
            this.lastDetections = [];

            await this.detector.load(e.target.value);

            ui.status.textContent   = 'Tracking active';
            ui.modelSelect.disabled = false;
            ui.btnCamera.disabled   = false;
            this.isPlaying          = true;
            if (!this.isLooping) this._loop();
        });

        ui.btnPlay.addEventListener('click', () => {
            this.isPlaying = !this.isPlaying;
            ui.btnPlay.textContent = this.isPlaying ? 'Pause Tracking' : 'Resume Tracking';
            ui.btnPlay.classList.toggle('active', !this.isPlaying);
            if (this.isPlaying && !this.isLooping) this._loop();
        });

        ui.btnCamera.addEventListener('click', async () => {
            ui.modelSelect.disabled = true;
            ui.btnCamera.disabled   = true;
            ui.status.textContent   = 'Switching camera…';
            await this.camera.toggle();
            ui.status.textContent   = 'Tracking active';
            ui.modelSelect.disabled = false;
            ui.btnCamera.disabled   = false;
        });
    }

    // -------------------------------------------------------------------------
    async init() {
        ui('status', 'Initialising hardware…');

        // Prefer WebGPU, fall back to WebGL
        try {
            await tf.setBackend('webgpu');
            await tf.ready();
            console.log('[App] Backend: WebGPU 🚀');
        } catch {
            await tf.setBackend('webgl');
            await tf.ready();
            console.log('[App] Backend: WebGL ⚡');
        }

        ui('status', 'Starting camera…');
        await this.camera.start();
        this.camera.video.addEventListener('loadedmetadata', () => this.camera.syncCanvas());

        ui('status', 'Loading model…');
        await this.detector.load(this.ui.modelSelect.value);

        ui('status', 'Tracking active');
        this._loop();

        // Small helper so we don't repeat `this.ui.status.textContent`
        function ui(key, text) { document.getElementById('statusText').textContent = text; }
    }

    // -------------------------------------------------------------------------
    async _loop() {
        if (!this.isPlaying) { this.isLooping = false; return; }
        this.isLooping = true;

        const now            = performance.now();
        const frameBudget    = 1000 / this.targetFPS;
        const detectBudget   = 1000 / this.detectionFPS;

        if (now - this.lastFrameTime >= frameBudget) {
            this.lastFrameTime = now - ((now - this.lastFrameTime) % frameBudget);

            // Run detection only when the detection interval has elapsed
            if (now - this.lastDetectTime >= detectBudget) {
                this.lastDetectTime = now - ((now - this.lastDetectTime) % detectBudget);

                const t0 = performance.now();
                this.lastDetections = this.detector.run(this.camera.video);
                this._updateDetFps(performance.now() - t0);
            }

            // Always redraw (may reuse stale detections for smooth animation)
            const cfg = MODEL_CONFIGS[this.ui.modelSelect.value];
            const classNames = cfg ? cfg.classNames : this.detector.classNames;
            this.renderer.draw(
                this.ctx,
                this.camera.canvas,
                this.lastDetections,
                classNames,
                this.camera.useFrontCamera
            );

            this._updateDisplayFps(now);
        }

        if (this.isPlaying) {
            requestAnimationFrame(() => this._loop());
        } else {
            this.isLooping = false;
        }
    }

    // -------------------------------------------------------------------------
    _updateDisplayFps(now) {
        if (this.lastFpsTime === 0) { this.lastFpsTime = now; return; }
        const fps = 1000 / (now - this.lastFpsTime);
        this.lastFpsTime = now;

        this.fpsWindow.push(fps);
        if (this.fpsWindow.length > 10) this.fpsWindow.shift();
        const avg = this.fpsWindow.reduce((a, b) => a + b) / this.fpsWindow.length;

        this.ui.actualFps.textContent = Math.round(avg);
        this.ui.actualFps.style.color =
            avg >= this.targetFPS - 2 ? '#4dff6f' : (avg > 15 ? '#ffd96f' : '#ff6f6f');
    }

    _updateDetFps(ms) {
        const fps = 1000 / ms;
        this.detFpsWindow.push(fps);
        if (this.detFpsWindow.length > 5) this.detFpsWindow.shift();
        const avg = this.detFpsWindow.reduce((a, b) => a + b) / this.detFpsWindow.length;

        this.ui.detectionFps.textContent = (Math.round(avg * 10) / 10).toFixed(1);
        this.ui.detectionFps.style.color =
            avg >= this.detectionFPS - 0.5 ? '#6f9dff' : '#ff9f6f';
    }
}

// Boot
const app = new App();
app.init();