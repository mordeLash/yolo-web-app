// --- 3. MAIN APP CONTROLLER ---
class App {
    constructor() {
        this.camera = new Camera(document.getElementById('webcam'));
        this.yolo = new YoloModel();
        this.canvas = document.getElementById('overlay');
        this.ctx = this.canvas.getContext('2d');
        
        // UI Elements
        this.uiStatus = document.getElementById('statusText');
        this.uiModelSelect = document.getElementById('modelSelect');
        this.uiActualFps = document.getElementById('actualFps');
        this.uiDetectionFps = document.getElementById('detectionFps');
        this.uiFpsSlider = document.getElementById('fpsSlider');
        this.uiTargetFpsLabel = document.getElementById('targetFpsLabel');
        this.uiDetectionFpsSlider = document.getElementById('detectionFpsSlider');
        this.uiDetectionFpsLabel = document.getElementById('detectionFpsLabel');
        this.btnTogglePlay = document.getElementById('togglePlay');
        this.btnCameraToggle = document.getElementById('cameraToggle');

        // Loop Controls
        this.isPlaying = true;
        this.targetFPS = 30;
        this.detectionFPS = 3;
        this.lastFrameTime = performance.now();
        this.lastDetectionTime = performance.now();
        this.lastFpsUpdateTime = performance.now();
        this.frameCount = 0;
        this.fpsSmoothing = [];
        this.detectionFpsSmoothing = [];
        this.lastPredictions = null;
        
        this.bindEvents();
    }

    bindEvents() {
        // Change Display FPS
        this.uiFpsSlider.addEventListener('input', (e) => {
            this.targetFPS = parseInt(e.target.value);
            this.uiTargetFpsLabel.innerText = this.targetFPS;
        });

        // Change Detection FPS
        this.uiDetectionFpsSlider.addEventListener('input', (e) => {
            this.detectionFPS = parseFloat(e.target.value);
            this.uiDetectionFpsLabel.innerText = this.detectionFPS;
        });

        // Swap Models
        this.uiModelSelect.addEventListener('change', async (e) => {
            this.isPlaying = false;
            this.uiStatus.innerText = "Loading new model...";
            await this.yolo.load(e.target.value);
            this.uiStatus.innerText = "Tracking active";
            this.isPlaying = true;
            this.inferenceLoop();
        });

        // Pause/Play
        this.btnTogglePlay.addEventListener('click', () => {
            this.isPlaying = !this.isPlaying;
            this.btnTogglePlay.innerText = this.isPlaying ? "Pause Tracking" : "Resume Tracking";
            this.btnTogglePlay.classList.toggle('active');
            if (this.isPlaying) this.inferenceLoop();
        });

        // Switch Front/Back Camera
        this.btnCameraToggle.addEventListener('click', async () => {
            this.uiStatus.innerText = "Switching camera...";
            await this.camera.toggle();
            this.resizeCanvasToVideo();
            this.uiStatus.innerText = "Tracking active";
        });
    }

    updateFPSMeter() {
        const now = performance.now();
        const fps = 1000 / (now - this.lastFpsUpdateTime);
        this.lastFpsUpdateTime = now;
        
        this.fpsSmoothing.push(fps);
        if (this.fpsSmoothing.length > 10) this.fpsSmoothing.shift();
        
        const avgFps = this.fpsSmoothing.reduce((a, b) => a + b) / this.fpsSmoothing.length;
        this.uiActualFps.innerText = Math.round(avgFps);
        
        this.uiActualFps.style.color = avgFps >= this.targetFPS - 2 ? '#4dff6f' : (avgFps > 15 ? '#ffd96f' : '#ff6f6f');
    }

    updateDetectionFPSMeter(timeTakenMs) {
        const currentFps = 1000 / timeTakenMs;
        this.detectionFpsSmoothing.push(currentFps);
        if (this.detectionFpsSmoothing.length > 5) this.detectionFpsSmoothing.shift(); // Keep last 5 detections
        
        const avgFps = this.detectionFpsSmoothing.reduce((a, b) => a + b) / this.detectionFpsSmoothing.length;
        this.uiDetectionFps.innerText = Math.round(avgFps * 10) / 10;
        
        // Color code based on target
        this.uiDetectionFps.style.color = avgFps >= this.detectionFPS - 0.5 ? '#6f9dff' : '#ff9f6f';
    }

    resizeCanvasToVideo() {
        const video = this.camera.video;
        if (!video.videoWidth || !video.videoHeight) return;

        // Keep canvas drawing resolution equal to actual video frame dimensions.
        this.canvas.width = video.videoWidth;
        this.canvas.height = video.videoHeight;

        // For clarity, keep overlay container scaled via CSS while drawing to exact size.
        this.canvas.style.width = '100%';
        this.canvas.style.height = '100%';
    }

    async init() {
        this.uiStatus.innerText = "Initializing AI Hardware...";

        // --- THE HARDWARE ACCELERATION MAGIC ---
        try {
            await tf.setBackend('webgpu');
            await tf.ready();
            console.log("Hardware: Running on WebGPU 🚀");
        } catch (e) {
            await tf.setBackend('webgl');
            await tf.ready();
            console.log("Hardware: Running on WebGL ⚡");
        }

        this.uiStatus.innerText = "Starting camera...";
        await this.camera.start();

        // Ensure canvas matches actual camera dimensions.
        this.resizeCanvasToVideo();
        this.camera.video.addEventListener('loadedmetadata', () => this.resizeCanvasToVideo());

        this.uiStatus.innerText = "Loading AI Model...";
        await this.yolo.load(this.uiModelSelect.value);
        
        this.uiStatus.innerText = "Tracking active";
        this.inferenceLoop();
    }

    async inferenceLoop() {
        if (!this.isPlaying) return;

        const frameStart = performance.now();
        
        // Calculate time since last frame
        const elapsed = frameStart - this.lastFrameTime;
        const fpsInterval = 1000 / this.targetFPS;

        let didRunDetection = false;

        // FPS THROTTLE: Only run if enough time has passed based on target FPS
        if (elapsed > fpsInterval) {
            this.lastFrameTime = frameStart - (elapsed % fpsInterval);

            // Check if enough time has passed for detection
            const detectionElapsed = frameStart - this.lastDetectionTime;
            const detectionInterval = 1000 / this.detectionFPS;

            if (detectionElapsed > detectionInterval) {
                this.lastDetectionTime = frameStart - (detectionElapsed % detectionInterval);

                // Dispose old predictions before running new detection
                if (this.lastPredictions) {
                    this.lastPredictions.dispose();
                }

                // Run AI
                const detectionStart = performance.now();
                const predictions = await this.yolo.predict(this.camera.video);
                this.lastPredictions = predictions; // Store for reuse
                
                const detectionEnd = performance.now();
                this.updateDetectionFPSMeter(detectionEnd - detectionStart);
                didRunDetection = true;
            }

            // Always draw the overlay with the last predictions (or clear if none)
            await this.yolo.parseAndDraw(this.lastPredictions, this.ctx, this.canvas);
            
            this.updateFPSMeter();
        }

        // Keep the loop alive for smooth video
        requestAnimationFrame(() => this.inferenceLoop());
    }
}

// Boot up the application
const app = new App();
app.init();