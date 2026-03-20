// --- 1. CAMERA MANAGER ---
class Camera {
    constructor(videoElement) {
        this.video = videoElement;
        this.stream = null;
        this.useFrontCamera = false; // Default to back camera
    }

    async start() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }
        
        const mode = this.useFrontCamera ? 'user' : 'environment';
        
        // Mirror the video feed ONLY if using the front selfie camera
        if (this.useFrontCamera) {
            this.video.classList.add('mirrored');
        } else {
            this.video.classList.remove('mirrored');
        }

        this.stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: mode }
        });
        
        this.video.srcObject = this.stream;
        return new Promise(resolve => this.video.onloadedmetadata = () => resolve());
    }

    toggle() {
        this.useFrontCamera = !this.useFrontCamera;
        return this.start();
    }
}

// --- 2. YOLO MODEL MANAGER ---
class YoloModel {
    constructor() {
        this.model = null;
    }

    async load(modelPath) {
        if (this.model) {
            this.model.dispose(); // Clean up old model memory before loading a new one
        }
        this.model = await tf.loadGraphModel(modelPath);
        
        // Warmup
        const dummy = tf.zeros([1, 640, 640, 3]);
        await this.model.executeAsync(dummy);
        dummy.dispose();
    }

    async predict(videoElement) {
        if (!this.model) return null;
        
        return tf.tidy(() => { // tf.tidy automatically cleans up intermediate tensors
            const tfTensor = tf.browser.fromPixels(videoElement);
            const resized = tf.image.resizeBilinear(tfTensor, [640, 640]);
            const normalized = resized.div(255.0).expandDims(0);
            return this.model.execute(normalized); // execute (sync) instead of executeAsync if model supports it, but Async is safer.
        });
    }
    
    // (We put your Universal Parser in here so it's neatly tucked away)
    async parseAndDraw(predictions, canvasContext, canvas) {
        if (!predictions) return;
        
        canvasContext.clearRect(0, 0, canvas.width, canvas.height);
        const shape = predictions.shape;
        const data = predictions.dataSync();
        
        let numBoxes, numClasses, isTransposed;
        if (shape[1] === 8400 || shape[1] === 3549) {
            numBoxes = shape[1]; numClasses = shape[2] - 4; isTransposed = false;
        } else {
            numClasses = shape[1] - 4; numBoxes = shape[2]; isTransposed = true;
        }

        const boxes = [], scores = [], classes = [];

        for (let i = 0; i < numBoxes; i++) {
            let maxScore = 0, classIndex = -1;
            for (let c = 0; c < numClasses; c++) {
                let score = isTransposed ? data[(4 + c) * numBoxes + i] : data[i * (4 + numClasses) + 4 + c];
                if (score > maxScore) { maxScore = score; classIndex = c; }
            }

            if (maxScore > 0.4) {
                let cx, cy, w, h;
                if (isTransposed) {
                    cx = data[0 * numBoxes + i]; cy = data[1 * numBoxes + i]; w = data[2 * numBoxes + i]; h = data[3 * numBoxes + i];
                } else {
                    const offset = i * (4 + numClasses);
                    cx = data[offset]; cy = data[offset + 1]; w = data[offset + 2]; h = data[offset + 3];
                }

                if (w < 2 && h < 2) { cx *= 640; cy *= 640; w *= 640; h *= 640; }

                boxes.push([cy - h / 2, cx - w / 2, cy + h / 2, cx + w / 2]);
                scores.push(maxScore);
                classes.push(classIndex);
            }
        }

        if (boxes.length > 0) {
            const tfBoxes = tf.tensor2d(boxes);
            const tfScores = tf.tensor1d(scores);
            const indices = await tf.image.nonMaxSuppressionAsync(tfBoxes, tfScores, 20, 0.45, 0.4);
            const keepIndices = indices.dataSync();

            for (let i = 0; i < keepIndices.length; i++) {
                const idx = keepIndices[i];
                const [y1, x1, y2, x2] = boxes[idx];
                
                const scaleX = canvas.width / 640;
                const scaleY = canvas.height / 640;

                const drawX = x1 * scaleX, drawY = y1 * scaleY;
                const drawW = (x2 - x1) * scaleX, drawH = (y2 - y1) * scaleY;

                const label = numClasses === 1 ? "Volleyball" : `Class ${classes[idx]}`;
                const scoreStr = Math.round(scores[idx] * 100) + '%';

                canvasContext.strokeStyle = '#00FF00';
                canvasContext.lineWidth = 3;
                canvasContext.strokeRect(drawX, drawY, drawW, drawH);

                canvasContext.fillStyle = '#00FF00';
                canvasContext.fillRect(drawX, drawY - 20, canvasContext.measureText(label).width + 45, 20);
                canvasContext.fillStyle = '#000000';
                canvasContext.font = 'bold 14px sans-serif';
                canvasContext.fillText(`${label} ${scoreStr}`, drawX + 5, drawY - 5);
            }
            tfBoxes.dispose(); tfScores.dispose(); indices.dispose();
        }
    }
}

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
        this.uiFpsSlider = document.getElementById('fpsSlider');
        this.uiTargetFpsLabel = document.getElementById('targetFpsLabel');
        this.btnTogglePlay = document.getElementById('togglePlay');
        this.btnCameraToggle = document.getElementById('cameraToggle');

        // Loop Controls
        this.isPlaying = true;
        this.targetFPS = 30;
        this.lastFrameTime = performance.now();
        this.frameCount = 0;
        this.fpsSmoothing = [];
        
        this.bindEvents();
    }

    bindEvents() {
        // Change Target FPS
        this.uiFpsSlider.addEventListener('input', (e) => {
            this.targetFPS = parseInt(e.target.value);
            this.uiTargetFpsLabel.innerText = this.targetFPS;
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
            this.uiStatus.innerText = "Tracking active";
        });
    }

    updateFPSMeter(timeTakenMs) {
        const currentFps = 1000 / timeTakenMs;
        this.fpsSmoothing.push(currentFps);
        if (this.fpsSmoothing.length > 10) this.fpsSmoothing.shift(); // Keep last 10 frames
        
        const avgFps = this.fpsSmoothing.reduce((a, b) => a + b) / this.fpsSmoothing.length;
        this.uiActualFps.innerText = Math.round(avgFps);
        
        // Color code the FPS based on performance
        this.uiActualFps.style.color = avgFps >= this.targetFPS - 2 ? '#00FF00' : (avgFps > 15 ? '#FFAA00' : '#FF0000');
    }

    async init() {
        this.uiStatus.innerText = "Initializing AI Hardware...";

        // --- THE HARDWARE ACCELERATION MAGIC ---
        try {
            // 1. Try the absolute fastest backend first (WebGPU)
            await tf.setBackend('webgpu');
            await tf.ready();
            console.log("Hardware: Running on WebGPU 🚀");
        } catch (e) {
            // 2. If the iPhone blocks WebGPU, fallback to WebGL
            await tf.setBackend('webgl');
            await tf.ready();
            console.log("Hardware: Running on WebGL ⚡");
        }
        // ---------------------------------------

        this.uiStatus.innerText = "Starting camera...";
        await this.camera.start();
        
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

        // FPS THROTTLE: Only run if enough time has passed based on target FPS
        if (elapsed > fpsInterval) {
            this.lastFrameTime = frameStart - (elapsed % fpsInterval);

            // Run AI
            const predictions = await this.yolo.predict(this.camera.video);
            
            // Draw
            await this.yolo.parseAndDraw(predictions, this.ctx, this.canvas);
            
            if (predictions) predictions.dispose(); // Prevent memory leaks
            
            const frameEnd = performance.now();
            this.updateFPSMeter(frameEnd - frameStart);
        }

        // Keep the loop alive
        requestAnimationFrame(() => this.inferenceLoop());
    }
}

// Boot up the application
const app = new App();
app.init();