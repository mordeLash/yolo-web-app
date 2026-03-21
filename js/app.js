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
        this.classNames = [];
    }

    async load(modelPath) {
        if (this.model) {
            this.model.dispose(); // Clean up old model memory before loading a new one
        }
        this.model = await tf.loadGraphModel(modelPath);
        
        // Set class names based on model
        if (modelPath.includes('vbn11_web_model')) {
            this.classNames = ['Volleyball'];
        } else if (modelPath.includes('yolov11n_web_model')) {
            this.classNames = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
                'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
                'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
                'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
                'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
                'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed',
                'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
                'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
            ];
        } else {
            // For unknown models, generate generic names
            this.classNames = Array.from({length: 80}, (_, i) => `Class ${i}`);
        }
        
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
        canvasContext.clearRect(0, 0, canvas.width, canvas.height);
        if (!predictions) return;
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

                const label = this.classNames[classes[idx]] || `Class ${classes[idx]}`;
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