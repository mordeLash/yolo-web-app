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