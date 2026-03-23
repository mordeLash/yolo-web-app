// =============================================================================
// renderer.js — Draws detection boxes + labels onto a 2D canvas context.
//
// Input: plain JS objects: { x1, y1, x2, y2, score, classId }
//        All coordinates are in MODEL space (0–640).
// =============================================================================

class Renderer {
    constructor() {
        this.BOX_COLOR   = '#00FF41';
        this.FONT        = 'bold 14px "Segoe UI", sans-serif';
        this.LABEL_PAD_X = 6;
        this.LABEL_PAD_Y = 4;
        this.LABEL_H     = 22;
    }

    // Clear the canvas then draw all detections.
    // classNames  — string[] matching classId indices
    // isMirrored  — true when the front camera is active (flips boxes on X)
    draw(ctx, canvas, detections, classNames, isMirrored = false) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!detections || detections.length === 0) return;

        const scaleX = canvas.width  / MODEL_INPUT_SIZE;
        const scaleY = canvas.height / MODEL_INPUT_SIZE;

        for (const det of detections) {
            let x1 = det.x1 * scaleX;
            let y1 = det.y1 * scaleY;
            let x2 = det.x2 * scaleX;
            let y2 = det.y2 * scaleY;

            // Clamp to canvas bounds
            x1 = Math.max(0, x1);
            y1 = Math.max(0, y1);
            x2 = Math.min(canvas.width,  x2);
            y2 = Math.min(canvas.height, y2);

            const w = x2 - x1;
            const h = y2 - y1;
            if (w <= 0 || h <= 0) continue;

            // Mirror X for front camera
            const drawX = isMirrored ? canvas.width - x2 : x1;

            const label     = classNames[det.classId] ?? `Class ${det.classId}`;
            const scoreText = `${Math.round(det.score * 100)}%`;
            const text      = `${label} ${scoreText}`;

            // --- Bounding box ---
            ctx.strokeStyle = this.BOX_COLOR;
            ctx.lineWidth   = 2;
            ctx.strokeRect(drawX, y1, w, h);

            // --- Label background ---
            ctx.font = this.FONT;
            const textW   = ctx.measureText(text).width;
            const labelW  = textW + this.LABEL_PAD_X * 2;
            const labelY  = Math.max(0, y1 - this.LABEL_H); // never above canvas top

            ctx.fillStyle = this.BOX_COLOR;
            ctx.fillRect(drawX, labelY, labelW, this.LABEL_H);

            // --- Label text ---
            ctx.fillStyle = '#000000';
            ctx.fillText(text, drawX + this.LABEL_PAD_X, labelY + this.LABEL_H - this.LABEL_PAD_Y);
        }
    }
}
