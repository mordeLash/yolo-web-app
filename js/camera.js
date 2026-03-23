// =============================================================================
// camera.js — Manages the webcam stream and keeps the overlay canvas in sync.
// =============================================================================

class Camera {
    constructor(videoEl, canvasEl) {
        this.video  = videoEl;
        this.canvas = canvasEl;
        this.stream = null;
        this.useFrontCamera = false;
    }

    // Start (or restart) the camera stream.
    async start() {
        // Stop any existing tracks to release the hardware
        if (this.stream) {
            this.stream.getTracks().forEach(t => t.stop());
        }

        const facingMode = this.useFrontCamera ? 'user' : 'environment';

        // Mirror the VIDEO element only for the selfie camera so the
        // live view looks natural.  The CANVAS is NOT mirrored — we
        // handle coordinate flipping in the renderer instead.
        this.video.classList.toggle('mirrored', this.useFrontCamera);

        this.stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width:      { ideal: 640 },
                height:     { ideal: 480 },
                facingMode,
            },
        });

        this.video.srcObject = this.stream;

        // Wait until the browser knows the video dimensions
        await new Promise(resolve => {
            this.video.onloadedmetadata = resolve;
        });

        this.syncCanvas();
    }

    toggle() {
        this.useFrontCamera = !this.useFrontCamera;
        return this.start();
    }

    // Keep canvas drawing-buffer === actual video pixel dimensions so that
    // scaleX/scaleY in the renderer are always correct.
    syncCanvas() {
        const { videoWidth: w, videoHeight: h } = this.video;
        if (!w || !h) return;
        this.canvas.width  = w;
        this.canvas.height = h;
        // CSS makes it fill the container — the internal resolution stays native.
        this.canvas.style.width  = '100%';
        this.canvas.style.height = '100%';
    }
}
