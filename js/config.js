// =============================================================================
// config.js — Central constants for the entire app.
// Change thresholds, model paths and class lists here.
// =============================================================================

const DETECTION_THRESHOLD = 0.4;  // min confidence to keep a candidate
const NMS_IOU_THRESHOLD   = 0.45; // IOU above which a lower-score box is suppressed
const MAX_DETECTIONS      = 20;   // max boxes kept after NMS
const MODEL_INPUT_SIZE    = 640;  // px — YOLO always expects a square 640×640 input

// One entry per selector <option value="...">
const MODEL_CONFIGS = {
    './models/vbn11_web_model/model.json': {
        label: 'Volleyball (Custom)',
        classNames: ['Volleyball'],
    },
    './models/yolov11n_web_model/model.json': {
        label: 'Standard COCO (80 Classes)',
        classNames: [
            'person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
            'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat',
            'dog','horse','sheep','cow','elephant','bear','zebra','giraffe','backpack',
            'umbrella','handbag','tie','suitcase','frisbee','skis','snowboard','sports ball',
            'kite','baseball bat','baseball glove','skateboard','surfboard','tennis racket',
            'bottle','wine glass','cup','fork','knife','spoon','bowl','banana','apple',
            'sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake','chair',
            'couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
            'remote','keyboard','cell phone','microwave','oven','toaster','sink',
            'refrigerator','book','clock','vase','scissors','teddy bear','hair drier',
            'toothbrush',
        ],
    },
};
