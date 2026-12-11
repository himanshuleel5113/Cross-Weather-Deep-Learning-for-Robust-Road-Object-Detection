import os
import sys
import io
import csv
import time
import base64
import random
import re
from pathlib import Path
from flask import Flask, request, jsonify, send_file, send_from_directory, render_template
from flask_cors import CORS
import cv2
import numpy as np

# ── Dynamic Project Paths ───────────────────────────────────────────────────
FILE_DIR = Path(__file__).resolve().parent
if (FILE_DIR / "cross_weather_outputs").exists():
    PROJECT_ROOT = FILE_DIR
else:
    PROJECT_ROOT = FILE_DIR.parent

OUTPUTS_DIR = PROJECT_ROOT / "cross_weather_outputs"
DATASET_IMG_DIR = PROJECT_ROOT / "dataset_yolo" / "images"
RESULTS_CSV = PROJECT_ROOT / "results.csv"
IEEE_DIR = PROJECT_ROOT / "ieee_paper"

# ── Flask Application Setup ────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=str(FILE_DIR / "templates"),
    static_folder=str(FILE_DIR / "static"),
    static_url_path="/static"
)
CORS(app)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# ── Class Names & Palette ──────────────────────────────────────────────────
CLASS_NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "train", "truck"]

CLASS_COLORS = {
    "person":     {"hex": "#10b981", "bgr": (129, 185, 16),   "tag": "Person"},       # Emerald / Pedestrian
    "bicycle":    {"hex": "#0d9488", "bgr": (136, 148, 13),   "tag": "Bicycle"},      # Teal
    "car":        {"hex": "#2563eb", "bgr": (235, 99, 37),   "tag": "Car"},          # Royal Blue
    "motorcycle": {"hex": "#e11d48", "bgr": (72, 29, 225),   "tag": "Motorcycle"},   # Rose
    "bus":        {"hex": "#d97706", "bgr": (6, 119, 217),   "tag": "Bus"},          # Amber
    "train":      {"hex": "#4f46e5", "bgr": (229, 70, 79),   "tag": "Train"},        # Indigo
    "truck":      {"hex": "#7c3aed", "bgr": (237, 58, 124),  "tag": "Truck"},        # Purple
}

MODEL_REGISTRY = {
    "baseline_mixed": {
        "name": "Production Baseline (Mixed Weathers)",
        "desc": "Trained on the pooled multi-weather distribution (fog, rain, sand, snow).",
        "path": OUTPUTS_DIR / "baseline_mixed" / "weights" / "best.pt",
        "tag": "Baseline",
        "weather": "all"
    },
    "lowo_snow": {
        "name": "Zero-Shot Snow (Unseen Domain)",
        "desc": "Trained on Fog/Rain/Sand only. Evaluated zero-shot on snow (-39.5% relative mAP drop).",
        "path": OUTPUTS_DIR / "lowo_snow" / "weights" / "best.pt",
        "tag": "Zero-Shot",
        "weather": "snow"
    },
    "lowo_snow_aug": {
        "name": "Snow + Weather Augmentation",
        "desc": "Trained with synthetic snow augmentation (+27.8% relative mAP over zero-shot).",
        "path": OUTPUTS_DIR / "lowo_snow_aug" / "weights" / "best.pt",
        "tag": "Augmented",
        "weather": "snow"
    },
    "lowo_fog": {
        "name": "Zero-Shot Fog (Unseen Domain)",
        "desc": "Trained on Rain/Sand/Snow only. Evaluated zero-shot on fog (-12.3% relative mAP drop).",
        "path": OUTPUTS_DIR / "lowo_fog" / "weights" / "best.pt",
        "tag": "Zero-Shot",
        "weather": "fog"
    },
    "lowo_fog_aug": {
        "name": "Fog + Weather Augmentation",
        "desc": "Trained with synthetic fog augmentation (48.3% vs 51.4% zero-shot).",
        "path": OUTPUTS_DIR / "lowo_fog_aug" / "weights" / "best.pt",
        "tag": "Augmented",
        "weather": "fog"
    },
    "lowo_rain": {
        "name": "Zero-Shot Rain (Unseen Domain)",
        "desc": "Trained on Fog/Sand/Snow only. Evaluated zero-shot on rain (-2.5% relative mAP drop).",
        "path": OUTPUTS_DIR / "lowo_rain" / "weights" / "best.pt",
        "tag": "Zero-Shot",
        "weather": "rain"
    },
    "lowo_rain_aug": {
        "name": "Rain + Weather Augmentation",
        "desc": "Trained with synthetic rain augmentation (51.6% vs 57.1% zero-shot).",
        "path": OUTPUTS_DIR / "lowo_rain_aug" / "weights" / "best.pt",
        "tag": "Augmented",
        "weather": "rain"
    },
    "lowo_sand": {
        "name": "Zero-Shot Sand (Unseen Domain)",
        "desc": "Trained on Fog/Rain/Snow only. Evaluated zero-shot on sand (-30.4% relative mAP drop).",
        "path": OUTPUTS_DIR / "lowo_sand" / "weights" / "best.pt",
        "tag": "Zero-Shot",
        "weather": "sand"
    },
    "lowo_sand_aug": {
        "name": "Sand + Weather Augmentation",
        "desc": "Trained with synthetic sand augmentation (41.3% vs 40.7% zero-shot).",
        "path": OUTPUTS_DIR / "lowo_sand_aug" / "weights" / "best.pt",
        "tag": "Augmented",
        "weather": "sand"
    }
}

# In-memory Model & Inference Cache
LOADED_MODELS = {}
INFERENCE_CACHE = {}

def get_yolo_model(model_key: str):
    """Retrieve or lazy-load YOLO model instance."""
    if model_key not in MODEL_REGISTRY:
        model_key = "baseline_mixed"
    
    if model_key in LOADED_MODELS:
        return LOADED_MODELS[model_key]
    
    weight_path = MODEL_REGISTRY[model_key]["path"]
    if not weight_path.exists():
        raise FileNotFoundError(f"Model weights not found at {weight_path}")
    
    from ultralytics import YOLO
    print(f"[Model Loader] Loading weights: {model_key} from {weight_path}")
    model = YOLO(str(weight_path))
    
    # Warmup with dummy camera frame
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    model(dummy, verbose=False)
    
    LOADED_MODELS[model_key] = model
    return model

# ── Driving Video Clips Discovery ──────────────────────────────────────────
def discover_driving_sequences():
    """Extract continuous video dashcam sequences from DAWN dataset."""
    sequences = {}
    if not DATASET_IMG_DIR.exists():
        return sequences

    # Group files by sequence prefix
    for f in sorted(DATASET_IMG_DIR.glob("*.*")):
        match = re.match(r"^([a-zA-Z]+)_(.+?)-(\d+)\.(jpg|png|jpeg)$", f.name)
        if match:
            weather, clip_key, frame_num, ext = match.groups()
            seq_id = f"{weather}_{clip_key}"
            if seq_id not in sequences:
                sequences[seq_id] = {
                    "id": seq_id,
                    "weather": weather,
                    "label": format_clip_label(weather, clip_key),
                    "frames": [],
                    "thumbnail": f"/api/sample-image/{f.name}"
                }
            sequences[seq_id]["frames"].append(f.name)

    # Sort frames naturally inside each sequence
    for k, v in sequences.items():
        v["frames"] = sorted(v["frames"])
        v["frame_count"] = len(v["frames"])

    return sequences

def format_clip_label(weather: str, clip_key: str) -> str:
    labels = {
        "snow_snow_storm": "Snow Storm",
        "rain_rain_storm": "Rain Storm",
        "fog_foggy": "Fog",
        "fog_haze": "Haze",
        "fog_mist": "Mist",
        "sand_sand_storm": "Sand Storm",
        "sand_dusttornado": "Dust Tornado"
    }
    return labels.get(f"{weather}_{clip_key}", f"{weather.capitalize()} {clip_key.replace('_', ' ').title()}")

DRIVING_CLIPS = discover_driving_sequences()

# ── Detection Annotator ────────────────────────────────────────────────────
def annotate_image(img_bgr: np.ndarray, detections: list) -> np.ndarray:
    """Draw 2px class-colored bounding boxes with 'class confidence' labels."""
    annotated = img_bgr.copy()
    h, w = annotated.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cls_name = det["class_name"]
        conf = det["confidence"]

        color_info = CLASS_COLORS.get(cls_name, {"bgr": (235, 99, 37)})
        box_bgr = color_info["bgr"]

        # Clean 2px solid bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_bgr, 2, cv2.LINE_AA)

        # Standard label tag: "car 0.91"
        label_text = f"{cls_name} {conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.42
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        # Tag positioning
        if y1 - th - 6 >= 0:
            py1 = y1 - th - 6
            py2 = y1
            text_y = y1 - 4
        else:
            py1 = y1
            py2 = y1 + th + 6
            text_y = y1 + th + 2

        px1 = x1
        px2 = min(x1 + tw + 8, w - 1)

        # Solid pill background
        cv2.rectangle(annotated, (px1, py1), (px2, py2), box_bgr, -1)

        # Luminance-based text contrast (black on light colors, white on dark colors)
        lum = 0.299 * box_bgr[2] + 0.587 * box_bgr[1] + 0.114 * box_bgr[0]
        text_color = (15, 23, 42) if lum > 140 else (255, 255, 255)

        cv2.putText(annotated, label_text, (px1 + 4, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)

    return annotated

# ── Image Utilities ────────────────────────────────────────────────────────
def cv2_to_base64(img_bgr: np.ndarray, quality: int = 90) -> str:
    ret, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ret:
        raise ValueError("Image encoding failed")
    return f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"

def read_image_from_request():
    if "file" in request.files:
        file = request.files["file"]
        if file.filename == "":
            raise ValueError("No file uploaded")
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img, file.filename

    data = request.get_json(silent=True) or request.form
    if data:
        if "sample_name" in data and data["sample_name"]:
            sample_path = DATASET_IMG_DIR / data["sample_name"]
            if not sample_path.exists():
                raise FileNotFoundError(f"Frame {data['sample_name']} not found")
            return cv2.imread(str(sample_path)), data["sample_name"]

        if "image_b64" in data and data["image_b64"]:
            b64_str = data["image_b64"]
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            file_bytes = np.frombuffer(base64.b64decode(b64_str), np.uint8)
            return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR), "live_camera_frame.jpg"

    raise ValueError("No image payload detected")

# ── Synthetic Weather Models ───────────────────────────────────────────────
def apply_synthetic_fog(img: np.ndarray, intensity: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    y_coords = np.linspace(1.0, 0.45, h).reshape(h, 1)
    depth = np.tile(y_coords, (1, w))
    beta = 0.9 * max(0.05, min(intensity, 1.0))
    transmission = np.clip(np.exp(-beta * depth), 0.15, 1.0)[:, :, np.newaxis]
    A = 225.0
    foggy = img.astype(np.float32) * transmission + A * (1.0 - transmission)
    ksize = int(3 + int(intensity * 4)) * 2 + 1
    return np.clip(cv2.GaussianBlur(foggy, (ksize, ksize), 0), 0, 255).astype(np.uint8)

def apply_synthetic_rain(img: np.ndarray, intensity: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    streak_mask = np.zeros((h, w), dtype=np.uint8)
    for _ in range(int(intensity * 1400)):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        cv2.line(streak_mask, (x, y), (x - 4, y + random.randint(14, 30)), 210, 1)
    streak_blur = cv2.blur(streak_mask, (3, 7))
    rainy = img.astype(np.float32) * (1.0 - 0.18 * intensity)
    for c in range(3):
        rainy[:, :, c] += streak_blur * 0.85
    return np.clip(rainy, 0, 255).astype(np.uint8)

def apply_synthetic_snow(img: np.ndarray, intensity: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    snow_layer = np.zeros((h, w, 3), dtype=np.float32)
    for _ in range(int(intensity * 1800)):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        rad = random.choice([1, 1, 2, 2, 3])
        lum = random.randint(190, 255)
        cv2.circle(snow_layer, (x, y), rad, (lum, lum, lum), -1)
    snow_blur = cv2.GaussianBlur(snow_layer, (3, 3), 0)
    snowy = img.astype(np.float32) * (1.0 - 0.22 * intensity) + (0.22 * intensity * 245) + snow_blur
    return np.clip(snowy, 0, 255).astype(np.uint8)

def apply_synthetic_sand(img: np.ndarray, intensity: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    sand_tint = np.zeros((h, w, 3), dtype=np.float32)
    sand_tint[:, :, 0] = 55.0
    sand_tint[:, :, 1] = 165.0
    sand_tint[:, :, 2] = 215.0
    alpha = 0.50 * intensity
    sand_img = img.astype(np.float32) * (1.0 - alpha) + sand_tint * alpha + np.random.normal(0, 12 * intensity, (h, w, 3))
    return np.clip(sand_img, 0, 255).astype(np.uint8)

# ── API Routes ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status", methods=["GET"])
def get_status():
    import torch
    import ultralytics
    return jsonify({
        "status": "online",
        "system_name": "Cross-Weather Object Detection Studio",
        "author": "Himanshu Leel",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "CUDA High-Performance GPU" if torch.cuda.is_available() else "Host CPU Engine (AVX2 Optimized)",
        "ultralytics_version": ultralytics.__version__,
        "models": {k: {"name": v["name"], "desc": v["desc"], "tag": v["tag"], "weather": v["weather"], "exists": v["path"].exists()} for k, v in MODEL_REGISTRY.items()},
        "classes": CLASS_NAMES,
        "class_colors": {k: v["hex"] for k, v in CLASS_COLORS.items()}
    })

@app.route("/api/clips", methods=["GET"])
def get_driving_clips():
    """Return all available driving video sequences."""
    return jsonify({
        "total_sequences": len(DRIVING_CLIPS),
        "sequences": DRIVING_CLIPS
    })

@app.route("/api/clip-frames/<seq_id>", methods=["GET"])
def get_clip_frames(seq_id):
    """Return list of sorted image filenames for a specific driving clip."""
    if seq_id in DRIVING_CLIPS:
        return jsonify({
            "sequence_id": seq_id,
            "frames": DRIVING_CLIPS[seq_id]["frames"],
            "total_frames": len(DRIVING_CLIPS[seq_id]["frames"])
        })
    return jsonify({"error": f"Sequence {seq_id} not found"}), 404

@app.route("/api/samples", methods=["GET"])
def get_samples():
    samples = {"fog": [], "rain": [], "sand": [], "snow": []}
    if DATASET_IMG_DIR.exists():
        for f in sorted(DATASET_IMG_DIR.glob("*.*")):
            name = f.name.lower()
            for w in samples.keys():
                if name.startswith(w + "_"):
                    samples[w].append({
                        "name": f.name,
                        "weather": w,
                        "url": f"/api/sample-image/{f.name}"
                    })
                    break
    return jsonify({
        "total_images": sum(len(v) for v in samples.values()),
        "categories": {w: imgs[:25] for w, imgs in samples.items()}
    })

@app.route("/api/sample-image/<path:filename>", methods=["GET"])
def serve_sample_image(filename):
    return send_from_directory(str(DATASET_IMG_DIR), filename)

@app.route("/api/detect", methods=["POST"])
def detect_objects():
    t_start = time.time()
    try:
        img_bgr, filename = read_image_from_request()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    model_name = request.form.get("model", request.json.get("model", "baseline_mixed") if request.is_json else "baseline_mixed")
    conf_thresh = float(request.form.get("conf", request.json.get("conf", 0.25) if request.is_json else 0.25))
    iou_thresh = float(request.form.get("iou", request.json.get("iou", 0.45) if request.is_json else 0.45))
    allowed_classes = request.form.getlist("classes") or (request.json.get("classes") if request.is_json else None)

    # Check cache for static / sequence images
    cache_key = f"{model_name}:{filename}:{conf_thresh}:{iou_thresh}"
    if filename not in ["live_camera_frame.jpg", "custom_upload.jpg"] and "file" not in request.files:
        if cache_key in INFERENCE_CACHE:
            cached_data = dict(INFERENCE_CACHE[cache_key])
            cached_data["cached"] = True
            return jsonify(cached_data)

    try:
        model = get_yolo_model(model_name)
    except Exception as e:
        return jsonify({"error": f"Failed to load weights: {str(e)}"}), 500

    h, w = img_bgr.shape[:2]
    t_infer_start = time.time()
    results = model(img_bgr, conf=conf_thresh, iou=iou_thresh, verbose=False)
    infer_time_ms = round((time.time() - t_infer_start) * 1000, 1)

    detections = []
    class_counts = {c: 0 for c in CLASS_NAMES}

    if results and len(results) > 0 and results[0].boxes is not None:
        boxes = results[0].boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"

            if allowed_classes and cls_name not in allowed_classes:
                continue

            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

            det_obj = {
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "box_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                "class_id": cls_id,
                "class_name": cls_name,
                "confidence": round(conf, 3),
                "color": CLASS_COLORS.get(cls_name, {}).get("hex", "#3b82f6")
            }

            detections.append(det_obj)

    annotated_bgr = annotate_image(img_bgr, detections)
    annotated_b64 = cv2_to_base64(annotated_bgr)
    raw_b64 = cv2_to_base64(img_bgr)

    # Weather Classification score (based on filename or pixel variance)
    weather_type = "Clear / Neutral"
    for w_prefix in ["snow", "fog", "rain", "sand"]:
        if filename.lower().startswith(w_prefix):
            weather_type = w_prefix.upper()
            break

    total_time_ms = round((time.time() - t_start) * 1000, 1)

    out_payload = {
        "filename": filename,
        "width": w,
        "height": h,
        "model": model_name,
        "model_display": MODEL_REGISTRY.get(model_name, {}).get("name", model_name),
        "model_tag": MODEL_REGISTRY.get(model_name, {}).get("tag", "Standard"),
        "inference_time_ms": infer_time_ms,
        "fps_estimate": round(1000.0 / max(infer_time_ms, 1.0), 1),
        "total_time_ms": total_time_ms,
        "total_detections": len(detections),
        "class_counts": class_counts,
        "weather_condition": weather_type,
        "detections": detections,
        "annotated_image": annotated_b64,
        "raw_image": raw_b64
    }

    if filename not in ["live_camera_frame.jpg", "custom_upload.jpg"] and "file" not in request.files:
        INFERENCE_CACHE[cache_key] = out_payload

    return jsonify(out_payload)

@app.route("/api/compare", methods=["POST"])
def compare_models():
    """Run dual inference for A/B scientific benchmarking."""
    try:
        img_bgr, filename = read_image_from_request()
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    data = request.get_json(silent=True) or request.form
    model_a_name = data.get("model_a", "lowo_snow")
    model_b_name = data.get("model_b", "lowo_snow_aug")
    conf_thresh = float(data.get("conf", 0.25))
    iou_thresh = float(data.get("iou", 0.45))

    compare_cache_key = f"comp:{model_a_name}:{model_b_name}:{filename}:{conf_thresh}:{iou_thresh}"
    if compare_cache_key in INFERENCE_CACHE:
        return jsonify(INFERENCE_CACHE[compare_cache_key])

    model_a = get_yolo_model(model_a_name)
    model_b = get_yolo_model(model_b_name)

    h, w = img_bgr.shape[:2]

    # Model A
    t0 = time.time()
    res_a = model_a(img_bgr, conf=conf_thresh, iou=iou_thresh, verbose=False)
    time_a = round((time.time() - t0) * 1000, 1)

    # Model B
    t0 = time.time()
    res_b = model_b(img_bgr, conf=conf_thresh, iou=iou_thresh, verbose=False)
    time_b = round((time.time() - t0) * 1000, 1)

    def parse_boxes(results):
        dets = []
        counts = {c: 0 for c in CLASS_NAMES}
        if results and len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                counts[cls_name] = counts.get(cls_name, 0) + 1
                det_obj = {
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "box_norm": [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)],
                    "class_name": cls_name,
                    "confidence": round(conf, 3),
                    "color": CLASS_COLORS.get(cls_name, {}).get("hex", "#3b82f6")
                }
                dets.append(det_obj)
        return dets, counts

    dets_a, counts_a = parse_boxes(res_a)
    dets_b, counts_b = parse_boxes(res_b)

    img_a_hud = annotate_image(img_bgr, dets_a)
    img_b_hud = annotate_image(img_bgr, dets_b)

    payload = {
        "filename": filename,
        "width": w,
        "height": h,
        "raw_image": cv2_to_base64(img_bgr),
        "model_a": {
            "key": model_a_name,
            "display": MODEL_REGISTRY.get(model_a_name, {}).get("name", model_a_name),
            "tag": MODEL_REGISTRY.get(model_a_name, {}).get("tag", ""),
            "inference_time_ms": time_a,
            "latency_ms": time_a,
            "total_detections": len(dets_a),
            "class_counts": counts_a,
            "detections": dets_a,
            "annotated_image": cv2_to_base64(img_a_hud)
        },
        "model_b": {
            "key": model_b_name,
            "display": MODEL_REGISTRY.get(model_b_name, {}).get("name", model_b_name),
            "tag": MODEL_REGISTRY.get(model_b_name, {}).get("tag", ""),
            "inference_time_ms": time_b,
            "latency_ms": time_b,
            "total_detections": len(dets_b),
            "class_counts": counts_b,
            "detections": dets_b,
            "annotated_image": cv2_to_base64(img_b_hud)
        },
        "delta_detections": len(dets_b) - len(dets_a),
        "recovery_percentage": round(((len(dets_b) - len(dets_a)) / max(len(dets_a), 1)) * 100, 1)
    }
    INFERENCE_CACHE[compare_cache_key] = payload
    return jsonify(payload)

@app.route("/api/synthetic-weather", methods=["POST"])
@app.route("/api/simulate-weather", methods=["POST"])
def simulate_weather():
    data = request.get_json(silent=True) or request.form
    weather_type = data.get("weather_type", data.get("weather", "fog")).lower()
    intensity = float(data.get("severity", data.get("intensity", 0.6)))
    model_name = data.get("model", "baseline_mixed")
    sample_name = data.get("sample_name", "snow_snow_storm-001.jpg")

    # Load image
    sample_path = DATASET_IMG_DIR / sample_name
    if not sample_path.exists():
        return jsonify({"error": f"Sample {sample_name} not found"}), 404
    img_bgr = cv2.imread(str(sample_path))
    if img_bgr is None:
        return jsonify({"error": "Failed to read image"}), 500

    # Apply weather degradation
    if weather_type == "fog":
        degraded = apply_synthetic_fog(img_bgr, intensity)
    elif weather_type == "rain":
        degraded = apply_synthetic_rain(img_bgr, intensity)
    elif weather_type == "snow":
        degraded = apply_synthetic_snow(img_bgr, intensity)
    elif weather_type == "sand":
        degraded = apply_synthetic_sand(img_bgr, intensity)
    else:
        degraded = img_bgr.copy()

    # Run detection on both clean and degraded
    try:
        model = get_yolo_model(model_name)
    except Exception as e:
        return jsonify({"error": f"Model load failed: {str(e)}"}), 500

    h, w = img_bgr.shape[:2]
    res_clean = model(img_bgr, conf=0.25, iou=0.45, verbose=False)
    res_degraded = model(degraded, conf=0.25, iou=0.45, verbose=False)

    clean_count = len(res_clean[0].boxes) if res_clean and res_clean[0].boxes is not None else 0
    degraded_count = len(res_degraded[0].boxes) if res_degraded and res_degraded[0].boxes is not None else 0
    retention = round((degraded_count / max(clean_count, 1)) * 100, 1)

    # Annotate degraded image
    dets = []
    if res_degraded and res_degraded[0].boxes is not None:
        for box in res_degraded[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
            dets.append({
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "class_name": cls_name,
                "confidence": round(conf, 3)
            })
    annotated = annotate_image(degraded, dets)

    return jsonify({
        "weather": weather_type,
        "intensity": intensity,
        "clean_detections": clean_count,
        "degraded_detections": degraded_count,
        "retention_rate_pct": retention,
        "annotated_image": cv2_to_base64(annotated),
        "raw_image": cv2_to_base64(img_bgr)
    })

@app.route("/api/experiments", methods=["GET"])
def get_experiments():
    if not RESULTS_CSV.exists():
        return jsonify({"error": "results.csv not found"}), 404

    experiments = []
    with open(RESULTS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            experiments.append({
                "experiment": row["experiment"],
                "val_mAP50": float(row["val_mAP50"]),
                "test_mAP50": float(row["test_mAP50"]),
                "test_mAP50_95": float(row["test_mAP50_95"])
            })

    baseline = next((e for e in experiments if e["experiment"] == "baseline_mixed"), None)
    baseline_test = baseline["test_mAP50"] if baseline else 0.5852

    comparison = {}
    for weather in ["fog", "rain", "sand", "snow"]:
        lowo = next((e for e in experiments if e["experiment"] == f"lowo_{weather}"), None)
        lowo_aug = next((e for e in experiments if e["experiment"] == f"lowo_{weather}_aug"), None)
        
        lowo_val = lowo["test_mAP50"] if lowo else 0.0
        aug_val = lowo_aug["test_mAP50"] if lowo_aug else 0.0
        gap = lowo_val - baseline_test
        recovery = aug_val - lowo_val

        comparison[weather] = {
            "baseline_mAP50": baseline_test,
            "lowo_mAP50": lowo_val,
            "lowo_aug_mAP50": aug_val,
            "domain_gap": round(gap, 4),
            "domain_gap_pct": round((gap / baseline_test) * 100, 1),
            "recovery_gain": round(recovery, 4),
            "recovery_gain_pct": round((recovery / lowo_val) * 100, 1) if lowo_val > 0 else 0
        }

    return jsonify({
        "experiments": experiments,
        "baseline_mAP50": baseline_test,
        "comparison": comparison
    })

@app.route("/api/artifacts/<exp_name>/<filename>", methods=["GET"])
def get_artifact(exp_name, filename):
    exp_dir = OUTPUTS_DIR / exp_name
    if not exp_dir.exists():
        return jsonify({"error": f"Experiment {exp_name} not found"}), 404
    return send_from_directory(str(exp_dir), filename)

# ── Main Entrypoint ────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 70)
    print("  CROSS-WEATHER OBJECT DETECTION STUDIO")
    print("  Author: Himanshu Leel")
    print(f"  Project Root: {PROJECT_ROOT}")
    print(f"  Active Driving Video Clips Discovered: {len(DRIVING_CLIPS)}")
    print("=" * 70)

    try:
        get_yolo_model("baseline_mixed")
        print("  ✓ Preloaded baseline_mixed weights")
    except Exception as e:
        print(f"  [WARN] Preload failed: {e}")

    print("\n  >>> Open the UI at: http://127.0.0.1:5000 <<<\n")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
