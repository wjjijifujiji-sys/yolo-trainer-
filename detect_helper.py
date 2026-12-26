"""Detection helper - runs via system Python subprocess."""

import sys
import os
import json
from datetime import datetime
import cv2

#唧唧复唧唧著
def detect_image(model_path, image_path, output_dir, conf, iou):
    """Detect objects in a single image."""
    from ultralytics import YOLO
    from PIL import Image
    import tempfile

    model = YOLO(model_path)
    results = model.predict(source=image_path, conf=conf, iou=iou, verbose=False)

    all_dets = []
    annotated_img = None
    for r in results:
        img = r.plot()
        annotated_img = img
        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = r.names[cls_id]
                conf_val = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                all_dets.append({
                    "class": cls_name, "confidence": conf_val,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })

    # Save annotated image
    if annotated_img is not None:
        # r.plot() returns BGR, save directly
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_path = os.path.join(output_dir, f"detected_{ts}.jpg")
            cv2.imwrite(out_path, annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        # Also save to temp dir for preview
        temp_dir = os.path.join(tempfile.gettempdir(), "yolo_detect_output")
        os.makedirs(temp_dir, exist_ok=True)
        temp_path = os.path.join(temp_dir, "_detected.jpg")
        cv2.imwrite(temp_path, annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Output JSON
    print(f"JSON:{json.dumps(all_dets)}", flush=True)
    return all_dets


def detect_video(model_path, video_path, output_dir, conf, iou):
    """Detect objects in video, output annotated frames."""
    from ultralytics import YOLO
    from PIL import Image
    import base64

    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    last_frame_path = None
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"detected_{ts}.mp4")
        last_frame_path = os.path.join(output_dir, "_last_frame.jpg")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    all_dets = []
    frame_idx = 0
    last_img = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=conf, iou=iou, verbose=False)
        img = frame
        for r in results:
            img = r.plot()
            last_img = img
            if r.boxes is not None:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    cls_name = r.names[cls_id]
                    conf_val = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    all_dets.append({
                        "frame": frame_idx, "class": cls_name, "confidence": conf_val,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    })
            if writer:
                writer.write(img)

        # Output frame as base64 for real-time preview (smaller size for speed)
        _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 50])
        frame_b64 = base64.b64encode(buf).decode('utf-8')
        print(f"FRAME:{frame_idx}:{total_frames}:{frame_b64}", flush=True)
        frame_idx += 1

    cap.release()
    if writer:
        writer.release()

    # Save last frame
    if last_img is not None and last_frame_path:
        cv2.imwrite(last_frame_path, last_img, [cv2.IMWRITE_JPEG_QUALITY, 80])

    # Output detections as JSON
    print(f"JSON:{json.dumps(all_dets)}", flush=True)
    return all_dets


if __name__ == "__main__":
    import tempfile
    try:
        try:
            from utils.cjk_font import ensure_cjk_font
            ensure_cjk_font()
        except Exception:
            pass
        # Support both argv and config file
        if len(sys.argv) > 1 and sys.argv[1].endswith('.json'):
            with open(sys.argv[1], 'r', encoding='utf-8') as f:
                cfg = json.load(f)
            action = cfg.get("action", "")
            model_path = cfg.get("model", "")
            source = cfg.get("source", "")
            output_dir = cfg.get("output_dir", "")
            conf = cfg.get("conf", 0.25)
            iou = cfg.get("iou", 0.45)
        else:
            action = sys.argv[1] if len(sys.argv) > 1 else ""
            model_path = sys.argv[2] if len(sys.argv) > 2 else ""
            source = sys.argv[3] if len(sys.argv) > 3 else ""
            output_dir = sys.argv[4] if len(sys.argv) > 4 else ""
            conf = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
            iou = float(sys.argv[6]) if len(sys.argv) > 6 else 0.45

        print(f"DEBUG: action={action}, model={model_path}, source={source}", file=sys.stderr)
        print(f"DEBUG: output_dir={output_dir}", file=sys.stderr)

        if str(model_path).lower().endswith(".onnx"):
            # Skip ultralytics' auto pip-install of onnxruntime-gpu on CUDA machines when
            # loading .onnx; skip that auto-install (provider selection still works).
            os.environ["ULTRALYTICS_SKIP_REQUIREMENTS_CHECKS"] = "1"
            from utils.onnx_env import prepare_onnx_env
            prepare_onnx_env(model_path)

#唧唧复唧唧著
        if action == "image":
            detect_image(model_path, source, output_dir, conf, iou)
        elif action == "video":
            detect_video(model_path, source, output_dir, conf, iou)
        else:
            raise ValueError(f"Unknown action {action}")
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
