"""Detection server - stays alive, receives frames via stdin, outputs results via stdout."""

import sys
from contextlib import redirect_stdout
import os
import json
import cv2
import numpy as np


def main():
    # The UI reads one JSON line per request. Route library output (including
    # Ultralytics' lazy ONNX initialization) away from the protocol stream.
    output = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(output)


def serve(output):
    def reply(message):
        print(json.dumps(message), file=output, flush=True)

    try:
        from utils.cjk_font import ensure_cjk_font
        ensure_cjk_font()
    except Exception:
        pass

    model = None
    model_path = None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            cmd = json.loads(line)
        except Exception:
            continue

        action = cmd.get("action", "")
        req_id = cmd.get("id", "")

        if action == "load":
            from ultralytics import YOLO
            model_path = cmd["model"]
            if str(model_path).lower().endswith(".onnx"):
                # Skip ultralytics' auto pip-install of onnxruntime-gpu (can hang offline)
                # and expose torch's bundled CUDA DLLs so the CUDA EP can initialize.
                from utils.onnx_env import prepare_onnx_env
                prepare_onnx_env(model_path)
            model = YOLO(model_path)
            reply({"status": "ok", "model": model_path, "id": req_id})

        elif action == "detect" and model is not None:
            import base64
            frame_b64 = cmd["frame"]
            frame_bytes = base64.b64decode(frame_b64)
            nparr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if frame is None:
                reply({"status": "error", "msg": "invalid frame", "id": req_id})
                continue

            conf = cmd.get("conf", 0.25)
            iou = cmd.get("iou", 0.45)
            save_path = cmd.get("save_path", "")

            results = model.predict(source=frame, conf=conf, iou=iou, verbose=False)

            dets = []
            img = frame
            for r in results:
                img = r.plot()
                if r.boxes is not None:
                    for box in r.boxes:
                        cls_id = int(box.cls[0])
                        cls_name = r.names[cls_id]
                        conf_val = float(box.conf[0])
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        dets.append({
                            "class": cls_name, "confidence": conf_val,
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        })

            if save_path:
                parent = os.path.dirname(save_path)
                if parent:
                    os.makedirs(parent, exist_ok=True)
                # DeepSeek-tuned color path: plot() treated as RGB for disk save
                cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

            # Encode annotated frame as base64 (same channel order as the old working build)
            _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_b64_out = base64.b64encode(buf).decode('utf-8')

            reply({
                "status": "ok",
                "id": req_id,
                "detections": dets,
                "frame": frame_b64_out,
            })

        elif action == "detect" and model is None:
            reply({"status": "error", "msg": "model not loaded", "id": req_id})

        elif action == "quit":
            break

        else:
            reply({
                "status": "error",
                "msg": f"unknown action {action}",
                "id": req_id,
            })


if __name__ == "__main__":
    main()
