"""Local inference worker. One model per process, JSON lines on stdin/stdout."""
import base64
import json
import os
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np


def read_image(path):
    # Match QPixmap's raw pixel coordinates, including files with EXIF orientation.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


class Engine:
    def __init__(self, mode):
        import torch

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.key = None
        self.mode = mode
        if mode == "sam":
            from ultralytics.models.sam import SAM2Predictor

            self.model = SAM2Predictor(overrides=dict(
                model="sam2.1_t.pt", task="segment", mode="predict", imgsz=1024,
                device=self.device, verbose=False, save=False,
            ))
        else:
            from ultralytics import YOLOE

            self.model = YOLOE("yoloe-26n-seg.pt")

    def predict(self, job):
        path = Path(job["path"])
        if self.mode == "sam":
            return self.segment(path, job)
        image = read_image(path)
        options = dict(device=self.device, conf=job["conf"], verbose=False, save=False)
        if self.mode == "text":
            prompt = job["text"]
            if prompt != self.key:
                self.model.set_classes([prompt], self.model.get_text_pe([prompt]))
                self.key = prompt
        else:
            ref = Path(job["reference"])
            key = (ref, ref.stat().st_mtime_ns, job["box"])
            if self.key != key:
                options.update(
                    refer_image=image if ref == path else read_image(ref),
                    visual_prompts={"bboxes": np.array([job["box"]], dtype=np.float32),
                                    "cls": np.array([0], dtype=np.int32)},
                )
        result = self.model.predict(image, **options)[0]
        if self.mode == "example":
            self.key = key
        return {"boxes": result.boxes.xyxy.cpu().tolist()}

    def segment(self, path, job):
        key = (path, path.stat().st_mtime_ns)
        if self.key != key:
            self.key = None
            image = read_image(path)
            self.model.set_image(image)
            self.shape = image.shape[:2]
            self.key = key
        points = job["points"]
        box = job["box"]
        masks, _ = self.model.inference_features(
            self.model.features, self.shape,
            bboxes=[box] if box else None,
            points=[[p[:2] for p in points]] if points else None,
            labels=[[p[2] for p in points]] if points else None,
        )
        if masks is None or not len(masks):
            return {"boxes": []}
        mask = masks[0].cpu().numpy().astype(np.uint8)
        x, y, w, h = cv2.boundingRect(mask)
        if not w or not h:
            return {"boxes": []}
        # Only transfer the cropped translucent preview, never the original image.
        rgba = mask[y:y+h, x:x+w, None] * np.array([248, 189, 56, 85], np.uint8)
        png = cv2.imencode(".png", rgba)[1]
        return {"boxes": [[x, y, x+w, y+h]], "mask": base64.b64encode(png).decode("ascii")}


def main():
    output, sys.stdout = sys.stdout, sys.stderr
    os.environ["YOLO_AUTOINSTALL"] = "false"
    engine = None
    for line in sys.stdin:
        try:
            job = json.loads(line)
            if engine is None:
                engine = Engine(job["mode"])
            result = engine.predict(job)
            result["device"] = engine.device
        except Exception as exc:
            traceback.print_exc()
            result = {"error": f"{type(exc).__name__}: {exc}"}
            engine = None
        print(json.dumps(result), file=output, flush=True)


if __name__ == "__main__":
    main()
