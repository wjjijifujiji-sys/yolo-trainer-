"""Training helper - runs via system Python subprocess."""

import sys
import os
import json

#唧唧复唧唧著
def main():
    if len(sys.argv) < 2:
        print("Usage: py train_helper.py <config.json>")
        return

    with open(sys.argv[1], 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    dataset_dir = cfg["dataset"]
    model = cfg["model"]
    epochs = cfg["epochs"]
    batch = cfg["batch"]
    imgsz = cfg["imgsz"]
    device = cfg["device"]
    project = cfg["project"]
    name = cfg.get("name", "run")
    hyper = cfg.get("hyper", {})
    if os.name == "nt":
        # Windows 下多进程 DataLoader 会重复加载 PyTorch/CUDA DLL，易触发 WinError 1455 / 1114 / OOM
        hyper["workers"] = 0

    try:
        from ultralytics import YOLO

        if cfg.get("resume"):
            print(f"Resuming training from: {cfg['resume']}", flush=True)
            yolo = YOLO(cfg["resume"])
            results = yolo.train(
                resume=True,
                data=cfg.get("yaml", ""),
                project=project,
                name=name,
                exist_ok=True,
                verbose=True,
                workers=0 if os.name == "nt" else hyper.get("workers", 0),
            )
        else:
            print(f"Loading model: {model}", flush=True)
            yolo = YOLO(model)

            print(f"Training started...", flush=True)
            results = yolo.train(
                data=cfg.get("yaml", ""),
                epochs=epochs,
                batch=batch,
                imgsz=imgsz,
                device=device,
                project=project,
                name=name,
                exist_ok=True,
                verbose=True,
                **hyper,
            )

        best = os.path.join(project, name, "weights", "best.pt")
        print("JSON:" + json.dumps({"status": "done", "best": best}, ensure_ascii=False), flush=True)

    except Exception as e:
        print("JSON:" + json.dumps({"status": "error", "msg": str(e)}, ensure_ascii=False), flush=True)

#唧唧复唧唧著
if __name__ == "__main__":
    main()
