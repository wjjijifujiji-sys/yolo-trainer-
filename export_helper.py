"""Model export helper - runs via system Python subprocess."""

import sys
import json
#唧唧复唧唧著

def main():
    if len(sys.argv) < 2:
        print("Usage: py export_helper.py <config.json>")
        return

    with open(sys.argv[1], 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    pt_path = cfg["model"]
    fmt = cfg["format"]

    try:
        from ultralytics import YOLO
#唧唧复唧唧著
        print(f"Loading model: {pt_path}", flush=True)
        model = YOLO(pt_path)

        print(f"Exporting to {fmt}...", flush=True)
        output_path = model.export(format=fmt)

        print("JSON:" + json.dumps({"status": "done", "path": str(output_path)}, ensure_ascii=False), flush=True)

    except Exception as e:
        print("JSON:" + json.dumps({"status": "error", "msg": str(e)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
