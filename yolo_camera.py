"""
Real-time object detection from your webcam using YOLO.

Spots and labels every object it recognizes (80 COCO classes: person, car,
dog, cup, phone, laptop, chair, bottle, book, ...), draws boxes around them,
and shows a live count of each object type on screen.

Usage:
    python yolo_camera.py                     # default webcam, nano model
    python yolo_camera.py --model yolo11s.pt  # bigger = more accurate, slower
    python yolo_camera.py --camera 1          # use a second camera
    python yolo_camera.py --source video.mp4  # run on a video file instead
    python yolo_camera.py --conf 0.4          # only show confident detections

Keys while running:
    q / Esc  quit
    s        save a screenshot
    +/-      raise / lower the confidence threshold
"""

import argparse
import time
from collections import Counter

import cv2
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Live YOLO object detection")
    p.add_argument("--model", default="yolo11n.pt",
                   help="YOLO weights: yolo11n/s/m/l/x.pt (downloaded automatically)")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--source", default=None, help="video file or stream URL (overrides --camera)")
    p.add_argument("--conf", type=float, default=0.35, help="confidence threshold 0-1")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--device", default=None, help="'cpu', '0' (GPU), 'mps' (Apple). Auto if empty")
    return p.parse_args()


def draw_summary(frame, counts, fps, conf):
    """Draw a panel listing each detected object type and how many there are."""
    lines = [f"FPS: {fps:.1f}   conf >= {conf:.2f}", f"Objects: {sum(counts.values())}"]
    lines += [f"  {name}: {n}" for name, n in counts.most_common()]

    pad, line_h = 8, 22
    width = max(cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for l in lines) + 2 * pad
    height = line_h * len(lines) + pad

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (pad, pad + 14 + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    args = parse_args()
    model = YOLO(args.model)  # downloads weights on first run
    print(f"Loaded {args.model} — it can recognize {len(model.names)} object types:")
    print(", ".join(model.names.values()))

    source = args.source if args.source else args.camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera/source: {source!r}. "
                         "Try --camera 1, or check camera permissions.")

    conf = args.conf
    prev = time.time()
    fps = 0.0
    window = "YOLO Object Detection (q to quit)"

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No more frames / camera disconnected.")
            break

        results = model(frame, conf=conf, imgsz=args.imgsz, device=args.device, verbose=False)[0]

        # Boxes + labels drawn by ultralytics, then our summary panel on top
        annotated = results.plot()
        counts = Counter(model.names[int(c)] for c in results.boxes.cls)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))  # smoothed
        prev = now
        draw_summary(annotated, counts, fps, conf)

        cv2.imshow(window, annotated)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            name = f"detection_{int(now)}.jpg"
            cv2.imwrite(name, annotated)
            print(f"Saved {name}")
        elif key in (ord("+"), ord("=")):
            conf = min(conf + 0.05, 0.95)
        elif key in (ord("-"), ord("_")):
            conf = max(conf - 0.05, 0.05)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
