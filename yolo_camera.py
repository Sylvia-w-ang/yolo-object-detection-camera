"""
Real-time object detection from your webcam using YOLO.

Spots and labels every object it recognizes (80 COCO classes: person, car,
dog, cup, phone, laptop, chair, bottle, book, ...), draws boxes around them,
and shows a live count of each object type on screen.

Real-time design:
  * A background thread reads the camera nonstop and keeps only the newest
    frame. YOLO always works on what is in front of the camera *now*, never
    on a backlog of old frames, so the picture doesn't drift behind reality.
  * Uses an NVIDIA GPU (with half precision) or Apple Silicon automatically
    when available, and warms the model up before the first frame.

Usage:
    python yolo_camera.py                     # default webcam, small model
    python yolo_camera.py --model yolo11m.pt  # bigger = more accurate, slower
    python yolo_camera.py --camera 1          # use a second camera
    python yolo_camera.py --source video.mp4  # run on a video file instead
    python yolo_camera.py --imgsz 320         # faster on slow computers
    python yolo_camera.py --conf 0.4          # only show confident detections

Keys while running:
    q / Esc  quit
    s        save a screenshot
    +/-      raise / lower the confidence threshold
"""

import argparse
import os
import threading
import time
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser(description="Real-time YOLO object detection")
    p.add_argument("--model", default="yolo11s.pt",
                   help="YOLO weights: yolo11n/s/m/l/x.pt (downloaded automatically)")
    p.add_argument("--camera", type=int, default=0, help="webcam index")
    p.add_argument("--source", default=None, help="video file or stream URL (overrides --camera)")
    p.add_argument("--conf", type=float, default=0.35, help="confidence threshold 0-1")
    p.add_argument("--imgsz", type=int, default=640,
                   help="inference size; 320 or 480 is faster on a CPU")
    p.add_argument("--width", type=int, default=1280, help="requested camera width")
    p.add_argument("--height", type=int, default=720, help="requested camera height")
    p.add_argument("--device", default=None,
                   help="'cpu', '0' (NVIDIA GPU) or 'mps' (Apple). Picked automatically if empty")
    return p.parse_args()


def pick_device(requested):
    """Use the fastest hardware available unless the user chose one."""
    if requested:
        return requested
    try:
        import torch
        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class LatestFrameReader:
    """Reads frames in a background thread and keeps only the most recent one.

    Without this, OpenCV buffers frames whenever detection is slower than the
    camera, and the display falls further and further behind real time.
    """

    def __init__(self, source, width, height):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise SystemExit(f"Could not open camera/source: {source!r}. "
                             "Try --camera 1, or check camera permissions.")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some backends; the thread covers it
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # A video file must be played at its own speed, not as fast as it can be decoded
        self.is_file = isinstance(source, str) and os.path.isfile(source)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frame_delay = 1.0 / fps if self.is_file and fps and fps > 0 else 0.0

        self.frame = None
        self.frame_id = 0
        self.running = True
        self.lock = threading.Lock()
        self.new_frame = threading.Condition(self.lock)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            start = time.time()
            ok, frame = self.cap.read()
            with self.lock:
                if not ok:
                    self.running = False
                else:
                    self.frame = frame
                    self.frame_id += 1
                self.new_frame.notify_all()
            if self.frame_delay:
                time.sleep(max(0.0, self.frame_delay - (time.time() - start)))

    def read(self, last_id):
        """Wait for a frame newer than last_id; return (frame_id, frame) or (None, None) at the end."""
        with self.lock:
            while self.running and self.frame_id == last_id:
                self.new_frame.wait(timeout=1.0)
            if self.frame_id == last_id:
                return None, None
            return self.frame_id, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def draw_summary(frame, counts, fps, infer_ms, conf):
    """Draw a panel listing each detected object type and how many there are."""
    lines = [f"FPS: {fps:.1f}   detect: {infer_ms:.0f} ms   conf >= {conf:.2f}",
             f"Objects: {sum(counts.values())}"]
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
    device = pick_device(args.device)
    half = device not in ("cpu", "mps")  # half precision is a big speed-up on NVIDIA GPUs

    model = YOLO(args.model)  # downloads weights on first run
    print(f"Loaded {args.model} on device '{device}' — it can recognize "
          f"{len(model.names)} object types:")
    print(", ".join(model.names.values()))

    # Warm-up: the first inference is slow (setup, memory allocation), so do it before going live
    model(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8),
          imgsz=args.imgsz, device=device, half=half, verbose=False)

    source = args.source if args.source else args.camera
    reader = LatestFrameReader(source, args.width, args.height)

    conf = args.conf
    fps = 0.0
    prev = time.time()
    last_id = 0
    window = "YOLO Object Detection (q to quit)"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while True:
            last_id, frame = reader.read(last_id)
            if frame is None:
                print("No more frames / camera disconnected.")
                break

            t0 = time.time()
            results = model(frame, conf=conf, imgsz=args.imgsz, device=device,
                            half=half, agnostic_nms=True, verbose=False)[0]  # one label per object
            infer_ms = (time.time() - t0) * 1000

            annotated = results.plot()
            counts = Counter(model.names[int(c)] for c in results.boxes.cls)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))  # smoothed
            prev = now
            draw_summary(annotated, counts, fps, infer_ms, conf)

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
            # Closing the window with its X button also quits
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
