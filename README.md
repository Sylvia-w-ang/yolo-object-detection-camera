# yolo-object-detection-camera

Real-time object detection from your webcam using a pretrained YOLO11 model. It draws a labelled box around every object it recognizes and shows a running count of each kind in the corner.

It stays in real time: a background thread always hands YOLO the newest camera frame, so the picture never falls behind what is in front of the camera. It also uses an NVIDIA GPU or Apple Silicon automatically when one is available. The corner panel shows the frame rate and how long each detection takes.

![Sample output](sample_output.jpg)

## Website version (no install)

Open **https://sylvia-w-ang.github.io/yolo-object-detection-camera/**, press **Start camera** and allow camera access. It runs the same YOLO11 model inside your browser, on a computer or a phone. Your video never leaves your device. The website's files are in [`docs/`](docs/).

On a computer whose browser supports WebGPU (recent Chrome or Edge), it uses the graphics card. Otherwise it uses the processor.

- **On the video:** pause, save a snapshot, mirror, switch camera and full screen. Shortcuts: `Space`, `S`, `M`, `C` and `F`.
- **Find:** type an object name, or tap it in the list at the bottom of the page, to spotlight just that kind of object.
- **Model:** Fast (YOLO11n), Better (YOLO11s, the default) or Best (YOLO11m). Larger models tell similar objects apart much better, such as a phone and a laptop, but are slower and take longer to download.
- **Detail:** if it feels slow, choose **Fastest**. It works on a smaller copy of the picture, which can miss small objects.
- Each object gets one label. That label settles over a few frames instead of flickering between look-alikes, and boxes glide smoothly between detections.

## Python version

## What it can spot

The model knows 80 common kinds of object, including people, phones, laptops, cups, bottles, chairs, books, keyboards, backpacks, cars, dogs and cats. The full list is printed when the program starts. Objects outside those 80 are missed or labelled as the closest match.

### Setup

```bash
pip install -r requirements.txt
```

The model weights (about 5 MB) download automatically the first time you run it.

### Usage

```bash
python yolo_camera.py
```

Options:

| Option | What it does |
| --- | --- |
| `--model yolo11m.pt` | Choose the model (`n`, `s`, `m`, `l`, `x`). Larger is more accurate but slower. Default: `yolo11s.pt` |
| `--camera 1` | Use a different camera |
| `--source video.mp4` | Run on a video file instead of the camera |
| `--imgsz 320` | Smaller detection size: faster on slow computers, but it misses more small objects. Default: 640 |
| `--conf 0.4` | Confidence threshold, from 0 to 1. Default: 0.35 |
| `--device 0` / `--device mps` | Choose the hardware yourself. It picks the fastest one automatically by default |

Keys while running:

- `q` or `Esc`: quit
- `s`: save a screenshot
- `+` / `-`: raise or lower the confidence threshold
