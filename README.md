# yolo-object-detection-camera

Live object detection from your webcam using a pretrained YOLO11 model. It draws a labelled box around every object it recognizes and shows a running count of each kind in the corner.

![Sample output](sample_output.jpg)

## What it can spot

The model knows 80 common kinds of object, including people, phones, laptops, cups, bottles, chairs, books, keyboards, backpacks, cars, dogs and cats. The full list is printed when the program starts. Objects outside those 80 are missed or labelled as the closest match.

## Setup

```bash
pip install -r requirements.txt
```

The model weights (about 5 MB) download automatically the first time you run it.

## Usage

```bash
python yolo_camera.py
```

Options:

| Option | What it does |
| --- | --- |
| `--model yolo11s.pt` | Use a larger model (`n`, `s`, `m`, `l`, `x`). Larger is more accurate but slower. Default: `yolo11n.pt` |
| `--camera 1` | Use a different camera |
| `--source video.mp4` | Run on a video file instead of the camera |
| `--conf 0.4` | Confidence threshold, from 0 to 1. Default: 0.35 |
| `--device 0` / `--device mps` | Run on an NVIDIA GPU or Apple Silicon |

Keys while running:

- `q` or `Esc`: quit
- `s`: save a screenshot
- `+` / `-`: raise or lower the confidence threshold
