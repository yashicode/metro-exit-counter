# Metro exit counter (YOLOv8n)

Counts people leaving a metro station through a marked exit zone. The program reads a video, finds people with YOLOv8n, follows each one across frames, and adds to the count the first time someone steps into the exit area. It writes out an annotated copy of the video with the boxes, trails, and a small stats panel drawn on top.

I built it around the nano model because I wanted it to run at something close to real time on ordinary hardware, and I was willing to trade some detection accuracy to get there.

## What it does

- Finds people in each frame with YOLOv8n
- Tracks them across frames so the same person isn't counted twice
- Counts anyone who enters the exit polygon
- Draws motion trails and a direction arrow for each tracked person
- Estimates rough crowd density and shows live FPS
- Picks up the input video automatically and saves a processed copy

## Stack

| Tool | Used for |
| ---- | -------- |
| Python | the program itself |
| Ultralytics YOLO (YOLOv8n) | detection and inference |
| OpenCV | reading frames, drawing overlays, writing output |
| NumPy | the coordinate math |

## How it flows

```text
Input video
    -> extract frame
    -> resize
    -> YOLOv8n detection
    -> keep only people
    -> track (assign IDs)
    -> check feet against exit polygon
    -> update count
    -> draw overlays
    -> output video
```

## Project layout

```text
project/
├── main.py
├── yolov8n.pt
├── input_video.mp4
├── output_compressed.mp4
├── requirements.txt
└── README.md
```

![Pipeline diagram](yolov8n_pipeline_overview.jpg)

## Configuration

### Model

```python
MODEL_NAME = "yolov8n.pt"
CONFIDENCE = 0.40
IOU = 0.45
```

`CONFIDENCE` is the minimum score a detection needs to be kept. `IOU` is the overlap threshold for non-max suppression.

### Video processing

```python
PROCESS_W = 960
TRAIL_LEN = 28
PERSON_CLASS = 0
```

Frames get resized to `PROCESS_W` pixels wide before detection. `TRAIL_LEN` is how many past positions each person keeps for its trail. `PERSON_CLASS` is the COCO class ID for a person, which is 0.

### Exit zone

```python
EXIT_REGION_REL = np.array([
    [0.04, 0.70],
    [0.96, 0.70],
    [0.96, 0.98],
    [0.04, 0.98],
])
```

This is the polygon where counting happens. The points are fractions of frame width and height rather than pixels, so the zone lands in the same spot no matter what resolution the video is.

## The pipeline, step by step

**Loading the video.** The program scans for a supported file and uses the first one it finds. It reads MP4, AVI, MOV, and MKV.

**Reading frames.** OpenCV pulls frames one at a time, and each one is resized before it goes to the model.

**Detecting people.** YOLOv8n returns a class, a confidence score, and a box for everything it sees in the frame. Everything that isn't a person gets dropped.

**Tracking.** Each person gets an ID that follows them frame to frame. That ID is what keeps the count honest, since it lets the program tell a new person from one it already counted, and it's also where the direction estimate comes from.

**Checking the exit zone.** The program takes the point at a person's feet and tests whether it's inside the exit polygon. The first time a tracked person lands inside, the count goes up by one and that ID gets flagged as counted so it won't trigger again.

**Drawing.** Boxes, trails, direction arrows, the exit polygon, and the stats panel all get rendered onto the frame before it's written out.

## Why the nano model

YOLOv8n is the smallest model in the family, so it's fast and doesn't need much hardware, which is what matters for keeping up with video in real time. The cost is accuracy: a larger model would catch more people, especially in crowds. Swapping in a bigger one is the obvious next step if accuracy matters more than speed.

## Sample output

The stats panel looks like this:

```text
AI ACTIVE

METRO EXIT COUNTER

EXIT COUNT : 023
TRACKED    : 07
FPS        : 29.8

DENSITY    : MEDIUM
```

## Known issues and where it goes next

The count is only as good as the video. Poor quality footage, people blocking each other, and dense crowds all cause missed detections, and the tracker can lose people when they're occluded. The exit zone also has to be placed by hand for each camera angle.

A few things I'd want to add: entry counting alongside exits, support for more than one zone, and a custom model trained on actual metro footage instead of the generic COCO weights. Past that, logging counts to a database and a small web dashboard would make it useful for ongoing monitoring rather than just one-off runs.

## Results

| Metric | Value |
| ------ | ----- |
| Model | YOLOv8n |
| Confidence threshold | 0.40 |
| IOU threshold | 0.45 |
| Processing width | 960 px |
| Average FPS | (fill in) |
| Total exit count | (fill in) |

---

Built by Yashicode.