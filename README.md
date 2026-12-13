# Conveyor belt monitor (Raspberry Pi 4, edge only)

Counts the objects on a conveyor belt, measures each object's speed and estimates the belt speed, live, from one fixed camera. Detection, tracking and all the maths run on a Raspberry Pi 4 (CPU only, no cloud, no laptop). The phone is only the camera.

Built for the Guardex AI Computer Vision & AI assignment, Task 1.

## The task

A CCTV camera watches a conveyor belt in a factory. The plant manager wants three numbers, live:

1. How many objects have passed.
2. The speed of each object.
3. The speed of the belt itself.

A real line has touching objects, uneven spacing, a belt that slows or stops, and changing light. The system has to suit an edge device, so only small models are used.

## Demo

Video of the system running: [`demo/belt_demo.mp4`](demo/belt_demo.mp4)

The video shows the counting line, the running count, the speed above each object and the belt speed.

## Test setup

- Camera: Android phone running IP Webcam, on a tripod, facing the belt square-on, streaming over a phone hotspot (2.4 GHz).
- Computer: Raspberry Pi 4 Model B (8 GB), Raspberry Pi OS 64-bit, Python 3.13.
- Belt: TODO describe your belt (how it is built, visible length, speed range).
- Objects: bottle, cup, bowl, scissors.
- Scale: 1600 px = 900 mm in the camera image, so `PX_PER_MM = 1600 / 900`.

## How it works

```
phone camera (IP Webcam, video over Wi-Fi)
        |
reader thread: keeps only the newest frame and its time stamp
        |
YOLOv8n (NCNN, 416 px) + ByteTrack: boxes with an ID and a class
        |
   +----+--------------------+------------------------+
   |                         |                        |
count: ID crosses        object speed:            belt speed:
the counting line        line fit over the        median of the
(once per ID)            last positions           object speeds
   |                         |                        |
   +-------------------------+------------------------+
        |
annotated video (belt_demo.mp4) + live page (Flask, port 5000)
```

### Design choices

- **Pretrained model, no training.** The objects are large and belong to COCO classes (bottle, cup, bowl, scissors), so a pretrained YOLOv8n detects them. Training on a small dataset would take most of the time available and would probably be less accurate than the pretrained model.
- **NCNN export at 416 px.** NCNN is built for ARM CPUs. On the Pi 4 it was about 2.6 times faster than PyTorch at the same input size (table below).
- **Newest-frame reader.** A phone stream buffers frames. If the model is slower than the camera, a normal read loop processes old frames and falls further behind. A background thread reads constantly and keeps only the latest frame, so the numbers always describe the present.
- **ByteTrack for IDs.** The class tells you what an object is, not which one it is from frame to frame. The tracker gives each object an ID that stays with it, which is what makes "count once" and "speed of this object" possible.

### The three numbers

**Count.** A vertical line sits at 65% of the frame width (`LINE_FRAC`). An ID is counted once, the first time its centre goes from before the line to on or past it. An ID first seen after the line is not counted. The class is read at the moment of crossing.

**Object speed.** For each ID the last 6 positions (capture time, centre x) are kept. Once there are at least 4, a straight line is fitted to x against time. Its slope is the speed in pixels per second, divided by `PX_PER_MM` to give mm/s. The time stamps are taken when each frame is read from the stream, not when the model finishes, so the varying inference time does not change the speed. The Pi processes only some frames, and the time stamps account for the skipped ones.

**Belt speed.** Objects ride the belt without slipping, so the belt speed is estimated as the median of the current object speeds. If it stays below `STOP_PX_S` for 5 processed frames the display says `STOPPED`. With no objects in view it says `no objects`.

### Speed on the Raspberry Pi 4

Measured with `benchmark.py` on a still image (`bus.jpg`): 3 warm-up runs, then the mean of 20. These include pre- and post-processing. The full pipeline (stream decoding, tracking, drawing, video encoding) is slower, so the real pipeline FPS is reported under Results.

| Model | Input size | ms per frame | FPS |
|---|---|---|---|
| YOLOv8n, PyTorch | 640 | 1037 | 1.0 |
| YOLOv8n, PyTorch | 416 | 453 | 2.2 |
| YOLOv8n, PyTorch | 320 | 298 | 3.4 |
| YOLOv8n, NCNN | 416 | 174 | 5.8 |

### Calibration (`PX_PER_MM`)

The scale is one number for the whole belt: the number of pixels in the image that cover 1 mm of belt. It was measured once with the belt stopped and the camera fixed:

1. Mark two points a known distance apart along the belt (here 900 mm).
2. Take one frame at the stream resolution used for the run.
3. Read the pixel distance between the two points in that frame (here 1600 px).
4. `PX_PER_MM = pixels / millimetres`.

If the camera is moved or the stream resolution changes, measure it again. The script prints the frame size at start-up so you can check it matches. If `PX_PER_MM` is `None` the speeds are shown in px/s.

## Run it

On the Pi:

```bash
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# one-time: export the model for the Pi (creates yolov8n_ncnn_model/)
yolo export model=yolov8n.pt format=ncnn imgsz=416

# start the phone stream (IP Webcam, "Start server"), then:
python belt_full.py http://<phone-ip>:8080/video
```

The address in `SOURCE` inside the file is the author's phone, so always pass your own on the command line. `python belt_full.py 0` uses a webcam instead.

- Live view with the counts and speeds: `http://<pi-ip>:5000`
- The annotated video is saved as `belt_demo.mp4`. When you stop with Ctrl+C it prints the passed objects and the average pipeline FPS.
- Time a model: `python benchmark.py yolov8n_ncnn_model 416 bus.jpg`

### Settings (top of `belt_full.py`)

| Setting | Meaning |
|---|---|
| `PX_PER_MM` | pixels per mm at the belt, see Calibration |
| `WANT_NAMES` | COCO classes to count |
| `LINE_FRAC` | counting line position as a fraction of the frame width |
| `LEFT_TO_RIGHT` | belt direction (set `False` for right to left) |
| `STOP_PX_S` | belt speed below this (px/s) counts as stopped |
| `OUT_FPS` | frame rate of the saved video, set to the measured FPS |
| `OUT_W` | width of the saved video and the live page (processing uses the full frame) |

## Real-line problems and how each is handled

| Situation | What the system does |
|---|---|
| Uneven spacing | Counting is per tracked ID at a line, so gaps between objects do not matter. |
| Belt slows | Object speeds are measured continuously, so the displayed speed follows. |
| Belt stops | Speeds fall under `STOP_PX_S`, and after 5 processed frames it shows `STOPPED`. An object that stays past the line is not counted again, because each ID is counted once. |
| Touching objects | Not specially handled. If the detector returns one box for two objects, they are counted as one. Boxes can also swap IDs. Test result: TODO. |
| Changing light | Not handled in code. Lock the phone's exposure and white balance, and keep the lighting steady. Test result: TODO. |

## Constraints and known limits

- **CPU-only Pi 4.** The pipeline runs at a few frames per second, so objects move a long way between processed frames. As a rough rule, keep the belt speed below about 0.25 x the object width x the pipeline FPS, or the tracker starts losing IDs. This is a rule of thumb, so check it against the measured maximum below.
- **Belt speed is estimated from the objects.** It is not measured on the belt itself, so it is unknown on an empty belt, and an empty belt that stops cannot be detected. A belt-only measurement (for example phase correlation on a strip of the belt) would fix this.
- **Speed is measured along the image x axis.** The camera must face the belt square-on, with the belt running left to right (or right to left).
- **One scale for the belt plane.** An object at a different distance from the camera than the calibration marks reads slightly fast or slow.
- **Pretrained COCO classes only.** The system counts bottle, cup, bowl and scissors. There is no box class in COCO. Class labels can flicker, and the class is read at the crossing frame.
- **Direction is fixed.** Counting assumes one direction of travel.
- **Test rig, not a factory line.** Everything was tested on a small belt with a phone camera.

## Results

Fill these in from the final runs.

| Measurement | Value |
|---|---|
| Average pipeline FPS on the Pi (printed at exit) | TODO |
| Count vs manual count (objects passed / counted) | TODO |
| Object speed vs known value (error) | TODO |
| Belt speed vs lap-time check (error) | TODO |
| Fastest belt speed with correct count | TODO |

## In my own words

TODO: write a few lines here yourself about what you built, what you found hard and what you would do next.

## Files

| File | What it is |
|---|---|
| `belt_full.py` | the whole system |
| `benchmark.py` | times a model on one image |
| `requirements.txt` | Python packages |
| `demo/` | put `belt_demo.mp4` here |

## Third-party software

Uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0, plus OpenCV, NCNN, Flask and NumPy. Check the Ultralytics license before any commercial use.
