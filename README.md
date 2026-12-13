# Conveyor belt monitor on a Raspberry Pi 4

Counts objects on a conveyor belt and estimates their speed and the belt speed, using a phone camera, YOLOv8n (NCNN, CPU only) and a Raspberry Pi 4.

## What it does
- **Count:** each tracked ID is counted once, when its centre crosses a vertical line (65% of the frame width) in the belt direction.
- **Object speed:** pixels moved per second, from a straight-line fit of x against *capture* time over the last 6 points, divided by `PX_PER_MM`.
- **Belt speed (estimate):** the median of the object speeds in the current frame. Objects ride the belt, so they move at belt speed. This is **not** measured on the belt itself.
- **Live page:** Flask serves the annotated video at `http://<pi-ip>:5000` and the numbers as JSON at `/stats`.
- **Demo video:** saved as `belt_demo.mp4`.

## Approach
1. The phone runs an IP-camera app and streams `http://<phone-ip>:8080/video`.
2. A background thread reads the stream and keeps only the newest frame, so the Pi never works through a backlog.
3. YOLOv8n exported to NCNN (`imgsz=416`) detects the chosen classes, and ByteTrack gives each object an ID.
4. Counting, speed and the overlay are computed per frame and pushed to the Flask page.

## Setup
```
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
yolo export model=yolov8n.pt format=ncnn imgsz=416     # creates yolov8n_ncnn_model/
python belt_full.py http://<phone-ip>:8080/video
```
Stop with Ctrl+C. At exit it prints the average pipeline FPS: set `OUT_FPS` in `belt_full.py` to that value so the saved video plays at real speed.

## Calibration (`PX_PER_MM`)
Put two marks a known distance apart on the belt, measure the pixel distance between them in a frame, and divide pixels by millimetres. Current value: 1600 px = 900 mm. It is valid only at the frame size where it was measured; the script prints the frame size at start-up.

## Settings (top of `belt_full.py`)
`WANT_NAMES` (classes counted), `LINE_FRAC`, `LEFT_TO_RIGHT`, `STOP_PX_S` (below this the belt counts as stopped), `OUT_W`, `FLASK_PORT`.

## Test setup
No conveyor was available, so testing used a flat table, with objects pushed by hand and a phone camera over a short section. The conveyor length is about 30 cm and the camera view about 15 cm wide. `PX_PER_MM` was measured at the frame size the script prints at start-up.

## Constraints and limits
- CPU only on a Raspberry Pi 4, so a small model (YOLOv8n) at 416 px.
- Speed uses only x movement, so the camera must face the belt square-on.
- Belt speed is an estimate from objects. With an empty belt it shows "no objects", and an empty belt that stops cannot be detected.
- The scale holds only at the frame size where it was measured.
- Not yet tested on a real conveyor.

## Demo
Demo video: add `demo/belt_demo.mp4` here, or link it if it is too large for GitHub (limit 100 MB).
