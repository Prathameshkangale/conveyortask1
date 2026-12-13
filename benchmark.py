"""
Time a YOLO model on one image (steady state, after warm-up).

Usage:   python benchmark.py <model> <imgsz> [image]
Example: python benchmark.py yolov8n_ncnn_model 416 bus.jpg
"""
import sys, time, cv2
from ultralytics import YOLO

if len(sys.argv) < 3:
    sys.exit(__doc__)
path, size = sys.argv[1], int(sys.argv[2])
image = sys.argv[3] if len(sys.argv) > 3 else "bus.jpg"

model = YOLO(path, task="detect")
img = cv2.imread(image)
if img is None:
    sys.exit(f"could not read {image}")

for _ in range(3):                      # warm-up, not timed
    model(img, imgsz=size, verbose=False)

N = 20
t = time.time()
for _ in range(N):
    model(img, imgsz=size, verbose=False)
dt = (time.time() - t) / N
print(f"{path} imgsz={size}: {dt * 1000:.0f} ms/frame = {1 / dt:.1f} FPS (includes pre and post)")
