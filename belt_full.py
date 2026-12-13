"""
Conveyor belt monitor for Raspberry Pi 4 (CPU, NCNN YOLOv8n).

Run (from the folder that contains yolov8n_ncnn_model):
    python belt_full.py
or give the stream address on the command line:
    python belt_full.py http://<phone-ip>:8080/video
Stop with Ctrl+C. It saves belt_demo.mp4 and serves a live page on port 5000.

Set PX_PER_MM below once you have measured it:
    pixels between two marks 300 mm apart, divided by 300.
If PX_PER_MM is None, speeds are shown in px/s.

How the numbers are made
  count        an ID is counted once, when its centre crosses the line in the belt direction
  object speed pixels moved per second (line fit over the last points, using CAPTURE
               timestamps) divided by PX_PER_MM
  belt speed   ESTIMATED as the median of the object speeds. Objects ride the belt without
               slipping, so they move at belt speed. It is not measured on the belt itself,
               and it is unknown when the belt is empty.
"""
import sys, time, threading, statistics
from collections import defaultdict, deque
import numpy as np
import cv2

# ---------------- settings ----------------
SOURCE = sys.argv[1] if len(sys.argv) > 1 else "http://192.0.0.4:8080/video"
PX_PER_MM = 1600 / 900                 # 1600 px = 90 cm (900 mm) -> 1.778 px per mm (0.5625 mm per px). Valid only at the frame size where the 1600 px was measured
MODEL_PATH = "yolov8n_ncnn_model"        # folder made by: yolo export model=yolov8n.pt format=ncnn imgsz=416
WANT_NAMES = ["bottle", "cup", "bowl", "scissors"]   # classes to count
LINE_FRAC = 0.65                         # counting line at 65% of the frame width
LEFT_TO_RIGHT = True                     # False if the belt moves right to left
STOP_PX_S = 6                            # belt speed below this (px/s) counts as stopped
OUT_FILE = "belt_demo.mp4"
OUT_FPS = 5                              # video playback fps; set to the average FPS printed at exit
OUT_W = 960                              # width of the saved video and live page (the processing still uses the full frame). None = full size
FLASK_PORT = 5000
# ------------------------------------------

if isinstance(SOURCE, str) and SOURCE.isdigit():
    SOURCE = int(SOURCE)                 # "0" means the first webcam


class LatestFrame:
    """Reads the stream in a background thread and keeps only the newest frame."""
    def __init__(self, src):
        self.src, self.frame, self.ts = src, None, 0
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        cap = cv2.VideoCapture(self.src)
        while self.running:
            ok, f = cap.read()
            if not ok:                       # stream dropped: reconnect
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(self.src)
                continue
            with self.lock:
                self.frame, self.ts = f, time.time()   # ts = capture time of this frame
        cap.release()

    def read(self):
        with self.lock:
            return self.frame, self.ts

    def stop(self):
        self.running = False


def check_source():
    if isinstance(SOURCE, str) and "PHONE_IP" in SOURCE:
        sys.exit("Give the phone stream address, for example:\n"
                 "  python belt_full.py http://192.168.43.1:8080/video")


def open_stream():
    src = LatestFrame(SOURCE)
    for _ in range(100):                     # wait up to ~10 s for the first frame
        if src.read()[0] is not None:
            return src
        time.sleep(0.1)
    sys.exit("Could not read the stream. Check the address and that the phone app is running.")


def start_flask(state, lock):
    from flask import Flask, Response, jsonify
    app = Flask(__name__)
    page = ("<html><body style='font-family:sans-serif'><h3>Belt monitor</h3>"
            "<img src='/video_feed' style='max-width:100%'>"
            "<pre id='s'></pre><script>setInterval(()=>fetch('/stats').then(r=>r.json())"
            ".then(d=>document.getElementById('s').textContent=JSON.stringify(d,null,1)),1000)"
            "</script></body></html>")

    @app.route("/")
    def index():
        return page

    def gen():
        last = None
        while True:
            with lock:
                j = state["jpeg"]
            if j is not None and j is not last:
                last = j
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + j + b"\r\n"
            else:
                time.sleep(0.05)

    @app.route("/video_feed")
    def video_feed():
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/stats")
    def stats():
        with lock:
            return jsonify(state["stats"])

    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=FLASK_PORT, threaded=True, use_reloader=False),
        daemon=True).start()
    print(f"Flask stream on port {FLASK_PORT}: open http://<pi-ip>:{FLASK_PORT}")


def main():
    check_source()
    from ultralytics import YOLO

    unit = "mm/s" if PX_PER_MM else "px/s"
    factor = (1.0 / PX_PER_MM) if PX_PER_MM else 1.0
    if not PX_PER_MM:
        print("PX_PER_MM is None: speeds will be shown in px/s.")

    model = YOLO(MODEL_PATH, task="detect")
    classes = [i for i, n in model.names.items() if n in WANT_NAMES]
    if not classes:
        sys.exit(f"None of {WANT_NAMES} found in model.names: {list(model.names.values())[:20]} ...")
    print("tracking classes:", [model.names[i] for i in classes])

    src = open_stream()
    h0, w0 = src.read()[0].shape[:2]
    print(f"frame size {w0}x{h0} (PX_PER_MM must be measured at this size)")

    state = {"jpeg": None, "stats": {}}
    slock = threading.Lock()
    start_flask(state, slock)

    last_x, counted, passed = {}, set(), []
    hist = defaultdict(lambda: deque(maxlen=6))   # id -> recent (capture time, centre x)
    slow_count, last_ts, writer = 0, 0, None
    n_frames, t_first, fps = 0, None, 0.0

    def object_speed_px(tid, ts, cx):
        d = hist[tid]
        if d and ts - d[-1][0] > 1.5:        # object was lost for a while: start fresh
            d.clear()
        d.append((ts, cx))
        if len(d) < 4:                       # need a few points first
            return None
        t, x = zip(*d)
        t = np.array(t) - t[0]               # small numbers keep the fit accurate
        return abs(np.polyfit(t, np.array(x), 1)[0])   # slope of x versus time, px/s

    try:
        while True:
            frame, ts = src.read()
            if frame is None or ts == last_ts:
                time.sleep(0.005)
                continue
            last_ts = ts
            if t_first is None:
                t_first = ts
            n_frames += 1
            if n_frames > 1 and ts > t_first:
                fps = (n_frames - 1) / (ts - t_first)
            line_x = int(LINE_FRAC * frame.shape[1])

            res = model.track(frame, persist=True, classes=classes, conf=0.3,
                              tracker="bytetrack.yaml", imgsz=416, verbose=False)[0]

            speeds_px = {}
            if res.boxes.id is not None:
                for (x1, y1, x2, y2), tid, c in zip(res.boxes.xyxy.tolist(),
                                                     res.boxes.id.int().tolist(),
                                                     res.boxes.cls.int().tolist()):
                    cx = (x1 + x2) / 2
                    prev = last_x.get(tid)
                    if prev is not None and tid not in counted:
                        crossed = (prev < line_x <= cx) if LEFT_TO_RIGHT else (prev > line_x >= cx)
                        if crossed:
                            counted.add(tid)
                            passed.append((tid, model.names[c]))
                            print(f"Object {len(passed)} crossed: id={tid}, class={model.names[c]}")
                    last_x[tid] = cx
                    v = object_speed_px(tid, ts, cx)
                    if v is not None:
                        speeds_px[tid] = v

            # belt speed (estimate): median of the object speeds in this frame
            belt_px = None
            if not speeds_px:
                belt_txt = "Belt: no objects"
            else:
                belt_px = statistics.median(speeds_px.values())
                slow_count = slow_count + 1 if belt_px < STOP_PX_S else 0
                belt_txt = ("Belt: STOPPED" if slow_count >= 5
                            else f"Belt: {belt_px * factor:.0f} {unit}")

            out = res.plot()
            cv2.line(out, (line_x, 0), (line_x, out.shape[0]), (0, 0, 255), 2)
            cv2.putText(out, f"Passed: {len(passed)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(out, belt_txt, (10, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            if res.boxes.id is not None:
                for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.tolist(),
                                                  res.boxes.id.int().tolist()):
                    if tid in speeds_px:
                        cv2.putText(out, f"{speeds_px[tid] * factor:.0f} {unit}",
                                    (int(x1), int(y2) + 18),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            if OUT_W and out.shape[1] > OUT_W:       # smaller output = less CPU on the Pi
                out = cv2.resize(out, (OUT_W, int(out.shape[0] * OUT_W / out.shape[1])))

            if writer is None:
                hh, ww = out.shape[:2]
                writer = cv2.VideoWriter(OUT_FILE, cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS, (ww, hh))
            writer.write(out)

            ok, jpg = cv2.imencode(".jpg", out)
            if ok:
                names = [n for _, n in passed]
                with slock:
                    state["jpeg"] = jpg.tobytes()
                    state["stats"] = {
                        "passed": len(passed),
                        "per_class": {n: names.count(n) for n in set(names)},
                        "belt": belt_txt,
                        "unit": unit,
                        "object_speeds": {str(k): round(v * factor, 1) for k, v in speeds_px.items()},
                        "pipeline_fps": round(fps, 1),
                    }
    except KeyboardInterrupt:
        pass
    finally:
        src.stop()
        if writer:
            writer.release()
        print(passed)
        print(f"average pipeline FPS: {fps:.1f}  (set OUT_FPS to this so the saved video plays at real speed)")


if __name__ == "__main__":
    main()
