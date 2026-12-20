"""Real-time detection demo. Runs the fine-tuned model on a webcam (--source 0), a video file, or a stream URL,
draws boxes + class labels + confidences + live FPS, and records the annotated output to an mp4 (default 20 s).

  python demo.py --source 0                      # laptop webcam (press q to stop early)
  python demo.py --source drone_clip.mp4         # aerial video / any video stream
  python demo.py --source rtsp://... --seconds 18
Add --no-show on a headless machine (e.g. Colab): the mp4 is still written.
"""
import argparse, time
from collections import deque
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="weights/best.pt")
ap.add_argument("--source", default="0")
ap.add_argument("--seconds", type=float, default=20, help="recording length (15-20 s for the assignment)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--out", default="results/demo.mp4")
ap.add_argument("--no-show", action="store_true")
ap.add_argument("--device", default="")
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
if not cap.isOpened():
    raise SystemExit(f"cannot open source {a.source}")
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
if src_fps != src_fps or src_fps > 120: src_fps = 30
ok, frame = cap.read()
h, w = frame.shape[:2]
scale = min(1.0, 1280 / w)                                     # keep the recording a sane size
size = (int(w * scale), int(h * scale))
from pathlib import Path
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
writer = None
t0, stamps, n = time.time(), deque(maxlen=30), 0
while ok and time.time() - t0 < a.seconds:
    t = time.time()
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device or None, verbose=False)[0]
    vis = r.plot(line_width=2, font_size=10)                   # boxes + class names + confidences
    stamps.append(time.time() - t); fps = len(stamps) / sum(stamps)
    cv2.putText(vis, f"FPS: {fps:4.1f}   detections: {len(r.boxes)}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(vis, f"FPS: {fps:4.1f}   detections: {len(r.boxes)}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    vis = cv2.resize(vis, size) if scale < 1 else vis
    if writer is None:   # write at the *measured* processing rate so the clip plays back in real time
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), max(1.0, min(fps, src_fps)), size)
    writer.write(vis); n += 1
    if not a.no_show:
        cv2.imshow("YOLOv8 fine-tuned - VisDrone (q to quit)", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
    ok, frame = cap.read()
cap.release(); writer and writer.release(); cv2.destroyAllWindows()
print(f"wrote {a.out}: {n} frames in {time.time()-t0:.1f}s, mean {n/(time.time()-t0):.1f} FPS")
