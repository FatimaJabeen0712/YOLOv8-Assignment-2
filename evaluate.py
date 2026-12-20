"""Evaluate one model on the VisDrone test split. Run once for the baseline, once for the fine-tuned model.

Both runs use identical images, image size, NMS IoU, max_det and metric code, so the comparison is fair.
The COCO baseline predicts 80 COCO classes; its predictions are mapped onto the VisDrone classes it can
express (person, bicycle, car, motorcycle, bus, truck) and the rest are dropped (see common.COCO_TO_VISDRONE).
Metrics are reported in three modes:
  all       - all 10 VisDrone classes (primary; the baseline cannot predict 4 of them)
  shared    - only the 6 classes both models can predict (apples-to-apples class-aware)
  agnostic  - class ignored; pure "is there an object here" localisation quality
"""
import argparse, json, platform
from pathlib import Path
import numpy as np, torch, ultralytics
from ultralytics import YOLO
from common import DATA_DIR, RESULTS_DIR, COCO_TO_VISDRONE, SHARED_CLASSES, SEED
from evalutils import ap_summary, threshold_stats, prepare

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--name", required=True, help="baseline | finetuned")
ap.add_argument("--coco-map", action="store_true", help="map COCO classes to VisDrone (use for the baseline)")
ap.add_argument("--split", default="test")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--nms-iou", type=float, default=0.6)
ap.add_argument("--max-det", type=int, default=300)
ap.add_argument("--conf-thr", type=float, default=0.25, help="operating point for P/R counts, FP, per-size recall")
ap.add_argument("--crowded-pct", type=float, default=75, help="images with >= this percentile of GT count are 'crowded'")
ap.add_argument("--timing-n", type=int, default=200)
ap.add_argument("--max-images", type=int, default=0, help="debug: evaluate only first N images")
ap.add_argument("--native-val", action="store_true", help="also run ultralytics model.val() as a cross-check (fine-tuned model only)")
ap.add_argument("--device", default="")
a = ap.parse_args()

# Ultralytics' own validator uses multi-label NMS when computing mAP; mirror that for the metric pass so our
# numbers are comparable with model.val(). Timing (below) switches back to standard single-label NMS.
from ultralytics.utils import nms as _nms
_orig_nms, _ML = _nms.non_max_suppression, {"on": True}
_nms.non_max_suppression = lambda *x, **k: _orig_nms(*x, **{**k, "multi_label": _ML["on"]})
dev = a.device or (0 if torch.cuda.is_available() else "cpu")

img_dir, lab_dir = DATA_DIR / "images" / a.split, DATA_DIR / "labels" / a.split
imgs = sorted(img_dir.glob("*.jpg"))
if a.max_images:
    imgs = imgs[:a.max_images]
model = YOLO(a.weights)
print(f"{a.name}: {a.weights} on {len(imgs)} {a.split} images, imgsz={a.imgsz}, device={dev}")


def load_gt(path, w, h):
    arr = np.loadtxt(path, ndmin=2) if path.exists() and path.stat().st_size else np.zeros((0, 5))
    c = arr[:, 0].astype(int)
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    return c, np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) if len(arr) else np.zeros((0, 4))


recs = []
for i, im in enumerate(imgs):
    r = model.predict(str(im), imgsz=a.imgsz, conf=0.001, iou=a.nms_iou, max_det=a.max_det,
                      device=dev, verbose=False)[0]
    h, w = r.orig_shape
    pb, pf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
    pc = r.boxes.cls.cpu().numpy().astype(int)
    if a.coco_map:
        keep = np.isin(pc, list(COCO_TO_VISDRONE))
        pb, pf, pc = pb[keep], pf[keep], np.array([COCO_TO_VISDRONE[c] for c in pc[keep]], dtype=int)
    gc, gb = load_gt(lab_dir / f"{im.stem}.txt", w, h)
    recs.append(dict(name=im.name, gt_cls=gc, gt_boxes=gb, p_cls=pc, p_boxes=pb, p_conf=pf))
    if (i + 1) % 200 == 0:
        print(f"  {i+1}/{len(imgs)}")

n_gt = np.array([len(r["gt_cls"]) for r in recs])
crowd_thr = float(np.percentile(n_gt, a.crowded_pct))
crowded = [r for r, n in zip(recs, n_gt) if n >= crowd_thr]
sparse = [r for r, n in zip(recs, n_gt) if n < crowd_thr]

out = {"name": a.name, "weights": str(a.weights), "split": a.split, "n_images": len(recs),
       "n_gt_boxes": int(n_gt.sum()), "imgsz": a.imgsz, "nms_iou": a.nms_iou, "max_det": a.max_det,
       "conf_thr": a.conf_thr, "crowded_gt_threshold": crowd_thr,
       "n_crowded_images": len(crowded), "n_other_images": len(sparse), "modes": {}}
for mode in ("all", "shared", "agnostic"):
    P = lambda rs: [prepare(r, mode, SHARED_CLASSES) for r in rs]
    out["modes"][mode] = {
        "overall": ap_summary(P(recs)),
        "at_conf": threshold_stats(P(recs), a.conf_thr),
        "crowded": {**ap_summary(P(crowded)), **{k: v for k, v in threshold_stats(P(crowded), a.conf_thr).items()
                                                  if k in ("recall", "precision", "fp_per_image", "n_gt")}},
        "other": {**ap_summary(P(sparse)), **{k: v for k, v in threshold_stats(P(sparse), a.conf_thr).items()
                                               if k in ("recall", "precision", "fp_per_image", "n_gt")}},
    }

_ML["on"] = False
# ---- timing: batch size 1, conf 0.25 (deployment-like), first 10 images are warm-up ----
sp = []
for im in imgs[:a.timing_n + 10]:
    r = model.predict(str(im), imgsz=a.imgsz, conf=0.25, iou=0.7, device=dev, verbose=False)[0]
    sp.append([r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]])
sp = np.array(sp[10:]) if len(sp) > 10 else np.array(sp)
tot = sp.sum(1)
out["timing"] = {"n_images": len(sp), "preprocess_ms": float(sp[:, 0].mean()),
                 "inference_ms": float(sp[:, 1].mean()), "postprocess_ms": float(sp[:, 2].mean()),
                 "total_ms": float(tot.mean()), "total_ms_median": float(np.median(tot)),
                 "fps": float(1000 / tot.mean()),
                 "note": "batch=1, conf=0.25; excludes JPEG decoding/disk I/O"}
out["environment"] = {"device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                      "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                      "python": platform.python_version(), "seed": SEED}

if a.native_val:  # cross-check against ultralytics model.val()
    _ML["on"] = True
    v = YOLO(a.weights).val(data=str(DATA_DIR / "data.yaml"), split=a.split, imgsz=a.imgsz, conf=0.001,
                            iou=a.nms_iou, max_det=a.max_det, batch=1, device=dev, plots=False, verbose=False,
                            project=str(RESULTS_DIR / 'native_val_runs'), name=a.name, exist_ok=True)
    out["native_val"] = {"precision": float(v.box.mp), "recall": float(v.box.mr), "map50": float(v.box.map50),
                         "map50_95": float(v.box.map), "note": "ultralytics model.val(), multi-label NMS"}

(RESULTS_DIR / f"{a.name}_metrics.json").write_text(json.dumps(out, indent=2, default=float))
m = out["modes"]["all"]["overall"]
print(f"[{a.name}] ALL-CLASS P={m['precision']:.3f} R={m['recall']:.3f} mAP50={m['map50']:.3f} "
      f"mAP50-95={m['map50_95']:.3f} | {out['timing']['total_ms']:.1f} ms, {out['timing']['fps']:.1f} FPS")
