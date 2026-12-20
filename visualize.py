"""Qualitative results: GT vs baseline vs fine-tuned on >=5 test images, confidence comparison, loss curves."""
import argparse, json, random
import cv2, numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ultralytics import YOLO
from common import DATA_DIR, FIG_DIR, RESULTS_DIR, RUNS_DIR, CLASSES, COCO_TO_VISDRONE, SEED
from evalutils import greedy_match

ap = argparse.ArgumentParser()
ap.add_argument("--baseline", default="yolov8s.pt")
ap.add_argument("--finetuned", default="weights/best.pt")
ap.add_argument("--run", default="finetune", help="runs/<name>/results.csv for loss curves")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=SEED)
a = ap.parse_args()
dev = 0 if torch.cuda.is_available() else "cpu"
GREEN, ORANGE, BLUE = (60, 180, 60), (0, 160, 230), (178, 114, 0)   # BGR: GT green, baseline orange, fine-tuned blue


def gt_of(stem, w, h):
    p = DATA_DIR / "labels" / "test" / f"{stem}.txt"
    arr = np.loadtxt(p, ndmin=2) if p.exists() and p.stat().st_size else np.zeros((0, 5))
    cx, cy, bw, bh = arr[:, 1] * w, arr[:, 2] * h, arr[:, 3] * w, arr[:, 4] * h
    return arr[:, 0].astype(int), (np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1) if len(arr) else np.zeros((0, 4)))


def predict(model, path, coco):
    r = model.predict(str(path), imgsz=a.imgsz, conf=a.conf, iou=0.7, device=dev, verbose=False)[0]
    b, f, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)
    if coco:
        k = np.isin(c, list(COCO_TO_VISDRONE)); b, f, c = b[k], f[k], np.array([COCO_TO_VISDRONE[x] for x in c[k]], int)
    return c, b, f


def draw(img, boxes, color, labels=None, th=2):
    out = img.copy()
    for i, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, th)
        if labels is not None:
            cv2.putText(out, labels[i], (x1, max(y1 - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def best_window(gb, w, h, size=640, step=80):
    if len(gb) == 0:
        return 0, 0
    cx, cy = (gb[:, 0] + gb[:, 2]) / 2, (gb[:, 1] + gb[:, 3]) / 2
    best, pos = -1, (0, 0)
    for x in range(0, max(w - size, 0) + 1, step):
        for y in range(0, max(h - size, 0) + 1, step):
            n = ((cx >= x) & (cx < x + size) & (cy >= y) & (cy < y + size)).sum()
            if n > best: best, pos = n, (x, y)
    return pos


base, ft = YOLO(a.baseline), YOLO(a.finetuned)
imgs = sorted((DATA_DIR / "images" / "test").glob("*.jpg"))
counts = {p: sum(1 for _ in open(DATA_DIR / "labels" / "test" / f"{p.stem}.txt")) for p in imgs}
order = sorted(imgs, key=lambda p: counts[p]); rng = random.Random(a.seed)
crowded, mid, sparse = order[-len(order) // 4:], order[len(order) // 4: -len(order) // 4], [p for p in order[:len(order) // 4] if counts[p] >= 5] or order[:5]
k = a.n // 3
chosen = rng.sample(crowded, min(k + a.n % 3, len(crowded))) + rng.sample(mid, min(k, len(mid))) + rng.sample(sparse, min(k, len(sparse)))
rows = []
for p in chosen:
    img = cv2.imread(str(p)); h, w = img.shape[:2]
    gc, gb = gt_of(p.stem, w, h)
    res = {"Baseline": predict(base, p, True), "Fine-tuned": predict(ft, p, False)}
    x0, y0 = best_window(gb, w, h)
    sl = (slice(y0, y0 + 640), slice(x0, x0 + 640))
    panels, crops = [], []
    for name, color in (("Ground truth", GREEN), ("Baseline", ORANGE), ("Fine-tuned", BLUE)):
        if name == "Ground truth":
            boxes, labels = gb, [CLASSES[c] for c in gc]
            stat = f"{len(gb)} objects"
        else:
            c, b, f = res[name]; boxes, labels = b, [f"{CLASSES[ci][:4]} {fi:.2f}" for ci, fi in zip(c, f)]
            g_m, p_tp = greedy_match(gc, gb, c, b, f, 0.5)
            stat = f"{len(b)} det | TP {p_tp.sum()} FP {(~p_tp).sum()} | recall {g_m.mean() if len(gc) else 0:.2f}"
            rows.append(dict(image=p.name, model=name, n_gt=len(gb), detections=len(b), tp=int(p_tp.sum()), fp=int((~p_tp).sum()),
                             recall=round(float(g_m.mean()) if len(gc) else 0, 3),
                             mean_conf_all=round(float(f.mean()) if len(f) else 0, 3),
                             mean_conf_tp=round(float(f[p_tp].mean()) if p_tp.any() else 0, 3),
                             mean_conf_fp=round(float(f[~p_tp].mean()) if (~p_tp).any() else 0, 3)))
        panels.append((name, stat, draw(img, boxes, color, None, 2)))
        crops.append(draw(img, boxes, color, labels, 1)[sl])
    fig, axs = plt.subplots(2, 3, figsize=(18, 9.6), gridspec_kw={"height_ratios": [1, 1.25]})
    for j, (name, stat, im) in enumerate(panels):
        axs[0, j].imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); axs[0, j].set_title(f"{name}: {stat}", fontsize=12)
        axs[1, j].imshow(cv2.cvtColor(crops[j], cv2.COLOR_BGR2RGB)); axs[1, j].set_title("zoomed 640x640 crop (densest area)", fontsize=9)
        for r in (0, 1): axs[r, j].axis("off")
    fig.suptitle(f"{p.name}  (conf >= {a.conf}; baseline classes mapped COCO->VisDrone)", fontsize=12)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"sample_{p.stem}.png", dpi=90); plt.close(fig)
    print("saved", p.name)
tab = pd.DataFrame(rows); tab.to_csv(RESULTS_DIR / "sample_confidence_comparison.csv", index=False)
print(tab.to_string(index=False))
json.dump([p.name for p in chosen], open(RESULTS_DIR / "sample_images.json", "w"))

# ---- training / validation loss curves + validation mAP over epochs ----
csv = RUNS_DIR / a.run / "results.csv"
if csv.exists():
    d = pd.read_csv(csv); d.columns = [c.strip() for c in d.columns]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, k in zip(axs[:3], ("box_loss", "cls_loss", "dfl_loss")):
        ax.plot(d["epoch"], d[f"train/{k}"], color="#0072B2", label="train"); ax.plot(d["epoch"], d[f"val/{k}"], color="#D55E00", label="validation")
        ax.set_title(k.replace("_", " "), loc="left", fontsize=10); ax.set_xlabel("epoch")
    axs[0].legend(frameon=False)
    axs[3].plot(d["epoch"], d["metrics/mAP50(B)"], color="#0072B2", label="mAP@0.5"); axs[3].plot(d["epoch"], d["metrics/mAP50-95(B)"], color="#009E73", label="mAP@0.5:0.95")
    axs[3].set_title("validation mAP", loc="left", fontsize=10); axs[3].set_xlabel("epoch"); axs[3].legend(frameon=False)
    for ax in axs: ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "loss_curves.png", dpi=150); plt.close(fig); print("saved loss curves")
