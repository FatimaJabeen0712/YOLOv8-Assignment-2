"""Build comparison tables + graphs from results/baseline_metrics.json and results/finetuned_metrics.json."""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS_DIR, FIG_DIR

B = json.load(open(RESULTS_DIR / "baseline_metrics.json"))
F = json.load(open(RESULTS_DIR / "finetuned_metrics.json"))
CB, CF = "#E69F00", "#0072B2"   # colour-blind-safe pair: baseline orange, fine-tuned blue
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
LAB = [("precision", "Precision"), ("recall", "Recall"), ("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95")]


def main_table(mode):
    rows = []
    for k, n in LAB:
        b, f = B["modes"][mode]["overall"][k], F["modes"][mode]["overall"][k]
        rows.append([n, b, f, f - b])
    return rows


rows = main_table("all")
rows += [["Inference time (ms/img, model only)", B["timing"]["inference_ms"], F["timing"]["inference_ms"],
          F["timing"]["inference_ms"] - B["timing"]["inference_ms"]],
         ["Total time (ms/img, pre+inf+post)", B["timing"]["total_ms"], F["timing"]["total_ms"],
          F["timing"]["total_ms"] - B["timing"]["total_ms"]],
         ["FPS (batch 1)", B["timing"]["fps"], F["timing"]["fps"], F["timing"]["fps"] - B["timing"]["fps"]]]
df = pd.DataFrame(rows, columns=["Metric", "Baseline (COCO-pretrained)", "Fine-tuned (VisDrone)", "Change"])
df.to_csv(RESULTS_DIR / "comparison_table.csv", index=False)

md = ["## Main comparison (all 10 VisDrone classes, test split, "
      f"{B['n_images']} images / {B['n_gt_boxes']} boxes, imgsz {B['imgsz']})\n", df.round(4).to_markdown(index=False)]
for mode, title in (("shared", "6 classes both models can predict"), ("agnostic", "class-agnostic (localisation only)")):
    t = pd.DataFrame(main_table(mode), columns=["Metric", "Baseline", "Fine-tuned", "Change"])
    md += [f"\n## {title}\n", t.round(4).to_markdown(index=False)]

# operating point @ conf threshold, per size, crowded
op = []
for mode in ("all", "agnostic"):
    b, f = B["modes"][mode]["at_conf"], F["modes"][mode]["at_conf"]
    op.append([mode, b["precision"], f["precision"], b["recall"], f["recall"], b["fp_per_image"], f["fp_per_image"],
               b["mean_conf_tp"], f["mean_conf_tp"], b["mean_conf_fp"], f["mean_conf_fp"]])
op = pd.DataFrame(op, columns=["mode", "P base", "P ft", "R base", "R ft", "FP/img base", "FP/img ft",
                               "conf(TP) base", "conf(TP) ft", "conf(FP) base", "conf(FP) ft"])
md += [f"\n## Operating point conf >= {B['conf_thr']}, IoU 0.5\n", op.round(3).to_markdown(index=False)]
sz = []
for mode in ("all", "agnostic"):
    for s in B["modes"][mode]["at_conf"]["recall_by_size"]:
        sz.append([mode, s, B["modes"][mode]["at_conf"]["gt_by_size"][s],
                   B["modes"][mode]["at_conf"]["recall_by_size"][s], F["modes"][mode]["at_conf"]["recall_by_size"][s]])
sz = pd.DataFrame(sz, columns=["mode", "object size (sqrt area, original px)", "n GT", "recall base", "recall ft"])
md += ["\n## Recall by object size\n", sz.round(3).to_markdown(index=False)]
cr = []
for mode in ("all", "agnostic"):
    for g in ("crowded", "other"):
        b, f = B["modes"][mode][g], F["modes"][mode][g]
        cr.append([mode, g, B["n_crowded_images"] if g == "crowded" else B["n_other_images"],
                   b["map50"], f["map50"], b["recall"], f["recall"], b["fp_per_image"], f["fp_per_image"]])
cr = pd.DataFrame(cr, columns=["mode", "scenes", "n images", "mAP50 base", "mAP50 ft", "R@conf base", "R@conf ft",
                               "FP/img base", "FP/img ft"])
md += [f"\n## Crowded scenes (>= {B['crowded_gt_threshold']:.0f} GT objects/image) vs the rest\n", cr.round(3).to_markdown(index=False)]
(RESULTS_DIR / "comparison_tables.md").write_text("\n".join(md))
sz.to_csv(RESULTS_DIR / "recall_by_size.csv", index=False); cr.to_csv(RESULTS_DIR / "crowded_scenes.csv", index=False)
op.to_csv(RESULTS_DIR / "operating_point.csv", index=False)

# ---------- graphs ----------
def grouped(ax, labels, b, f, title, pct=True):
    x = np.arange(len(labels)); w = 0.38
    r1 = ax.bar(x - w / 2, b, w, label="Baseline (COCO)", color=CB)
    r2 = ax.bar(x + w / 2, f, w, label="Fine-tuned (VisDrone)", color=CF)
    for rs in (r1, r2):
        for r in rs:
            if r.get_height() is not None and not np.isnan(r.get_height()):
                ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{r.get_height():.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_title(title, fontsize=10, loc="left"); ax.set_ylim(0, 1.08)

fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (mode, t) in zip(axs, (("all", "All 10 classes"), ("shared", "6 shared classes"), ("agnostic", "Class-agnostic"))):
    grouped(ax, [n for _, n in LAB], [B["modes"][mode]["overall"][k] for k, _ in LAB],
            [F["modes"][mode]["overall"][k] for k, _ in LAB], t)
axs[0].legend(frameon=False, loc="upper left"); axs[0].set_ylabel("score")
fig.suptitle("Baseline vs fine-tuned YOLOv8 on the VisDrone test split", x=0.01, ha="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "metrics_comparison.png", dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for ax, (mode, t) in zip(axs, (("all", "Class-aware (10 classes)"), ("agnostic", "Class-agnostic"))):
    names = list(B["modes"][mode]["at_conf"]["recall_by_size"])
    grouped(ax, [n.replace(" (", "\n(") for n in names], [B["modes"][mode]["at_conf"]["recall_by_size"][n] or 0 for n in names],
            [F["modes"][mode]["at_conf"]["recall_by_size"][n] or 0 for n in names], f"Recall by GT object size - {t}")
axs[0].legend(frameon=False); axs[0].set_ylabel(f"recall @ conf>={B['conf_thr']}, IoU 0.5")
fig.tight_layout(); fig.savefig(FIG_DIR / "recall_by_size.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
grouped(ax, ["crowded", "other"], [B["modes"]["all"]["crowded"]["map50"], B["modes"]["all"]["other"]["map50"]],
        [F["modes"]["all"]["crowded"]["map50"], F["modes"]["all"]["other"]["map50"]], "mAP@0.5 - crowded vs other scenes")
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(FIG_DIR / "crowded_scenes.png", dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (nm, R, c) in zip(axs, (("Baseline", B, CB), ("Fine-tuned", F, CF))):
    s = R["modes"]["all"]["at_conf"]
    bins = np.linspace(R["conf_thr"], 1, 25)
    ax.hist(s["conf_tp"], bins, alpha=.85, color=c, label=f"true positives (n={s['tp']})")
    ax.hist(s["conf_fp"], bins, alpha=.55, color="#555555", label=f"false positives (n={s['fp']})")
    ax.set_yscale("log"); ax.set_title(f"{nm}: confidence of detections", loc="left", fontsize=10)
    ax.set_xlabel("confidence"); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel("detections (log)")
fig.tight_layout(); fig.savefig(FIG_DIR / "confidence_distribution.png", dpi=150); plt.close(fig)

# drop the bulky raw lists from the stored JSON copies used by the report
print(open(RESULTS_DIR / "comparison_tables.md").read())
