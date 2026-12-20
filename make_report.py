"""Generate the technical report (.docx) from the measured results. Every number comes from results/*.json,
runs/<run>/training_config.json and runs/<run>/results.csv - nothing is typed in by hand."""
import argparse, json
import numpy as np, pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm
from common import RESULTS_DIR, FIG_DIR, RUNS_DIR, DATA_DIR, CLASSES

ap = argparse.ArgumentParser()
ap.add_argument("--student", default="[Your name]"); ap.add_argument("--roll", default="[Roll no.]")
ap.add_argument("--semester", default="[Semester]"); ap.add_argument("--github", default="[GitHub repository link]")
ap.add_argument("--run", default="finetune"); ap.add_argument("--out", default="Technical_Report.docx")
a = ap.parse_args()

B = json.load(open(RESULTS_DIR / "baseline_metrics.json")); F = json.load(open(RESULTS_DIR / "finetuned_metrics.json"))
S = json.load(open(DATA_DIR / "split_sizes.json")); C = json.load(open(RUNS_DIR / a.run / "training_config.json"))
R = pd.read_csv(RUNS_DIR / a.run / "results.csv"); R.columns = [c.strip() for c in R.columns]
fit = 0.1 * R["metrics/mAP50(B)"] + 0.9 * R["metrics/mAP50-95(B)"]
best_ep, n_ep = int(R["epoch"][fit.idxmax()]), int(R["epoch"].max())
mA = lambda M, m="all", k="overall": M["modes"][m][k]
pct = lambda x: f"{100 * x:.1f}%"
f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
sample_names = json.load(open(RESULTS_DIR / "sample_images.json"))

doc = Document()
sec = doc.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for s in ("left_margin", "right_margin"): setattr(sec, s, Cm(2))
sec.top_margin = sec.bottom_margin = Cm(1.8)
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(10.5)
st.paragraph_format.space_after = Pt(4); st.paragraph_format.line_spacing = 1.05
for h, sz in (("Heading 1", 13), ("Heading 2", 11)):
    doc.styles[h].font.size = Pt(sz); doc.styles[h].font.name = "Calibri"
    doc.styles[h].paragraph_format.space_before = Pt(8); doc.styles[h].paragraph_format.space_after = Pt(3)


def para(text="", bold=False, italic=False, hl=False, align=None, size=None):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold, r.italic = bold, italic
    if hl: r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if size: r.font.size = Pt(size)
    if align: p.alignment = align
    return p


def rich(parts):
    p = doc.add_paragraph()
    for t, b in parts: p.add_run(t).bold = b
    return p


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color); tcPr.append(sh)


def table(rows, header, widths=None, size=9):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(size); shade(c, "DCE6F1")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""; r = cells[i].paragraphs[0].add_run(str(v)); r.font.size = Pt(size)
            if i: cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths): c.width = Cm(w)
    for row in t.rows:
        for c in row.cells:
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
    return t


def fig(name, width, caption):
    doc.add_picture(str(FIG_DIR / name), width=Cm(width)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = para(caption, italic=True, size=9, align=WD_ALIGN_PARAGRAPH.CENTER); c.paragraph_format.space_after = Pt(6)


# ------------------------------------------------------------------ title
t = para("AI 375 Computer Vision - Assignment 2", bold=True, size=16, align=WD_ALIGN_PARAGRAPH.CENTER)
para("Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model on VisDrone", bold=True, size=13, align=WD_ALIGN_PARAGRAPH.CENTER)
p = para(f"{a.student}  |  {a.roll}  |  Semester: {a.semester}  |  Code: {a.github}", size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
for r in p.runs: r.font.highlight_color = WD_COLOR_INDEX.YELLOW if "[" in p.text else None

# ------------------------------------------------------------------ 1 intro
mb, mf = mA(B), mA(F)
doc.add_heading("1. Objective", 1)
para(f"This report measures whether fine-tuning YOLOv8 improves detection of small objects in aerial imagery. A COCO-pretrained "
     f"{C['model']} (baseline) is compared with the same architecture fine-tuned on the VisDrone2019-DET training split. "
     f"Both models are evaluated on identical test images at the same input size ({B['imgsz']} px) with identical metric code.")

# ------------------------------------------------------------------ 2 data
doc.add_heading("2. Dataset and Experimental Setup", 1)
para("VisDrone2019-DET contains drone-captured images (up to roughly 2000x1500 px) of pedestrians, vehicles and other objects in "
     "dense, partially occluded urban scenes, with 10 annotated classes: " + ", ".join(CLASSES) + ". Boxes flagged as "
     "'ignored regions' and the 'others' category were removed during conversion to YOLO format. The official splits were used, "
     "and the test split is VisDrone2019-DET test-dev (the test split that ships ground truth).")
rows = [[sp.capitalize(), S[sp]["images_used"], S[sp]["boxes"],
         f"{S[sp]['boxes'] / max(S[sp]['images_used'], 1):.1f}", S[sp]["source_zip"]] for sp in ("train", "val", "test")]
table(rows, ["Split", "Images", "Boxes", "Boxes/image", "Source"], [2.5, 2.2, 2.2, 2.6, 7.5])
sub = [sp for sp in ("train", "val", "test") if S[sp]["images_used"] < S[sp]["images_available"]]
if sub:
    para("NOTE: at least one split is a random subset (seed %d) - this is not the full dataset." % S["seed"], bold=True, hl=True)
para("Test images were never used for training, validation monitoring or model selection.", italic=True, size=9.5)

# ------------------------------------------------------------------ 3 method
doc.add_heading("3. Methodology", 1)
doc.add_heading("3.1 Models and training", 2)
para(f"Baseline: pretrained {C['model']} (COCO, 80 classes), no fine-tuning. Fine-tuned: the same architecture, initialised from the "
     f"COCO weights with a new 10-class head, trained on the VisDrone training split. The validation split monitored training and "
     f"selected best.pt (best fitness at epoch {best_ep} of {n_ep}).")
table([["Epochs", C["epochs"]], ["Batch size", C["batch"]], ["Image resolution", f"{C['imgsz']} x {C['imgsz']}"],
       ["Optimizer / momentum", f"{C['optimizer']} / {C['momentum']}"], ["Initial / final LR", f"{C['lr0']} / {float(C['lr0']) * float(C['lrf']):.5g}"],
       ["Weight decay", C["weight_decay"]], ["Random seed (deterministic)", C["seed"]],
       ["Augmentation", "Ultralytics defaults (mosaic, HSV, flip, scale)"], ["Hardware", C["_environment"]["gpu"]]],
      ["Parameter", "Value"], [6, 6], 9)
doc.add_heading("3.2 Evaluation protocol", 2)
para(f"Both models were run on all {B['n_images']} test images ({B['n_gt_boxes']} boxes) with imgsz={B['imgsz']}, NMS IoU {B['nms_iou']}, "
     f"max {B['max_det']} detections and confidence threshold 0.001 for precision/recall/mAP (Ultralytics definitions: P and R at the "
     f"max-F1 confidence, mAP averaged over classes). The COCO baseline cannot name four VisDrone classes (people, van, tricycle, "
     f"awning-tricycle), so its outputs were mapped person to pedestrian, bicycle, car, motorcycle to motor, bus and truck, and everything "
     f"else dropped. To keep the comparison honest, results are reported three ways: all 10 classes (primary), the 6 shared classes, and "
     f"class-agnostic. Per-size recall, false positives and scene density use a fixed operating point of confidence >= {B['conf_thr']} at IoU 0.5; "
     f"object size is sqrt(box area) in original pixels (small < 32, medium 32-96, large > 96). 'Crowded' scenes are test images with "
     f">= {B['crowded_gt_threshold']:.0f} ground-truth objects (top quartile; {B['n_crowded_images']} images). Speed is measured at batch size 1 "
     f"on {F['environment']['device']} over {F['timing']['n_images']} images after 10 warm-up images, covering pre-processing, inference and NMS "
     f"(not JPEG decoding).")

# ------------------------------------------------------------------ 4 results
doc.add_heading("4. Results", 1)
tm = lambda M, k: M["timing"][k]
rows = [[n, f3(mb[k]), f3(mf[k]), f"{mf[k] - mb[k]:+.3f}"] for k, n in
        (("precision", "Precision"), ("recall", "Recall"), ("map50", "mAP@0.5"), ("map50_95", "mAP@0.5:0.95"))]
rows += [["Inference time (ms/image)", f"{tm(B, 'inference_ms'):.1f}", f"{tm(F, 'inference_ms'):.1f}", f"{tm(F, 'inference_ms') - tm(B, 'inference_ms'):+.1f}"],
         ["Total time incl. NMS (ms/image)", f"{tm(B, 'total_ms'):.1f}", f"{tm(F, 'total_ms'):.1f}", f"{tm(F, 'total_ms') - tm(B, 'total_ms'):+.1f}"],
         ["FPS", f"{tm(B, 'fps'):.1f}", f"{tm(F, 'fps'):.1f}", f"{tm(F, 'fps') - tm(B, 'fps'):+.1f}"]]
para("Table 2. Baseline vs fine-tuned on the test split (all 10 classes).", italic=True, size=9)
table(rows, ["Metric", "Baseline (COCO)", "Fine-tuned (VisDrone)", "Change"], [6, 3.5, 4, 2.5])
rows = []
for m, nm in (("shared", "6 shared classes"), ("agnostic", "Class-agnostic")):
    rows.append([nm, f3(mA(B, m)["precision"]), f3(mA(F, m)["precision"]), f3(mA(B, m)["recall"]), f3(mA(F, m)["recall"]),
                 f3(mA(B, m)["map50"]), f3(mA(F, m)["map50"]), f3(mA(B, m)["map50_95"]), f3(mA(F, m)["map50_95"])])
para("")
para("Table 3. Same comparison under fairer class handling (B = baseline, F = fine-tuned).", italic=True, size=9)
table(rows, ["Mode", "P (B)", "P (F)", "R (B)", "R (F)", "mAP50 (B)", "mAP50 (F)", "mAP50-95 (B)", "mAP50-95 (F)"], [3, 1.6, 1.6, 1.6, 1.6, 1.9, 1.9, 2.2, 2.2], 8)
if "native_val" in F:
    nv = F["native_val"]
    para(f"Cross-check: Ultralytics' own model.val() on the fine-tuned model gives P={nv['precision']:.3f}, R={nv['recall']:.3f}, "
         f"mAP50={nv['map50']:.3f}, mAP50-95={nv['map50_95']:.3f}.", size=9.5, italic=True)
fig("metrics_comparison.png", 17, "Figure 1. Baseline vs fine-tuned metrics in three class-handling modes.")
fig("loss_curves.png", 17, "Figure 2. Training/validation losses and validation mAP per epoch.")
fig("recall_by_size.png", 12.5, f"Figure 3. Recall at conf >= {B['conf_thr']} by ground-truth object size.")
big = sample_names[0].replace(".jpg", "")
fig(f"sample_{big}.png", 17, "Figure 4. Ground truth, baseline and fine-tuned detections on one test image (more in figures/).")

# ------------------------------------------------------------------ 5 analysis
doc.add_heading("5. Analysis", 1)
para("[Auto-drafted from the measured numbers. Rewrite in your own words and add what you see in the sample images, then delete this note.]", italic=True, hl=True, size=9.5)
ob, of_ = B["modes"]["all"]["at_conf"], F["modes"]["all"]["at_conf"]
ab, af = B["modes"]["agnostic"]["at_conf"], F["modes"]["agnostic"]["at_conf"]
sm = "small (<32px)"
d_map = mf["map50"] - mb["map50"]
rich([("Does fine-tuning improve small-object detection? ", True),
      (f"{'Yes' if d_map > 0 and (af['recall_by_size'][sm] or 0) > (ab['recall_by_size'][sm] or 0) else 'Not clearly'}. "
       f"Overall mAP@0.5 changed from {f3(mb['map50'])} to {f3(mf['map50'])} ({d_map:+.3f}). For the {ab['gt_by_size'][sm]} small objects (< 32 px), "
       f"class-agnostic recall moved from {pct(ab['recall_by_size'][sm] or 0)} to {pct(af['recall_by_size'][sm] or 0)} and class-aware recall from "
       f"{pct(ob['recall_by_size'][sm] or 0)} to {pct(of_['recall_by_size'][sm] or 0)}. Medium objects: "
       f"{pct(ab['recall_by_size']['medium (32-96px)'] or 0)} to {pct(af['recall_by_size']['medium (32-96px)'] or 0)} (class-agnostic). "
       + ("A plausible reason is the domain gap: COCO contains few top-down views of tiny vehicles and people, whereas VisDrone training teaches the detector this appearance and scale range."
        if d_map > 0 else "Check the training curves and sample images for under-training or a configuration problem before drawing conclusions."), False)])
rich([("Which model has better precision and recall? ", True),
      (f"Precision {f3(mb['precision'])} (baseline) vs {f3(mf['precision'])} (fine-tuned); recall {f3(mb['recall'])} vs {f3(mf['recall'])}. "
       f"At the fixed operating point (conf >= {B['conf_thr']}) precision is {pct(ob['precision'])} vs {pct(of_['precision'])} and recall {pct(ob['recall'])} vs {pct(of_['recall'])}. "
       f"Restricting to the 6 shared classes, recall is {f3(mA(B, 'shared')['recall'])} vs {f3(mA(F, 'shared')['recall'])}, "
       "which separates the effect of learning aerial appearance from the baseline's inability to name four classes.", False)])
rich([("Does fine-tuning introduce false positives? ", True),
      (f"At conf >= {B['conf_thr']} the baseline produces {ob['fp_per_image']:.1f} false positives per image and the fine-tuned model {of_['fp_per_image']:.1f}; "
       f"their mean confidence is {f3(ob['mean_conf_fp'])} vs {f3(of_['mean_conf_fp'])}, against {f3(ob['mean_conf_tp'])} vs {f3(of_['mean_conf_tp'])} for true positives. "
       + ("The fine-tuned model therefore emits more false detections in absolute terms; this can happen even when precision does not fall, because it also finds far more objects in dense scenes. "
          if of_['fp_per_image'] > ob['fp_per_image'] else "The fine-tuned model therefore emits fewer false detections per image than the baseline. ")
       + "Some 'false positives' are also real but unlabelled objects or objects inside VisDrone ignored regions (Figure 5).", False)])
cb, cf, ob2, of2 = B["modes"]["all"]["crowded"], F["modes"]["all"]["crowded"], B["modes"]["all"]["other"], F["modes"]["all"]["other"]
rich([("Does it perform better on crowded scenes? ", True),
      (f"In crowded images (>= {B['crowded_gt_threshold']:.0f} objects) mAP@0.5 is {f3(cb['map50'])} (baseline) vs {f3(cf['map50'])} (fine-tuned) and recall at the operating point "
       f"{pct(cb['recall'])} vs {pct(cf['recall'])}; in the remaining images mAP@0.5 is {f3(ob2['map50'])} vs {f3(of2['map50'])}. "
       f"The detection cap of {B['max_det']} per image and NMS suppression of heavily overlapping neighbours both limit what any model can recover in the densest scenes.", False)])
rich([("What limitations remain? ", True),
      (f"Even after fine-tuning, small-object recall is {pct(af['recall_by_size'][sm] or 0)} (class-agnostic). Images of up to ~2000x1500 px are downsized to {B['imgsz']} px, so a 20 px object "
       f"shrinks to roughly {20 * B['imgsz'] / 2000:.0f} px; higher resolution or tiled (sliced) inference would help at higher cost. Other limitations: confusable classes (pedestrian/people, car/van), "
       "occlusion, a single training run (no confidence intervals), and a baseline evaluated through an approximate class mapping.", False)])
fig("confidence_distribution.png", 15, "Figure 5. Confidence of true and false positives (conf >= 0.25).")

# ------------------------------------------------------------------ 6 conclusion
doc.add_heading("6. Conclusions", 1)
para(f"Fine-tuning YOLOv8 on VisDrone changed test mAP@0.5 from {f3(mb['map50'])} to {f3(mf['map50'])} and mAP@0.5:0.95 from {f3(mb['map50_95'])} to {f3(mf['map50_95'])}, "
     f"with inference time {tm(B, 'total_ms'):.1f} ms vs {tm(F, 'total_ms'):.1f} ms per image (same architecture, so speed is essentially unchanged). "
     "The per-size and crowded-scene breakdowns above show where the change comes from and what remains hard. Reproduction steps, seeds and environment are in README.txt.")
para(f"Code, notebook and outputs: {a.github}", bold=True)
doc.save(a.out); print("saved", a.out)
