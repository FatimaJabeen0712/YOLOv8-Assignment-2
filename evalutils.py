"""Matching + metric helpers shared by evaluate.py and visualize.py."""
import numpy as np, torch
from ultralytics.utils.metrics import box_iou, ap_per_class

IOUV = np.linspace(0.5, 0.95, 10)
SIZE_BINS = {"small (<32px)": (0, 32), "medium (32-96px)": (32, 96), "large (>96px)": (96, 1e9)}


def iou_matrix(gt_boxes, pred_boxes):
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pred_boxes)))
    return box_iou(torch.from_numpy(gt_boxes).float(), torch.from_numpy(pred_boxes).float()).numpy()


def match_tp(gt_cls, gt_boxes, p_cls, p_boxes):
    """Ultralytics-style TP matrix (n_pred, 10 IoU thresholds), class-aware, one-to-one."""
    correct = np.zeros((len(p_cls), len(IOUV)), dtype=bool)
    if len(gt_cls) == 0 or len(p_cls) == 0:
        return correct
    iou = iou_matrix(gt_boxes, p_boxes) * (gt_cls[:, None] == p_cls[None, :])
    for i, th in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= th)).T
        if m.shape[0]:
            if m.shape[0] > 1:
                m = np.concatenate([m, iou[m[:, 0], m[:, 1]][:, None]], 1)
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[m[:, 2].argsort()[::-1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1].astype(int), i] = True
    return correct


def greedy_match(gt_cls, gt_boxes, p_cls, p_boxes, p_conf, thr=0.5):
    """Greedy confidence-ordered matching at a single IoU. Returns (gt_matched[G], pred_is_tp[P])."""
    g_m, p_tp = np.zeros(len(gt_cls), bool), np.zeros(len(p_cls), bool)
    if len(gt_cls) == 0 or len(p_cls) == 0:
        return g_m, p_tp
    iou = iou_matrix(gt_boxes, p_boxes) * (gt_cls[:, None] == p_cls[None, :])
    for j in np.argsort(-p_conf):
        col = np.where(g_m, 0, iou[:, j])
        i = int(col.argmax())
        if col[i] >= thr:
            g_m[i], p_tp[j] = True, True
    return g_m, p_tp


def prepare(rec, mode, shared):
    """Return (gt_cls, gt_boxes, p_cls, p_boxes, p_conf) for an evaluation mode.
    all = 10 VisDrone classes; shared = only classes the COCO baseline can output; agnostic = ignore class."""
    gc, gb, pc, pb, pf = rec["gt_cls"], rec["gt_boxes"], rec["p_cls"], rec["p_boxes"], rec["p_conf"]
    if mode == "shared":
        gk, pk = np.isin(gc, shared), np.isin(pc, shared)
        gc, gb, pc, pb, pf = gc[gk], gb[gk], pc[pk], pb[pk], pf[pk]
    elif mode == "agnostic":
        gc, pc = np.zeros_like(gc), np.zeros_like(pc)
    return gc, gb, pc, pb, pf


def ap_summary(preps):
    """mP, mR (at max-F1 conf), mAP50, mAP50-95 over a list of prepared images (ultralytics definition)."""
    tps, confs, pcls, tcls = [], [], [], []
    for gc, gb, pc, pb, pf in preps:
        tps.append(match_tp(gc, gb, pc, pb)); confs.append(pf); pcls.append(pc); tcls.append(gc)
    tp, conf, pcls, tcls = map(np.concatenate, (tps, confs, pcls, tcls))
    if len(tcls) == 0 or len(tp) == 0:
        return dict(precision=0.0, recall=0.0, map50=0.0, map50_95=0.0)
    out = ap_per_class(tp, conf, pcls, tcls)
    p, r, ap = out[2], out[3], out[5]
    return dict(precision=float(p.mean()), recall=float(r.mean()),
                map50=float(ap[:, 0].mean()), map50_95=float(ap.mean()))


def threshold_stats(preps, conf_thr=0.25):
    """Counts at a fixed operating point (conf >= conf_thr, IoU 0.5): TP/FP/FN, per-size recall, confidences."""
    tp = fp = n_gt = 0
    size_tot = {k: 0 for k in SIZE_BINS}; size_hit = {k: 0 for k in SIZE_BINS}
    conf_tp, conf_fp = [], []
    for gc, gb, pc, pb, pf in preps:
        k = pf >= conf_thr
        pc2, pb2, pf2 = pc[k], pb[k], pf[k]
        g_m, p_tp = greedy_match(gc, gb, pc2, pb2, pf2, 0.5)
        tp += int(p_tp.sum()); fp += int((~p_tp).sum()); n_gt += len(gc)
        conf_tp += pf2[p_tp].tolist(); conf_fp += pf2[~p_tp].tolist()
        if len(gc):
            side = np.sqrt((gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1]))
            for name, (lo, hi) in SIZE_BINS.items():
                s = (side >= lo) & (side < hi)
                size_tot[name] += int(s.sum()); size_hit[name] += int((g_m & s).sum())
    return dict(conf_thr=conf_thr, tp=tp, fp=fp, fn=n_gt - tp, n_gt=n_gt,
                precision=tp / max(tp + fp, 1), recall=tp / max(n_gt, 1),
                fp_per_image=fp / max(len(preps), 1),
                recall_by_size={k: (size_hit[k] / size_tot[k] if size_tot[k] else None) for k in SIZE_BINS},
                gt_by_size=size_tot,
                mean_conf_tp=float(np.mean(conf_tp)) if conf_tp else None,
                mean_conf_fp=float(np.mean(conf_fp)) if conf_fp else None,
                conf_tp=conf_tp, conf_fp=conf_fp)
