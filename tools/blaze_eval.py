"""Score 3D body joints from existing models on rendered clips with ground truth (each clip dir: f_*.png frames and a
joints.json with per-frame camera-space joints "cam_m" and the camera's "f_px"): 12 COCO body joints, root = hip
midpoint, frames t >= 26 (comparable with 27-frame temporal models), s-MPJPE (best single scale) and PA-MPJPE; plus
plain MPJPE (root-relative, no scale: the models claim metres).

  python blaze_eval.py <out.json> <label>=<kind>:<pred dir> [...] -- <clip dir> [<clip dir> ...]

Crossed arms (2D models tend to break with arms crossed over the chest): a frame is "crossed" when a GT wrist is
past the torso midline toward the other side by > 3 cm (body frame from the GT hips). For crossed vs other frames:
elbow + wrist error in 2D (box units, as eval_render: MoveNet "movenet", BlazePose image landmarks "blaze2d", Apple
pointInImage "apple2d") and in 3D (mm after the 12-joint s-MPJPE scale, and after the PA fit).

kind blaze: <pred dir>/<clip>.jsonl from examples/blaze_clips.rs (33 BlazePose world landmarks, x right, y up, z toward
            the camera; MoveNet 2D joints "j2" in 0..1 for matching the dancer).
kind apple: <pred dir>/<clip>.jsonl from tools/vision3d.swift ({"people":[{"c17":{coco name:[x,y,z]}, "img":{name:[x,y]}}]},
            camera-relative metres). Apple's camera axes are fixed by the better of the two right-handed camera
            conventions (OpenGL: y up, z toward the viewer; OpenCV: y down, z forward), chosen ONCE over all clips and
            reported (a convention, not a per-frame fit).
"""
import json, os, sys
import numpy as np

COCO = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"]
BODY = list(range(5, 17))
BLAZE = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
W = 27

a = sys.argv[1:]; sep = a.index("--")
out_path, preds, clips = a[0], a[1:sep], a[sep + 1:]

def pa_j(p, g):
    ma, mb = p.mean(0), g.mean(0); A, B = p - ma, g - mb
    u, s, vt = np.linalg.svd(A.T @ B); r = u @ vt
    if np.linalg.det(r) < 0: u[:, -1] *= -1; s[-1] *= -1; r = u @ vt
    sc = s.sum() / (A ** 2).sum()
    return np.linalg.norm(sc * A @ r - B, axis=-1)

def pa(p, g):
    return float(pa_j(p, g).mean())

ARM = [2, 3, 4, 5]   # BODY indices of left/right elbow, left/right wrist (COCO 7..10)

def crossed(g):
    """g: [12,3] GT body joints. True when a wrist is > 3 cm past the torso midline toward the other side."""
    bx = g[6] - g[7]; bx = bx / np.linalg.norm(bx)          # right hip -> left hip
    mid = ((g[0] + g[1]) / 2 + (g[6] + g[7]) / 2) / 2
    return bool((g[4] - mid) @ bx < -0.03 or (g[5] - mid) @ bx > 0.03)

def gt(cd):
    meta = json.load(open(os.path.join(cd, "joints.json"))); S = meta["size"]; fr = meta["frames"]
    gt3 = np.array([[f["cam_m"][COCO[j]] for j in BODY] for f in fr], np.float32)
    if meta.get("axes") != "x right, y up, z toward camera":
        gt3[..., 2] *= -1   # renders before 11-25 wrote +z away from the camera
    assert np.median(gt3[..., 2]) < 0
    fpx = meta["camera"]["f_px"]; dep = -gt3[..., 2]
    gt2 = np.stack([S / 2 + fpx * gt3[..., 0] / dep, S / 2 - fpx * gt3[..., 1] / dep], -1)   # exact projection (px)
    return meta, S, gt2, gt3

def load_pred(kind, path, S, T):
    """-> per frame: list of (centre px (2,), joints [17,3] or None, {name: 2D [17,2] px})"""
    rows = [json.loads(l) for l in open(path)]
    assert len(rows) == T, f"{path}: {len(rows)} frames != {T}"
    out = []
    for r in rows:
        ppl = []
        for p in r["people"]:
            if kind == "blaze":
                j2 = np.array(p["j2"], np.float32); ok = j2[:, 2] > 0.2
                c = ((j2[ok, :2].min(0) + j2[ok, :2].max(0)) / 2 * S) if ok.any() else np.array([S / 2, S / 2])
                j = None if p.get("w") is None else np.array(p["w"], np.float32)[BLAZE]
                d2 = {"movenet": j2[:, :2] * S}
                if p.get("img"): d2["blaze2d"] = np.array(p["img"], np.float32)[BLAZE, :2] * S
            else:
                img = p.get("img") or {}
                pts = np.array([img[n] for n in COCO if n in img], np.float32).reshape(-1, 2)
                c = (pts.min(0) + pts.max(0)) / 2 * S if len(pts) else np.array([S / 2, S / 2])
                j = np.array([p["c17"].get(n, [np.nan] * 3) for n in COCO], np.float32) if p.get("c17") else None
                d2 = {"apple2d": np.array([img.get(n, [np.nan] * 2) for n in COCO], np.float32) * S}
            ppl.append((c, j, d2))
        out.append(ppl)
    return out, rows

def score(kind, d, flip_yz=False):
    agg = {"s": [], "pa": [], "raw": [], "sc": []}; per = []; miss = 0; nppl = []; ms = []
    arm = {}   # (subset, metric) -> list of per-frame mean over the 4 arm joints
    for cd in clips:
        meta, S, gt2, gt3 = gt(cd); T = len(gt3); name = os.path.basename(os.path.normpath(cd))
        pred, rows = load_pred(kind, os.path.join(d, name + ".jsonl"), S, T)
        ms += [r.get("ms3d", r.get("ms", 0)) for r in rows]; nppl += [len(p) for p in pred]
        c = {"s": [], "pa": [], "raw": [], "sc": []}
        for t in range(W - 1, T):
            g_c = (gt2[t].min(0) + gt2[t].max(0)) / 2
            cand = [(np.hypot(*(cc - g_c)), j, d2) for cc, j, d2 in pred[t]]
            if not cand: miss += 1; continue
            _, j, d2 = min(cand, key=lambda x: x[0])
            sub = "crossed" if crossed(gt3[t]) else "other"
            side = (gt2[t].max(0) - gt2[t].min(0)).max()
            for nm, q in d2.items():
                e = np.linalg.norm(q[BODY][ARM] - gt2[t][ARM], axis=-1) / side
                if np.isfinite(e).all(): arm.setdefault((sub, nm + "_box"), []).append(float(e.mean()))
            if j is None or not np.isfinite(j[BODY]).all(): miss += 1; continue
            p = j[BODY].astype(np.float64)
            if flip_yz: p = p * np.array([1, -1, -1])
            pb = p - (p[6] + p[7]) / 2
            g = gt3[t] - (gt3[t][6] + gt3[t][7]) / 2
            sc = float((pb * g).sum() / (pb * pb).sum())
            c["s"].append(np.linalg.norm(sc * pb - g, axis=-1).mean()); c["pa"].append(pa(pb, g))
            c["raw"].append(np.linalg.norm(pb - g, axis=-1).mean()); c["sc"].append(sc)
            arm.setdefault((sub, "3d_s_mm"), []).append(1000 * float(np.linalg.norm(sc * pb - g, axis=-1)[ARM].mean()))
            arm.setdefault((sub, "3d_pa_mm"), []).append(1000 * float(pa_j(pb, g)[ARM].mean()))
        for k in agg: agg[k] += c[k]
        per.append({"clip": name, "frames": len(c["s"]), "s_mpjpe_mm": round(1000 * float(np.mean(c["s"])), 1) if c["s"] else None,
                    "pa_mpjpe_mm": round(1000 * float(np.mean(c["pa"])), 1) if c["pa"] else None,
                    "mpjpe_mm": round(1000 * float(np.mean(c["raw"])), 1) if c["raw"] else None})
    r = {"frames": len(agg["s"]), "missing": miss, "people_mean": round(float(np.mean(nppl)), 2),
         "ms_p50": round(float(np.median(ms)), 2) if ms else None}
    if agg["s"]:
        r.update({"s_mpjpe_mm": round(1000 * float(np.mean(agg["s"])), 1), "pa_mpjpe_mm": round(1000 * float(np.mean(agg["pa"])), 1),
                  "mpjpe_mm": round(1000 * float(np.mean(agg["raw"])), 1), "scale_mean": round(float(np.mean(agg["sc"])), 3)})
    r["arms"] = {f"{k[0]}/{k[1]}": [round(float(np.mean(v)), 4 if k[1].endswith("box") else 1), len(v)] for k, v in sorted(arm.items())}
    return r, per

res = {"metric": "12 COCO body joints, root = hip midpoint, frames t >= 26 of each clip ", "models": {}}
for spec in preds:
    label, rest = spec.split("=", 1); kind, d = rest.split(":", 1)
    if kind == "apple":
        a0, p0 = score(kind, d, False); a1, p1 = score(kind, d, True)
        pick = 1 if a1.get("s_mpjpe_mm", 1e9) < a0.get("s_mpjpe_mm", 1e9) else 0
        r, per = (a1, p1) if pick else (a0, p0)
        r["axes"] = "OpenCV (y down, z forward) -> flipped y,z" if pick else "as given (y up, z toward the viewer)"
        r["other_axes_s_mpjpe_mm"] = (a0 if pick else a1).get("s_mpjpe_mm")
    else:
        r, per = score(kind, d)
    res["models"][label] = {"all": r, "clips": per}
    print(f"MODEL {label}: " + json.dumps(r), flush=True)
    for c in per: print(f"  {c}", flush=True)
json.dump(res, open(out_path, "w"), indent=1)
