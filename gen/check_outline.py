"""Did the face outline actually move to the persona's? Compare detected jaw/cheek contour landmarks
(InsightFace 2d106, points 0-32) on the original and on each output with the move FLAME predicts at
those points (dst - src of the nearest projected FLAME vertex)."""

import json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

GEO, OUT = Path("work/flame"), Path("work/flame_warp")
app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "landmark_2d_106"], providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def contour(img):
    m = max(img.shape[:2]) // 4  # the detector misses faces that fill the frame
    faces = app.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.landmark_2d_106[:33].astype(np.float64) - m


res = {}
for g in sorted(GEO.glob("*_p*.npz")):
    ph, p = g.stem.rsplit("_", 1)
    geo = np.load(g)
    src, dst = geo["xy_src"][geo["keep"]], geo["xy_dst"][geo["keep"]]
    c0 = contour(cv2.imread(str(GEO / f"{ph}.png")))
    nearest = np.argmin(np.linalg.norm(src[None] - c0[:, None], axis=2), axis=1)
    want = dst[nearest] - src[nearest]
    swap0 = contour(cv2.imread(str(OUT / f"{p}_{ph}_swap.jpg")))
    # each warp is measured against its own unwarped baseline, so inswapper's landmark shifts cancel
    for name, after, before in [("warp − original", "warp", c0), ("warp+swap − swap", "warp_swap", swap0)]:
        got = contour(cv2.imread(str(OUT / f"{p}_{ph}_{after}.jpg"))) - before
        achieved = float(np.sum(got * want) / np.sum(want * want))  # share of the predicted move realised
        res[f"{p}/{ph}/{name}"] = {"predicted_px": round(float(np.linalg.norm(want, axis=1).mean()), 1),
                                   "moved_px": round(float(np.linalg.norm(got, axis=1).mean()), 1),
                                   "share_of_predicted": round(achieved, 2)}
        print(p, ph, name, res[f"{p}/{ph}/{name}"])
    jitter = np.linalg.norm(swap0 - c0, axis=1).mean()  # how far the swap alone moves the contour
    res[f"{p}/{ph}/swap − original"] = {"moved_px": round(float(jitter), 1)}
    print(p, ph, "swap − original", res[f"{p}/{ph}/swap − original"])
json.dump(res, open(OUT / "outline.json", "w"), indent=1)
for name in ["warp − original", "warp+swap − swap"]:
    v = [r["share_of_predicted"] for k, r in res.items() if k.endswith(name)]
    print(f"{name}: share of predicted move, median {np.median(v):.2f}, range {min(v):.2f}..{max(v):.2f}")
print("swap − original contour shift, mean px:", round(float(np.mean([r["moved_px"] for k, r in res.items() if k.endswith("swap − original")])), 1))
