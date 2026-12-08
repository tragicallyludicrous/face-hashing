"""Re-embed test 1's images (padded, so faces filling the frame are still detected) and summarise:
per row, cosine to its target vector, to Zack's centroid, and between that row's own images."""

import json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis

OUT = Path("work/arc2face")
app = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
saved = json.load(open(OUT / "results.json"))
meta = saved["meta"]


def embed(path):
    img = cv2.imread(str(path))
    m = img.shape[0] // 3
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE)  # SCRFD misses faces that fill the frame
    faces = app.get(img)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.embedding / np.linalg.norm(f.embedding)


# rebuild the targets from test 1's saved basis and seeds
import sys  # noqa: E402

import test_arc2face_targets as T  # noqa: E402

rows = {}
for p in sorted(OUT.glob("*_s*.png")):
    rows.setdefault(p.name.split("_")[0], []).append((p.name, embed(p)))

summary = {}
for row, items in rows.items():
    target = T.zack_c if row == "zack" else T.personas[row]
    E = [e for _, e in items if e is not None]
    pair = [float(E[i] @ E[j]) for i in range(len(E)) for j in range(i + 1, len(E))]
    summary[row] = {
        "detected": f"{len(E)}/{len(items)}",
        "cos_to_target": round(float(np.mean([e @ target for e in E])), 3),
        "cos_to_zack": round(float(np.mean([e @ T.zack_c for e in E])), 3),
        "within_row": round(float(np.mean(pair)), 3) if pair else None,
        "per_image_to_target": {n: (None if e is None else round(float(e @ target), 3)) for n, e in items},
    }
    if row != "zack":
        others = [e2 for r2, it2 in rows.items() if r2 not in (row, "zack") for _, e2 in it2 if e2 is not None]
        summary[row]["to_other_personas"] = round(float(np.mean([a @ b for a in E for b in others])), 3)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
for row, s in summary.items():
    print(row, {k: v for k, v in s.items() if k != "per_image_to_target"})
