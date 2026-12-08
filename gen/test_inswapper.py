"""Test 4: local face swapping with InsightFace's inswapper_128, driven by buffalo_l ArcFace vectors.

Step 1: donors from two clean synthetic SFHQ photos (vectors real faces actually produce).
Step 2: facehash personas 2-4 sampled from a PCA of buffalo_l space over the 1,450 SFHQ faces,
        same seed formula and test key as test 1.
Step 3: GFPGAN 1.4 (FaceFusion's ONNX export) on every swap, to see what restoration adds.
Scores: ArcFace cosine in buffalo_l (the space inswapper was trained against) and in Arc2Face's
separate arcface.onnx (an independent check).
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model

from paths import LOCAL as FH
sys.path.insert(0, str(FH))
from build_basis import fit  # noqa: E402
from persona import gaussians, persona_seed  # noqa: E402

OUT = Path("work/inswapper")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
DONORS = {"d1": "work/sfhq/sfhq_000420.jpg", "d2": "work/sfhq/sfhq_000360.jpg"}
SECRET = hashlib.sha256(b"facehash-test-secret").digest()
TOKEN = hashlib.sha256(b"facehash-test-token").digest()
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731

buf = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])  # ~/.insightface/models/buffalo_l
buf.prepare(ctx_id=-1, det_size=(640, 640))
a2f = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])  # Arc2Face's arcface.onnx
a2f.prepare(ctx_id=-1, det_size=(640, 640))
swapper = get_model(str(Path.home() / ".insightface/models/inswapper_128.onnx"), providers=["CPUExecutionProvider"])


def largest(app, img):
    m = max(img.shape[:2]) // 4
    faces = app.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])) if faces else None


def emb(app, img):
    f = largest(app, img)
    return None if f is None else unit(f.embedding.astype(np.float64))


def load(path, max_side=1536):
    img = cv2.imread(str(path))
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


# ---- GFPGAN 1.4 (ONNX), aligned to the FFHQ-512 five-point template, pasted back with a feathered mask ----
gfp = ort.InferenceSession("models/gfpgan_1.4.onnx", providers=["CPUExecutionProvider"])
FFHQ_512 = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                     [0.39308822, 0.72541100], [0.61150205, 0.72490465]]) * 512


def restore(img):
    """GFPGAN on the largest face. Returns (image, applied); applied is False when no face is found."""
    pad = max(img.shape[:2]) // 4
    f = buf.get(cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE))
    if not f:
        return img, False
    f = max(f, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    M, _ = cv2.estimateAffinePartial2D(f.kps - pad, FFHQ_512, method=cv2.LMEDS)
    crop = cv2.warpAffine(img, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    x = (crop[:, :, ::-1].astype(np.float32) / 255 - 0.5) / 0.5
    y = gfp.run(None, {gfp.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    out = ((np.clip(y.transpose(1, 2, 0), -1, 1) + 1) / 2 * 255)[:, :, ::-1].astype(np.uint8)
    mask = np.zeros((512, 512), np.float32)
    cv2.rectangle(mask, (40, 40), (472, 472), 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 20)
    Mi = cv2.invertAffineTransform(M)
    h, w = img.shape[:2]
    back = cv2.warpAffine(out, Mi, (w, h)).astype(np.float32)
    m = cv2.warpAffine(mask, Mi, (w, h))[:, :, None]
    return (back * m + img.astype(np.float32) * (1 - m)).astype(np.uint8), True


class Src:  # inswapper only reads .normed_embedding from the source face
    def __init__(self, v):
        self.normed_embedding = v.astype(np.float32)


def swap(img, vec):
    target = max(buf.get(img), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return swapper.get(img, target, Src(vec), paste_back=True)


# ---- identities ----
zack_imgs = {p.stem: load(p) for p in sorted((FH / "in").glob("zack-normal-*.jpeg"))}
zack_buf = unit(np.mean([emb(buf, i) for i in zack_imgs.values()], axis=0))
zack_a2f = unit(np.mean([emb(a2f, i) for i in zack_imgs.values()], axis=0))

basis = OUT / "basis_buffalo.npz"
if not basis.exists():
    E = [e for p in sorted(Path("work/sfhq").glob("*.jpg")) if (e := emb(buf, cv2.imread(str(p)))) is not None]
    np.savez(basis, *fit(np.array(E), var=0.95), n=len(E))
b = np.load(basis)
mu, V, sigma = b["arr_0"], b["arr_1"], b["arr_2"]
print(f"buffalo_l basis: {len(sigma)} axes from {int(b['n'])} synthetic faces")

ids = {}
for d, path in DONORS.items():
    img = cv2.imread(path)
    ids[d] = {"kind": "donor", "buf": emb(buf, img), "a2f": emb(a2f, img)}
for p in ["p2", "p3", "p4"]:
    v = unit(mu + (sigma * gaussians(persona_seed(SECRET, TOKEN, p), len(sigma), b"facehash-v2/arcface")) @ V)
    ids[p] = {"kind": "persona", "buf": v, "a2f": None}

# ---- swap, restore, score ----
rows = []
for name, idv in ids.items():
    for ph in PHOTOS:
        raw = swap(zack_imgs[ph], idv["buf"])
        restored, applied = restore(raw)
        if not applied:
            print(name, ph, "gfpgan SKIPPED: no face found for restoration", flush=True)
        for stage, img in [("raw", raw)] + ([("gfpgan", restored)] if applied else []):
            cv2.imwrite(str(OUT / f"{name}_{ph}_{stage}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            eb, ea = emb(buf, img), emb(a2f, img)
            rows.append({
                "id": name, "kind": idv["kind"], "photo": ph, "stage": stage,
                "buf_to_id": float(eb @ idv["buf"]), "buf_to_zack": float(eb @ zack_buf),
                "a2f_to_id": None if idv["a2f"] is None else float(ea @ idv["a2f"]), "a2f_to_zack": float(ea @ zack_a2f),
                "a2f_vec": ea.tolist(),
            })
            print(name, ph, stage, f"buf id {rows[-1]['buf_to_id']:+.3f} zack {rows[-1]['buf_to_zack']:+.3f} | "
                  f"a2f id {rows[-1]['a2f_to_id'] if rows[-1]['a2f_to_id'] is None else round(rows[-1]['a2f_to_id'], 3)} zack {rows[-1]['a2f_to_zack']:+.3f}", flush=True)

# consistency: same identity across the 3 photos, in Arc2Face space (the independent model)
summary = {}
for name in ids:
    for stage in ["raw", "gfpgan"]:
        R = [r for r in rows if r["id"] == name and r["stage"] == stage]
        if not R:
            continue
        E = [np.array(r["a2f_vec"]) for r in R]
        summary[f"{name}/{stage}"] = {
            k: round(float(np.mean([r[k] for r in R])), 3) if R[0][k] is not None else None
            for k in ["buf_to_id", "buf_to_zack", "a2f_to_id", "a2f_to_zack"]
        } | {"n": len(R), "a2f_within": round(float(np.mean([E[i] @ E[j] for i in range(len(E)) for j in range(i + 1, len(E))])), 3) if len(E) > 1 else None}

# what restoration changes: paired (raw → gfpgan) deltas, only where GFPGAN actually ran
by = {(r["id"], r["photo"], r["stage"]): r for r in rows}
pairs = [(by[(i, p, "raw")], g) for (i, p, s), g in by.items() if s == "gfpgan"]
summary["gfpgan_paired_deltas"] = {"n": len(pairs)} | {
    k: {"mean": round(float(np.mean([g[k] - r[k] for r, g in pairs])), 3),
        "rose_in": int(sum(g[k] > r[k] for r, g in pairs))}
    for k in ["buf_to_id", "buf_to_zack", "a2f_to_zack"]
}
for r in rows:
    r.pop("a2f_vec")
json.dump({"rows": rows, "summary": summary}, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
