"""Step B of the FLAME persona warp (gen .venv): reshape the head outline, then swap the inner face.

1. Warp: thin-plate-spline field through the projected FLAME vertices (flame_geometry.py output),
   moving Zack's head outline to the persona's, held at zero on a ring around the head and the image
   border so the background stays put.
2. Swap: inswapper_128 with the persona's buffalo_l vector (same seeds as test 4).
Scores every stage with buffalo_l and Arc2Face's arcface.onnx, and writes a contact sheet.
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import RBFInterpolator

from paths import LOCAL as FH
sys.path.insert(0, str(FH))
from persona import gaussians, persona_seed  # noqa: E402

GEO = Path("work/flame")
OUT = Path("work/flame_warp")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
PERSONAS = ["p2", "p3", "p4"]
SECRET = hashlib.sha256(b"facehash-test-secret").digest()
TOKEN = hashlib.sha256(b"facehash-test-token").digest()
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)  # noqa: E731


def warp_field(g, step=8):
    """Backward map (map_x, map_y): output pixel at a persona vertex samples the photo at Zack's vertex."""
    H, W = (int(x) for x in g["size"])
    keep = g["keep"]
    dst, src = g["xy_dst"][keep][::5], g["xy_src"][keep][::5]
    lo, hi = g["xy_src"][keep].min(0), g["xy_src"][keep].max(0)
    c, r = (lo + hi) / 2, (hi - lo) / 2
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ring = c + 1.6 * r * np.stack([np.cos(t), np.sin(t)], 1)  # beyond the hair: zero displacement
    e = np.linspace(0, 1, 16)
    border = np.concatenate([np.stack([e * W, 0 * e], 1), np.stack([e * W, H + 0 * e], 1),
                             np.stack([0 * e, e * H], 1), np.stack([W + 0 * e, e * H], 1)])
    pts = np.concatenate([dst, ring, border])
    disp = np.concatenate([src - dst, np.zeros((len(ring) + len(border), 2))])
    rbf = RBFInterpolator(pts, disp, kernel="thin_plate_spline", smoothing=2.0)
    gy, gx = np.mgrid[0:H:step, 0:W:step]
    d = rbf(np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)).reshape(gx.shape + (2,))
    dx = cv2.resize(d[..., 0].astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(d[..., 1].astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return X + dx, Y + dy


buf = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
buf.prepare(ctx_id=-1, det_size=(640, 640))
a2f = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
a2f.prepare(ctx_id=-1, det_size=(640, 640))
swapper = get_model(str(Path.home() / ".insightface/models/inswapper_128.onnx"), providers=["CPUExecutionProvider"])


def largest(app, img):
    m = max(img.shape[:2]) // 4
    faces = app.get(cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE))
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def emb(app, img):
    return unit(largest(app, img).embedding.astype(np.float64))


class Src:
    def __init__(self, v):
        self.normed_embedding = v.astype(np.float32)


def swap(img, vec):
    """inswapper on the largest face; works on a padded copy because the detector misses faces that fill the frame."""
    m = max(img.shape[:2]) // 4
    padded = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE)
    target = max(buf.get(padded), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return swapper.get(padded, target, Src(vec), paste_back=True)[m:-m, m:-m]


b = np.load("work/inswapper/basis_buffalo.npz")
mu, V, sigma = b["arr_0"], b["arr_1"], b["arr_2"]
vecs = {p: unit(mu + (sigma * gaussians(persona_seed(SECRET, TOKEN, p), len(sigma), b"facehash-v2/arcface")) @ V) for p in PERSONAS}
originals = {ph: cv2.imread(str(GEO / f"{ph}.png")) for ph in PHOTOS}
zack_buf = unit(np.mean([emb(buf, i) for i in originals.values()], axis=0))
zack_a2f = unit(np.mean([emb(a2f, i) for i in originals.values()], axis=0))
boxes = {}  # square face crops per photo, for contact sheets
for ph, img in originals.items():
    f = largest(buf, img)
    m = max(img.shape[:2]) // 4
    x0, y0, x1, y1 = f.bbox - m
    hgt, wid = img.shape[:2]
    side = min(1.6 * max(x1 - x0, y1 - y0), hgt, wid)
    left = int(min(max((x0 + x1) / 2 - side / 2, 0), wid - side))
    top = int(min(max((y0 + y1) / 2 - side / 2, 0), hgt - side))
    boxes[ph] = (left, top, left + int(side), top + int(side))


def main():
    rows = []
    for p in PERSONAS:
        for ph in PHOTOS:
            img = originals[ph]
            mx, my = warp_field(np.load(GEO / f"{ph}_{p}.npz"))
            warped = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            stages = {"swap": swap(img, vecs[p]), "warp": warped, "warp+swap": swap(warped, vecs[p])}
            for st, im in stages.items():
                cv2.imwrite(str(OUT / f"{p}_{ph}_{st.replace('+', '_')}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
                eb, ea = emb(buf, im), emb(a2f, im)
                rows.append({"persona": p, "photo": ph, "stage": st, "buf_to_persona": float(eb @ vecs[p]),
                             "buf_to_zack": float(eb @ zack_buf), "a2f_to_zack": float(ea @ zack_a2f)})
                print(p, ph, f"{st:9s} persona {rows[-1]['buf_to_persona']:+.3f}  zack buf {rows[-1]['buf_to_zack']:+.3f}  a2f {rows[-1]['a2f_to_zack']:+.3f}", flush=True)
    json.dump(rows, open(OUT / "results.json", "w"), indent=1)
    for st in ["swap", "warp", "warp+swap"]:
        R = [r for r in rows if r["stage"] == st]
        print(f"{st:9s} mean: persona {np.mean([r['buf_to_persona'] for r in R]):+.3f}  zack buf {np.mean([r['buf_to_zack'] for r in R]):+.3f}  zack a2f {np.mean([r['a2f_to_zack'] for r in R]):+.3f}")

    # contact sheet: per photo, original | swap only | warp only | warp+swap, one row per persona
    S, LW, TOP = 230, 110, 30
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    cols = [(ph, st) for ph in PHOTOS for st in ["original", "swap", "warp", "warp+swap"]]
    sheet = Image.new("RGB", (LW + len(cols) * S, TOP + len(PERSONAS) * S), "white")
    d = ImageDraw.Draw(sheet)
    for j, (ph, st) in enumerate(cols):
        d.text((LW + j * S + 6, 6), f"photo {ph[-1]} · {st}", fill="black", font=font)
    for r, p in enumerate(PERSONAS):
        y = TOP + r * S
        d.text((8, y + S // 2 - 8), f"persona {p[1]}", fill="black", font=font)
        for j, (ph, st) in enumerate(cols):
            im = originals[ph] if st == "original" else cv2.imread(str(OUT / f"{p}_{ph}_{st.replace('+', '_')}.jpg"))
            sheet.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).crop(boxes[ph]).resize((S, S)), (LW + j * S, y))
    sheet.save("work/flame_warp_sheet.jpg", quality=86)
    print(sheet.size)


if __name__ == "__main__":
    main()
