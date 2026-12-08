"""Test 8: FaceFusion's HyperSwap 256 (1a, 1b) vs inswapper_128, on test 7's cached arm-A 2K edits.

HyperSwap takes the normalised ArcFace w600k_r50 vector directly (FaceFusion prepare_source_embedding,
type 'hyperswap'), so the buffalo_l persona vectors are used as they are, if FaceFusion's
arcface_w600k_r50 matches buffalo_l's w600k_r50 (checked first, on a donor face).
Preprocessing follows FaceFusion: 5-point warp to the arcface_128 template at 256 px, RGB, mean/std 0.5,
box mask with blur 0.3, paste back; face_swapper_weight 0.5 (no blending with the target vector).
"""

import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2

OUT = Path("work/hyperswap")
OUT.mkdir(parents=True, exist_ok=True)
CASES = [("p3", "zack-normal-09"), ("p2", "zack-normal-03"), ("p2", "zack-normal-04")]

# ---- 1. is FaceFusion's recogniser the same model as buffalo_l's? ----
ff_rec = ort.InferenceSession("models/arcface_w600k_r50.onnx", providers=["CPUExecutionProvider"])
donor = cv2.imread("work/sfhq/sfhq_000420.jpg")
face = fw.largest(fw.buf, donor)
m = max(donor.shape[:2]) // 4
from insightface.utils import face_align  # noqa: E402

crop = face_align.norm_crop(donor, face.kps - m, 112)  # buffalo_l's own alignment
x = ((crop[:, :, ::-1].astype(np.float32) / 127.5) - 1).transpose(2, 0, 1)[None]
ff = ff_rec.run(None, {"input": x})[0][0]
ff /= np.linalg.norm(ff)
print(f"FaceFusion arcface_w600k_r50 vs buffalo_l w600k_r50, same aligned crop: cosine {float(ff @ face.normed_embedding):.4f}")



def with_frames(p, edited, swapped):
    a = (f2.frame_mask(edited, f2.parse(edited)) if f2.look[p]["eyewear"] else np.zeros(edited.shape[:2], np.float32))[..., None]
    return (a * edited + (1 - a) * swapped).astype(np.uint8)


rows, finals = [], {}
for p, ph in CASES:
    edited = cv2.resize(cv2.imread(f"work/ab/A_{p}_{ph}_edit.png"), fw.originals[ph].shape[1::-1], interpolation=cv2.INTER_AREA)
    for name, fn in [("inswapper_128", lambda im: fw.swap(im, fw.vecs[p])),
                     ("hyperswap_1a_256", lambda im: f2.hyperswap(im, fw.vecs[p], "hyperswap_1a_256")),
                     ("hyperswap_1b_256", lambda im: f2.hyperswap(im, fw.vecs[p], "hyperswap_1b_256"))]:
        final = with_frames(p, edited, fn(edited))
        finals[(name, p, ph)] = final
        cv2.imwrite(str(OUT / f"{name}_{p}_{ph}.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 95])
        eb, ea = fw.emb(fw.buf, final), fw.emb(fw.a2f, final)
        rows.append({"swapper": name, "persona": p, "photo": ph, "buf_to_persona": float(eb @ fw.vecs[p]),
                     "buf_to_zack": float(eb @ fw.zack_buf), "a2f_to_zack": float(ea @ fw.zack_a2f)})
        r = rows[-1]
        print(f"{name:17s} {p} {ph}  persona {r['buf_to_persona']:+.3f}  zack buf {r['buf_to_zack']:+.3f}  a2f {r['a2f_to_zack']:+.3f}")
json.dump(rows, open(OUT / "results.json", "w"), indent=1)

# ---- close-ups: face crop at full resolution, one row per case ----
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
names = ["inswapper_128", "hyperswap_1a_256", "hyperswap_1b_256"]
S = 420
sheet = Image.new("RGB", (len(names) * S, len(CASES) * (S + 30)), "white")
d = ImageDraw.Draw(sheet)
for r, (p, ph) in enumerate(CASES):
    f = fw.largest(fw.buf, fw.originals[ph])
    pad = max(fw.originals[ph].shape[:2]) // 4
    x0, y0, x1, y1 = (f.bbox - pad).astype(int)
    s = int(1.15 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    box = (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)
    for j, n in enumerate(names):
        d.text((j * S + 6, r * (S + 30) + 6), f"{n} · persona {p[1]}, photo {ph[-1]}", fill="black", font=font)
        t = Image.fromarray(cv2.cvtColor(finals[(n, p, ph)], cv2.COLOR_BGR2RGB)).crop(box).resize((S, S), Image.LANCZOS)
        sheet.paste(t, (j * S, r * (S + 30) + 30))
sheet.save("work/hyperswap_sheet.jpg", quality=92)
print(sheet.size)
