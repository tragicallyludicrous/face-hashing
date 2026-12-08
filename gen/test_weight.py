"""Test 9: HyperSwap 1a identity weight sweep, with facial hair and frames pasted back from the edit.

Same three cached arm-A 2K edits as tests 7 and 8 (local, no fal calls). FaceFusion's face_swapper_weight
0.5 is plain (test 8); higher values subtract the target face's own vector from the persona's.
Writes work/weight/, results.json and work/weight_sheet.jpg (face crops + facial-hair masks).
"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2

OUT = Path("work/weight")
OUT.mkdir(parents=True, exist_ok=True)
CASES = [("p3", "zack-normal-09"), ("p2", "zack-normal-03"), ("p2", "zack-normal-04")]
WEIGHTS = [0.5, 0.75, 1.0]

rows, finals, masks = [], {}, {}
for p, ph in CASES:
    edited = cv2.resize(cv2.imread(f"work/ab/A_{p}_{ph}_edit.png"), fw.originals[ph].shape[1::-1], interpolation=cv2.INTER_AREA)
    for w in WEIGHTS:
        final, _, hair = f2.finish(p, edited, lambda im: f2.hyperswap(im, fw.vecs[p], "hyperswap_1a_256", weight=w))
        finals[(w, p, ph)], masks[(p, ph)] = final, hair
        cv2.imwrite(str(OUT / f"w{w}_{p}_{ph}.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 95])
        eb, ea = fw.emb(fw.buf, final), fw.emb(fw.a2f, final)
        rows.append({"weight": w, "persona": p, "photo": ph, "buf_to_persona": float(eb @ fw.vecs[p]),
                     "buf_to_zack": float(eb @ fw.zack_buf), "a2f_to_zack": float(ea @ fw.zack_a2f)})
        r = rows[-1]
        print(f"w={w:<4} {p} {ph}  persona {r['buf_to_persona']:+.3f}  zack buf {r['buf_to_zack']:+.3f}  a2f {r['a2f_to_zack']:+.3f}")
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
for w in WEIGHTS:
    R = [r for r in rows if r["weight"] == w]
    print(f"w={w}: persona mean {np.mean([r['buf_to_persona'] for r in R]):.3f}, zack max {max(r['buf_to_zack'] for r in R):+.3f} / {max(r['a2f_to_zack'] for r in R):+.3f}")

font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
S = 360
cols = [f"weight {w}" for w in WEIGHTS] + ["facial-hair mask"]
sheet = Image.new("RGB", (len(cols) * S, len(CASES) * (S + 28)), "white")
d = ImageDraw.Draw(sheet)
for r, (p, ph) in enumerate(CASES):
    f = fw.largest(fw.buf, fw.originals[ph])
    pad = max(fw.originals[ph].shape[:2]) // 4
    x0, y0, x1, y1 = (f.bbox - pad).astype(int)
    s = int(1.2 * max(x1 - x0, y1 - y0))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 + s // 12
    box = (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)
    for j, c in enumerate(cols):
        d.text((j * S + 6, r * (S + 28) + 5), f"{c} · persona {p[1]}, photo {ph[-1]}", fill="black", font=font)
        im = (masks[(p, ph)] * 255).astype(np.uint8) if j == len(WEIGHTS) else cv2.cvtColor(finals[(WEIGHTS[j], p, ph)], cv2.COLOR_BGR2RGB)
        sheet.paste(Image.fromarray(im).crop(box).resize((S, S), Image.LANCZOS), (j * S, r * (S + 28) + 28))
sheet.save("work/weight_sheet.jpg", quality=92)
print(sheet.size)
