"""Test 7: does editing last (warp -> swap -> edit) beat the current order (warp -> edit -> swap -> frames)?

Both arms: Nano Banana Pro at 2K, test 6's seeded looks and prompt, no eye colour, no references.
Cases: persona 3 on photo 9 (moustache, wide-eyed expression) and persona 2 on photos 3 and 4
(thin silver frames). 6 fal calls. Writes work/ab/, results.json and work/ab_sheet.jpg + close-ups.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw
import flame_warp2 as f2

OUT = Path("work/ab")
OUT.mkdir(parents=True, exist_ok=True)
CASES = [("p3", "zack-normal-09"), ("p2", "zack-normal-03"), ("p2", "zack-normal-04")]


def warp(p, ph):
    # plain FLAME warp: no rigid-glasses step, since both arms remove or replace Zack's glasses in the edit
    mx, my = fw.warp_field(np.load(fw.GEO / f"{ph}_{p}.npz"))
    return cv2.remap(fw.originals[ph], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def arm_a(p, ph, w):
    """current order: edit, swap, then the persona's frames pasted back"""
    edited = f2.edit_look(w, p, ph, dest=OUT / f"A_{p}_{ph}_edit.png", resolution="2K")
    swapped = fw.swap(edited, fw.vecs[p])
    a = (f2.frame_mask(edited, f2.parse(edited)) if f2.look[p]["eyewear"] else np.zeros(w.shape[:2], np.float32))[..., None]
    return (a * edited + (1 - a) * swapped).astype(np.uint8)


def arm_b(p, ph, w):
    """edit last: swap the warped photo, then the edit draws hair, facial hair and eyewear"""
    swapped = fw.swap(w, fw.vecs[p])
    cv2.imwrite(str(OUT / f"B_{p}_{ph}_swap.jpg"), swapped, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return f2.edit_look(swapped, p, ph, dest=OUT / f"B_{p}_{ph}_edit.png", resolution="2K"), swapped


warped = {c: warp(*c) for c in CASES}
with ThreadPoolExecutor(6) as ex:
    fa = {c: ex.submit(arm_a, *c, warped[c]) for c in CASES}
    fb = {c: ex.submit(arm_b, *c, warped[c]) for c in CASES}
    finals = {("A",) + c: fa[c].result() for c in CASES} | {("B",) + c: fb[c].result()[0] for c in CASES}
    b_swaps = {c: fb[c].result()[1] for c in CASES}

rows = []
for (arm, p, ph), img in finals.items():
    cv2.imwrite(str(OUT / f"{arm}_{p}_{ph}_final.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    eb, ea = fw.emb(fw.buf, img), fw.emb(fw.a2f, img)
    rows.append({"arm": arm, "persona": p, "photo": ph, "buf_to_persona": float(eb @ fw.vecs[p]),
                 "buf_to_zack": float(eb @ fw.zack_buf), "a2f_to_zack": float(ea @ fw.zack_a2f)})
for c, img in b_swaps.items():  # B's swap before the edit: how much does the edit move the identity?
    eb = fw.emb(fw.buf, img)
    rows.append({"arm": "B-swap-only", "persona": c[0], "photo": c[1], "buf_to_persona": float(eb @ fw.vecs[c[0]]),
                 "buf_to_zack": float(eb @ fw.zack_buf), "a2f_to_zack": float(fw.emb(fw.a2f, img) @ fw.zack_a2f)})
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
for r in rows:
    print(f"{r['arm']:12s} {r['persona']} {r['photo']}  persona {r['buf_to_persona']:+.3f}  zack buf {r['buf_to_zack']:+.3f}  a2f {r['a2f_to_zack']:+.3f}")

# ---- sheets: whole heads, and eye/mouth close-ups at full resolution ----
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)


def head_box(ph, pad_frac=0.25):
    x0, y0, x1, y1 = fw.boxes[ph]
    pad = int(pad_frac * (x1 - x0))
    H, W = fw.originals[ph].shape[:2]
    return max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, W), min(y1 + pad // 2, H)


def region(ph, what):
    """eyes or mouth band from the original's landmarks, in pixels"""
    f = fw.largest(fw.buf, fw.originals[ph])
    m = max(fw.originals[ph].shape[:2]) // 4
    k = f.kps - m
    eye_d = np.linalg.norm(k[1] - k[0])
    c = (k[0] + k[1]) / 2 if what == "eyes" else (k[3] + k[4]) / 2
    w, h = 1.9 * eye_d, (0.7 if what == "eyes" else 0.9) * eye_d
    return int(c[0] - w / 2), int(c[1] - h / 2), int(c[0] + w / 2), int(c[1] + h / 2)


def tile(img, box, size):
    t = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).crop(box)
    t.thumbnail(size)
    return t


cols = [("original", None), ("A: edit → swap → frames", "A"), ("B: swap → edit", "B")]
S = 380
sheet = Image.new("RGB", (len(cols) * S, len(CASES) * (S + 30)), "white")
d = ImageDraw.Draw(sheet)
for r, (p, ph) in enumerate(CASES):
    y = r * (S + 30)
    for j, (label, arm) in enumerate(cols):
        d.text((j * S + 6, y + 6), f"{label} · persona {p[1]}, photo {ph[-1]}", fill="black", font=font)
        img = fw.originals[ph] if arm is None else finals[(arm, p, ph)]
        t = tile(img, head_box(ph), (S, S))
        sheet.paste(t, (j * S + (S - t.size[0]) // 2, y + 30))
sheet.save("work/ab_sheet.jpg", quality=90)

close = Image.new("RGB", (3 * 520, len(CASES) * 2 * 210 + len(CASES) * 30), "white")
d = ImageDraw.Draw(close)
y = 0
for p, ph in CASES:
    d.text((6, y + 6), f"persona {p[1]}, photo {ph[-1]}: original | A | B (full-resolution crops)", fill="black", font=font)
    y += 30
    for what in ["eyes", "mouth"]:
        box = region(ph, what)
        for j, arm in enumerate([None, "A", "B"]):
            img = fw.originals[ph] if arm is None else finals[(arm, p, ph)]
            t = tile(img, box, (515, 205))
            close.paste(t, (j * 520, y))
        y += 210
close.save("work/ab_closeups.jpg", quality=92)
print(sheet.size, close.size)
