"""Export test 18's Nano Banana 3 results (masked variant) for the TL-Lab post's PersonaReplace widget.

For each reference set (manifold, naive): one face-centred square crop per photo, the same crop for the
original and each persona's replacement, plus the reference portraits and the face-recognition scores.

    cd <data dir> && .venv/bin/python "<face-hashing>/gen/export_nb3_widget.py" ~/code/TL-Lab
"""

import json
import sys
from pathlib import Path

import cv2

import flame_warp as fw
from source import SOURCE

SITE = Path(sys.argv[1]).expanduser()
ASSETS, DATA = SITE / "src/assets/face-hashing/nb3", SITE / "src/data/face-hashing"
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
SIDE_PX = 768


def box(img):
    f = fw.largest(fw.buf, img)
    m = max(img.shape[:2]) // 4
    x0, y0, x1, y1 = f.bbox - m
    side = min(2.6 * max(x1 - x0, y1 - y0), *img.shape[:2])
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 + 0.12 * (y1 - y0)
    H, W = img.shape[:2]
    left, top = int(min(max(cx - side / 2, 0), W - side)), int(min(max(cy - side / 2, 0), H - side))
    return left, top, int(side)


def save(img, b, dest):
    left, top, side = b
    crop = cv2.resize(img[top:top + side, left:left + side], (SIDE_PX, SIDE_PX), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dest), crop, [cv2.IMWRITE_JPEG_QUALITY, 84])


scores = {}
for refset, src in [("manifold", Path(f"work/nb3_person{SOURCE.suffix}")), ("naive", Path(f"work/nb3_person{SOURCE.suffix}_naive"))]:
    out = ASSETS / refset
    out.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(src / "results.json"))
    for ph in PHOTOS:
        orig = cv2.imread(str(src / f"{ph}.png"))
        b = box(orig)
        save(orig, b, ASSETS / f"original_{ph[-2:]}.jpg")
        for p in SOURCE.labels:
            res = cv2.resize(cv2.imread(str(src / f"{ph}_{p}_masked.png")), orig.shape[1::-1], interpolation=cv2.INTER_AREA)
            save(res, b, out / f"{ph[-2:]}_{p}.jpg")
    for p in SOURCE.labels:
        ref = cv2.imread(f"work/naive_arc2face{SOURCE.suffix}/{refset}_{p}_s0.png")
        cv2.imwrite(str(out / f"ref_{p}.jpg"), cv2.resize(ref, (256, 256), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 84])
    scores[refset] = {f"{r['photo'][-2:]}_{r['persona']}": {"portrait": r["to_portrait"], "persona": r["to_persona"],
                                                            "me": r["to_zack"]}
                      for r in rows if r["variant"] == "masked"}
json.dump({"photos": [ph[-2:] for ph in PHOTOS], "personas": list(SOURCE.labels), "scores": scores},
          open(DATA / "nb3.json", "w"), indent=1)
print("exported to", ASSETS)
