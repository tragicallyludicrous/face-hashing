"""Contact sheet for test 4: tight face crops, raw and GFPGAN per photo, donors shown by their row."""

from pathlib import Path

import cv2
from insightface.app import FaceAnalysis
from PIL import Image, ImageDraw, ImageFont

from paths import LOCAL

FH = LOCAL / "in"
O = Path("work/inswapper")
S, LAB_W, TOP = 240, 200, 30
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
ROWS = [("input (Zack)", None, None), ("donor 1 (SFHQ)", "d1", "work/sfhq/sfhq_000420.jpg"),
        ("donor 2 (SFHQ)", "d2", "work/sfhq/sfhq_000360.jpg"), ("persona 2", "p2", None),
        ("persona 3", "p3", None), ("persona 4", "p4", None)]

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
boxes, srcs = {}, {}
for ph in PHOTOS:
    img = cv2.imread(str(FH / f"{ph}.jpeg"))
    sc = 1536 / max(img.shape[:2])
    if sc < 1:  # same sizing as test_inswapper.load()
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    srcs[ph] = img
    f = max(app.get(img), key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x0, y0, x1, y1 = f.bbox
    h, w = img.shape[:2]
    side = min(1.45 * max(x1 - x0, y1 - y0), h, w)
    left = int(min(max((x0 + x1) / 2 - side / 2, 0), w - side))
    top = int(min(max((y0 + y1) / 2 - side / 2, 0), h - side))
    boxes[ph] = (left, top, left + int(side), top + int(side))


def tile(img, ph):
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).crop(boxes[ph]).resize((S, S))


font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
sheet = Image.new("RGB", (LAB_W + 6 * S, TOP + len(ROWS) * S), "white")
d = ImageDraw.Draw(sheet)
for j, ph in enumerate(PHOTOS):
    for k, st in enumerate(["raw", "GFPGAN"]):
        d.text((LAB_W + (2 * j + k) * S + 6, 6), f"photo {ph[-1]} · {st}", fill="black", font=font)
for r, (label, idn, donor) in enumerate(ROWS):
    y = TOP + r * S
    d.text((8, y + 8), label, fill="black", font=font)
    if donor:
        im = Image.open(donor).convert("RGB")
        m = int(im.size[0] * 0.2)
        sheet.paste(im.crop((m, m, im.size[0] - m, im.size[1] - m)).resize((150, 150)), (8, y + 40))
    for j, ph in enumerate(PHOTOS):
        for k, st in enumerate(["raw", "gfpgan"]):
            x = LAB_W + (2 * j + k) * S
            if idn is None:
                if k == 0:
                    sheet.paste(tile(srcs[ph], ph), (x, y))
            else:
                sheet.paste(tile(cv2.imread(str(O / f"{idn}_{ph}_{st}.jpg")), ph), (x, y))
sheet.save("work/inswapper_sheet.jpg", quality=88)
print(sheet.size)
