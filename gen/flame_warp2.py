"""Test 6: FLAME persona warp, seeded persona hair, facial hair and eyewear, then the inner-face swap.

Per photo and persona:
  1. warp     thin-plate-spline field from flame_geometry.py (as flame_warp.py), except the glasses:
              a face parser (BiSeNet, FaceFusion's ONNX) finds them, and they get one rigid motion
              (rotation + translation, fitted to the field over the glasses) instead of bending.
  2. edit     the persona's hairstyle, hair colour, facial hair and eyewear (none, or a different
              frame) are seeded choices (persona.gaussians, info facehash-v2/<attribute>), applied by
              Nano Banana Pro on fal in one edit, at 2K. Zack's own glasses never survive this step.
  3. swap     HyperSwap 1a 256 (FaceFusion) with the persona's buffalo_l vector, identity weight 1.0
              (test 9); then the edit's facial hair and, if the persona wears glasses, its frames are
              composited back over the swap.
Seeds and the face gate come from source.py (test key by default; a real v3 enrolment with
FACEHASH_KEYFILE). Writes work/flame_warp2<suffix>/, results.json and work/flame_warp2<suffix>_sheet.jpg.
"""

import json
import math
import textwrap
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

import flame_warp as fw  # warp_field, models, emb, swap, persona vectors, originals, crop boxes

from paths import LOCAL as FH, load_fal_key  # noqa: E402

sys.path.insert(0, str(FH))
from persona import gaussians  # noqa: E402
from source import SOURCE  # noqa: E402

load_fal_key()
import fal_client  # noqa: E402

OUT = Path(f"work/flame_warp2{SOURCE.suffix}")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS, PERSONAS = fw.PHOTOS, fw.PERSONAS
STYLE_MENU = {  # hairstyle menu per presentation (see presentation()); "M" is the original menu, so masculine personas keep their hair
    "M": ["a short buzz cut", "short tightly curled hair", "a short side-parted cut", "medium-length wavy hair swept back",
          "shoulder-length straight hair", "a short textured crop with a fringe", "thick shaggy medium-length hair",
          "close-cropped hair with a receding hairline"],
    "F": ["long straight hair", "shoulder-length wavy hair", "a sleek chin-length bob", "long curly hair",
          "a short pixie cut", "long hair tied back in a low ponytail", "shoulder-length straight hair with a fringe",
          "long layered hair"],
    "?": ["a short textured crop with a fringe", "a chin-length bob", "medium-length wavy hair swept back",
          "shoulder-length straight hair", "a short side-parted cut", "thick shaggy medium-length hair"],
}
COLOURS = ["black", "dark brown", "medium brown", "light brown", "dark blond", "auburn", "salt-and-pepper grey", "sandy blond"]
FACIAL = ["clean-shaven", "clean-shaven", "light stubble", "a moustache only", "a goatee", "a short neat full beard",
          "a thick full beard", "clean-shaven with long sideburns"]  # clean-shaven weighted x2
EYEWEAR = [None, None, None, "thin gold wire-rimmed round glasses", "rectangular black plastic glasses",
           "rimless glasses", "thin silver metal rectangular glasses", "large clear plastic frames"]  # none weighted x3
GLASSES, HAIR = 6, 17  # CelebAMask-HQ labels in BiSeNet's output
SWAP_WEIGHT = 1.0  # FaceFusion face_swapper_weight; test 9: least Zack leak at equal persona match


def choice(seed, info, options):
    """A seeded uniform pick: one persona.gaussians draw through the normal CDF."""
    z = float(gaussians(seed, 1, info)[0])
    return options[min(int(0.5 * (1 + math.erf(z / math.sqrt(2))) * len(options)), len(options) - 1)]


# ---- face parsing: glasses mask in full-image coordinates ----
parser = ort.InferenceSession("models/bisenet_resnet_34.onnx", providers=["CPUExecutionProvider"])


def parse(img):
    f = fw.largest(fw.buf, img)
    m = max(img.shape[:2]) // 4
    x0, y0, x1, y1 = f.bbox - m
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2 - 0.1 * (y1 - y0), 1.9 * max(x1 - x0, y1 - y0)
    M = np.array([[512 / side, 0, 256 - cx * 512 / side], [0, 512 / side, 256 - cy * 512 / side]], np.float32)
    crop = cv2.warpAffine(img, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    x = (crop[:, :, ::-1].astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    lab = parser.run(None, {parser.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0].argmax(0)
    H, W = img.shape[:2]
    return cv2.warpAffine(lab.astype(np.uint8), cv2.invertAffineTransform(M), (W, H), flags=cv2.INTER_NEAREST, borderValue=0)


def frame_mask(img, labels):
    """Soft mask of the glasses FRAMES only. The parser's glasses label fills the lenses too, so keep
    (a) a thin band along the label's outer edge (the outer rim and the bridge, whatever their colour)
    and (b) dark pixels within a wider band (the rest of the rims), but never the lens centres, where
    the eyes are."""
    g = (labels == GLASSES).astype(np.uint8)
    if g.sum() < 200:
        return np.zeros(g.shape, np.float32)
    dist = cv2.distanceTransform(g, cv2.DIST_L2, 5)
    width = np.sqrt(g.sum() / 2 / np.pi)  # rough lens radius from the label's area (two lenses)
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dark = lum < np.percentile(lum[g > 0], 35)
    frame = (dist > 0) & ((dist <= 0.08 * width) | (dark & (dist <= 0.3 * width)))
    frame = cv2.morphologyEx(frame.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(frame.astype(np.float32), (0, 0), 1.5)


# ---- HyperSwap 256 (FaceFusion), with FaceFusion's identity weight ----
ARCFACE_128 = np.array([[0.36167656, 0.40387734], [0.63696719, 0.40235469], [0.50019687, 0.56044219],
                        [0.38710391, 0.72160547], [0.61507734, 0.72034453]])
_hyperswap = {}


def _box_mask(size=256, blur=0.3):
    amount = int(size * 0.5 * blur)
    area = max(amount // 2, 1)
    mk = np.ones((size, size), np.float32)
    mk[:area, :], mk[-area:, :], mk[:, :area], mk[:, -area:] = 0, 0, 0, 0
    return cv2.GaussianBlur(mk, (0, 0), amount * 0.25)


def hyperswap(img, vec, model="hyperswap_1a_256", weight=0.5):
    """FaceFusion's HyperSwap path. `weight` is FaceFusion's face_swapper_weight: the source vector becomes
    src*(1-c) + target*c with c = interp(weight, [0,1], [0.35,-0.35]), so weight > 0.5 subtracts the target
    face's own identity (here: what is left of Zack's) from the persona vector."""
    if model not in _hyperswap:
        _hyperswap[model] = ort.InferenceSession(f"models/{model}.onnx", providers=["CPUExecutionProvider"])
    pad = max(img.shape[:2]) // 4
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    target = fw.largest(fw.buf, img)  # detected on a copy padded by the same amount: padded coordinates
    c = float(np.interp(weight, [0, 1], [0.35, -0.35]))
    src = vec * (1 - c) + target.normed_embedding * c
    M = cv2.estimateAffinePartial2D(target.kps, ARCFACE_128 * 256, method=cv2.RANSAC, ransacReprojThreshold=100)[0]
    crop = cv2.warpAffine(padded, M, (256, 256), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_AREA)
    t = ((crop[:, :, ::-1] / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)[None].astype(np.float32)
    out = _hyperswap[model].run(None, {"source": src.reshape(1, -1).astype(np.float32), "target": t})[0][0]
    out = (np.clip(out.transpose(1, 2, 0) * 0.5 + 0.5, 0, 1)[:, :, ::-1] * 255).astype(np.float32)
    Mi = cv2.invertAffineTransform(M)
    H, W = padded.shape[:2]
    back = cv2.warpAffine(out, Mi, (W, H), borderMode=cv2.BORDER_REPLICATE)
    mk = cv2.warpAffine(_box_mask(), Mi, (W, H)).clip(0, 1)[..., None]
    return (padded * (1 - mk) + back * mk)[pad:-pad, pad:-pad].astype(np.uint8)


# ---- facial hair: the swap erases fine beards and moustaches; take them back from the edited image ----
SKIN, NECK, MOUTH_PARTS = 1, 14, (11, 12, 13)


def facial_hair_mask(edited, swapped, labels, texture=9.0):
    """Soft mask of facial hair the swap removed: lower-face skin/neck/hair pixels (below the nose, not the
    lips or mouth) that are clearly darker in the edited image than in the swap, after removing the
    overall brightness shift between the two, AND hair-textured in the edit (local luminance std above
    `texture`). Without the texture test the mask also took smooth dark skin around the mouth, which
    carried Zack's identity back (persona 2 / photo 3: Zack 0.150 → 0.063 with it, test 10)."""
    f = fw.largest(fw.buf, edited)
    pad = max(edited.shape[:2]) // 4
    k, (x0, y0, x1, y1) = f.kps - pad, f.bbox - pad
    d = np.linalg.norm(k[1] - k[0])
    H, W = edited.shape[:2]
    Y, X = np.mgrid[0:H, 0:W]
    region = np.isin(labels, (SKIN, NECK, HAIR)) & (Y > k[2][1] + 0.1 * d) & (Y < y1 + 0.4 * d) \
        & (np.abs(X - (x0 + x1) / 2) < 0.55 * (x1 - x0))
    region &= ~np.isin(labels, MOUTH_PARTS)
    if region.sum() < 200:
        return np.zeros((H, W), np.float32)
    L = cv2.cvtColor(edited, cv2.COLOR_BGR2GRAY).astype(np.float32)
    le = cv2.GaussianBlur(L, (0, 0), 1.5)
    ls = cv2.GaussianBlur(cv2.cvtColor(swapped, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5)
    diff = ls - le
    diff -= np.median(diff[region])
    hair = (diff > 12) & region
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    soft = cv2.GaussianBlur(hair.astype(np.float32), (0, 0), 2.5) * region
    std = np.sqrt(np.maximum(cv2.GaussianBlur(L * L, (0, 0), 2) - cv2.GaussianBlur(L, (0, 0), 2) ** 2, 0))
    tight = ((soft * (std > texture)) > 0.3).astype(np.uint8)
    tight = cv2.morphologyEx(tight, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.GaussianBlur(tight.astype(np.float32), (0, 0), 2)


def finish(p, edited, swap_fn):
    """swap, then paste back the edit's facial hair and (if the persona wears glasses) its frames"""
    swapped = swap_fn(edited)
    labels = parse(edited)
    out = swapped.astype(np.float32)
    a = facial_hair_mask(edited, swapped, labels)[..., None]
    out = a * edited + (1 - a) * out
    if look[p]["eyewear"]:
        g = frame_mask(edited, labels)[..., None]
        out = g * edited + (1 - g) * out
    return out.astype(np.uint8), swapped, a[..., 0]


# ---- the persona's look: seeded, and consistent with the persona's own face ----
FACIAL_MENU = {"M": FACIAL, "F": ["clean-shaven"], "?": ["clean-shaven", "clean-shaven", "light stubble"]}
_probe = np.load("work/presentation_probe.npz")  # fit_presentation.py: logistic probe on buffalo_l vectors, 5-fold acc 0.86


def presentation(p):
    """How the persona's identity vector presents, read off the vector alone (never Zack's face): the
    gender probe's P(masculine). 'M' above 0.7, 'F' below 0.3, '?' in between."""
    pm = 1 / (1 + np.exp(-(fw.vecs[p] @ _probe["w"] + float(_probe["b"]))))
    return "M" if pm > 0.7 else "F" if pm < 0.3 else "?"


def build_looks():
    looks = {}
    for p in PERSONAS:
        s = SOURCE.seed(p)
        pres = presentation(p)
        looks[p] = {"presents": pres,
                    "hair": f"{choice(s, b'facehash-v2/hair-style', STYLE_MENU[pres])}, {choice(s, b'facehash-v2/hair-colour', COLOURS)}",
                    "facial": choice(s, b"facehash-v2/facial-hair", FACIAL_MENU[pres]),
                    "eyewear": choice(s, b"facehash-v2/eyewear", EYEWEAR)}
        print(p, looks[p])
    return looks


look = build_looks()


def rigid_glasses(mx, my, labels):
    """Replace the field over the glasses with one rigid motion, fitted to where the field sends them."""
    mask = cv2.dilate((labels == GLASSES).astype(np.uint8), np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero(mask)
    if len(xs) < 200:
        return mx, my, None
    pick = np.random.default_rng(0).choice(len(xs), min(4000, len(xs)), replace=False)
    out_pts = np.stack([xs[pick], ys[pick]], 1).astype(np.float64)  # output pixels over the glasses...
    in_pts = np.stack([mx[ys[pick], xs[pick]], my[ys[pick], xs[pick]]], 1).astype(np.float64)  # ...and their source
    # Kabsch: rotation + translation taking output coords to source coords
    co, ci = out_pts.mean(0), in_pts.mean(0)
    U, _, Vt = np.linalg.svd((out_pts - co).T @ (in_pts - ci))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = (U @ Vt).T
    t = ci - co @ R.T
    H, W = mx.shape
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    rx = R[0, 0] * X + R[0, 1] * Y + t[0]
    ry = R[1, 0] * X + R[1, 1] * Y + t[1]
    # glasses mask in output space = the source mask pulled through the rigid map; feathered blend
    w = cv2.remap(mask.astype(np.float32), rx.astype(np.float32), ry.astype(np.float32), cv2.INTER_LINEAR)
    w = cv2.GaussianBlur(cv2.dilate(w, np.ones((15, 15), np.uint8)), (0, 0), 6)
    return (w * rx + (1 - w) * mx).astype(np.float32), (w * ry + (1 - w) * my).astype(np.float32), w


EDIT_PROMPT = ("Change only these things: the hair on top of the head to {hair}; the facial hair to: {facial} (remove "
               "any existing beard, moustache or stubble that does not match); {eyewear}. Keep everything else exactly "
               "the same: the face, facial features, eyes, expression, head shape, ears, skin, clothing, lighting, camera "
               "angle, framing and background. Photorealistic, same photo.")


def describe(p):
    e = look[p]["eyewear"]
    reads = {"M": "reads masculine", "F": "reads feminine", "?": "reads ambiguous"}[look[p]["presents"]]
    return f"{reads}; {look[p]['hair']}; {look[p]['facial']}; " + (f"wears {e}" if e else "no glasses")


def edit_prompt(p):
    e = look[p]["eyewear"]
    eyewear = (f"replace the glasses with {e}" if e else
               "remove the glasses completely, showing the bare eyes and the skin where the frames were")
    return EDIT_PROMPT.format(hair=look[p]["hair"], facial=look[p]["facial"], eyewear=eyewear)


def edit_look(img, p, ph, dest=None, resolution="1K"):
    """One Nano Banana Pro edit applying the persona's seeded look. Cached at `dest`, keyed on the prompt
    (stored beside it as .prompt.txt): a changed look re-edits, an unchanged one reuses the image."""
    dest = dest or OUT / f"{p}_{ph}_edit.png"
    prompt, sidecar = edit_prompt(p), dest.with_suffix(".prompt.txt")
    if not (dest.exists() and sidecar.exists() and sidecar.read_text() == prompt):
        tmp = dest.with_name(f"_up_{dest.stem}.jpg")
        cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        r = fal_client.subscribe("fal-ai/nano-banana-pro/edit", arguments={
            "prompt": prompt, "image_urls": [fal_client.upload_file(str(tmp))], "resolution": resolution})
        urllib.request.urlretrieve(r["images"][0]["url"], dest)
        sidecar.write_text(prompt)
    out = cv2.imread(str(dest))
    return cv2.resize(out, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)


def main():
    # ---- 1. warps (local) ----
    warped = {}
    for ph in PHOTOS:
        labels = parse(fw.originals[ph])
        for p in PERSONAS:
            mx, my = fw.warp_field(np.load(fw.GEO / f"{ph}_{p}.npz"))
            mx, my, _ = rigid_glasses(mx, my, labels)
            warped[(p, ph)] = cv2.remap(fw.originals[ph], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cv2.imwrite(str(OUT / f"{p}_{ph}_warp.jpg"), warped[(p, ph)], [cv2.IMWRITE_JPEG_QUALITY, 92])

    # ---- 2. hair, facial hair, eyewear (fal, in parallel, 2K) ----
    with ThreadPoolExecutor(9) as ex:
        edited = dict(zip(warped, ex.map(
            lambda k: edit_look(warped[k], *k, dest=OUT / f"{k[0]}_{k[1]}_edit2k.png", resolution="2K"), warped)))

    # ---- 3. HyperSwap 1a (identity weight 1.0, test 9), then the edit's facial hair and frames pasted back ----
    rows = []
    for (p, ph), img in edited.items():
        final, swapped, hair_mask = finish(p, img, lambda im: hyperswap(im, fw.vecs[p], "hyperswap_1a_256", weight=SWAP_WEIGHT))
        cv2.imwrite(str(OUT / f"{p}_{ph}_swap.jpg"), swapped, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / f"{p}_{ph}_final.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(OUT / f"{p}_{ph}_hairmask.png"), (hair_mask * 255).astype(np.uint8))
        for st, im in [("edit", img), ("final", final)]:
            eb, ea = fw.emb(fw.buf, im), fw.emb(fw.a2f, im)
            rows.append({"persona": p, "photo": ph, "stage": st, **look[p], "buf_to_persona": float(eb @ fw.vecs[p]),
                         "buf_to_zack": float(eb @ fw.zack_buf), "a2f_to_zack": float(ea @ fw.zack_a2f)})
    json.dump(rows, open(OUT / "results.json", "w"), indent=1)
    for st in ["edit", "final"]:
        R = [r for r in rows if r["stage"] == st]
        print(f"{st:9s} persona {np.mean([r['buf_to_persona'] for r in R]):+.3f} (min {min(r['buf_to_persona'] for r in R):+.3f})  "
              f"zack buf {np.mean([r['buf_to_zack'] for r in R]):+.3f} (max {max(r['buf_to_zack'] for r in R):+.3f})  "
              f"zack a2f {np.mean([r['a2f_to_zack'] for r in R]):+.3f} (max {max(r['a2f_to_zack'] for r in R):+.3f})")

    # ---- sheet: one block per photo, rows = personas; original | warp (rigid glasses) | + hair | + swap ----
    S, LW, TOP = 260, 230, 34
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 17)
    small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 14)
    stages = ["original", "warp", "edit", "final"]
    titles = {"original": "original", "warp": "warp", "edit": "+ hair, beard, eyewear", "final": "+ inner-face swap"}
    sheet = Image.new("RGB", (LW + 4 * S, len(PHOTOS) * (TOP + len(PERSONAS) * S)), "white")
    d = ImageDraw.Draw(sheet)
    for b, ph in enumerate(PHOTOS):
        y0 = b * (TOP + len(PERSONAS) * S)
        for j, st in enumerate(stages):
            d.text((LW + j * S + 6, y0 + 8), f"photo {ph[-1]} · {titles[st]}", fill="black", font=font)
        x0, y0b, x1, y1 = fw.boxes[ph]
        pad = int(0.25 * (x1 - x0))  # wider than test 5's crop, so the hair is in frame
        Himg, Wimg = fw.originals[ph].shape[:2]
        box = (max(x0 - pad, 0), max(y0b - pad, 0), min(x1 + pad, Wimg), min(y1 + pad // 2, Himg))
        for r, p in enumerate(PERSONAS):
            y = y0 + TOP + r * S
            d.text((8, y + 10), f"persona {p}", fill="black", font=font)
            d.multiline_text((8, y + 36), textwrap.fill(describe(p), 26), fill="#444", font=small)
            for j, st in enumerate(stages):
                if st == "original":
                    im = fw.originals[ph]
                elif st == "edit":
                    im = edited[(p, ph)]
                else:
                    im = cv2.imread(str(OUT / f"{p}_{ph}_{st}.jpg"))
                tile = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).crop(box)
                tile.thumbnail((S, S))
                sheet.paste(tile, (LW + j * S + (S - tile.size[0]) // 2, y + (S - tile.size[1]) // 2))
    sheet.save(f"work/flame_warp2{SOURCE.suffix}_sheet.jpg", quality=86)
    print(sheet.size)


if __name__ == "__main__":
    main()
