"""Test 3: hosted image editors as the "swap a persona into a real photo" step.

Inputs per call: image 1 = one of Zack's real photos (downscaled to 1536 px), image 2 = a
persona's neutral Arc2Face portrait from test 1. Models are called through fal (key from FAL_KEY or
FAL_KEY_FILE, see paths.py). Every output is re-embedded with Arc2Face's ArcFace and
compared with the persona's target vector, the persona's reference portrait, and Zack's centroid.
"""

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from paths import load_fal_key

load_fal_key()
import fal_client  # noqa: E402

import test_arc2face_targets as T  # noqa: E402

OUT = Path("work/api_swap")
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
PERSONA_REF = {p: f"work/arc2face/{p}_zack-normal-03_s1.png" for p in ["p2", "p3", "p4"]}  # cleanest neutral render each
PROMPT = (
    "Image 1 is a photo of a person. Image 2 is a portrait of a different person. "
    "Edit image 1 so that the person in it has the face and identity of the person in image 2: "
    "their face shape, facial features, skin tone, eye shape and facial hair. "
    "Keep everything else from image 1 exactly as it is: head pose, facial expression, gaze, "
    "glasses, hairstyle, clothing, lighting, camera angle, framing and background. Photorealistic."
)
MODELS = {
    "gpt-image-2": ("openai/gpt-image-2/edit", {"quality": "high", "image_size": "auto"}),
    "nano-banana-pro": ("fal-ai/nano-banana-pro/edit", {}),
    "flux-2-pro": ("fal-ai/flux-2-pro/edit", {}),
    "seedream-4.5": ("fal-ai/bytedance/seedream/v4.5/edit", {}),
}


def upload(path, max_side=1536):
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    tmp = OUT / f"_upload_{Path(path).stem}.jpg"
    img.save(tmp, quality=92)
    return fal_client.upload_file(str(tmp))


urls = {s: upload(T.FH / "in" / f"{s}.jpeg") for s in PHOTOS}
urls |= {p: upload(f) for p, f in PERSONA_REF.items()}


def run(job):
    model, photo, persona = job
    dest = OUT / f"{model}_{persona}_{photo}.png"
    if dest.exists():
        return job, "cached"
    endpoint, extra = MODELS[model]
    t = time.time()
    try:
        r = fal_client.subscribe(endpoint, arguments={"prompt": PROMPT, "image_urls": [urls[photo], urls[persona]], **extra})
        urllib.request.urlretrieve(r["images"][0]["url"], dest)
        return job, f"{time.time() - t:.0f}s"
    except Exception as e:  # refusals and errors are results too
        (OUT / f"{dest.stem}.error.txt").write_text(repr(e))
        return job, f"ERROR {str(e)[:160]}"


jobs = [(m, ph, pe) for m in MODELS for pe in PERSONA_REF for ph in PHOTOS]
with ThreadPoolExecutor(8) as ex:
    for job, status in ex.map(run, jobs):
        print(*job, status, flush=True)

# ---- measure ----
from insightface.app import FaceAnalysis  # noqa: E402

app = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))


def embed(path):
    img = cv2.imread(str(path))
    m = max(img.shape[:2]) // 4
    img = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE)
    faces = app.get(img)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return f.embedding / np.linalg.norm(f.embedding)


ref_emb = {p: embed(f) for p, f in PERSONA_REF.items()}
rows = {}
for m in MODELS:
    for pe in PERSONA_REF:
        E = []
        for ph in PHOTOS:
            f = OUT / f"{m}_{pe}_{ph}.png"
            e = embed(f) if f.exists() else None
            rows.setdefault(m, []).append(
                {"persona": pe, "photo": ph, "ok": e is not None,
                 "to_target": None if e is None else float(e @ T.personas[pe]),
                 "to_ref": None if e is None else float(e @ ref_emb[pe]),
                 "to_zack": None if e is None else float(e @ T.zack_c)}
            )
            if e is not None:
                E.append(e)
        rows[m][-1]["within"] = float(np.mean([E[i] @ E[j] for i in range(len(E)) for j in range(i + 1, len(E))])) if len(E) > 1 else None
json.dump(rows, open(OUT / "results.json", "w"), indent=1)
print("\nmodel            ok   ->persona_vec  ->persona_ref  ->zack   within-persona")
for m, rs in rows.items():
    ok = [r for r in rs if r["ok"]]
    w = [r["within"] for r in rs if r.get("within") is not None]
    mean = lambda k: np.mean([r[k] for r in ok]) if ok else float("nan")  # noqa: E731
    print(f"{m:16s} {len(ok)}/{len(rs)}  {mean('to_target'):+.3f}        {mean('to_ref'):+.3f}        {mean('to_zack'):+.3f}  {np.mean(w) if w else float('nan'):+.3f}")
print("persona refs ->zack:", {p: round(float(e @ T.zack_c), 3) for p, e in ref_emb.items()})
print("persona refs ->target vec:", {p: round(float(e @ T.personas[p]), 3) for p, e in ref_emb.items()})
