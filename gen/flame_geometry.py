"""Step A of the FLAME persona warp (run with face-hashing's local/.venv, which has SMIRK + FLAME).

For each photo: SMIRK fits FLAME (shape, expression, jaw, pose, camera). Project two meshes into the
photo with that same expression, pose and camera:
  src = SMIRK's own shape for the photo (Zack's head as fitted)
  dst = the facehash persona's FLAME shape (persona.persona_shape; seeds from source.py: the test key,
        or a real enrolment with FACEHASH_KEYFILE)
The 2D difference dst - src, at front-facing non-eyeball vertices, is how the persona's head outline
differs from Zack's in this exact pose. Writes work/flame<suffix>/<photo>_<persona>.npz for flame_warp.py.
Photos that fail the enrolment's face gate are skipped.

    cd <data dir> && "<face-hashing>/local/.venv/bin/python" "<face-hashing>/gen/flame_geometry.py"
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from paths import LOCAL as FH

DATA = Path.cwd()  # the data directory the script was started from (see paths.py); captured before the chdir below
sys.path.insert(0, str(FH))
os.chdir(FH)  # smirk_local resolves its SMIRK checkout and assets relative to local/
import render_cond as rc  # noqa: E402
import smirk_local as smirk  # noqa: E402
import torch  # noqa: E402
from persona import SHAPE_INFO, gaussians, persona_shape  # noqa: E402
from source import SOURCE  # noqa: E402

# FACEHASH_SHAPE_SCALE > 1 (test_monsters.py): skip the ±3σ clip and stretch the draw off FLAME's
# face prior, to see what the hash looks like without the "plausible head" step.
SCALE = float(os.environ.get("FACEHASH_SHAPE_SCALE", "1"))
OUT = DATA / f"work/flame{SOURCE.suffix}" if SCALE == 1 else DATA / f"work/flame{SOURCE.suffix}_x{SCALE:g}"
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]
EYEBALLS = np.arange(3931, 5023)  # FLAME's two eyeball meshes: they only rotate, never reshape

h = smirk.load(device="cpu")
faces = rc._flame_faces(h)

print(f"personas: {SOURCE.mode}, labels {SOURCE.labels}")
for ph in PHOTOS:
    ok, cos = SOURCE.gate(ph)
    print(f"{ph}: gate {'pass' if ok else 'FAIL, skipped'}" + ("" if cos is None else f" (cosine {cos:.3f})"))
    if not ok:
        continue
    img = cv2.imread(str(FH / "in" / f"{ph}.jpeg"))
    s = 1536 / max(img.shape[:2])
    if s < 1:  # same sizing as the swap tests, so pixel coordinates line up
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    src_path = OUT / f"{ph}.png"
    cv2.imwrite(str(src_path), img)

    out, tform, _ = rc.encode_with_tform(h, str(src_path))
    cam = out["cam"][0].cpu().numpy()
    v_src = rc._flame_verts(h, out)
    xy_src, _ = rc.project_to_image(v_src, cam, tform)
    vn = rc._vertex_normals(v_src, faces)
    keep = vn[:, 2] > 0.15  # facing the camera (FLAME's face looks down +z)
    keep[EYEBALLS] = False
    K = out["shape_params"].shape[1]
    for p in SOURCE.labels:
        seed = SOURCE.seed(p)
        shape = (persona_shape(seed) if SCALE == 1 else (SCALE * gaussians(seed, 300, SHAPE_INFO)).astype(np.float32))[:K]
        o = dict(out)
        o["shape_params"] = torch.tensor(shape[None], device=h.device)
        xy_dst, _ = rc.project_to_image(rc._flame_verts(h, o), cam, tform)
        np.savez(OUT / f"{ph}_{p}.npz", xy_src=xy_src, xy_dst=xy_dst, keep=keep, size=img.shape[:2])
        d = np.linalg.norm(xy_dst[keep] - xy_src[keep], axis=1)
        print(f"{ph} {p}: {keep.sum()} vertices, displacement median {np.median(d):.1f}px, max {d.max():.1f}px")
