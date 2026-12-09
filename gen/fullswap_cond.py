"""Full-person replacement, step A (face-hashing's local/.venv, which has SMIRK + FLAME).

For each photo, SMIRK fits FLAME (expression, jaw, eyelids, head pose, camera). The persona's FLAME head
(persona.persona_shape, seeds from source.py) is posed exactly like that and rendered as a normal map in
the photo's own pixel frame, in the style Arc2Face's pose ControlNet was trained on (EMOCA's
normal_images): RGB = n * 0.5 + 0.5 with x to the image right, y up, z toward the camera, on grey.
Also renders Zack's own fitted head ("zack") as a control. Writes work/fullswap<suffix>/cond/.

    cd <data dir> && "<face-hashing>/local/.venv/bin/python" "<face-hashing>/gen/fullswap_cond.py"
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from paths import LOCAL as FH

DATA = Path.cwd()
sys.path.insert(0, str(FH))
os.chdir(FH)  # smirk_local resolves its SMIRK checkout and assets relative to local/
import render_cond as rc  # noqa: E402
import smirk_local as smirk  # noqa: E402
import torch  # noqa: E402
from persona import persona_shape  # noqa: E402
from source import SOURCE  # noqa: E402

OUT = DATA / f"work/fullswap{SOURCE.suffix}/cond"
OUT.mkdir(parents=True, exist_ok=True)
PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]

h = smirk.load(device="cpu")
faces = rc._flame_faces(h)


def normal_map(out, tform, size):
    v = rc._flame_verts(h, out)
    xy, z = rc.project_to_image(v, out["cam"][0].cpu().numpy(), tform)
    _, cover, n = rc.rasterize(xy, -z, faces, size[1], size[0], rc._vertex_normals(v, faces), cull=-1)
    n = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    img = np.full(size + (3,), 128, np.uint8)
    img[cover] = ((n[cover] * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)  # RGB
    return img[..., ::-1]  # BGR for cv2


for ph in PHOTOS:
    ok, cos = SOURCE.gate(ph)
    if not ok:
        print(f"{ph}: fails the enrolment gate (cos {cos:.3f}), skipped")
        continue
    src = str(DATA / f"work/flame{SOURCE.suffix}/{ph}.png")  # flame_geometry.py's copy of the photo
    out, tform, img = rc.encode_with_tform(h, src)
    K = out["shape_params"].shape[1]
    cv2.imwrite(str(OUT / f"{ph}_zack.png"), normal_map(out, tform, img.shape[:2]))
    for p in SOURCE.labels:
        o = dict(out)
        o["shape_params"] = torch.tensor(persona_shape(SOURCE.seed(p))[None, :K], device=h.device)
        cv2.imwrite(str(OUT / f"{ph}_{p}.png"), normal_map(o, tform, img.shape[:2]))
    print(ph, "done", flush=True)
