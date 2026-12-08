"""Test 1: stock Arc2Face + Expression Adapter, driven by fixed sampled persona IDs.

Personas are facehash v2 seeds (persona.py's HMAC seed) expanded into a draw from a PCA model of
Arc2Face's own ArcFace space, fitted on synthetic SFHQ faces. Expressions are SMIRK parameters from
three of Zack's photos. Every generated face is re-embedded with the same ArcFace to check:
  - does each persona stay one person across expressions and seeds?
  - are personas distinct from each other?
  - how far is each persona from Zack?
A control row renders Zack's own embedding through the same pipeline.

Run from ~/code/face-hash-gen with .venv:  python test_arc2face.py
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline, UNet2DConditionModel
from insightface.app import FaceAnalysis
from PIL import Image

sys.path.insert(0, "Arc2Face")
from arc2face import CLIPTextModelWrapper, project_face_embs  # noqa: E402
from arc2face.exp_utils import ExpressionEncoder, run_smirk  # noqa: E402

from paths import LOCAL as FH  # noqa: E402
sys.path.insert(0, str(FH))
from build_basis import fit  # noqa: E402
from persona import gaussians, persona_seed  # noqa: E402

OUT = Path("work/arc2face")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE, DTYPE = "mps", torch.float32
EXPRESSION_PHOTOS = ["zack-normal-03", "zack-normal-04", "zack-normal-09"]  # neutral, grin, open-mouth surprise
PERSONAS = ["p1", "p2", "p3", "p4"]
GEN_SEEDS = [0, 1]
# Fixed test key material: these personas are throwaway and published only as test output.
SECRET = hashlib.sha256(b"facehash-test-secret").digest()
TOKEN = hashlib.sha256(b"facehash-test-token").digest()


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


app = FaceAnalysis(name="antelopev2", root=".", providers=["CPUExecutionProvider"])  # recognition = Arc2Face's arcface.onnx
app.prepare(ctx_id=-1, det_size=(640, 640))


def embed(img_bgr):
    faces = app.get(img_bgr)
    if not faces:
        return None
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return unit(f.embedding.astype(np.float64))


# ---- 1. the persona distribution: PCA of Arc2Face's ArcFace space over synthetic faces ----
basis_path = OUT / "basis.npz"
if basis_path.exists():
    b = np.load(basis_path)
    mu, V, sigma = b["mu"], b["V"], b["sigma"]
else:
    E = [e for p in sorted(Path("work/sfhq").glob("*.jpg")) if (e := embed(cv2.imread(str(p)))) is not None]
    mu, V, sigma = fit(np.array(E), var=0.95)
    np.savez(basis_path, mu=mu, V=V, sigma=sigma, n=len(E))
    print(f"basis from {len(E)} synthetic faces: k={len(sigma)} axes for 95% variance")


def persona_vector(label):
    z = gaussians(persona_seed(SECRET, TOKEN, label), len(sigma), b"facehash-v2/arcface")
    return unit(mu + (sigma * z) @ V)


personas = {p: persona_vector(p) for p in PERSONAS}

# ---- 2. Zack in the same space: his enrolled centroid and per-photo vectors ----
zack = {p.stem: embed(cv2.imread(str(p))) for p in sorted((FH / "in").glob("zack-normal-*.jpeg"))}
zack_c = unit(np.mean([v for v in zack.values()], axis=0))

# ---- 3. the pipeline ----
encoder = CLIPTextModelWrapper.from_pretrained("models", subfolder="encoder", torch_dtype=DTYPE)
unet = UNet2DConditionModel.from_pretrained("models", subfolder="arc2face", torch_dtype=DTYPE)
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5", text_encoder=encoder, unet=unet, torch_dtype=DTYPE, safety_checker=None
)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to(DEVICE)
pipe.load_ip_adapter("models", subfolder="exp_adapter", weight_name="exp_adapter.bin", image_encoder_folder=None)
pipe.set_ip_adapter_scale(1.0)

smirk = ExpressionEncoder(n_exp=50).to(DEVICE)
ck = torch.load("models/smirk/SMIRK_em1.pt", map_location="cpu")
smirk.load_state_dict({k.replace("smirk_encoder.expression_encoder.", ""): v for k, v in ck.items() if "smirk_encoder.expression_encoder." in k})
smirk.eval()
expressions = {}
for stem in EXPRESSION_PHOTOS:
    o = run_smirk(smirk, np.array(Image.open(FH / "in" / f"{stem}.jpeg").convert("RGB")), device=DEVICE)
    expressions[stem] = torch.cat([o["expression_params"], o["eyelid_params"], o["jaw_params"]], dim=1).to(DTYPE)


def generate(id_vec, exp, seed):
    emb = project_face_embs(pipe, torch.tensor(id_vec[None], dtype=DTYPE, device=DEVICE))
    exp_embeds = torch.cat([torch.zeros_like(exp[:, None, :]), exp[:, None, :]], dim=0)
    g = torch.Generator(device="cpu").manual_seed(seed)
    return pipe(prompt_embeds=emb, ip_adapter_image_embeds=[exp_embeds], num_inference_steps=25, guidance_scale=3.0, generator=g).images[0]


rows = {"zack (control)": zack_c, **personas}
results = {}
for name, vec in rows.items():
    for stem in EXPRESSION_PHOTOS:
        for seed in GEN_SEEDS if name != "zack (control)" else [0]:
            img = generate(vec, expressions[stem], seed)
            path = OUT / f"{name.split()[0]}_{stem}_s{seed}.png"
            img.save(path)
            e = embed(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
            results[path.name] = None if e is None else {
                "row": name,
                "cos_to_target": float(e @ vec),
                "cos_to_zack": float(e @ zack_c),
                "cos_to_personas": {p: round(float(e @ v), 3) for p, v in personas.items()},
                "vec": e.tolist(),
            }
            print(path.name, "no face" if e is None else f"target {e @ vec:+.3f}  zack {e @ zack_c:+.3f}", flush=True)

meta = {
    "persona_vs_zack": {p: float(v @ zack_c) for p, v in personas.items()},
    "persona_vs_persona": {f"{a}-{b}": float(personas[a] @ personas[b]) for i, a in enumerate(PERSONAS) for b in PERSONAS[i + 1 :]},
    "zack_photo_vs_centroid": {k: float(v @ zack_c) for k, v in zack.items()},
}
json.dump({"meta": meta, "results": results}, open(OUT / "results.json", "w"), indent=1)
print(json.dumps(meta, indent=1))
