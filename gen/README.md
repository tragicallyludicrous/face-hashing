# gen/: photoreal persona experiments

Scripts that turn a facehash persona into a photoreal edit of a real photo, and the tests that led
there. The current pipeline is `flame_warp2.py`:

1. **Warp** (`flame_geometry.py`, then `flame_warp.warp_field`): SMIRK fits FLAME to the photo; the
   head outline is warped from the photo's own FLAME shape to the persona's (`persona.persona_shape`),
   glasses kept rigid.
2. **Edit** (Nano Banana Pro on fal, 2K): seeded hairstyle, hair colour, facial hair and eyewear.
   Hair and facial-hair menus follow how the persona's identity vector presents
   (`fit_presentation.py`); the photo's own glasses are always removed or replaced.
3. **Swap** (HyperSwap 1a 256, identity weight 1.0): the inner face becomes the persona's ArcFace
   vector; the edit's facial hair and frames are pasted back.

Personas come from `source.py`. By default it uses a **throwaway test key** (hashes of fixed
strings, labels p2–p4, no face gate): tests 1–11 ran that way and wrote to the unsuffixed `work/`
folders. With a real enrolment it uses **facehash v3** (`local/persona.py`, `stage2-design.md` §5.2):

```bash
export FACEHASH_KEYFILE=<face-hashing>/local/zack.fhash FACEHASH_KEY=<typed key> FACEHASH_PASSPHRASE=…
export FACEHASH_LABELS=p1,p2,p3          # optional; one persona per label
```

Each photo must then pass the enrolment's face gate, using its Stage-1 embedding
(`local/out/<stem>/<stem>_arcface.npy` from `local/run.py`); failing photos are skipped. Outputs go
to `work/*_v3` folders and `work/flame_warp2_v3_sheet.jpg`.

## Layout

The code lives here; nothing bulky does. Run every script from a **data directory** (the Mac Studio
uses `~/code/face-hash-gen`) holding:

```
.venv/          Python 3.11 environment (below)
models/         downloaded weights (below)
work/           all outputs; sfhq/ holds the synthetic faces
Arc2Face/       git clone --depth 1 https://github.com/foivospar/Arc2Face
nullface/       git clone --depth 1 https://github.com/hanweikung/nullface   (test 2 only)
```

```bash
cd ~/code/face-hash-gen
"<face-hashing>/local/.venv/bin/python" "<face-hashing>/gen/flame_geometry.py"   # SMIRK/FLAME: local/.venv
.venv/bin/python "<face-hashing>/gen/flame_warp2.py"                             # everything else: this .venv
```

Photos are read from `../local/in/` (git-ignored). `work/` holds crops of those photos and fal
results: keep it out of git and off shared drives.

## Environment

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy==1.26.4 torch torchvision diffusers==0.30.0 \
  transformers==4.44.2 "huggingface_hub<0.26" accelerate peft==0.12.0 opencv-python==4.10.0.84 \
  scikit-image onnxruntime mediapipe==0.10.14 timm cython einops scipy pillow fal-client \
  cryptography argon2-cffi protobuf==4.25.5 onnx==1.16.2
uv pip install --python .venv/bin/python --no-build-isolation insightface==0.7.3
```

protobuf 4.25.5 and onnx 1.16.2 are pinned so mediapipe and insightface import together. Tested
versions: torch 2.15.0 (MPS), onnxruntime 1.32.0, scipy 1.17.1.

## Models

| Path | Source | Used by |
|---|---|---|
| `~/.insightface/models/buffalo_l/` | insightface auto-download | detection, buffalo_l ArcFace, gender |
| `~/.insightface/models/inswapper_128.onnx` | [InsightFace model-zoo release](https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx) | tests 4–6 |
| `models/hyperswap_1a_256.onnx`, `_1b_` | FaceFusion assets `models-3.3.0` | current swap |
| `models/arcface_w600k_r50.onnx` | FaceFusion assets `models-3.0.0` | test 8 (same model as buffalo_l's) |
| `models/bisenet_resnet_34.onnx` | FaceFusion assets `models-3.0.0` | face parsing |
| `models/gfpgan_1.4.onnx` | FaceFusion assets `models-3.0.0` | test 4 (dropped) |
| `models/arc2face/`, `encoder/`, `exp_adapter/`, `antelopev2/arcface.onnx` | HF `FoivosPar/Arc2Face` | test 1 |
| `models/antelopev2/` other files | symlinks to `~/.insightface/models/antelopev2/` | test 1 |
| `models/smirk/` | `face_landmarker.task` (MediaPipe), `SMIRK_em1.pt` (as in `local/`) | test 1 |
| SD 1.5, IP-Adapter-FaceID | HF cache, downloaded on first run | tests 1–2 |

FaceFusion assets: `https://github.com/facefusion/facefusion-assets/releases/download/<release>/<file>`.

Derived files in `work/`: `inswapper/basis_buffalo.npz` (persona sampling statistics, from
`test_inswapper.py`) and `presentation_probe.npz` (`fit_presentation.py`). Both come from the SFHQ
faces (`../local/fetch_synthetic_faces.py -o work/sfhq`).

## fal

`load_fal_key()` in `paths.py` uses `FAL_KEY` if set, else the file in `FAL_KEY_FILE` (default
`~/code/retouch-harness/.venv/FAL-key`). Edits are cached beside their prompt
(`*_edit2k.png` + `.prompt.txt`), so only changed looks are paid for again. Nano Banana Pro is about
$0.15 per image.

## Licences

Research or non-commercial only: InsightFace models (buffalo_l, antelopev2, inswapper), HyperSwap
(ResearchRAIL), IP-Adapter-FaceID, SD 1.5 (CreativeML OpenRAIL-M). Arc2Face code is MIT. Check
these before publishing any render.
