# facehash

Replace a person in a photo with a stranger who is derived, by a keyed hash, from that person's
face. The pose, expression, framing, light and background stay; the whole person (face, hair, skin,
ears, neck, clothes) is redrawn as someone else. The same face and key always give the same
stranger; a different key, label or enrollment gives an unrelated one.

This is a research project, not an anonymisation tool: see [Limits](#limits).

## How it works

```mermaid
flowchart LR
  photos[enrollment photos] --> centroid[average identity vector]
  centroid --> keyfile[(encrypted key file)]
  photo[new photo] --> gate{matches the enrollment?}
  keyfile --> gate
  gate -->|yes| seed["seed = HMAC-SHA256(SHA-256(key), label, centroid bytes)"]
  seed --> identity[persona identity on the face manifold]
  identity --> portrait[Arc2Face portrait]
  photo --> mask[whole-person mask]
  portrait --> edit[Nano Banana 3 masked edit]
  mask --> edit
  photo --> edit
  edit --> result[result + face-recognition scores]
```

1. **Enroll.** A few photos of one person are embedded with an ArcFace face-recognition model and
   averaged into a centroid. Photos that don't match the others are dropped. The centroid is stored
   in a key file encrypted with a passphrase (argon2id, AES-256-GCM).
2. **Gate.** A new photo must match the centroid (cosine ≥ 0.5) before anything is hashed. The new
   photo's own embedding is never hashed: no two photos give the same numbers, and a hash turns any
   difference into an unrelated output. The stored centroid is the stable input.
3. **Hash.** `seed = HMAC-SHA256(SHA-256(typed key), "facehash-v3" ‖ 0 ‖ label ‖ 0 ‖ centroid as float32 bytes)`.
   Enrolling with one photo more or fewer moves the centroid only slightly (cosine about 0.996) but
   flips about half the seed's bits.
4. **Persona.** HKDF and Box–Muller turn the seed into standard normals `z`, read as coordinates on
   a face manifold: `identity = unit(mu + Vᵀ(σ ⊙ z))`, where `mu`, `V` and `σ` are the mean, principal
   directions and spread of about 1,500 synthetic faces' identity vectors. Using the hash's bytes
   directly as the identity (`--naive`) lands off the manifold: Arc2Face draws caricatures, a
   different person each render, sometimes a cartoon.
5. **Portrait.** Arc2Face paints a face from the identity vector alone.
6. **Replace.** Nano Banana 3 (hosted on fal.ai) gets the photo, the portrait and a mask of the whole
   person (a face parser's every non-background label, dilated). It redraws the person as the
   portrait's and keeps everything outside the mask.
7. **Score.** The result is compared, by face recognition, with the portrait, with the hashed
   identity and with the enrolled person. A warning is printed if it still passes the gate as the
   enrolled person.

## Quick start

Python 3.11. Needs about 5 GB of models and a [fal.ai](https://fal.ai) API key. Runs on Apple silicon
(MPS), CUDA or CPU (slow). `insightface` builds from source, so pip needs a C/C++ compiler.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m facehash selftest          # the hash and key file; no models needed
.venv/bin/python -m facehash setup             # model weights -> models/
.venv/bin/python -m facehash basis             # face manifold from synthetic faces -> models/basis.npz

# enroll: a handful of clear photos of one person (asks for a passphrase)
.venv/bin/python -m facehash enroll me/*.jpg -o me.fhash

# replace: one fal call per run
export FAL_KEY=...
.venv/bin/python -m facehash run photo.jpg --keyfile me.fhash --key banksy --label p1
```

`run` writes `out/<photo>_<label>/`: `portrait.png`, `mask.png`, `result.png` and `scores.json`.
Options: `--naive` (skip the manifold, for comparison), `--no-mask` (let the model decide what to
change), `--render-seed` (another rendering of the same portrait), `--resolution 2K`.
`FACEHASH_PASSPHRASE` and `FACEHASH_MODELS` override the prompt and the `models/` directory.

## What the scores mean

Cosines from Arc2Face's ArcFace model, where 1 is identical. In our tests the same person's photos
scored 0.67–0.83 against their own enrollment and other people's photos at most 0.22.

| Score | Against | Typical (manifold personas, masked) |
|---|---|---|
| `to_portrait` | the portrait the edit was shown | 0.24–0.85 |
| `to_identity` | the identity the hash named | 0.15–0.54 |
| `to_enrolled` | the enrolled person | at most 0.27 |

## Limits

- **Not anonymity.** Pose, expression, body position and background are kept on purpose, and any of
  them can identify someone. The scores are a face-recognition model's opinion; whether people can
  still recognise the original has not been tested.
- **Leaks when the stranger resembles you.** When the portrait looked like the enrolled person (same
  rough age, build, hair and glasses), the edit kept the original's face: 0.31–0.52 to the enrolled
  person. The `to_enrolled` warning catches the worst cases; try another label.
- **Linkable.** Anyone with your exact enrollment photos, this code and the typed key can recompute
  your persona. The key file is encrypted, but it holds your face embedding: keep it private.
- **Your photo leaves your machine.** The edit runs on fal.ai.
- **Model terms.** Several downloaded models are licensed for non-commercial research only; see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Small sample.** The gate threshold and the numbers above come from one person's nine photos and
  a few dozen others. Re-measure on your own data before relying on the gate.

## History

The `main` branch holds the full research history: an earlier ComfyUI and SDXL pipeline, a
FLAME-head warp with an inner-face swap (HyperSwap), and the tests behind each decision here.

## License

The code is MIT ([LICENSE](LICENSE)). The models it downloads are not covered by it and have their
own terms; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
