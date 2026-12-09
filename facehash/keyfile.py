"""Enrollment and the encrypted key file.

Hashing a face needs a stable input: a hash turns any tiny change into an unrelated output, and no
two photos of a person give the same embedding. Enrollment provides one. A few photos' embeddings
are averaged into a centroid, which is stored (as float32) in a key file encrypted with a
passphrase (argon2id -> AES-256-GCM). Later photos only have to match the centroid (the gate) before
the stored centroid, not the new photo, is hashed.
"""

from __future__ import annotations

import base64
import datetime
import json
import os

import numpy as np
from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

FORMAT, VERSION = "facehash-keyfile", 3
# Cosines to an enrolled centroid in Arc2Face's ArcFace space (models/antelopev2/arcface.onnx),
# measured on one person's nine enrollment photos (each against the other eight: 0.67-0.83) and 85
# photos of ten other people (all <= 0.22). A small sample: re-measure on your own photos.
ENROLL_MIN_COS = 0.5  # an enrollment photo below this against the others is dropped as someone else
VERIFY_TAU = 0.5  # the gate for later photos
KDF = {"alg": "argon2id", "t": 3, "m": 65536, "p": 4}  # time cost, memory (KiB), lanes


def unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def enroll_centroid(embeddings, min_cos=ENROLL_MIN_COS):
    """One identity from a person's embeddings: drop photos that don't match the average of the
    others (leave-one-out, so a stray photo can't vouch for itself), average the rest, renormalise.
    Returns (centroid as float32 little-endian, the exact bytes that get hashed; indices kept)."""
    E = unit(np.stack([np.ravel(e) for e in embeddings]))
    if len(E) < 2:
        raise ValueError("enroll with at least two photos")
    total = E.sum(0)
    loo = np.array([E[i] @ unit(total - E[i]) for i in range(len(E))])
    keep = np.where(loo >= min_cos)[0]
    if len(keep) < 2:
        raise ValueError("fewer than two enrollment photos agree with the others; are they one person?")
    return unit(E[keep].mean(0)).astype("<f4"), keep


def verify(embedding, centroid, tau=VERIFY_TAU):
    """The gate: is this photo the enrolled person? Returns (passed, cosine)."""
    cos = float(unit(np.ravel(embedding)) @ unit(centroid))
    return cos >= tau, cos


def _kdf(passphrase: str, salt: bytes) -> bytes:
    return hash_secret_raw(passphrase.encode("utf-8"), salt, time_cost=KDF["t"], memory_cost=KDF["m"],
                           parallelism=KDF["p"], hash_len=32, type=Type.ID)


def seal(payload: dict, passphrase: str) -> bytes:
    salt, nonce = os.urandom(16), os.urandom(12)
    header = {"format": FORMAT, "version": VERSION, "kdf": {**KDF, "salt": base64.b64encode(salt).decode()},
              "cipher": "AES-256-GCM", "nonce": base64.b64encode(nonce).decode()}
    aad = json.dumps(header, sort_keys=True).encode()
    ct = AESGCM(_kdf(passphrase, salt)).encrypt(nonce, json.dumps(payload).encode(), aad)
    return json.dumps({"header": header, "ciphertext": base64.b64encode(ct).decode()}, indent=1).encode()


def unseal(blob: bytes, passphrase: str) -> dict:
    f = json.loads(blob)
    h = f["header"]
    aad = json.dumps(h, sort_keys=True).encode()
    key = _kdf(passphrase, base64.b64decode(h["kdf"]["salt"]))
    return json.loads(AESGCM(key).decrypt(base64.b64decode(h["nonce"]), base64.b64decode(f["ciphertext"]), aad))


def new_payload(embeddings, sources=()):
    c, keep = enroll_centroid(embeddings)
    return {
        "version": VERSION,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "extractor": "arc2face-arcface",
        "centroid": base64.b64encode(c.tobytes()).decode(),
        "match_threshold": VERIFY_TAU,
        "enrolled": [str(sources[i]) for i in keep] if sources else int(len(keep)),
    }


def centroid(payload) -> np.ndarray:
    return np.frombuffer(base64.b64decode(payload["centroid"]), dtype="<f4")
