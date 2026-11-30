"""persona.py — Stage 2, v2: enrolled identity -> keyed, one-way synthetic persona.

The keymix transforms (arcface_hash.py) scramble the face itself, so they're reversible with the
key and keep the geometry between faces. v2 keeps the face out of the persona entirely: the face
decides only *who may unlock* a key file; the persona comes from random values stored in it.
Enrolment makes that stable (one person, one key file), and the avalanche effect of HMAC-SHA256
turns any change of token, secret or label into an unrelated face.

    enrol    photos' ArcFace embeddings e_1..e_n  ->  centroid c (for verification only),
             random identity token t, random secret s  ->  encrypted key file
    verify   new photo's embedding e:  cos(e, c) >= tau   (1:1 check that the key file is yours)
    persona  seed = HMAC-SHA256(s, "facehash-v2" 0x00 label 0x00 t)
             z    = Box–Muller(HKDF-SHA256(seed, info="facehash-v2/flame-shape"))   ~ N(0, I)
             beta = clip(z, -3, 3)         a FLAME shape: a plausible head no one has

The persona depends on neither the photo being processed nor the centroid, so every photo of the
enrolled person gets the same face, and nothing about the face can be read back from it.
Re-enrolling makes new random values, so a different persona. No anonymity is guaranteed: hair,
ears, glasses, body, background and the pose/expression kept from the photo can still identify
someone.

The key file is encrypted with the passphrase (argon2id -> AES-256-GCM). Needs numpy, cryptography
and argon2-cffi.

    python persona.py enrol out/zack-normal-0*/*_arcface.npy -o zack.fhash
    python persona.py persona zack.fhash --label banksy --check out/zack-normal-03/zack-normal-03_arcface.npy -o banksy.npy
    python persona.py selftest

The persona .npy is a 300-d FLAME shape: pass it to render_cond.py --shape.
The browser studio on the blog runs the same seed formula and expansion, but with no key file it
puts SHA-256 of the shape on screen where t goes and SHA-256(typed key) as s, to show the avalanche
effect on a face; see FaceHashStudio.astro.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import getpass
import hashlib
import hmac
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

VERSION = 2
DOMAIN = b"facehash-v2"
SHAPE_INFO = b"facehash-v2/flame-shape"
ARCFACE_INFO = b"facehash-v2/arcface"
# Thresholds are cosines to an enrolled centroid, measured on local/out (2026-11-30): Zack's photos
# against a centroid of his other eight scored 0.644–0.817; his closest lookalike's photos scored
# up to 0.628, the next-closest person 0.533. stage2-design.md's 0.35 would let both through. Nine
# photos is a tiny sample: re-measure before trusting the gate.
ENROL_MIN_COS = 0.60  # an enrolment photo below this against the others is dropped as someone else
VERIFY_TAU = 0.64  # the 1:1 gate for later photos
KDF = {"alg": "argon2id", "t": 3, "m": 65536, "p": 4}  # time cost, memory (KiB), lanes


# --------------------------------------------------------------------------- #
# enrolment
# --------------------------------------------------------------------------- #
def _unit(v):
    v = np.asarray(v, np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def enrol_centroid(embeddings, min_cos=ENROL_MIN_COS):
    """Collapse a person's embeddings to one identity: drop photos that don't match the average
    of the *others* (leave-one-out, so a stray photo can't vouch for itself), then average the
    rest and renormalise. Returns (centroid as float32, the exact bytes everything hashes;
    indices kept)."""
    E = _unit(np.stack([np.ravel(e) for e in embeddings]))
    if len(E) < 2:
        raise ValueError("enrol with at least two photos")
    total = E.sum(0)
    loo = np.array([E[i] @ _unit(total - E[i]) for i in range(len(E))])
    keep = np.where(loo >= min_cos)[0]
    if len(keep) < 2:
        raise ValueError("fewer than two enrolment photos agree with the others; are they one person?")
    c = _unit(E[keep].mean(0)).astype("<f4")
    return c, keep


def verify(embedding, centroid, tau=VERIFY_TAU):
    """1:1 gate: is this photo the enrolled person? Returns (passed, cosine)."""
    cos = float(_unit(np.ravel(embedding)) @ _unit(centroid))
    return cos >= tau, cos


# --------------------------------------------------------------------------- #
# the hash
# --------------------------------------------------------------------------- #
def persona_seed(secret: bytes, token: bytes, label: str = "") -> bytes:
    """seed = HMAC-SHA256(secret, DOMAIN || 0x00 || label || 0x00 || token). The token is the
    enrolled identity's random handle, not derived from the face."""
    msg = DOMAIN + b"\x00" + label.encode("utf-8") + b"\x00" + token
    return hmac.new(secret, msg, hashlib.sha256).digest()


def gaussians(seed: bytes, n: int, info: bytes) -> np.ndarray:
    """n standard normals from a seed: HKDF-SHA256 (empty salt) -> 8 bytes per normal ->
    two little-endian uint32 -> uniforms u = (x + 0.5) / 2^32 -> Box–Muller (cosine branch).
    HKDF-SHA256 outputs at most 255 * 32 bytes, so n <= 1020."""
    if n > 1020:
        raise ValueError(f"HKDF-SHA256 can expand to at most 1020 normals, not {n}")
    stream = HKDF(algorithm=hashes.SHA256(), length=8 * n, salt=None, info=info).derive(seed)
    x = np.array(struct.unpack(f"<{2 * n}I", stream), dtype=np.float64).reshape(n, 2)
    u1, u2 = (x[:, 0] + 0.5) / 2**32, (x[:, 1] + 0.5) / 2**32
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def persona_shape(seed: bytes, k: int = 300, clip: float = 3.0) -> np.ndarray:
    """The persona as a FLAME shape: FLAME's prior on shape is N(0, I), so a seeded standard
    normal draw, clipped to ±3σ, is a plausible head that belongs to no one."""
    return np.clip(gaussians(seed, k, SHAPE_INFO), -clip, clip).astype(np.float32)


def persona_arcface(seed: bytes, basis) -> np.ndarray:
    """The persona as an ArcFace embedding, for the InstantID side: a seeded draw from the
    synthetic-face distribution in build_basis.py's whitened PCA space, e = mu + V^T (sigma * z),
    renormalised. Needs a basis built from synthetic faces (none exists yet)."""
    mu, V, sigma = (np.asarray(b, np.float64) for b in basis)
    z = gaussians(seed, V.shape[0], ARCFACE_INFO)
    return _unit(mu + (sigma * z) @ V).astype(np.float32)


# --------------------------------------------------------------------------- #
# the key file
# --------------------------------------------------------------------------- #
def _kdf(passphrase: str, salt: bytes) -> bytes:
    return hash_secret_raw(passphrase.encode("utf-8"), salt, time_cost=KDF["t"], memory_cost=KDF["m"],
                           parallelism=KDF["p"], hash_len=32, type=Type.ID)


def seal(payload: dict, passphrase: str) -> bytes:
    salt, nonce = os.urandom(16), os.urandom(12)
    header = {"format": "facehash-keyfile", "version": VERSION, "kdf": {**KDF, "salt": base64.b64encode(salt).decode()},
              "cipher": "AES-256-GCM", "nonce": base64.b64encode(nonce).decode()}
    aad = json.dumps(header, sort_keys=True).encode()
    ct = AESGCM(_kdf(passphrase, salt)).encrypt(nonce, json.dumps(payload).encode(), aad)
    return json.dumps({"header": header, "ciphertext": base64.b64encode(ct).decode()}, indent=1).encode()


def unseal(blob: bytes, passphrase: str) -> dict:
    f = json.loads(blob)
    h = f["header"]
    aad = json.dumps(h, sort_keys=True).encode()
    key = _kdf(passphrase, base64.b64decode(h["kdf"]["salt"]))
    pt = AESGCM(key).decrypt(base64.b64decode(h["nonce"]), base64.b64decode(f["ciphertext"]), aad)
    return json.loads(pt)


def new_payload(embeddings, sources=()):
    c, keep = enrol_centroid(embeddings)
    return {
        "version": VERSION,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "extractor": "arcface",
        "centroid": base64.b64encode(c.tobytes()).decode(),  # for the verify gate only
        "match_threshold": VERIFY_TAU,
        "token": base64.b64encode(os.urandom(32)).decode(),  # the identity's random handle: hashed for the persona
        "secret": base64.b64encode(os.urandom(32)).decode(),  # the HMAC key; neither is derived from the face
        "enrolled": [str(sources[i]) for i in keep] if sources else int(len(keep)),
    }


def _centroid(payload):
    return np.frombuffer(base64.b64decode(payload["centroid"]), dtype="<f4")


# --------------------------------------------------------------------------- #
# self-test
# --------------------------------------------------------------------------- #
def selftest():
    rng = np.random.default_rng(0)
    person = _unit(rng.standard_normal(512))
    photos = [_unit(person + 0.035 * rng.standard_normal(512)) for _ in range(9)]  # cos ~0.6 to each other
    stranger = _unit(rng.standard_normal(512))
    secret, token = os.urandom(32), os.urandom(32)

    c, keep = enrol_centroid(photos + [stranger])
    assert len(keep) == 9, "the stranger should be dropped at enrolment"
    assert verify(photos[0], c)[0] and not verify(stranger, c)[0]

    seed = persona_seed(secret, token, "banksy")
    assert seed == persona_seed(secret, bytes(token), "banksy"), "deterministic"
    # The centroid is not an input: re-enrolling the same token and secret with different photos
    # (so a different centroid) leaves the persona unchanged.
    c2, _ = enrol_centroid(photos[:5])
    assert not np.array_equal(c, c2)
    assert persona_shape(persona_seed(secret, token, "banksy")).tobytes() == persona_shape(seed).tobytes()

    def bits_changed(a, b):
        return sum(bin(x ^ y).count("1") for x, y in zip(a, b))

    flipped = bytearray(token)
    flipped[0] ^= 1  # one bit of the token
    variants = {
        "1 bit of the token": persona_seed(secret, bytes(flipped), "banksy"),
        "label banksy -> banksz": persona_seed(secret, token, "banksz"),
        "another secret": persona_seed(os.urandom(32), token, "banksy"),
    }
    base = persona_shape(seed)
    print("avalanche (seed bits changed of 256; persona shape correlation):")
    for name, s in variants.items():
        r = np.corrcoef(base, persona_shape(s))[0, 1]
        print(f"  {name:<24} {bits_changed(seed, s):>3} bits   r = {r:+.3f}")
        assert 90 < bits_changed(seed, s) < 166 and abs(r) < 0.3

    z = np.concatenate([gaussians(os.urandom(32), 1000, SHAPE_INFO) for _ in range(100)])
    print(f"normals: mean {z.mean():+.4f}, std {z.std():.4f} (want 0, 1)")
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02

    blob = seal({"x": 1}, "correct horse")
    assert unseal(blob, "correct horse") == {"x": 1}
    try:
        unseal(blob, "wrong")
        raise AssertionError("wrong passphrase must fail")
    except Exception as e:  # cryptography raises InvalidTag
        assert type(e).__name__ == "InvalidTag"
    print("selftest passed")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _passphrase(confirm=False):
    p = os.environ.get("FACEHASH_PASSPHRASE")
    if p:
        return p
    p = getpass.getpass("key file passphrase: ")
    if confirm and p != getpass.getpass("again: "):
        raise SystemExit("passphrases differ")
    return p


def main():
    ap = argparse.ArgumentParser(description="Stage 2 v2: enrol -> keyed one-way synthetic persona.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("enrol", help="ArcFace .npy files of one person -> encrypted key file")
    e.add_argument("embeddings", nargs="+", type=Path)
    e.add_argument("-o", "--out", required=True, type=Path)
    p = sub.add_parser("persona", help="key file (+ label) -> 300-d FLAME shape .npy")
    p.add_argument("keyfile", type=Path)
    p.add_argument("--label", default="", help="persona name: one person can hold several")
    p.add_argument("--check", type=Path, help="this photo's ArcFace .npy: verify it is the enrolled person first")
    p.add_argument("--basis", type=Path, help="build_basis.py .npz: also write the persona's ArcFace embedding")
    p.add_argument("--column", default="antelope")
    p.add_argument("-o", "--out", required=True, type=Path)
    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "enrol":
        payload = new_payload([np.load(f) for f in a.embeddings], [f.name for f in a.embeddings])
        if a.out.exists():
            raise SystemExit(f"{a.out} exists; enrolling again makes a different secret, so a different persona")
        a.out.write_bytes(seal(payload, _passphrase(confirm=True)))
        print(f"enrolled {len(payload['enrolled'])}/{len(a.embeddings)} photos -> {a.out}")
    elif a.cmd == "persona":
        payload = unseal(a.keyfile.read_bytes(), _passphrase())
        if a.check:
            ok, cos = verify(np.load(a.check), _centroid(payload), payload["match_threshold"])
            print(f"verify: cosine {cos:.3f} vs threshold {payload['match_threshold']}: {'pass' if ok else 'FAIL'}")
            if not ok:
                raise SystemExit(1)
        seed = persona_seed(base64.b64decode(payload["secret"]), base64.b64decode(payload["token"]), a.label)
        np.save(a.out, persona_shape(seed))
        print(f"persona {a.label!r}: 300-d FLAME shape -> {a.out}")
        if a.basis:
            from arcface_hash import load_basis
            out = a.out.with_name(a.out.stem + "_arcface.npy")
            np.save(out, persona_arcface(seed, load_basis(a.basis, a.column)))
            print(f"persona {a.label!r}: ArcFace embedding -> {out}")


if __name__ == "__main__":
    sys.exit(main())
