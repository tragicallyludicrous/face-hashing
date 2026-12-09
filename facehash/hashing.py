"""The hash: enrolled centroid + typed key -> seed -> a persona identity.

    seed      = HMAC-SHA256(SHA-256(typed key), "facehash-v3" 0x00 label 0x00 centroid float32 LE bytes)
    z         = Box-Muller(HKDF-SHA256(seed, info))                      standard normals
    identity  = unit(mu + V^T (sigma * z))                               on the face manifold

mu, V and sigma (basis.py) are the mean, principal directions and spread of real-looking faces'
identity vectors, fitted on synthetic faces, so the hash's numbers are read as coordinates among
faces rather than as a raw 512-number vector. `naive_identity` skips that step, for comparison.
"""

from __future__ import annotations

import hashlib
import hmac
import struct

import numpy as np
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .keyfile import unit

DOMAIN = b"facehash-v3"
IDENTITY_INFO = b"facehash-v2/arcface"  # HKDF label for the identity draw (unchanged since v2)
NAIVE_INFO = b"facehash-naive/arcface"


def seed(typed_key: str, centroid, label: str = "") -> bytes:
    c = np.ascontiguousarray(np.ravel(centroid), dtype="<f4")
    msg = DOMAIN + b"\x00" + label.encode("utf-8") + b"\x00" + c.tobytes()
    return hmac.new(hashlib.sha256(typed_key.encode("utf-8")).digest(), msg, hashlib.sha256).digest()


def gaussians(seed: bytes, n: int, info: bytes) -> np.ndarray:
    """n standard normals: HKDF-SHA256 (empty salt) -> 8 bytes per normal -> two little-endian
    uint32 -> uniforms (x + 0.5) / 2^32 -> Box-Muller (cosine branch). At most 1020 normals."""
    if n > 1020:
        raise ValueError(f"HKDF-SHA256 can expand to at most 1020 normals, not {n}")
    stream = HKDF(algorithm=hashes.SHA256(), length=8 * n, salt=None, info=info).derive(seed)
    x = np.array(struct.unpack(f"<{2 * n}I", stream), dtype=np.float64).reshape(n, 2)
    u1, u2 = (x[:, 0] + 0.5) / 2**32, (x[:, 1] + 0.5) / 2**32
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def identity(seed: bytes, basis) -> np.ndarray:
    """The persona's identity vector, a seeded point on the face manifold."""
    mu, V, sigma = basis["mu"], basis["V"], basis["sigma"]
    return unit(mu + (sigma * gaussians(seed, len(sigma), IDENTITY_INFO)) @ V)


def naive_identity(seed: bytes) -> np.ndarray:
    """The hash's bytes used directly as the identity: 512 numbers in [-1, 1], length 1. Off the
    face manifold; only for showing why the manifold step exists."""
    raw = HKDF(algorithm=hashes.SHA256(), length=512, salt=None, info=NAIVE_INFO).derive(seed)
    return unit(np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 127.5 - 1.0)
