"""Where the gen/ scripts get their personas: one seed per label, and a face gate per photo.

Default: the throwaway test key (hashes of fixed strings, labels p2-p4), no gate. This is what
tests 1-11 used, and its outputs go to the unsuffixed work/ folders.

With FACEHASH_KEYFILE set: facehash v3 on a real enrolment (persona.py). The key file is opened
with FACEHASH_PASSPHRASE; FACEHASH_KEY is the typed key; FACEHASH_LABELS (default p1,p2,p3) names
the personas. Each seed is HMAC-SHA256(SHA-256(key), "facehash-v3" | label | enrolled centroid), and
every photo must pass the enrolment's verify gate first, using its Stage-1 ArcFace embedding
(local/out/<stem>/<stem>_arcface.npy, made by local/run.py). Outputs go to work/*_v3 folders.
"""

import base64
import hashlib
import os
import sys

import numpy as np

from paths import LOCAL

sys.path.insert(0, str(LOCAL))
import persona  # noqa: E402


class Source:
    def __init__(self):
        keyfile = os.environ.get("FACEHASH_KEYFILE")
        if not keyfile:
            self.mode, self.suffix = "test key", ""
            self.labels = ["p2", "p3", "p4"]
            secret = hashlib.sha256(b"facehash-test-secret").digest()
            token = hashlib.sha256(b"facehash-test-token").digest()
            self._seed = lambda label: persona.persona_seed(secret, token, label)
            self._centroid = None
            return
        if not os.environ.get("FACEHASH_KEY"):
            raise SystemExit("FACEHASH_KEYFILE is set: also set FACEHASH_KEY (the typed key)")
        payload = persona.unseal(open(os.path.expanduser(keyfile), "rb").read(), persona._passphrase())
        self.mode, self.suffix = "v3, enrolled", "_v3"
        self.labels = os.environ.get("FACEHASH_LABELS", "p1,p2,p3").split(",")
        self._centroid = persona._centroid(payload)
        self._tau = payload["match_threshold"]
        key = hashlib.sha256(os.environ["FACEHASH_KEY"].encode("utf-8")).digest()
        self._seed = lambda label: persona.persona_seed_v3(key, self._centroid, label)
        self.fingerprint = base64.b16encode(hashlib.sha256(self._centroid.tobytes()).digest()[:4]).decode()

    def seed(self, label):
        return self._seed(label)

    def gate(self, stem):
        """(passed, cosine) for a photo, by its Stage-1 embedding. Always passes with the test key."""
        if self._centroid is None:
            return True, None
        emb = np.load(LOCAL / "out" / stem / f"{stem}_arcface.npy")
        return persona.verify(emb, self._centroid, self._tau)


SOURCE = Source()
