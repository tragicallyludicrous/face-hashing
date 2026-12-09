"""python -m facehash {setup, basis, enroll, run, selftest}; see README.md."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag


def _passphrase(confirm=False):
    p = os.environ.get("FACEHASH_PASSPHRASE")
    if p:
        return p
    p = getpass.getpass("key file passphrase: ")
    if confirm and p != getpass.getpass("again: "):
        raise SystemExit("passphrases differ")
    return p


def enroll(photos, out: Path):
    import cv2

    from . import keyfile
    from .faces import embed

    if out.exists():
        raise SystemExit(f"{out} exists")
    E, names = [], []
    for p in photos:
        img = cv2.imread(str(p))
        e = None if img is None else embed(img)
        if e is None:
            print(f"  {'cannot read' if img is None else 'no face in'} {p}, skipped")
            continue
        E.append(e)
        names.append(p.name)
    payload = keyfile.new_payload(E, names)
    out.write_bytes(keyfile.seal(payload, _passphrase(confirm=True)))
    print(f"enrolled {len(payload['enrolled'])} of {len(photos)} photos -> {out}")


def run(a):
    import cv2

    from . import basis, hashing, keyfile
    from .faces import embed, largest_face, person_mask
    from .portrait import render
    from .replace import replace

    img = cv2.imread(str(a.photo))
    if img is None:
        raise SystemExit(f"cannot read {a.photo}")
    face = largest_face(img)
    if face is None:
        raise SystemExit(f"no face in {a.photo}")
    try:
        payload = keyfile.unseal(a.keyfile.read_bytes(), _passphrase())
    except InvalidTag:
        raise SystemExit(f"wrong passphrase for {a.keyfile}") from None
    c, tau = keyfile.centroid(payload), payload["match_threshold"]
    ok, cos = keyfile.verify(face.embedding, c, tau)
    print(f"gate: {cos:.3f} to the enrolled face (threshold {tau}): {'pass' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(1)

    seed = hashing.seed(a.key, c, a.label)
    identity = hashing.naive_identity(seed) if a.naive else hashing.identity(seed, basis.load())
    out = a.out / f"{a.photo.stem}_{a.label or 'persona'}{'_naive' if a.naive else ''}"
    out.mkdir(parents=True, exist_ok=True)
    portrait = render(identity, seed=a.render_seed)
    portrait.save(out / "portrait.png")
    mask = None if a.no_mask else person_mask(img, face)
    if mask is not None:
        cv2.imwrite(str(out / "mask.png"), mask)
    result = replace(img, portrait, mask, resolution=a.resolution)
    cv2.imwrite(str(out / "result.png"), result)

    # Face-recognition cosines: the result against the portrait it was shown, the identity the hash
    # named, and the enrolled person. "No face" is None.
    e = embed(result)
    ep = embed(cv2.cvtColor(np.asarray(portrait), cv2.COLOR_RGB2BGR))
    score = lambda v: None if e is None or v is None else round(float(e @ v), 3)  # noqa: E731
    scores = {"to_portrait": score(ep), "to_identity": score(identity), "to_enrolled": score(keyfile.unit(c)),
              "gate": round(cos, 3), "label": a.label, "naive": a.naive, "masked": mask is not None}
    (out / "scores.json").write_text(json.dumps(scores, indent=1))
    print(f"result -> {out}/result.png  {json.dumps(scores)}")
    if scores["to_enrolled"] is not None and scores["to_enrolled"] >= tau:
        print(f"WARNING: the result still passes the gate as the enrolled person ({scores['to_enrolled']} >= {tau}); "
              "try another label")


def selftest():
    from . import hashing, keyfile

    rng = np.random.default_rng(0)
    person = keyfile.unit(rng.standard_normal(512))
    photos = [keyfile.unit(person + 0.035 * rng.standard_normal(512)) for _ in range(9)]  # cos ~0.6 to each other
    stranger = keyfile.unit(rng.standard_normal(512))

    c, keep = keyfile.enroll_centroid(photos + [stranger])
    assert len(keep) == 9, "the stranger should be dropped at enrollment"
    assert keyfile.verify(photos[0], c)[0] and not keyfile.verify(stranger, c)[0]

    def bits(a, b):
        return sum(bin(x ^ y).count("1") for x, y in zip(a, b))

    s = hashing.seed("banksy", c, "a")
    c_again, _ = keyfile.enroll_centroid(photos + [stranger])
    assert hashing.seed("banksy", c_again, "a") == s, "the same photos must give the same persona"
    c_fewer, _ = keyfile.enroll_centroid(photos[:8])
    print(f"one enrollment photo fewer moves the centroid to cosine {float(keyfile.unit(c) @ keyfile.unit(c_fewer)):.3f}")
    base = hashing.gaussians(s, 300, hashing.IDENTITY_INFO)
    for name, v in {"one enrollment photo fewer": hashing.seed("banksy", c_fewer, "a"),
                    "another typed key": hashing.seed("banksz", c, "a"),
                    "label a -> b": hashing.seed("banksy", c, "b")}.items():
        r = np.corrcoef(base, hashing.gaussians(v, 300, hashing.IDENTITY_INFO))[0, 1]
        print(f"  {name:<26} {bits(s, v):>3} of 256 seed bits flip, persona correlation {r:+.3f}")
        assert 90 < bits(s, v) < 166 and abs(r) < 0.3

    z = np.concatenate([hashing.gaussians(os.urandom(32), 1000, b"x") for _ in range(100)])
    print(f"normals: mean {z.mean():+.4f}, std {z.std():.4f}")
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.02

    rng_basis = {"mu": keyfile.unit(rng.standard_normal(512)), "V": np.linalg.qr(rng.standard_normal((512, 20)))[0].T,
                 "sigma": np.full(20, 0.05)}
    assert abs(np.linalg.norm(hashing.identity(s, rng_basis)) - 1) < 1e-9
    assert abs(np.linalg.norm(hashing.naive_identity(s)) - 1) < 1e-9

    blob = keyfile.seal({"x": 1}, "correct horse")
    assert keyfile.unseal(blob, "correct horse") == {"x": 1}
    try:
        keyfile.unseal(blob, "wrong")
        raise AssertionError("a wrong passphrase must fail")
    except Exception as e:  # cryptography raises InvalidTag
        assert type(e).__name__ == "InvalidTag", e
    print("selftest passed")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m facehash", description="Replace a person in a photo with a stranger hashed from their face.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup", help="download model weights into models/")
    sub.add_parser("basis", help="fit the face manifold on synthetic faces -> models/basis.npz")
    e = sub.add_parser("enroll", help="photos of one person -> encrypted key file")
    e.add_argument("photos", nargs="+", type=Path)
    e.add_argument("-o", "--out", required=True, type=Path)
    r = sub.add_parser("run", help="gate -> hash -> portrait -> whole-person replacement")
    r.add_argument("photo", type=Path)
    r.add_argument("--keyfile", required=True, type=Path)
    r.add_argument("--key", required=True, help="the typed key; SHA-256 of it keys the HMAC")
    r.add_argument("--label", default="", help="persona name: one enrollment can hold several")
    r.add_argument("--naive", action="store_true", help="skip the face manifold (for comparison)")
    r.add_argument("--no-mask", action="store_true", help="let the model decide what to change")
    r.add_argument("--render-seed", type=int, default=0, help="Arc2Face rendering seed (pose, light, background)")
    r.add_argument("--resolution", default="1K", choices=["1K", "2K", "4K"])
    r.add_argument("-o", "--out", type=Path, default=Path("out"))
    sub.add_parser("selftest", help="check the hash and key file (no models needed)")
    a = ap.parse_args(argv)

    if a.cmd == "setup":
        from .setup_models import main as setup
        setup()
    elif a.cmd == "basis":
        from .basis import build
        build()
    elif a.cmd == "enroll":
        enroll(a.photos, a.out)
    elif a.cmd == "run":
        run(a)
    else:
        selftest()


if __name__ == "__main__":
    sys.exit(main())
