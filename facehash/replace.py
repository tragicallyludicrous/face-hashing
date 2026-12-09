"""Whole-person replacement with Nano Banana 3 (google/nano-banana-3/edit on fal.ai).

The edit gets the photo and the persona's Arc2Face portrait, and a mask over the whole person. It
redraws everything inside the mask as the portrait's person and keeps the photo's pose, expression,
framing, light and background; pixels outside the mask are kept as they are. Needs FAL_KEY.
"""

from __future__ import annotations

import tempfile
import urllib.request
from pathlib import Path

import cv2
import fal_client

MODEL = "google/nano-banana-3/edit"
PROMPT = ("Replace the person in the first image completely with the person shown in the second image: their face, "
          "facial features, hair, skin tone, ears, neck and build. Dress them in different, plain everyday clothes. "
          "Nothing of the original person's face, hair, beard, glasses or clothing should remain. Keep exactly the "
          "first image's pose, head angle, facial expression, mouth shape, gaze direction, camera angle, framing, "
          "lighting and background. Photorealistic, same photo, the new person lit by the same light as the scene.")


def replace(photo, portrait, mask=None, resolution="1K", seed=0):
    """photo: BGR array; portrait: PIL image; mask: uint8 0/255 array the size of photo, or None to
    let the model decide what to change. Returns the edited photo as a BGR array, resized to the input."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        cv2.imwrite(str(tmp / "photo.png"), photo)  # PNG: no EXIF rotation, so the mask lines up
        portrait.save(tmp / "portrait.png")
        args = {"prompt": PROMPT, "resolution": resolution, "output_format": "png", "seed": seed,
                "image_urls": [fal_client.upload_file(str(tmp / "photo.png")), fal_client.upload_file(str(tmp / "portrait.png"))]}
        if mask is not None:
            cv2.imwrite(str(tmp / "mask.png"), mask)
            args["mask_url"] = fal_client.upload_file(str(tmp / "mask.png"))
        result = fal_client.subscribe(MODEL, arguments=args)
        urllib.request.urlretrieve(result["images"][0]["url"], tmp / "out.png")
        out = cv2.imread(str(tmp / "out.png"))
    return cv2.resize(out, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_AREA)
