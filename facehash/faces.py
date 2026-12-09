"""Face detection, identity embeddings and person masks.

Detection is InsightFace's SCRFD (antelopev2), the embedding is Arc2Face's ArcFace model, so every
identity vector here lives in the space Arc2Face draws from. The mask comes from a BiSeNet face
parser (FaceFusion's bisenet_resnet_34): every label but background, so face, hair, ears, neck,
glasses, hat and clothes.
"""

from __future__ import annotations

from functools import cache

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app.common import Face
from insightface.model_zoo import get_model

from .keyfile import unit
from .paths import MODELS


@cache
def _models():
    det = get_model(str(MODELS / "antelopev2" / "scrfd_10g_bnkps.onnx"), providers=["CPUExecutionProvider"])
    det.prepare(ctx_id=-1, input_size=(640, 640))
    rec = get_model(str(MODELS / "antelopev2" / "arcface.onnx"), providers=["CPUExecutionProvider"])
    rec.prepare(ctx_id=-1)
    return det, rec


def largest_face(img):
    """The largest face, found on a copy padded by a quarter of the image (the detector misses
    faces that fill the frame), with coordinates mapped back to the image. None if no face."""
    det, rec = _models()
    m = max(img.shape[:2]) // 4
    padded = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_REPLICATE)
    boxes, kpss = det.detect(padded, max_num=0, metric="default")
    if len(boxes) == 0:
        return None
    i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    face = Face(bbox=boxes[i, :4], kps=kpss[i], det_score=boxes[i, 4])
    rec.get(padded, face)
    face.bbox, face.kps = face.bbox - m, face.kps - m
    return face


def embed(img):
    """Unit identity vector of the largest face, or None."""
    face = largest_face(img)
    return None if face is None else unit(face.embedding)


@cache
def _parser():
    return ort.InferenceSession(str(MODELS / "bisenet_resnet_34.onnx"), providers=["CPUExecutionProvider"])


def person_mask(img, face, grow=1 / 60):
    """uint8 0/255 mask of the whole person around `face`, dilated by `grow` of the image size so the
    outline of the original doesn't survive."""
    x0, y0, x1, y1 = face.bbox
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2 - 0.1 * (y1 - y0), 1.9 * max(x1 - x0, y1 - y0)
    M = np.array([[512 / side, 0, 256 - cx * 512 / side], [0, 512 / side, 256 - cy * 512 / side]], np.float32)
    crop = cv2.warpAffine(img, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
    x = (crop[:, :, ::-1].astype(np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    p = _parser()
    labels = p.run(None, {p.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0].argmax(0)
    H, W = img.shape[:2]
    person = cv2.warpAffine((labels > 0).astype(np.uint8), cv2.invertAffineTransform(M), (W, H),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    return cv2.dilate(person, np.ones((3, 3), np.uint8), iterations=max(1, int(max(H, W) * grow))) * 255
