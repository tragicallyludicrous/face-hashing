# Third-party notices

## Arc2Face (vendored code)

`facehash/arc2face.py` is adapted from https://github.com/foivospar/Arc2Face (`arc2face/models.py`,
`arc2face/utils.py`).

```
MIT License

Copyright (c) 2024 Foivos Paraperas Papantoniou

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Downloaded models and data (not in this repository)

`python -m facehash setup` and `basis` download these; each has its own terms, several of them
research or non-commercial only. Read them before using the results for anything but research.

| What | Source | Terms |
|---|---|---|
| Arc2Face UNet, encoder, ArcFace model | Hugging Face `FoivosPar/Arc2Face` | see the model card |
| Stable Diffusion 1.5 | Hugging Face `stable-diffusion-v1-5/stable-diffusion-v1-5` | CreativeML OpenRAIL-M |
| SCRFD face detector (antelopev2) | InsightFace release `v0.7` | InsightFace models: non-commercial research only |
| BiSeNet face parser | FaceFusion assets `models-3.0.0` | see FaceFusion's model terms |
| Synthetic faces (basis only) | Hugging Face `bitmind/SyntheticFacesHQ` | see the dataset card |
| Nano Banana 3 edit | fal.ai `google/nano-banana-3/edit` (hosted) | fal.ai and Google terms; your photo is uploaded |
