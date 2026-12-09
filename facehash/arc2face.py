"""Arc2Face's text-encoder wrapper and identity projection, vendored from
https://github.com/foivospar/Arc2Face (arc2face/models.py and utils.py; MIT License,
Copyright (c) 2024 Foivos Paraperas Papantoniou), trimmed to what generation needs.

Arc2Face replaces the "id" token in "photo of a id person" with a 512-number ArcFace identity
vector and conditions Stable Diffusion 1.5 on that, so it paints a face from the identity alone.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from transformers import CLIPTextModel
from transformers.modeling_attn_mask_utils import _create_4d_causal_attention_mask, _prepare_4d_attention_mask


class CLIPTextModelWrapper(CLIPTextModel):
    """CLIPTextModel that accepts precomputed token embeddings (input_token_embs) or returns them."""

    def forward(self, input_ids: Optional[torch.Tensor] = None, attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None, output_attentions: Optional[bool] = None,
                output_hidden_states: Optional[bool] = None, return_dict: Optional[bool] = None,
                input_token_embs: Optional[torch.Tensor] = None, return_token_embs: Optional[bool] = False):
        if return_token_embs:
            return self.text_model.embeddings.token_embedding(input_ids)
        cfg = self.text_model.config
        output_attentions = output_attentions if output_attentions is not None else cfg.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else cfg.output_hidden_states
        return_dict = return_dict if return_dict is not None else cfg.use_return_dict
        input_shape = input_ids.size()
        input_ids = input_ids.view(-1, input_shape[-1])
        hidden = self.text_model.embeddings(input_ids=input_ids, position_ids=position_ids, inputs_embeds=input_token_embs)
        causal = _create_4d_causal_attention_mask(input_shape, hidden.dtype, device=hidden.device)
        if attention_mask is not None:
            attention_mask = _prepare_4d_attention_mask(attention_mask, hidden.dtype)
        out = self.text_model.encoder(inputs_embeds=hidden, attention_mask=attention_mask, causal_attention_mask=causal,
                                      output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                                      return_dict=return_dict)
        last = self.text_model.final_layer_norm(out[0])
        return (last,) + tuple(out[1:])


def project_face_embs(pipeline, face_embs):
    """face_embs: (N, 512) unit ArcFace vectors -> prompt embeddings for the Arc2Face UNet."""
    token_id = pipeline.tokenizer.encode("id", add_special_tokens=False)[0]
    input_ids = pipeline.tokenizer("photo of a id person", truncation=True, padding="max_length",
                                   max_length=pipeline.tokenizer.model_max_length, return_tensors="pt").input_ids
    input_ids = input_ids.to(pipeline.device)
    padded = F.pad(face_embs, (0, pipeline.text_encoder.config.hidden_size - 512), "constant", 0)
    token_embs = pipeline.text_encoder(input_ids=input_ids.repeat(len(face_embs), 1), return_token_embs=True)
    token_embs[input_ids == token_id] = padded
    return pipeline.text_encoder(input_ids=input_ids, input_token_embs=token_embs)[0]
