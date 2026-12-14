"""Load the public OpenAI tiny.en checkpoint without modifying an installation."""

import hashlib
from pathlib import Path
import torch
from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperConfig, GenerationConfig

OPENAI = "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03"


def model(folder, pt=None):
    fe = WhisperFeatureExtractor.from_pretrained(str(folder), local_files_only=True)
    if pt is None:
        m = WhisperForConditionalGeneration.from_pretrained(
            str(folder), local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).eval()
    else:
        assert hashlib.sha256(Path(pt).read_bytes()).hexdigest() == OPENAI
        sd = torch.load(pt, map_location="cpu", weights_only=True)["model_state_dict"]
        mapping = [
            ("positional_embedding", "embed_positions.weight"),
            ("token_embedding", "embed_tokens"),
            ("blocks.", "layers."),
            ("mlp_ln", "final_layer_norm"),
            ("mlp.0", "fc1"),
            ("mlp.2", "fc2"),
            ("cross_attn_ln", "encoder_LAYERnorm"),
            ("attn_ln", "self_LAYERnorm"),
            ("cross_attn.", "encoder_ATTN."),
            ("attn.", "self_attn."),
            ("encoder_ATTN.", "encoder_attn."),
            ("LAYERnorm", "attn_layer_norm"),
            (".key.", ".k_proj."),
            (".query.", ".q_proj."),
            (".value.", ".v_proj."),
            (".out.", ".out_proj."),
            ("ln_post", "layer_norm"),
            ("decoder.ln.", "decoder.layer_norm."),
        ]
        state = {}
        for k, v in sd.items():
            for a, b in mapping:
                k = k.replace(a, b)
            state["model." + k] = v.float()
        state["proj_out.weight"] = state["model.decoder.embed_tokens.weight"]
        cfg = WhisperConfig.from_pretrained(str(folder), local_files_only=True)
        cfg._attn_implementation = "eager"
        m = WhisperForConditionalGeneration(cfg).eval()
        m.load_state_dict(state, strict=True)
        m.generation_config = GenerationConfig.from_pretrained(str(folder), local_files_only=True)
    return m, fe
