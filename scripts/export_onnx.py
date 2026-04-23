"""
Export openai/privacy-filter PyTorch model to ONNX for CPU inference in Go.

Usage:
    pip install torch safetensors tiktoken huggingface_hub onnx onnxscript
    python scripts/export_onnx.py --out artifacts

Output dir contains:
    privacy_filter.onnx
    config.json
    viterbi_calibration.json   (if present in HF repo)
    encoding.txt               (tiktoken encoding name)

Notes:
    - Weights cast to float32 for CPU ONNX Runtime (bf16 CPU kernels limited).
    - RoPE cos/sin computed inside forward; no registered buffers.
    - Dynamic seq_len axis. Export with opset 17.
    - ONNX graph large (MoE expert gather). CPU inference slow; acceptable for short text.
"""

import argparse
import json
import math
import os
import shutil
from pathlib import Path
from typing import Final

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open

PRIVACY_FILTER_MODEL_TYPE: Final[str] = "privacy_filter"


def load_config(checkpoint_dir: Path) -> dict:
    with (checkpoint_dir / "config.json").open("r", encoding="utf-8") as h:
        cfg = json.load(h)
    if cfg.get("model_type") != PRIVACY_FILTER_MODEL_TYPE:
        raise ValueError(f"unexpected model_type: {cfg.get('model_type')!r}")
    return cfg


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    t = x.float()
    t = t * torch.rsqrt(torch.mean(t * t, dim=-1, keepdim=True) + eps)
    return (t * weight).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.stack((out1, out2), dim=-1).reshape(x.shape)


def compute_rope_cos_sin(
    num_tokens: torch.Tensor,
    head_dim: int,
    base: float,
    initial_context_length: int,
    scaling_factor: float,
    ntk_alpha: float,
    ntk_beta: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    freq = base ** (
        torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
    )
    if scaling_factor > 1.0:
        concentration = 0.1 * math.log(scaling_factor) + 1.0
        d_half = head_dim / 2
        low = d_half * math.log(initial_context_length / (ntk_beta * 2 * math.pi)) / math.log(base)
        high = d_half * math.log(initial_context_length / (ntk_alpha * 2 * math.pi)) / math.log(base)
        interpolation = 1.0 / (scaling_factor * freq)
        extrapolation = 1.0 / freq
        ramp = (torch.arange(d_half, dtype=torch.float32, device=device) - low) / (high - low)
        mask = 1 - ramp.clamp(0, 1)
        inv_freq = interpolation * (1 - mask) + extrapolation * mask
    else:
        concentration = 1.0
        inv_freq = 1.0 / freq
    t = torch.arange(num_tokens.item() if isinstance(num_tokens, torch.Tensor) else num_tokens,
                     dtype=torch.float32, device=device)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos() * concentration
    sin = freqs.sin() * concentration
    return cos.to(dtype), sin.to(dtype)


def swiglu(x: torch.Tensor, alpha: float = 1.702, limit: float = 7.0) -> torch.Tensor:
    x_glu, x_linear = x.chunk(2, dim=-1)
    x_glu = x_glu.clamp(max=limit)
    x_linear = x_linear.clamp(min=-limit, max=limit)
    out_glu = x_glu * torch.sigmoid(alpha * x_glu)
    return out_glu * (x_linear + 1)


def sdpa_windowed(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, S: torch.Tensor,
    sm_scale: float, context_size: int,
) -> torch.Tensor:
    num_tokens, num_heads, q_mult, head_dim = Q.shape
    window = 2 * context_size + 1
    Kp = F.pad(K, (0, 0, 0, 0, context_size, context_size))
    Vp = F.pad(V, (0, 0, 0, 0, context_size, context_size))
    Kwin = Kp.unfold(0, window, 1).permute(0, 3, 1, 2)
    Vwin = Vp.unfold(0, window, 1).permute(0, 3, 1, 2)
    idx = torch.arange(window, device=Q.device) - context_size
    pos = torch.arange(num_tokens, device=Q.device)[:, None] + idx[None, :]
    valid = (pos >= 0) & (pos < num_tokens)
    scores = torch.einsum("nhqd,nwhd->nhqw", Q, Kwin).float() * sm_scale
    scores = scores.masked_fill(~valid[:, None, None, :], -1e9)
    sink_scores = (S * math.log(2.0)).reshape(num_heads, q_mult)
    sink_scores = sink_scores[None, :, :, None].expand(num_tokens, -1, -1, 1)
    scores = torch.cat([scores, sink_scores], dim=-1)
    weights = torch.softmax(scores, dim=-1)[..., :-1].to(V.dtype)
    attn = torch.einsum("nhqw,nwhd->nhqd", weights, Vwin)
    return attn.reshape(num_tokens, -1)


class AttnBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.head_dim = cfg["head_dim"]
        self.num_attention_heads = cfg["num_attention_heads"]
        self.num_key_value_heads = cfg["num_key_value_heads"]
        self.context_size = int(cfg["bidirectional_left_context"])
        self.initial_context_length = cfg["initial_context_length"]
        self.rope_theta = float(cfg["rope_theta"])
        self.rope_scaling = float(cfg["rope_scaling_factor"])
        self.rope_alpha = float(cfg["rope_ntk_alpha"])
        self.rope_beta = float(cfg["rope_ntk_beta"])
        h = cfg["hidden_size"]
        qkv_dim = self.head_dim * (self.num_attention_heads + 2 * self.num_key_value_heads)
        self.norm_scale = nn.Parameter(torch.ones(h, dtype=torch.float32))
        self.sinks = nn.Parameter(torch.zeros(self.num_attention_heads, dtype=torch.float32))
        self.qkv_w = nn.Parameter(torch.zeros(qkv_dim, h, dtype=torch.float32))
        self.qkv_b = nn.Parameter(torch.zeros(qkv_dim, dtype=torch.float32))
        self.out_w = nn.Parameter(torch.zeros(h, self.head_dim * self.num_attention_heads, dtype=torch.float32))
        self.out_b = nn.Parameter(torch.zeros(h, dtype=torch.float32))
        self.qk_scale = 1 / math.sqrt(math.sqrt(self.head_dim))

    def forward(self, x):
        t = rms_norm(x, self.norm_scale)
        qkv = F.linear(t, self.qkv_w, self.qkv_b)
        h_q = self.num_attention_heads * self.head_dim
        h_k = self.num_key_value_heads * self.head_dim
        query = qkv[:, :h_q].contiguous()
        key = qkv[:, h_q:h_q + h_k].contiguous()
        value = qkv[:, h_q + h_k:h_q + 2 * h_k].contiguous()

        num_tokens = query.shape[0]
        cos, sin = compute_rope_cos_sin(
            num_tokens, self.head_dim, self.rope_theta,
            self.initial_context_length, self.rope_scaling,
            self.rope_alpha, self.rope_beta, torch.float32, query.device,
        )
        query = query.view(num_tokens, -1, self.head_dim)
        key = key.view(num_tokens, -1, self.head_dim)
        query = apply_rope(query, cos, sin).reshape(num_tokens, h_q)
        key = apply_rope(key, cos, sin).reshape(num_tokens, h_k)
        query = query * self.qk_scale
        key = key * self.qk_scale

        query = query.view(
            num_tokens, self.num_key_value_heads,
            self.num_attention_heads // self.num_key_value_heads, self.head_dim,
        )
        key = key.view(num_tokens, self.num_key_value_heads, self.head_dim)
        value = value.view(num_tokens, self.num_key_value_heads, self.head_dim)

        attn_out = sdpa_windowed(query, key, value, self.sinks, 1.0, self.context_size)
        proj = F.linear(attn_out, self.out_w, self.out_b)
        return x + proj


class MoEBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.num_experts = cfg["num_experts"]
        self.experts_per_token = cfg["experts_per_token"]
        h = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.norm_scale = nn.Parameter(torch.ones(h, dtype=torch.float32))
        self.gate_w = nn.Parameter(torch.zeros(self.num_experts, h, dtype=torch.float32))
        self.gate_b = nn.Parameter(torch.zeros(self.num_experts, dtype=torch.float32))
        self.mlp1_w = nn.Parameter(torch.zeros(self.num_experts, h, inter * 2, dtype=torch.float32))
        self.mlp1_b = nn.Parameter(torch.zeros(self.num_experts, inter * 2, dtype=torch.float32))
        self.mlp2_w = nn.Parameter(torch.zeros(self.num_experts, inter, h, dtype=torch.float32))
        self.mlp2_b = nn.Parameter(torch.zeros(self.num_experts, h, dtype=torch.float32))

    def forward(self, x):
        t = rms_norm(x, self.norm_scale)
        gate_scores = F.linear(t, self.gate_w, self.gate_b)
        topk_vals, topk_idx = torch.topk(gate_scores, k=self.experts_per_token, dim=-1, sorted=True)
        expert_weights = torch.softmax(topk_vals, dim=-1) / self.experts_per_token

        mlp1_w = self.mlp1_w[topk_idx]
        mlp1_b = self.mlp1_b[topk_idx]
        mlp2_w = self.mlp2_w[topk_idx]
        mlp2_b = self.mlp2_b[topk_idx]

        num_rows = t.shape[0]
        k_dim = t.shape[-1]
        t_expanded = t.unsqueeze(1).expand(-1, self.experts_per_token, -1)
        out = torch.einsum("bek,bekj->bej", t_expanded, mlp1_w) + mlp1_b
        out = swiglu(out)
        out = torch.einsum("bei,beij->bej", out, mlp2_w) + mlp2_b
        out = torch.einsum("bec,be->bc", out, expert_weights) * self.experts_per_token
        return x + out


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.attn = AttnBlock(cfg)
        self.mlp = MoEBlock(cfg)

    def forward(self, x):
        return self.mlp(self.attn(x))


class PrivacyFilterModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.norm_scale = nn.Parameter(torch.ones(cfg["hidden_size"], dtype=torch.float32))
        self.unembedding_w = nn.Parameter(torch.zeros(cfg["num_labels"], cfg["hidden_size"], dtype=torch.float32))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.embedding(tokens)
        for block in self.blocks:
            x = block(x)
        x = rms_norm(x, self.norm_scale)
        return F.linear(x, self.unembedding_w, None)


def load_safetensors_to_model(model: PrivacyFilterModel, checkpoint_dir: Path) -> None:
    """Map HF checkpoint tensor names to our flattened parameter names."""
    files = sorted(checkpoint_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors in {checkpoint_dir}")

    tensors: dict[str, torch.Tensor] = {}
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as handle:
            for k in handle.keys():
                tensors[k] = handle.get_tensor(k).to(torch.float32)

    n_layers = model.cfg["num_hidden_layers"]
    sd = {}
    sd["embedding.weight"] = tensors["embedding.weight"]
    sd["norm_scale"] = tensors["norm.scale"]
    sd["unembedding_w"] = tensors["unembedding.weight"]

    for n in range(n_layers):
        p = f"block.{n}."
        sd[f"blocks.{n}.attn.norm_scale"] = tensors[p + "attn.norm.scale"]
        sd[f"blocks.{n}.attn.sinks"] = tensors[p + "attn.sinks"]
        sd[f"blocks.{n}.attn.qkv_w"] = tensors[p + "attn.qkv.weight"]
        sd[f"blocks.{n}.attn.qkv_b"] = tensors[p + "attn.qkv.bias"]
        sd[f"blocks.{n}.attn.out_w"] = tensors[p + "attn.out.weight"]
        sd[f"blocks.{n}.attn.out_b"] = tensors[p + "attn.out.bias"]
        sd[f"blocks.{n}.mlp.norm_scale"] = tensors[p + "mlp.norm.scale"]
        sd[f"blocks.{n}.mlp.gate_w"] = tensors[p + "mlp.gate.weight"]
        sd[f"blocks.{n}.mlp.gate_b"] = tensors[p + "mlp.gate.bias"]
        sd[f"blocks.{n}.mlp.mlp1_w"] = tensors[p + "mlp.swiglu.weight"]
        sd[f"blocks.{n}.mlp.mlp1_b"] = tensors[p + "mlp.swiglu.bias"]
        sd[f"blocks.{n}.mlp.mlp2_w"] = tensors[p + "mlp.out.weight"]
        sd[f"blocks.{n}.mlp.mlp2_b"] = tensors[p + "mlp.out.bias"]

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"missing params: {missing}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts", type=Path)
    parser.add_argument("--opset", default=17, type=int)
    parser.add_argument("--sample-len", default=64, type=int)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    print("downloading checkpoint...")
    root = snapshot_download("openai/privacy-filter", allow_patterns=["original/*"])
    checkpoint_dir = Path(root) / "original"
    cfg = load_config(checkpoint_dir)

    print("building model...")
    model = PrivacyFilterModel(cfg).eval()
    load_safetensors_to_model(model, checkpoint_dir)

    print("exporting onnx...")
    dummy = torch.zeros(args.sample_len, dtype=torch.int32)
    onnx_path = args.out / "privacy_filter.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (dummy,),
            onnx_path.as_posix(),
            input_names=["tokens"],
            output_names=["logits"],
            dynamic_axes={"tokens": {0: "seq"}, "logits": {0: "seq"}},
            opset_version=args.opset,
            do_constant_folding=True,
        )

    shutil.copy(checkpoint_dir / "config.json", args.out / "config.json")
    vit = checkpoint_dir / "viterbi_calibration.json"
    if vit.is_file():
        shutil.copy(vit, args.out / "viterbi_calibration.json")
    (args.out / "encoding.txt").write_text(str(cfg["encoding"]).strip() + "\n", encoding="utf-8")

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"done. onnx size: {size_mb:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
