#!/usr/bin/env python3
"""Generate golden PyTorch reference fixtures for `le-world-model-rs` parity tests.

Adapts PyTorch modules from `lucas-maes/le-wm` (`jepa.py`, `module.py`, `train.py`)
plus a HuggingFace-compatible ViT encoder, runs forward passes with deterministic weights
(including non-zero AdaLN-zero gates and non-trivial BatchNorm running stats so every
pathway is exercised), and writes `tests/fixtures/lewm_pytorch_golden.bin` in the
zero-dependency `LEWM0001` binary tensor format.

Usage:
    python3 scripts/generate_pytorch_fixtures.py
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Exact modules from lucas-maes/le-wm/module.py & HuggingFace ViTModel
# ---------------------------------------------------------------------------


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class SIGReg(nn.Module):
    def __init__(self, knots: int = 17, num_proj: int = 64):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward_with_proj(self, proj: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


class FeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dim_head: int = 16, dropout: float = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, causal: bool = True) -> torch.Tensor:
        b, t, _ = x.shape
        x = self.norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.heads, self.dim_head).permute(0, 2, 1, 3)
        k = k.view(b, t, self.heads, self.dim_head).permute(0, 2, 1, 3)
        v = v.view(b, t, self.heads, self.dim_head).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
        out = out.permute(0, 2, 1, 3).reshape(b, t, self.heads * self.dim_head)
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        self.attn = Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout)
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()
        )
        self.layers = nn.ModuleList(
            [ConditionalBlock(hidden_dim, heads, dim_head, mlp_dim) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        c = self.cond_proj(c)
        for block in self.layers:
            x = block(x, c)
        x = self.norm(x)
        return self.output_proj(x)


class ARPredictor(nn.Module):
    def __init__(
        self,
        num_frames: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dim_head: int,
    ):
        super().__init__()
        self.pos_embedding = nn.Parameter(torch.randn(1, num_frames, input_dim))
        self.transformer = Transformer(
            input_dim, hidden_dim, output_dim, depth, heads, dim_head, mlp_dim
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        x = x + self.pos_embedding[:, :t]
        return self.transformer(x, c)


class Embedder(nn.Module):
    def __init__(self, input_dim: int, smoothed_dim: int, emb_dim: int, mlp_scale: int = 4):
        super().__init__()
        self.patch_embed = nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
        self.embed = nn.Sequential(
            nn.Linear(smoothed_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().permute(0, 2, 1)
        x = self.patch_embed(x).permute(0, 2, 1)
        return self.embed(x)


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ViTSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.query(x).view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.key(x).view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.value(x).view(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return out.permute(0, 2, 1, 3).reshape(b, n, d)


class ViTAttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.attention = ViTSelfAttention(hidden_size, num_heads)
        self.output = nn.Module()
        self.output.dense = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output.dense(self.attention(x))


class ViTLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int, eps: float = 1e-12):
        super().__init__()
        self.layernorm_before = nn.LayerNorm(hidden_size, eps=eps)
        self.attention = ViTAttentionBlock(hidden_size, num_heads)
        self.layernorm_after = nn.LayerNorm(hidden_size, eps=eps)
        self.intermediate = nn.Module()
        self.intermediate.dense = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Module()
        self.output.dense = nn.Linear(intermediate_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.layernorm_before(x))
        h = F.gelu(self.intermediate.dense(self.layernorm_after(x)))
        return x + self.output.dense(h)


class ViTEncoder(nn.Module):
    def __init__(
        self,
        image_size: int = 16,
        patch_size: int = 4,
        num_channels: int = 3,
        hidden_size: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        intermediate_size: int = 64,
        eps: float = 1e-12,
    ):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.randn(1, 1, hidden_size) * 0.02)
        self.embeddings.position_embeddings = nn.Parameter(
            torch.randn(1, 1 + num_patches, hidden_size) * 0.02
        )
        self.embeddings.patch_embeddings = nn.Module()
        self.embeddings.patch_embeddings.projection = nn.Conv2d(
            num_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(
            [ViTLayer(hidden_size, num_heads, intermediate_size, eps) for _ in range(num_layers)]
        )
        self.layernorm = nn.LayerNorm(hidden_size, eps=eps)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        b = pixels.size(0)
        patches = self.embeddings.patch_embeddings.projection(pixels).flatten(2).transpose(1, 2)
        cls = self.embeddings.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, patches], dim=1) + self.embeddings.position_embeddings
        for layer in self.encoder.layer:
            x = layer(x)
        return self.layernorm(x)[:, 0]


class JEPA(nn.Module):
    def __init__(self, action_dim: int = 2, embed_dim: int = 32, history_size: int = 3):
        super().__init__()
        self.encoder = ViTEncoder(
            image_size=16,
            patch_size=4,
            num_channels=3,
            hidden_size=embed_dim,
            num_layers=2,
            num_heads=4,
            intermediate_size=64,
        )
        self.projector = MLP(embed_dim, 64, embed_dim)
        self.action_encoder = Embedder(action_dim, action_dim, embed_dim, mlp_scale=4)
        self.predictor = ARPredictor(
            num_frames=history_size,
            depth=2,
            heads=4,
            mlp_dim=64,
            input_dim=embed_dim,
            hidden_dim=embed_dim,
            output_dim=embed_dim,
            dim_head=16,
        )
        self.pred_proj = MLP(embed_dim, 64, embed_dim)

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = pixels.shape
        cls = self.encoder(pixels.reshape(b * t, c, h, w))
        return self.projector(cls).reshape(b, t, -1)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        b, t, _ = emb.shape
        preds = self.predictor(emb, act_emb)
        return self.pred_proj(preds.reshape(b * t, -1)).reshape(b, t, -1)

    def rollout(
        self,
        init_pixels: torch.Tensor,
        action_sequence: torch.Tensor,
        history_size: int = 3,
    ) -> torch.Tensor:
        b, s, t_total, _ = action_sequence.shape
        h_init = init_pixels.size(2)
        act_0, act_future = torch.split(action_sequence, [h_init, t_total - h_init], dim=2)
        n_steps = t_total - h_init

        init_emb = self.encode_pixels(init_pixels[:, 0])
        emb = init_emb.unsqueeze(1).expand(b, s, -1, -1).reshape(b * s, h_init, -1).clone()
        act = act_0.reshape(b * s, h_init, -1)
        act_future = act_future.reshape(b * s, n_steps, -1)

        for step in range(n_steps):
            act_emb = self.action_encoder(act)
            pred_emb = self.predict(emb[:, -history_size:], act_emb[:, -history_size:])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)
            act = torch.cat([act, act_future[:, step : step + 1, :]], dim=1)

        act_emb = self.action_encoder(act)
        pred_emb = self.predict(emb[:, -history_size:], act_emb[:, -history_size:])[:, -1:]
        emb = torch.cat([emb, pred_emb], dim=1)
        return emb.reshape(b, s, -1, emb.size(-1))

    def criterion(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        goal_last = goal_emb[:, -1:, :].unsqueeze(1).expand_as(pred_emb[..., -1:, :])
        return F.mse_loss(pred_emb[..., -1:, :], goal_last, reduction="none").sum(dim=(2, 3))


def save_lewm_archive(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(b"LEWM0001")
        f.write(struct.pack("<I", len(tensors)))
        for name, t in tensors.items():
            t_cpu = t.detach().contiguous().to(dtype=torch.float32, device="cpu")
            name_bytes = name.encode("utf-8")
            f.write(struct.pack("<I", len(name_bytes)))
            f.write(name_bytes)
            shape = list(t_cpu.shape)
            f.write(struct.pack("<I", len(shape)))
            for d in shape:
                f.write(struct.pack("<I", d))
            f.write(t_cpu.numpy().astype("<f4", copy=False).tobytes())


def main() -> None:
    torch.manual_seed(42)

    model = JEPA(action_dim=2, embed_dim=32, history_size=3)
    # Give BatchNorm non-trivial running stats and switch to eval mode
    for m in model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.running_mean.copy_(torch.randn_like(m.running_mean) * 0.25)
            m.running_var.copy_(torch.rand_like(m.running_var) + 0.5)
    model.eval()

    sigreg = SIGReg(knots=17, num_proj=64)

    with torch.no_grad():
        # Inputs for training objective & block-level parity
        pixels = torch.randn(2, 4, 3, 16, 16)
        actions = torch.randn(2, 4, 2)
        proj_a = torch.randn(32, 64)
        proj_a = proj_a / proj_a.norm(p=2, dim=0)

        # Component-level outputs
        flat_pix = pixels.reshape(-1, 3, 16, 16)
        vit_cls = model.encoder(flat_pix)
        proj_out = model.projector(vit_cls)
        emb = proj_out.reshape(2, 4, 32)
        act_emb = model.action_encoder(actions)

        ctx_emb = emb[:, :3]
        ctx_act = act_emb[:, :3]
        tgt_emb = emb[:, 1:]

        attn_out = model.predictor.transformer.layers[0].attn(ctx_emb, causal=True)
        cond_block_out = model.predictor.transformer.layers[0](ctx_emb, ctx_act)
        ar_pred_raw = model.predictor(ctx_emb, ctx_act)
        pred_emb = model.predict(ctx_emb, ctx_act)

        pred_loss = (pred_emb - tgt_emb).pow(2).mean()
        sigreg_loss = sigreg.forward_with_proj(emb.transpose(0, 1), proj_a)
        total_loss = pred_loss + 0.09 * sigreg_loss

        # Rollout & planning cost parity
        init_pixels = torch.randn(2, 3, 2, 3, 16, 16)
        goal_pixels = torch.randn(2, 3, 1, 3, 16, 16)
        action_seq = torch.randn(2, 3, 5, 2)
        rollout_emb = model.rollout(init_pixels, action_seq, history_size=3)
        goal_emb = model.encode_pixels(goal_pixels[:, 0])
        cost = model.criterion(rollout_emb, goal_emb)

    archive: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            archive[k] = v

    archive.update(
        {
            "input.pixels": pixels,
            "input.actions": actions,
            "input.proj_a": proj_a,
            "input.init_pixels": init_pixels,
            "input.goal_pixels": goal_pixels,
            "input.action_seq": action_seq,
            "ref.vit_cls": vit_cls,
            "ref.proj_out": proj_out,
            "ref.emb": emb,
            "ref.act_emb": act_emb,
            "ref.attn_out": attn_out,
            "ref.cond_block_out": cond_block_out,
            "ref.ar_pred_raw": ar_pred_raw,
            "ref.pred_emb": pred_emb,
            "ref.losses": torch.tensor([pred_loss.item(), sigreg_loss.item(), total_loss.item()]),
            "ref.rollout_emb": rollout_emb,
            "ref.cost": cost,
        }
    )

    out_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "lewm_pytorch_golden.bin"
    save_lewm_archive(out_path, archive)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {len(archive)} tensors to {out_path} ({size_kb:.1f} KB)")
    print(
        f"PyTorch losses: pred={pred_loss.item():.6f}, "
        f"sigreg={sigreg_loss.item():.6f}, total={total_loss.item():.6f}"
    )


if __name__ == "__main__":
    main()
