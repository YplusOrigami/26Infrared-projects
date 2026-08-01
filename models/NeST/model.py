"""
NeST — Nested Spatio-Temporal model with Deformable Cross-Scale Attention.

真正的跨尺度架构：
  - NodeEncoder：raw 256×256 图像 → (d, 256, 256) 高分辨率 node feature map
  - MacroEncoder：256×256 → (C_mac, 64, 64) macro token map（FiLM lat/lon 条件化）
  - DeformableCrossScaleBlock：
      Top-Down: 每个 256×256 query 在 64×64 macro map 上采样 K=4 点（deformable）
      Bottom-Up: 64×64 macro token 做标准 MHA，KV = avg_pool(node_feat, 4×)
  - ImageDecoder：(d, 256, 256) → (1, 256, 256)，1×1 conv 直接输出，无需上采样

Rolling loop (P=3 frames/step, 4 steps for T_pred=12):
  step 0: Z_guide = zeros
          NodeEncoder(images_in) → node_feat_256
          MacroEncoder(images_in) → past_macro (64×64)
          DeformableCrossScaleBlock × n_cross
          node head → pred_images (256×256) + pred_latlon
          macro head → Z_next (64×64) → Z_guide for step 1
  step k: Z_guide = Z_next_{k-1} (or GT with ss_prob)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── LatLon FiLM ───────────────────────────────────────────────────────────────

class LatLonFiLM(nn.Module):
    """Inject normalised (lat, lon) into a 2-D feature map via FiLM scale+shift."""

    def __init__(self, latlon_dim: int = 2, feat_dim: int = 64):
        super().__init__()
        hidden = max(feat_dim, 16)
        self.net = nn.Sequential(
            nn.Linear(latlon_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * feat_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        return (1.0 + gamma)[..., None, None] * feat + beta[..., None, None]


# ── MacroEncoder ──────────────────────────────────────────────────────────────

class MacroEncoder(nn.Module):
    """
    (1,256,256) + latlon(2,) → (C_mac, 64, 64)

    Two stride-2 conv layers; LatLonFiLM injected after each.
    """

    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(1,          c_mac // 2, 3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(c_mac // 2, c_mac,      3, stride=2, padding=1)
        self.film1 = LatLonFiLM(2, c_mac // 2)
        self.film2 = LatLonFiLM(2, c_mac)
        self.act   = nn.GELU()
        for m in [self.conv1, self.conv2]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, img: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        x = self.film1(self.act(self.conv1(img)), latlon)
        x = self.film2(self.act(self.conv2(x)),   latlon)
        return x


# ── NodeEncoder ───────────────────────────────────────────────────────────────

class NodeEncoder(nn.Module):
    """
    Lightweight encoder that keeps full 256×256 resolution for node tokens.

    (B, 1, 256, 256) → (B, d, 256, 256)

    3 stride-1 conv layers + GroupNorm + GELU. No downsampling so the
    256×256 spatial structure is preserved for Deformable Cross Attention.
    """

    def __init__(self, d: int = 64):
        super().__init__()
        c_mid = max(d // 2, 32)
        self.net = nn.Sequential(
            nn.Conv2d(1,     c_mid, 3, padding=1),
            nn.GroupNorm(min(8, c_mid), c_mid),
            nn.GELU(),
            nn.Conv2d(c_mid, c_mid, 3, padding=1),
            nn.GroupNorm(min(8, c_mid), c_mid),
            nn.GELU(),
            nn.Conv2d(c_mid, d,     3, padding=1),
            nn.GroupNorm(min(8, d), d),
            nn.GELU(),
        )
        for m in self.net:
            if isinstance(m, nn.Conv2d):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (B, d, 256, 256)


# ── Deformable Cross Attention ────────────────────────────────────────────────

class DeformableCrossAttn(nn.Module):
    """
    Deformable cross-attention: high-res query × low-res key/value.

    query_feat : (B, d, H_q, W_q)   e.g. (B, d, 256, 256)
    kv_feat    : (B, d, H_k, W_k)   e.g. (B, d,  64,  64)

    Each query position predicts K offset vectors from a uniform reference
    grid (sampled at the query-to-KV scale ratio), then F.grid_sample fetches
    K values from kv_feat. Attention weights (softmax over K) are also
    predicted per query.

    Output: (B, d, H_q, W_q)  — same shape as query_feat, residual added.

    Memory: B × n_heads × K × H_q × W_q × 4B ≈ tractable (see plan).
    """

    def __init__(self, d: int, c_kv: int | None = None, n_heads: int = 4, K: int = 4):
        super().__init__()
        assert d % n_heads == 0
        c_kv = c_kv if c_kv is not None else d
        self.d       = d
        self.c_kv    = c_kv
        self.n_heads = n_heads
        self.K       = K
        self.d_head  = d // n_heads

        # Predict offsets: (B, n_heads*K*2, H_q, W_q)
        self.offset_conv = nn.Conv2d(d, n_heads * K * 2, 1)
        # Predict attention weights: (B, n_heads*K, H_q, W_q)
        self.weight_conv = nn.Conv2d(d, n_heads * K,     1)
        # Value projection on kv_feat (c_kv channels → d channels)
        self.proj_v = nn.Conv2d(c_kv, d, 1)
        # Output projection
        self.proj_out = nn.Conv2d(d, d, 1)
        # FFN
        self.norm1 = nn.GroupNorm(min(8, d), d)
        self.norm2 = nn.GroupNorm(min(8, d), d)
        self.ffn = nn.Sequential(
            nn.Conv2d(d, d * 4, 1), nn.GELU(),
            nn.Conv2d(d * 4, d, 1),
        )

        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        nn.init.zeros_(self.weight_conv.weight)
        nn.init.zeros_(self.weight_conv.bias)
        for m in [self.proj_v, self.proj_out]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        query_feat: torch.Tensor,   # (B, d, H_q, W_q)
        kv_feat:    torch.Tensor,   # (B, d, H_k, W_k)
    ) -> torch.Tensor:
        B, _, H_q, W_q = query_feat.shape
        H_k, W_k = kv_feat.shape[-2], kv_feat.shape[-1]
        K, nh = self.K, self.n_heads
        d_h   = self.d_head

        # ── 1. Reference grid at kv resolution mapped to [-1, 1] ─────────────
        # Each query position maps to a corresponding location in kv_feat.
        # Build uniform reference grid in [-1, 1] matching kv scale.
        # ref_grid: (1, H_q, W_q, 2)
        grid_y = torch.linspace(-1, 1, H_q, device=query_feat.device)
        grid_x = torch.linspace(-1, 1, W_q, device=query_feat.device)
        ref_grid = torch.stack(
            torch.meshgrid(grid_x, grid_y, indexing="xy"), dim=-1
        )[None]   # (1, H_q, W_q, 2)  — (x,y) order for grid_sample

        # ── 2. Predict offsets and clamp ─────────────────────────────────────
        # offsets: (B, nh*K*2, H_q, W_q) → scale by tanh so they stay in [-1,1]
        raw_offsets = self.offset_conv(self.norm1(query_feat))   # (B, nh*K*2, H_q, W_q)
        offsets = torch.tanh(raw_offsets) * (2.0 / H_k)         # max offset ≈ 2 pixels on kv map

        # ── 3. Build sampling locations (B*nh*K, H_q, W_q, 2) ───────────────
        # offsets: (B, nh, K, 2, H_q, W_q)
        offsets = offsets.reshape(B, nh, K, 2, H_q, W_q)
        # ref_grid: (1, 1, 1, H_q, W_q, 2) → broadcast
        ref     = ref_grid.permute(0, 3, 1, 2).reshape(1, 1, 1, 2, H_q, W_q)
        sampling_locs = (offsets + ref).reshape(B * nh * K, 2, H_q, W_q) \
                                        .permute(0, 2, 3, 1)   # (B*nh*K, H_q, W_q, 2)

        # ── 4 & 5. Per-head sampling + weighted sum (memory-efficient) ──────────
        # Full sampled tensor (B, nh, K, d_h, H_q, W_q) is too large to hold
        # all at once during training. Loop over heads instead.
        v = self.proj_v(kv_feat)    # (B, d, H_k, W_k)
        v_heads = v.reshape(B, nh, d_h, H_k, W_k)

        attn_w = self.weight_conv(query_feat)          # (B, nh*K, H_q, W_q)
        attn_w = attn_w.reshape(B, nh, K, H_q, W_q).softmax(dim=2)

        head_outs = []
        for h in range(nh):
            # sampling locs for this head: (B*K, H_q, W_q, 2)
            locs_h = sampling_locs.reshape(B, nh, K, H_q, W_q, 2)[:, h]  # (B,K,H_q,W_q,2)
            locs_h = locs_h.reshape(B * K, H_q, W_q, 2)

            v_h = v_heads[:, h]                              # (B, d_h, H_k, W_k)
            v_h_rep = v_h.unsqueeze(1).expand(-1, K, -1, -1, -1) \
                         .reshape(B * K, d_h, H_k, W_k)

            sampled_h = F.grid_sample(v_h_rep, locs_h,
                                      mode="bilinear", padding_mode="border",
                                      align_corners=True)    # (B*K, d_h, H_q, W_q)
            sampled_h = sampled_h.reshape(B, K, d_h, H_q, W_q)

            w_h = attn_w[:, h]                               # (B, K, H_q, W_q)
            out_h = (w_h.unsqueeze(2) * sampled_h).sum(dim=1)  # (B, d_h, H_q, W_q)
            head_outs.append(out_h)

        out = torch.cat(head_outs, dim=1)    # (B, d, H_q, W_q)
        out = self.proj_out(out)

        # residual + FFN
        x   = query_feat + out
        x   = x + self.ffn(self.norm2(x))
        return x


# ── Deformable Cross-Scale Block ──────────────────────────────────────────────

class DeformableCrossScaleBlock(nn.Module):
    """
    True cross-scale interaction: 256×256 node tokens × 64×64 macro tokens.

    Top-Down:   DeformableCrossAttn(Q=node_feat_256, KV=macro_feat_64)
                → update node_feat
    Bottom-Up:  each macro token (64×64) deformably samples K_bu=8 points
                from the 256×256 node feature map → update macro_feat
    """

    def __init__(self, d: int, c_mac: int, n_heads: int = 4,
                 K: int = 4, K_bu: int = 8):
        super().__init__()
        # Top-Down: node(256²) queries macro(64²), K=4
        self.td_attn = DeformableCrossAttn(d, c_kv=c_mac, n_heads=n_heads, K=K)

        # Bottom-Up: macro(64²) queries node(256²), K_bu=8
        # macro_feat is c_mac channels; we project node_feat (d chan) as kv
        self.bu_attn = DeformableCrossAttn(c_mac, c_kv=d, n_heads=n_heads, K=K_bu)

    def forward(
        self,
        node_feat:  torch.Tensor,   # (B, d, 256, 256)
        macro_feat: torch.Tensor,   # (B, c_mac, 64, 64)
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Top-Down: node queries macro
        node_feat  = self.td_attn(node_feat,  macro_feat)   # (B, d, 256, 256)

        # Bottom-Up: macro queries node (full 256×256, deformable K_bu points)
        macro_feat = self.bu_attn(macro_feat, node_feat)    # (B, c_mac, 64, 64)

        return node_feat, macro_feat


# ── Temporal aggregation for node features ───────────────────────────────────

class NodeTemporalAgg(nn.Module):
    """
    Aggregate T_in node feature maps (B, T, d, 256, 256) into one
    (B, d, 256, 256) via learnable per-timestep weights + 1×1 conv.
    """

    def __init__(self, d: int, t_in: int = 6):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, t_in, d, 1, 1))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.proj = nn.Conv2d(t_in * d, d, 1)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d, H, W)
        B, T, d, H, W = x.shape
        x = x + self.pos_emb[:, :T]
        x = x.reshape(B, T * d, H, W)
        return self.proj(x)   # (B, d, H, W)


# ── NeST Core (deformable, one rollout step) ─────────────────────────────────

class NeSTCore(nn.Module):
    """
    One rollout step using Deformable Cross-Scale Attention.

    images_past : (B, T_ctx, 1, 256, 256)   raw past images
    macro_past  : (B, T_ctx, C_mac, 64, 64) pre-encoded macro features
    Z_guide     : (B, P,     C_mac, 64, 64) macro guidance (zeros at step 0)

    Returns:
      node_feat  (B, P, d, 256, 256)         high-res node features
      Z_next     (B, P, C_mac, 64, 64)       macro prediction for next step
    """

    def __init__(
        self,
        c_mac:   int   = 32,
        d:       int   = 64,
        n_heads: int   = 4,
        n_cross: int   = 4,
        t_ctx:   int   = 6,
        p_patch: int   = 3,
        K:       int   = 4,
    ):
        super().__init__()
        self.c_mac   = c_mac
        self.d       = d
        self.p_patch = p_patch
        self.t_ctx   = t_ctx

        # Encode 256×256 images to d-dim node features (keeps resolution)
        self.node_encoder = NodeEncoder(d=d)

        # Temporal aggregation over T_ctx node maps → one (B, d, 256, 256)
        self.node_agg = NodeTemporalAgg(d=d, t_in=t_ctx)

        # Temporal aggregation over T_ctx macro maps → one (B, c_mac, 64, 64)
        self.pos_mac = nn.Parameter(torch.zeros(1, t_ctx, c_mac, 1, 1))
        nn.init.trunc_normal_(self.pos_mac, std=0.02)
        self.macro_agg = nn.Conv2d(t_ctx * c_mac, c_mac, 1)
        nn.init.trunc_normal_(self.macro_agg.weight, std=0.02)
        nn.init.zeros_(self.macro_agg.bias)

        # Z_guide temporal agg: (B, P, c_mac, 64, 64) → (B, c_mac, 64, 64)
        self.pos_z = nn.Parameter(torch.zeros(1, p_patch, c_mac, 1, 1))
        nn.init.trunc_normal_(self.pos_z, std=0.02)
        self.z_agg = nn.Conv2d(p_patch * c_mac, c_mac, 1)
        nn.init.trunc_normal_(self.z_agg.weight, std=0.02)
        nn.init.zeros_(self.z_agg.bias)

        # Cross-scale blocks
        self.blocks = nn.ModuleList([
            DeformableCrossScaleBlock(d, c_mac, n_heads=n_heads, K=K)
            for _ in range(n_cross)
        ])

        # Node head: (B, d, 256, 256) → (B, P, d, 256, 256)
        # Use P separate 1×1 convs bundled as one conv with P*d out channels
        self.node_head = nn.Sequential(
            nn.GroupNorm(min(8, d), d),
            nn.GELU(),
            nn.Conv2d(d, p_patch * d, 1),
        )
        # Macro head: (B, c_mac, 64, 64) → (B, P, c_mac, 64, 64)
        self.macro_head = nn.Sequential(
            nn.GroupNorm(min(8, c_mac), c_mac),
            nn.GELU(),
            nn.Conv2d(c_mac, p_patch * c_mac, 1),
        )
        nn.init.zeros_(self.node_head[-1].weight)
        nn.init.zeros_(self.node_head[-1].bias)
        nn.init.zeros_(self.macro_head[-1].weight)
        nn.init.zeros_(self.macro_head[-1].bias)

    def forward(
        self,
        images_past:    torch.Tensor,            # (B, T_ctx, 1, 256, 256)
        macro_past:     torch.Tensor,            # (B, T_ctx, C_mac, 64, 64)
        Z_guide:        torch.Tensor,            # (B, P, C_mac, 64, 64)
        node_feat_past: torch.Tensor | None = None,  # (B, T_ctx, d, 256, 256) pre-encoded
    ) -> tuple[torch.Tensor, torch.Tensor]:

        B, T = images_past.shape[:2]
        P    = Z_guide.size(1)
        d    = self.d
        cmac = self.c_mac
        H, W = 256, 256

        # ── Encode node features (256×256) ───────────────────────────────────
        if node_feat_past is not None:
            # Fast path: pre-encoded features, skip NodeEncoder entirely
            node_seq = node_feat_past   # (B, T, d, 256, 256)
        else:
            imgs_flat = images_past.reshape(B * T, 1, H, W)
            if self.training:
                node_flat = torch.utils.checkpoint.checkpoint(
                    self.node_encoder, imgs_flat, use_reentrant=False
                )
            else:
                node_flat = self.node_encoder(imgs_flat)          # (B*T, d, 256, 256)
            node_seq  = node_flat.reshape(B, T, d, H, W)

        # Temporal aggregation
        node_ctx  = self.node_agg(node_seq)                       # (B, d, 256, 256)

        # ── Aggregate macro past ──────────────────────────────────────────────
        mac_ctx = (macro_past + self.pos_mac[:, :T]) \
                      .reshape(B, T * cmac, 64, 64)
        mac_ctx = self.macro_agg(mac_ctx)                         # (B, c_mac, 64, 64)

        # ── Blend Z_guide into macro context ─────────────────────────────────
        z_ctx = (Z_guide + self.pos_z[:, :P]) \
                    .reshape(B, P * cmac, 64, 64)
        z_ctx = self.z_agg(z_ctx)                                 # (B, c_mac, 64, 64)
        macro_ctx = mac_ctx + z_ctx                               # (B, c_mac, 64, 64)

        # ── Cross-scale blocks (gradient checkpointing to save memory) ─────────
        feat_n = node_ctx
        feat_m = macro_ctx
        for blk in self.blocks:
            if self.training:
                feat_n, feat_m = torch.utils.checkpoint.checkpoint(
                    blk, feat_n, feat_m, use_reentrant=False
                )
            else:
                feat_n, feat_m = blk(feat_n, feat_m)

        # ── Node head → P predicted feature maps ─────────────────────────────
        node_out = self.node_head(feat_n)   # (B, P*d, 256, 256)
        node_feat = node_out.reshape(B, P, d, H, W)

        # ── Macro head → Ẑ_next ──────────────────────────────────────────────
        mac_out = self.macro_head(feat_m)   # (B, P*c_mac, 64, 64)
        Z_next  = mac_out.reshape(B, P, cmac, 64, 64)

        return node_feat, Z_next


# ── Image decoder (256×256, no upsampling needed) ────────────────────────────

class ImageDecoder(nn.Module):
    """
    (d, 256, 256) → (1, 256, 256)

    node_feat is already at 256×256 so we just need a lightweight projection.
    FiLM from macro token (global avg) provides spatial context.
    """

    def __init__(self, d: int = 64, c_mac: int = 32):
        super().__init__()
        c_mid = max(d // 2, 16)
        self.conv1 = nn.Conv2d(d,    c_mid, 3, padding=1)
        self.conv2 = nn.Conv2d(c_mid, 1,    3, padding=1)
        self.film  = _MacroFiLM(c_mac, c_mid)
        self.act   = nn.GELU()
        for m in [self.conv1, self.conv2]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, feat: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        # feat  (B, d, 256, 256)
        # macro (B, c_mac, 64, 64)  — used for FiLM global conditioning
        x = self.film(self.act(self.conv1(feat)), macro)   # (B, c_mid, 256, 256)
        return self.conv2(x)                                # (B, 1,    256, 256)


class _MacroFiLM(nn.Module):
    """FiLM: global-avg-pool macro → scale+shift for image feature map."""

    def __init__(self, mac_dim: int, feat_dim: int):
        super().__init__()
        hidden = max(feat_dim * 2, 32)
        self.net = nn.Sequential(
            nn.Linear(mac_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, 2 * feat_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feat: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        ctx = macro.mean(dim=(-2, -1))
        gamma, beta = self.net(ctx).chunk(2, dim=-1)
        return (1.0 + gamma)[..., None, None] * feat + beta[..., None, None]


# ── Scalar head ───────────────────────────────────────────────────────────────

class ScalarHead(nn.Module):
    """GlobalAvgPool node_feat (d,256,256) → normalised (lat, lon)."""

    def __init__(self, d: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(),
            nn.Linear(d * 2, 2),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat.mean(dim=(-2, -1)))   # (B, 2)


# ── Full NeST model ───────────────────────────────────────────────────────────

class NeST(nn.Module):
    """
    NeST with Deformable Cross-Scale Attention.

    Forward:
      step 0: Z_guide = zeros
              encode images_in via MacroEncoder → macro_past (B,T,C,64,64)
              NeSTCore(images_past, macro_past, Z_guide)
                → node_feat (B,P,d,256,256), Z_next (B,P,C_mac,64,64)
              ImageDecoder(node_feat) → pred_images (B,P,1,256,256)
              ScalarHead(node_feat)   → pred_latlon  (B,P,2)
      step k: Z_guide = Z_next_{k-1}
              macro_past updated by encoding predicted images

    Outputs (dict):
      pred_images  (B, T_pred, 1, 256, 256)
      pred_latlon  (B, T_pred, 2)
      macro_pred   (B, T_pred, C_mac, 64, 64)
    """

    def __init__(
        self,
        c_mac:   int   = 32,
        d:       int   = 64,
        n_heads: int   = 4,
        n_cross: int   = 4,
        K:       int   = 4,
        p_patch: int   = 3,
        t_in:    int   = 6,
        t_pred:  int   = 12,

    ):
        super().__init__()
        self.c_mac   = c_mac
        self.d       = d
        self.t_in    = t_in
        self.t_pred  = t_pred
        self.p_patch = p_patch
        self.n_steps = math.ceil(t_pred / p_patch)

        self.mac_encoder  = MacroEncoder(c_mac)
        self.nest_core    = NeSTCore(c_mac=c_mac, d=d, n_heads=n_heads,
                                     n_cross=n_cross, t_ctx=t_in,
                                     p_patch=p_patch, K=K)
        self.img_decoder  = ImageDecoder(d=d, c_mac=c_mac)
        self.scalar_head  = ScalarHead(d=d)

    def _encode_frames(self, images: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        B, T, _, H, W = images.shape
        imgs_flat   = images.reshape(B * T, 1, H, W)
        latlon_flat = latlon.reshape(B * T, 2)
        out_flat    = self.mac_encoder(imgs_flat, latlon_flat)
        return out_flat.view(B, T, self.c_mac, 64, 64)

    def forward(
        self,
        images_in:     torch.Tensor,                # (B, T_in, 1, 256, 256)
        meta_in:       torch.Tensor,                # (B, T_in, 4)
        macro_gt:      torch.Tensor | None = None,  # (B, T_pred, C_mac, 64, 64) for SS
        ss_prob:       float = 0.0,
        node_in:       torch.Tensor | None = None,  # (B, T_in, d, 256, 256) pre-encoded
        macro_past_in: torch.Tensor | None = None,  # (B, T_in, C_mac, 64, 64) pre-encoded
        macro_gt_in:   torch.Tensor | None = None,  # (B, T_pred, C_mac, 64, 64) pre-encoded
    ) -> dict[str, torch.Tensor]:

        B = images_in.size(0)
        P = self.p_patch

        # Use pre-encoded macro features if available, otherwise run MacroEncoder
        if macro_past_in is not None:
            macro_past = macro_past_in
        else:
            macro_past = self._encode_frames(images_in, meta_in[:, :, :2])

        # Use pre-encoded macro_gt if provided (for scheduled sampling)
        if macro_gt_in is not None:
            macro_gt = macro_gt_in

        images_past    = images_in   # (B, T_in, 1, 256, 256)
        node_feat_past = node_in     # (B, T_in, d, 256, 256) or None

        pred_images_list: list[torch.Tensor] = []
        pred_latlon_list: list[torch.Tensor] = []
        macro_pred_list:  list[torch.Tensor] = []

        Z_guide = torch.zeros(B, P, self.c_mac, 64, 64, device=images_in.device)

        for step in range(self.n_steps):
            start = step * P
            end   = min(start + P, self.t_pred)
            p_eff = end - start

            node_feat, Z_next = self.nest_core(
                images_past, macro_past, Z_guide,
                node_feat_past=node_feat_past,
            )
            # node_feat: (B, P, d, 256, 256)
            # Z_next:    (B, P, c_mac, 64, 64)

            # Decode each predicted frame
            nf_flat  = node_feat[:, :p_eff].reshape(B * p_eff, self.d, 256, 256)
            zg_flat  = Z_guide[:, :p_eff].reshape(B * p_eff, self.c_mac, 64, 64)

            imgs_flat = self.img_decoder(nf_flat, zg_flat)   # (B*p_eff, 1, 256, 256)
            ll_flat   = self.scalar_head(nf_flat)             # (B*p_eff, 2)

            pred_images_list.append(imgs_flat.view(B, p_eff, 1, 256, 256))
            pred_latlon_list.append(ll_flat.view(B, p_eff, 2))
            macro_pred_list.append(Z_next[:, :p_eff])

            # Scheduled sampling for Z_guide
            if macro_gt is not None and ss_prob > 0.0 and (start + P) < self.t_pred:
                mask = torch.rand(B, device=images_in.device) < ss_prob
                gt_patch   = macro_gt[:, start + p_eff : start + p_eff + P]
                pred_patch = Z_next.detach()
                m = mask.view(B, 1, 1, 1, 1).expand_as(pred_patch)
                Z_guide = torch.where(m, gt_patch, pred_patch)
            else:
                Z_guide = Z_next.detach()

            # Update sliding window: encode predicted images → new macro_past
            # (predicted frames always need real-time MacroEncoder — no pre-encoding available)
            # node_feat_past becomes None after step 0
            pred_imgs_patch = imgs_flat.view(B, p_eff, 1, 256, 256).detach()
            pred_ll_patch   = ll_flat.view(B, p_eff, 2).detach()
            with torch.no_grad():
                new_mac = self._encode_frames(pred_imgs_patch, pred_ll_patch)
            macro_past     = torch.cat([macro_past[:, p_eff:], new_mac], dim=1)
            images_past    = torch.cat([images_past[:, p_eff:], pred_imgs_patch], dim=1)
            node_feat_past = None

        return {
            "pred_images": torch.cat(pred_images_list, dim=1),
            "pred_latlon": torch.cat(pred_latlon_list, dim=1),
            "macro_pred":  torch.cat(macro_pred_list,  dim=1),
        }

    def freeze_encoder(self) -> None:
        for p in self.mac_encoder.parameters():
            p.requires_grad_(False)

    def unfreeze_encoder(self) -> None:
        for p in self.mac_encoder.parameters():
            p.requires_grad_(True)

    def encoder_params(self) -> list:
        return list(self.mac_encoder.parameters())

    def predictor_params(self) -> list:
        return (list(self.nest_core.parameters()) +
                list(self.img_decoder.parameters()) +
                list(self.scalar_head.parameters()))


# ── MacroAE (encoder pre-training only, unchanged) ───────────────────────────

class MacroDecoder(nn.Module):
    """Symmetric decoder for MacroEncoder pre-training. (C_mac,64,64) → (1,256,256)."""

    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.up1   = nn.ConvTranspose2d(c_mac,      c_mac // 2, 4, stride=2, padding=1)
        self.up2   = nn.ConvTranspose2d(c_mac // 2, 1,          4, stride=2, padding=1)
        self.film1 = LatLonFiLM(2, c_mac // 2)
        self.film2 = LatLonFiLM(2, 1)
        self.act   = nn.GELU()
        for m in [self.up1, self.up2]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, z: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        x = self.film1(self.act(self.up1(z)), latlon)
        x = self.film2(self.act(self.up2(x)), latlon)
        return x


class MacroAE(nn.Module):
    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.mac_encoder = MacroEncoder(c_mac)
        self.mac_decoder = MacroDecoder(c_mac)

    def forward(self, img: torch.Tensor, latlon: torch.Tensor):
        z     = self.mac_encoder(img, latlon)
        recon = self.mac_decoder(z, latlon)
        return recon, z


# ── Loss helpers ──────────────────────────────────────────────────────────────

def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.mse_loss(dx_p, dx_t) + F.mse_loss(dy_p, dy_t)


def fft_magnitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mag_p = torch.abs(torch.fft.rfft2(pred,   norm="ortho"))
    mag_t = torch.abs(torch.fft.rfft2(target, norm="ortho"))
    return F.mse_loss(mag_p, mag_t)

