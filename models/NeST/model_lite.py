"""
NeST-Lite — latent-space prediction model.

Pipeline
--------
  Offline preprocessing (encode_dataset.py) converts raw 256×256 images
  → 64×64 latent feature maps (C_mac=32) once using the pre-trained MacroEncoder.

  NeST-Lite works entirely in the 64×64 latent space:

    Input:  (B, T_in, C, 64, 64)  — pre-encoded latent features
            (B, T_in, 4)          — metadata (lat, lon, pressure, wind)

    MacroEncoder2   (64,64) → (16,16)   lightweight 2-layer stride-2 conv
    CrossScaleBlockV2         true cross-scale: N=4096 node tokens × M=256 macro tokens
    Node head       predict next P latent frames  (B, P, C, 64, 64)
    Macro head      predict Ẑ_next                (B, P, C_mac2, 16, 16)
    ScalarHead      predict (lat, lon)             (B, P, 2)

Cross-attention memory
----------------------
  Per layer:  B × heads × N × M = 8 × 4 × 4096 × 256 × 4B ≈ 134 MB
  4 layers → ~536 MB — well within 40 GB VRAM.

Rolling loop (P=3, 4 steps → T_pred=12)
-----------------------------------------
  step 0:  Z_guide = zeros  (cold-start)
           TemporalAgg(past_feat) → H_x (4096 tokens)
           MacroEncoder2(Z_guide) → H_z (256 tokens)
           CrossScaleBlock × n_cross → H_x', H_z'
           Node head  → node_feat (B, P, C, 64, 64) → next latent frames
           Macro head → Z_next    (B, P, C_mac2, 16, 16) → next Z_guide
           Scalar head→ pred_latlon (B, P, 2)
  step k:  Z_guide = Z_next_{k-1} (or GT with ss_prob)
           slide past_feat window with node_feat_{k-1}
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── MacroEncoder2: 64×64 → 16×16 ─────────────────────────────────────────────

class MacroEncoder2(nn.Module):
    """
    Lightweight encoder: (B, C_in, 64, 64) → (B, C_mac2, 16, 16).

    Two stride-2 conv layers: 64 → 32 → 16.
    No FiLM conditioning needed — lat/lon is already baked into the
    pre-encoded input features from the frozen MacroEncoder.
    """

    def __init__(self, c_in: int = 32, c_mac2: int = 32):
        super().__init__()
        c_mid = max(c_in, c_mac2)
        self.conv1 = nn.Conv2d(c_in,  c_mid,  3, stride=2, padding=1)  # 64→32
        self.conv2 = nn.Conv2d(c_mid, c_mac2, 3, stride=2, padding=1)  # 32→16
        self.act   = nn.GELU()
        self.norm1 = nn.GroupNorm(min(8, c_mid), c_mid)
        self.norm2 = nn.GroupNorm(min(8, c_mac2), c_mac2)
        for m in [self.conv1, self.conv2]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, 64, 64)
        x = self.act(self.norm1(self.conv1(x)))   # (B, C_mid, 32, 32)
        x = self.act(self.norm2(self.conv2(x)))   # (B, C_mac2, 16, 16)
        return x


# ── Temporal aggregator ───────────────────────────────────────────────────────

class TemporalAgg(nn.Module):
    """
    Aggregate T_in latent frames into a single (B, d, 64, 64) feature map.

    Implementation: 1×1 conv over the T*C channel dimension with learnable
    temporal position embedding added before projection.
    Lightweight alternative to per-pixel temporal attention.
    """

    def __init__(self, c_in: int = 32, t_in: int = 6, d: int = 128):
        super().__init__()
        self.t_in = t_in
        # Learnable temporal weighting: (T, C) → (1, d, H, W) via depthwise-style conv
        self.pos_emb = nn.Parameter(torch.zeros(1, t_in, c_in, 1, 1))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.proj = nn.Conv2d(t_in * c_in, d, 1)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        B, T, C, H, W = x.shape
        x = x + self.pos_emb[:, :T]                        # add temporal PE
        x = x.reshape(B, T * C, H, W)                      # (B, T*C, H, W)
        return self.proj(x)                                  # (B, d, H, W)


# ── True cross-scale CrossScaleBlock ─────────────────────────────────────────

class CrossScaleBlockV2(nn.Module):
    """
    True cross-scale interaction: N=4096 node tokens × M=256 macro tokens.

    H_x : (B, N, d)   node tokens  (N = 64*64 = 4096)
    H_z : (B, M, d)   macro tokens (M = 16*16 = 256)

    Top-Down:  H̃_x = H_x + CrossAttn(Q=H_x, K=H_z, V=H_z)
    Bottom-Up: H̃_z = H_z + CrossAttn(Q=H_z, K=H̃_x, V=H̃_x)
    FFN on both streams.

    Memory per layer: B × heads × N × M × 4B = 8×4×4096×256×4 ≈ 134 MB
    """

    def __init__(self, d: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm_x1 = nn.LayerNorm(d)
        self.norm_z1 = nn.LayerNorm(d)
        self.norm_x2 = nn.LayerNorm(d)
        self.norm_z2 = nn.LayerNorm(d)

        self.td_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                             batch_first=True)
        self.bu_attn = nn.MultiheadAttention(d, n_heads, dropout=dropout,
                                             batch_first=True)

        self.ffn_x = self._ffn(d, dropout)
        self.ffn_z = self._ffn(d, dropout)

    @staticmethod
    def _ffn(d: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d * 4), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d * 4, d), nn.Dropout(dropout),
        )

    def forward(
        self,
        H_x: torch.Tensor,   # (B, N, d)
        H_z: torch.Tensor,   # (B, M, d)
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Top-Down: node tokens query macro tokens
        td_out, _ = self.td_attn(self.norm_x1(H_x), self.norm_z1(H_z), self.norm_z1(H_z))
        H_x_tilde = H_x + td_out

        # Bottom-Up: macro tokens query updated node tokens
        bu_out, _ = self.bu_attn(self.norm_z2(H_z), self.norm_x2(H_x_tilde),
                                  self.norm_x2(H_x_tilde))
        H_z_tilde = H_z + bu_out

        # FFN
        H_x_out = H_x_tilde + self.ffn_x(H_x_tilde)
        H_z_out = H_z_tilde + self.ffn_z(H_z_tilde)

        return H_x_out, H_z_out


# ── NeST-Lite Core ────────────────────────────────────────────────────────────

class NeSTLiteCore(nn.Module):
    """
    One rollout step in latent space.

    past_feat : (B, T_ctx, C_in, 64, 64)   pre-encoded latent features
    Z_guide   : (B, P, C_mac2, 16, 16)     macro guidance (zeros at step 0)

    Returns:
      node_feat  (B, P, C_in,   64, 64)   predicted latent frame patch
      Z_next     (B, P, C_mac2, 16, 16)   macro prediction for next step
    """

    def __init__(
        self,
        c_in:    int   = 32,   # latent feature channels (from pre-trained encoder)
        c_mac2:  int   = 32,   # macro encoder2 output channels
        d:       int   = 128,
        n_heads: int   = 4,
        n_cross: int   = 4,
        t_ctx:   int   = 6,
        p_patch: int   = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.c_in    = c_in
        self.c_mac2  = c_mac2
        self.d       = d
        self.p_patch = p_patch
        self.t_ctx   = t_ctx

        # Temporal aggregation: (B, T, C, 64, 64) → (B, d, 64, 64)
        self.temporal_agg = TemporalAgg(c_in=c_in, t_in=t_ctx, d=d)

        # MacroEncoder2: compress latent node features 64×64 → 16×16
        # Used to compute macro_gt and to encode Z_guide candidates from latent space.
        # Z_guide itself is already at 16×16 so it's embedded directly via proj_z.
        self.macro_enc2 = MacroEncoder2(c_in=c_in, c_mac2=c_mac2)

        # Z_guide embed: (B*P, C_mac2, 16, 16) tokens → (B*P, M, d)
        self.proj_z = nn.Linear(c_mac2, d)

        # Cross-scale blocks
        self.blocks = nn.ModuleList([
            CrossScaleBlockV2(d, n_heads, dropout) for _ in range(n_cross)
        ])

        # Node head: (B, 4096, d) → (B, P, C_in, 64, 64)
        # Use a small per-patch MLP: (B, N, d) → (B, N, P*C_in)
        self.node_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, p_patch * c_in),
        )

        # Macro head: (B, M, d) → (B, P, C_mac2, 16, 16)
        self.macro_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, p_patch * c_mac2),
        )

        nn.init.zeros_(self.node_head[-1].weight)
        nn.init.zeros_(self.node_head[-1].bias)
        nn.init.zeros_(self.macro_head[-1].weight)
        nn.init.zeros_(self.macro_head[-1].bias)

    def forward(
        self,
        past_feat: torch.Tensor,   # (B, T_ctx, C_in, 64, 64)
        Z_guide:   torch.Tensor,   # (B, P, C_mac2, 16, 16)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H64, W64 = past_feat.shape
        P = Z_guide.size(1)
        M = 16 * 16

        # ── Node tokens: temporal aggregation → flatten spatial ───────────────
        H_x_map = self.temporal_agg(past_feat)              # (B, d, 64, 64)
        H_x = H_x_map.flatten(2).transpose(1, 2)            # (B, 4096, d)

        # ── Macro tokens: embed Z_guide directly (already 16×16) ─────────────
        # Z_guide: (B, P, C_mac2, 16, 16) → average over P → (B, C_mac2, 16, 16)
        # Keeps M=256 tokens, not P*256, so attention stays B×heads×4096×256
        M = 16 * 16   # 256
        z_mean   = Z_guide.mean(dim=1)                       # (B, C_mac2, 16, 16)
        z_tokens = z_mean.flatten(2).transpose(1, 2)         # (B, M, C_mac2)
        z_emb    = self.proj_z(z_tokens)                     # (B, M, d)
        H_z      = z_emb                                     # (B, 256, d)

        # ── Cross-scale blocks ────────────────────────────────────────────────
        for blk in self.blocks:
            H_x, H_z = blk(H_x, H_z)

        # ── Node head → predicted latent frames ───────────────────────────────
        # H_x: (B, 4096, d) → (B, 4096, P*C_in)
        node_out = self.node_head(H_x)                       # (B, 4096, P*C_in)
        # reshape: (B, 4096, P*C) → (B, H64, W64, P, C) → (B, P, C, H64, W64)
        node_feat = node_out.reshape(B, H64, W64, P, C) \
                            .permute(0, 3, 4, 1, 2)          # (B, P, C, 64, 64)

        # ── Macro head → Ẑ_next ──────────────────────────────────────────────
        # H_z: (B, M, d) → (B, M, P*C_mac2) → (B, P, C_mac2, 16, 16)
        mac_out = self.macro_head(H_z)                       # (B, M, P*C_mac2)
        # reshape: (B, M, P*C_mac2) → (B, 16, 16, P, C_mac2) → (B, P, C_mac2, 16, 16)
        mac_out = mac_out.reshape(B, 16, 16, P, self.c_mac2)
        Z_next  = mac_out.permute(0, 3, 4, 1, 2)            # (B, P, C_mac2, 16, 16)

        return node_feat, Z_next


# ── Scalar head ───────────────────────────────────────────────────────────────

class ScalarHeadLite(nn.Module):
    """GAP over node feature (64×64) → MLP → (lat, lon)."""

    def __init__(self, c_in: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_in, c_in * 2), nn.GELU(),
            nn.Linear(c_in * 2, 2),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, 64, 64)
        return self.net(feat.mean(dim=(-2, -1)))   # (B, 2)


# ── Full NeST-Lite model ──────────────────────────────────────────────────────

class NeSTLite(nn.Module):
    """
    NeST-Lite: fully latent-space typhoon prediction.

    All inputs are pre-encoded 64×64 latent features (from encode_dataset.py).
    A new MacroEncoder2 (64→16) produces macro tokens for true cross-scale
    cross-attention.  No raw image processing during training.

    Forward outputs (dict):
      pred_latents  (B, T_pred, C, 64, 64)   predicted latent frames
      pred_latlon   (B, T_pred, 2)            normalised (lat, lon)
      macro_pred    (B, T_pred, C_mac2,16,16) all Ẑ_next (for optional macro loss)
    """

    def __init__(
        self,
        c_in:    int   = 32,   # channels from pre-trained encoder (C_mac)
        c_mac2:  int   = 32,   # macro encoder2 output channels
        d:       int   = 128,
        n_heads: int   = 4,
        n_cross: int   = 4,
        p_patch: int   = 3,
        t_in:    int   = 6,
        t_pred:  int   = 12,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.c_in    = c_in
        self.c_mac2  = c_mac2
        self.t_in    = t_in
        self.t_pred  = t_pred
        self.p_patch = p_patch
        self.n_steps = math.ceil(t_pred / p_patch)

        self.core         = NeSTLiteCore(c_in=c_in, c_mac2=c_mac2, d=d,
                                         n_heads=n_heads, n_cross=n_cross,
                                         t_ctx=t_in, p_patch=p_patch,
                                         dropout=dropout)
        self.scalar_head  = ScalarHeadLite(c_in)

    def forward(
        self,
        feats_in:   torch.Tensor,                # (B, T_in, C, 64, 64)
        macro_gt:   torch.Tensor | None = None,  # (B, T_pred, C_mac2, 16, 16) for SS
        ss_prob:    float = 0.0,
    ) -> dict[str, torch.Tensor]:

        B = feats_in.size(0)
        P = self.p_patch
        C = self.c_in

        past_feat = feats_in.clone()

        pred_latents_list: list[torch.Tensor] = []
        pred_latlon_list:  list[torch.Tensor] = []
        macro_pred_list:   list[torch.Tensor] = []

        # Cold-start: Z_guide = zeros
        Z_guide = torch.zeros(B, P, self.c_mac2, 16, 16, device=feats_in.device)

        for step in range(self.n_steps):
            start = step * P
            end   = min(start + P, self.t_pred)
            p_eff = end - start

            node_feat, Z_next = self.core(past_feat, Z_guide)
            # node_feat: (B, P, C, 64, 64)
            # Z_next:    (B, P, C_mac2, 16, 16)

            # ScalarHead on each predicted latent frame
            nf_flat = node_feat[:, :p_eff].reshape(B * p_eff, C, 64, 64)
            ll_flat = self.scalar_head(nf_flat)                # (B*p_eff, 2)

            pred_latents_list.append(node_feat[:, :p_eff])
            pred_latlon_list.append(ll_flat.view(B, p_eff, 2))
            macro_pred_list.append(Z_next[:, :p_eff])

            # Scheduled sampling for Z_guide.
            # mask=True → use model's own prediction (probability = ss_prob).
            # mask=False → use GT (probability = 1 - ss_prob).
            # ss_prob ramps 0→ss_max over training, closing the train/inference gap.
            if macro_gt is not None and ss_prob < 1.0 and (start + P) < self.t_pred:
                use_pred = torch.rand(B, device=feats_in.device) < ss_prob
                gt_patch   = macro_gt[:, start + p_eff : start + p_eff + P]
                pred_patch = Z_next.detach()
                m = use_pred.view(B, 1, 1, 1, 1).expand_as(pred_patch)
                Z_guide = torch.where(m, pred_patch, gt_patch)
            else:
                Z_guide = Z_next.detach()

            # Slide past_feat window
            past_feat = torch.cat([past_feat[:, p_eff:], node_feat[:, :p_eff].detach()], dim=1)

        return {
            "pred_latents": torch.cat(pred_latents_list, dim=1),  # (B,T_pred,C,64,64)
            "pred_latlon":  torch.cat(pred_latlon_list,  dim=1),  # (B,T_pred,2)
            "macro_pred":   torch.cat(macro_pred_list,   dim=1),  # (B,T_pred,C_mac2,16,16)
        }


# ── MacroDecoder2: 16×16 → 64×64 (预训练用) ──────────────────────────────────

class MacroDecoder2(nn.Module):
    """
    对称解码器：(B, C_mac2, 16, 16) → (B, C_out, 64, 64)。
    仅用于预训练，主训练时丢弃。
    """

    def __init__(self, c_mac2: int = 32, c_out: int = 32):
        super().__init__()
        c_mid = max(c_mac2, c_out)
        self.up1  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c_mac2, c_mid, 3, padding=1),
        )
        self.up2  = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c_mid, c_out, 3, padding=1),
        )
        self.act   = nn.GELU()
        self.norm1 = nn.GroupNorm(min(8, c_mid), c_mid)
        self.norm2 = nn.GroupNorm(min(8, c_out),  c_out)
        for seq in [self.up1, self.up2]:
            nn.init.trunc_normal_(seq[1].weight, std=0.02)
            nn.init.zeros_(seq[1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: (B, C_mac2, 16, 16)
        x = self.act(self.norm1(self.up1(z)))   # (B, C_mid, 32, 32)
        x = self.act(self.norm2(self.up2(x)))   # (B, C_out, 64, 64)
        return x


class MacroAE2(nn.Module):
    """
    MacroEncoder2 + MacroDecoder2 的自编码器包装，用于预训练。

    forward: latent_64x64 → encode → decode → reconstructed_64x64
    损失在外部计算：MSE(recon, input) + lam_grad * gradient_loss(recon, input)

    预训练完成后只保存 encoder2 的权重（macro_enc2_only.pt），
    主训练以 --encoder2-ckpt 加载并冻结。
    """

    def __init__(self, c_in: int = 32, c_mac2: int = 32):
        super().__init__()
        self.encoder = MacroEncoder2(c_in=c_in,   c_mac2=c_mac2)
        self.decoder = MacroDecoder2(c_mac2=c_mac2, c_out=c_in)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C_in, 64, 64)
        z     = self.encoder(x)   # (B, C_mac2, 16, 16)
        recon = self.decoder(z)   # (B, C_in,   64, 64)
        return recon, z


# ── Loss helpers ──────────────────────────────────────────────────────────────

def latent_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Spatial gradient loss in latent space. pred/target: (B, C, H, W)."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.mse_loss(dx_p, dx_t) + F.mse_loss(dy_p, dy_t)
