"""
NeST — Nested Spatio-Temporal model for typhoon image + track prediction.

Strict NeST rolling logic (P=3 frames/step, 4 rollout steps for T_pred=12):
----------------------------------------------------------------------------

Per rollout step s (s = 0, 1, 2, 3):

  Inputs
    H_x_past  (B, T_ctx, C, 64, 64)   encoded past image features
    Z_guide   (B, P, C_mac, 64, 64)   macro guidance for t+1 … t+P
                step 0 → BoundaryDecoder (zero-tensor Z_guide)
                step k → Ẑ_{next} output by macro head at step k-1

  Dual-Horizon Encoding  (per spatial position, broadcast over 64×64 grid)
    H_x = proj_x(H_x_past) + pos_enc   shape (B, T_ctx, d, 64, 64)
    H_z = proj_z(Z_guide)  + pos_enc   shape (B, P,     d, 64, 64)

  Cross-Scale Block  ×n_cross
    Top-Down:   H̃_x ← H_x + CrossAttn(Q=H_x, K=H_z, V=H_z)
    Bottom-Up:  H̃_z ← H_z + CrossAttn(Q=H_z, K=H̃_x, V=H̃_x)
    FFN on both streams

  Dual-Head Decoding
    Node head:   last-P slice of H̃_x → proj_node → (B,P,C,64,64)
                 → ImageDecoder → pred_images  (B,P,1,256,256)
                 → ScalarHead  → pred_latlon   (B,P,2)
    Macro head:  H̃_z             → proj_mac  → Ẑ_next (B,P,C_mac,64,64)
                 used as Z_guide for step s+1

  Scheduled Sampling (training)
    prob ss_prob  → use ground-truth Z_guide (teacher forcing)
    prob 1-ss_prob → use stop_grad(Ẑ_next)

FiLM lat/lon conditioning
  MacroEncoder injects normalised (lat, lon) at each conv layer via FiLM,
  giving the encoder an unambiguous location signal.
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
        # cond (B,2)  feat (B,C,H,W)
        gamma, beta = self.net(cond).chunk(2, dim=-1)       # (B,C) each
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
        # img (B,1,256,256)  latlon (B,2)
        # Also supports batched-time input: img (B*T,1,256,256) latlon (B*T,2)
        x = self.film1(self.act(self.conv1(img)), latlon)   # (B, C//2, 128, 128)
        x = self.film2(self.act(self.conv2(x)),   latlon)   # (B, C_mac, 64,  64)
        return x


# ── Cross-Scale Block ─────────────────────────────────────────────────────────

class CrossScaleBlock(nn.Module):
    """
    One NeST cross-scale interaction layer.

    Operates on spatial tokens: each 64×64 position is treated independently,
    so temporal attention is over the T dimension at each (i,j).

    H_x : (B*H*W, T_ctx, d)   node (image) tokens
    H_z : (B*H*W, P,     d)   region (macro) tokens

    Top-Down:  H̃_x = H_x + CrossAttn(Q=H_x, K=H_z, V=H_z)
    Bottom-Up: H̃_z = H_z + CrossAttn(Q=H_z, K=H̃_x, V=H̃_x)
    FFN applied to both.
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
        H_x: torch.Tensor,   # (BHW, T_ctx, d)
        H_z: torch.Tensor,   # (BHW, P, d)
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Top-Down: node tokens query region tokens
        H_x_n  = self.norm_x1(H_x)
        H_z_n  = self.norm_z1(H_z)
        td_out, _ = self.td_attn(H_x_n, H_z_n, H_z_n)
        H_x_tilde = H_x + td_out

        # Bottom-Up: region tokens query updated node tokens
        H_x_n2 = self.norm_x2(H_x_tilde)
        H_z_n2 = self.norm_z2(H_z)
        bu_out, _ = self.bu_attn(H_z_n2, H_x_n2, H_x_n2)
        H_z_tilde = H_z + bu_out

        # FFN residuals
        shape_x = H_x_tilde.shape
        H_x_out = H_x_tilde + self.ffn_x(H_x_tilde.reshape(-1, shape_x[-1])
                                         ).reshape(shape_x)
        shape_z = H_z_tilde.shape
        H_z_out = H_z_tilde + self.ffn_z(H_z_tilde.reshape(-1, shape_z[-1])
                                         ).reshape(shape_z)

        return H_x_out, H_z_out


# ── NeST Core (one rollout step) ─────────────────────────────────────────────

class NeSTCore(nn.Module):
    """
    Executes one rollout step:
      (past_feat, Z_guide) → (pred_feat_patch, Ẑ_next)

    past_feat : (B, T_ctx, C_mac, 64, 64)   encoded past image features
    Z_guide   : (B, P,     C_mac, 64, 64)   macro guidance for this patch

    Dual-Horizon Encoding: project each spatial position independently to d,
    add learnable temporal positional encoding.

    After n_cross CrossScaleBlocks, decode:
      node head  → (B, P, C_mac, 64, 64)   fine prediction features
      macro head → (B, P, C_mac, 64, 64)   Ẑ_next for next rollout step
    """

    def __init__(
        self,
        c_mac:   int   = 32,
        d:       int   = 64,
        n_heads: int   = 4,
        n_cross: int   = 4,
        t_ctx:   int   = 6,
        p_patch: int   = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.c_mac   = c_mac
        self.d       = d
        self.p_patch = p_patch
        self.t_ctx   = t_ctx

        # Dual-horizon projections
        self.proj_x = nn.Linear(c_mac, d)   # node (past image) tokens
        self.proj_z = nn.Linear(c_mac, d)   # region (macro guide) tokens

        # Learnable temporal positional encodings
        self.pos_x = nn.Parameter(torch.zeros(1, t_ctx,   d))
        self.pos_z = nn.Parameter(torch.zeros(1, p_patch, d))
        nn.init.trunc_normal_(self.pos_x, std=0.02)
        nn.init.trunc_normal_(self.pos_z, std=0.02)

        self.blocks = nn.ModuleList([
            CrossScaleBlock(d, n_heads, dropout) for _ in range(n_cross)
        ])

        # Dual-head output projections
        self.proj_node = nn.Linear(d, c_mac)   # node head: predicts fine features
        self.proj_mac  = nn.Linear(d, c_mac)   # macro head: predicts Ẑ_next

        nn.init.trunc_normal_(self.proj_node.weight, std=0.02)
        nn.init.zeros_(self.proj_node.bias)
        nn.init.zeros_(self.proj_mac.weight)
        nn.init.zeros_(self.proj_mac.bias)

    def forward(
        self,
        past_feat: torch.Tensor,   # (B, T_ctx, C_mac, 64, 64)
        Z_guide:   torch.Tensor,   # (B, P,     C_mac, 64, 64)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          node_feat  (B, P, C_mac, 64, 64)   decoded fine feature patch
          Z_next     (B, P, C_mac, 64, 64)   predicted macro for next step
        """
        B, T, C, H, W = past_feat.shape
        P = Z_guide.size(1)

        # Reshape to (B*H*W, T, C) for per-pixel temporal attention
        # past_feat: (B,T,C,H,W) → (B,H,W,T,C) → (B*H*W, T, C)
        x = past_feat.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        z = Z_guide.permute(0, 3, 4, 1, 2).reshape(B * H * W, P, C)

        # Project + add positional encoding
        H_x = self.proj_x(x) + self.pos_x[:, :T, :]   # (B*H*W, T, d)
        H_z = self.proj_z(z) + self.pos_z[:, :P, :]   # (B*H*W, P, d)

        # Cross-scale blocks
        for blk in self.blocks:
            H_x, H_z = blk(H_x, H_z)

        # Node head: take last P steps of H_x (the most future-facing context)
        # After cross-scale interaction H_x is updated with macro info;
        # we decode the last P tokens as the predicted fine feature patch.
        node_out = self.proj_node(H_x[:, -P:, :])   # (B*H*W, P, C_mac)
        mac_out  = self.proj_mac(H_z)                # (B*H*W, P, C_mac)

        # Reshape back to (B, P, C, H, W)
        node_feat = node_out.reshape(B, H, W, P, C).permute(0, 3, 4, 1, 2)
        Z_next    = mac_out.reshape( B, H, W, P, C).permute(0, 3, 4, 1, 2)

        return node_feat, Z_next


# ── Image decoder ─────────────────────────────────────────────────────────────

class ImageDecoder(nn.Module):
    """
    (C_mac, 64, 64) → (1, 256, 256)

    Two ConvTranspose2d upsampling stages. Each stage receives a FiLM
    conditioning signal from the macro token map (global-avg-pool → scale/shift).
    """

    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.up1   = nn.ConvTranspose2d(c_mac,      c_mac // 2, 4, stride=2, padding=1)
        self.up2   = nn.ConvTranspose2d(c_mac // 2, c_mac // 4, 4, stride=2, padding=1)
        self.out   = nn.Conv2d(c_mac // 4, 1, 3, padding=1)
        self.film1 = _MacroFiLM(c_mac, c_mac // 2)
        self.film2 = _MacroFiLM(c_mac, c_mac // 4)
        self.act   = nn.GELU()
        for m in [self.up1, self.up2, self.out]:
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, feat: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        # feat  (B, C_mac, 64, 64)  — node head output
        # macro (B, C_mac, 64, 64)  — macro guide for FiLM conditioning
        x = self.film1(self.act(self.up1(feat)), macro)   # (B, C//2, 128, 128)
        x = self.film2(self.act(self.up2(x)),    macro)   # (B, C//4, 256, 256)
        return self.out(x)                                  # (B, 1,   256, 256)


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
        ctx = macro.mean(dim=(-2, -1))                      # (B, C_mac)
        gamma, beta = self.net(ctx).chunk(2, dim=-1)
        return (1.0 + gamma)[..., None, None] * feat + beta[..., None, None]


# ── Scalar head ───────────────────────────────────────────────────────────────

class ScalarHead(nn.Module):
    """GlobalAvgPool macro (C_mac,64,64) → normalised (lat, lon)."""

    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(c_mac, c_mac * 2), nn.GELU(),
            nn.Linear(c_mac * 2, 2),
        )

    def forward(self, macro: torch.Tensor) -> torch.Tensor:
        return self.net(macro.mean(dim=(-2, -1)))   # (B, 2)


# ── Full NeST model ───────────────────────────────────────────────────────────

class NeST(nn.Module):
    """
    Full NeST typhoon prediction model.

    Forward pass runs the strict NeST rolling loop:
      step 0: Z_guide = zeros (BoundaryDecoder cold-start)
              → NeSTCore → node_feat_0, Z_next_0
              → ImageDecoder + ScalarHead → images[0:P], latlon[0:P]
      step 1: Z_guide = Z_next_0 (or GT with ss_prob)
              → NeSTCore → node_feat_1, Z_next_1  → images[P:2P], ...
      ...

    Outputs (dict):
      pred_images  (B, T_pred, 1, 256, 256)
      pred_latlon  (B, T_pred, 2)
      macro_pred   (B, T_pred, C_mac, 64, 64)   all Ẑ_next stacked (for loss)
    """

    def __init__(
        self,
        c_mac:   int   = 32,
        d:       int   = 64,
        n_heads: int   = 4,
        n_cross: int   = 4,
        p_patch: int   = 3,
        t_in:    int   = 6,
        t_pred:  int   = 12,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.c_mac   = c_mac
        self.t_in    = t_in
        self.t_pred  = t_pred
        self.p_patch = p_patch
        self.n_steps = math.ceil(t_pred / p_patch)

        self.mac_encoder  = MacroEncoder(c_mac)
        self.nest_core    = NeSTCore(c_mac=c_mac, d=d, n_heads=n_heads,
                                     n_cross=n_cross, t_ctx=t_in,
                                     p_patch=p_patch, dropout=dropout)
        self.img_decoder  = ImageDecoder(c_mac)
        self.scalar_head  = ScalarHead(c_mac)

    def _encode_frames(self, images: torch.Tensor, latlon: torch.Tensor) -> torch.Tensor:
        """
        Encode a sequence of frames efficiently by flattening T into batch dim.
        images: (B, T, 1, H, W)   latlon: (B, T, 2)
        returns (B, T, C_mac, 64, 64)
        """
        B, T, _, H, W = images.shape
        imgs_flat   = images.reshape(B * T, 1, H, W)
        latlon_flat = latlon.reshape(B * T, 2)
        out_flat    = self.mac_encoder(imgs_flat, latlon_flat)  # (B*T, C, 64, 64)
        return out_flat.view(B, T, self.c_mac, 64, 64)

    def _encode_past(
        self, images_in: torch.Tensor, meta_in: torch.Tensor
    ) -> torch.Tensor:
        """Encode all T_in past frames → (B, T_in, C_mac, 64, 64)."""
        return self._encode_frames(images_in, meta_in[:, :, :2])

    def forward(
        self,
        images_in:  torch.Tensor,                # (B, T_in, 1, H, W)
        meta_in:    torch.Tensor,                # (B, T_in, 4)
        macro_gt:   torch.Tensor | None = None,  # (B, T_pred, C, 64, 64) for SS
        ss_prob:    float = 0.0,
    ) -> dict[str, torch.Tensor]:

        B = images_in.size(0)
        P = self.p_patch
        C = self.c_mac

        # Encode past frames
        past_feat = self._encode_past(images_in, meta_in)  # (B, T_in, C, 64, 64)

        pred_images_list: list[torch.Tensor] = []
        pred_latlon_list: list[torch.Tensor] = []
        macro_pred_list:  list[torch.Tensor] = []

        # Z_guide starts as zeros (BoundaryDecoder cold-start)
        Z_guide = torch.zeros(B, P, C, 64, 64, device=images_in.device)

        for step in range(self.n_steps):
            start = step * P
            end   = min(start + P, self.t_pred)
            p_eff = end - start

            # ── one NeST rollout step ────────────────────────────────────────
            node_feat, Z_next = self.nest_core(past_feat, Z_guide)
            # node_feat: (B, P, C, 64, 64)
            # Z_next:    (B, P, C, 64, 64)  → Z_guide for next step

            # ── decode node_feat → images + latlon ───────────────────────────
            # Flatten P into batch, decode each frame independently
            nf_flat  = node_feat[:, :p_eff].reshape(B * p_eff, C, 64, 64)
            zg_flat  = Z_guide[:, :p_eff].reshape(  B * p_eff, C, 64, 64)

            imgs_flat = self.img_decoder(nf_flat, zg_flat)        # (B*p_eff, 1, 256, 256)
            ll_flat   = self.scalar_head(nf_flat)                  # (B*p_eff, 2)

            pred_images_list.append(imgs_flat.view(B, p_eff, 1, 256, 256))
            pred_latlon_list.append(ll_flat.view(B, p_eff, 2))
            macro_pred_list.append(Z_next[:, :p_eff])

            # ── choose Z_guide for next step (scheduled sampling) ────────────
            if macro_gt is not None and ss_prob > 0.0 and (start + P) < self.t_pred:
                # NeST scheduled sampling: per-batch Bernoulli mask
                mask = torch.rand(B, device=images_in.device) < ss_prob  # (B,)
                gt_patch  = macro_gt[:, start + p_eff : start + p_eff + P]
                pred_patch = Z_next.detach()
                # Broadcast mask over spatial dims
                m = mask.view(B, 1, 1, 1, 1).expand_as(pred_patch)
                Z_guide = torch.where(m, gt_patch, pred_patch)
            else:
                Z_guide = Z_next.detach()

            # ── update sliding past context (roll in predicted frames) ────────
            with torch.no_grad():
                pred_imgs_patch = imgs_flat.view(B, p_eff, 1, 256, 256).detach()
                pred_ll_patch   = ll_flat.view(B, p_eff, 2).detach()
                new_mac = self._encode_frames(pred_imgs_patch, pred_ll_patch)
            past_feat = torch.cat([past_feat[:, p_eff:], new_mac], dim=1)

        return {
            "pred_images": torch.cat(pred_images_list, dim=1),   # (B,T_pred,1,H,W)
            "pred_latlon": torch.cat(pred_latlon_list, dim=1),   # (B,T_pred,2)
            "macro_pred":  torch.cat(macro_pred_list,  dim=1),   # (B,T_pred,C,64,64)
        }

    # ── Two-stage helpers ─────────────────────────────────────────────────────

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


# ── MacroAE (encoder pre-training only) ──────────────────────────────────────

class MacroDecoder(nn.Module):
    """
    Symmetric decoder for MacroEncoder pre-training.
    (C_mac, 64, 64) → (1, 256, 256)

    Two ConvTranspose2d stages mirroring the encoder's two stride-2 convs.
    LatLonFiLM injected at each stage (same conditioning as encoder).
    Not used during main NeST training.
    """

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
        # z (B, C_mac, 64, 64)  latlon (B, 2)
        x = self.film1(self.act(self.up1(z)), latlon)   # (B, C//2, 128, 128)
        x = self.film2(self.act(self.up2(x)), latlon)   # (B, 1,    256, 256)
        return x


class MacroAE(nn.Module):
    """
    Autoencoder wrapper for self-supervised MacroEncoder pre-training.

    Forward: img → encode → decode → reconstructed img
    Loss (computed externally):
      MSE(recon, img) + lam_grad * gradient_loss(recon, img)

    After pre-training, save full state_dict (includes decoder).
    Only mac_encoder.state_dict() is loaded into NeST for fine-tuning.
    """

    def __init__(self, c_mac: int = 32):
        super().__init__()
        self.mac_encoder = MacroEncoder(c_mac)
        self.mac_decoder = MacroDecoder(c_mac)

    def forward(
        self, img: torch.Tensor, latlon: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (recon, z):
          recon (B, 1, 256, 256)  reconstructed image
          z     (B, C_mac, 64, 64) latent token map
        """
        z     = self.mac_encoder(img, latlon)
        recon = self.mac_decoder(z, latlon)
        return recon, z


# ── Loss helpers ──────────────────────────────────────────────────────────────

def gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Spatial finite-difference gradient loss. pred/target: (B,1,H,W)."""
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    return F.mse_loss(dx_p, dx_t) + F.mse_loss(dy_p, dy_t)


def fft_magnitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Ortho-normalised 2-D FFT magnitude spectrum loss. pred/target: (B,1,H,W)."""
    mag_p = torch.abs(torch.fft.rfft2(pred,   norm="ortho"))
    mag_t = torch.abs(torch.fft.rfft2(target, norm="ortho"))
    return F.mse_loss(mag_p, mag_t)
