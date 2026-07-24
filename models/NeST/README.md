# NeST — Typhoon Image & Track Prediction

Adapted from *Nested Spatio-Temporal Forecasting* (arXiv:2605.16447v2, ICML 2026).

---

## Task

- **Input**: 6 frames (6 h) of typhoon infrared satellite images (256 × 256) + scalar states (lat, lon, pressure, wind)
- **Output**: 12 frames (12 h) of predicted images + predicted normalised (lat, lon) per frame

---

## Architecture

### Overview

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 INPUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  images_in  (B, T_in=6, 1, 256, 256)   — 6 h of IR satellite images
  meta_in    (B, T_in=6, 4)             — lat, lon, pressure, wind per frame

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 STEP 1 — MacroEncoder  [FROZEN after pre-training]
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Applied independently to every input frame (B·T frames in parallel).

  (B·T, 1, 256, 256) + (B·T, 2) lat/lon
          │
          ▼  Conv2d(1 → C//2, stride=2)
          │  LatLonFiLM — scale+shift with lat/lon            (B·T, C//2, 128, 128)
          ▼  Conv2d(C//2 → C_mac, stride=2)
          │  LatLonFiLM — scale+shift with lat/lon            (B·T, C_mac, 64, 64)
          │
          reshape → (B, T_in, C_mac, 64, 64)  ≡  past_feat

  Also called inside the rollout loop (no_grad) to re-encode
  newly predicted frames and slide the past context window forward.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 STEP 2 — NeST Rolling Loop  (4 steps × P=3 frames = T_pred=12)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Z_guide = zeros(B, P, C_mac, 64, 64)   ← cold-start (BoundaryDecoder)

  for step = 0, 1, 2, 3:
  ┌─────────────────────────────────────────────────────────────────┐
  │  NeSTCore (one rollout step)                                    │
  │                                                                 │
  │  past_feat (B, T_in, C_mac, 64,64)   ← encoded past context    │
  │  Z_guide   (B, P,    C_mac, 64,64)   ← macro guide for t+1..P  │
  │                    │                                            │
  │  ┌─────────────────▼────────────────────────────────────────┐  │
  │  │  Dual-Horizon Projection  (per spatial position)         │  │
  │  │                                                           │  │
  │  │  H_x = Linear(C_mac→d)(past_feat) + pos_enc_x            │  │
  │  │        reshape: (B·64·64, T_in, d)                        │  │
  │  │  H_z = Linear(C_mac→d)(Z_guide)   + pos_enc_z            │  │
  │  │        reshape: (B·64·64, P,    d)                        │  │
  │  └───────────────────┬──────────────────────────────────────┘  │
  │                      │                                          │
  │  ┌───────────────────▼──────────────────────────────────────┐  │
  │  │  CrossScaleBlock × n_cross=4  (shared weights)           │  │
  │  │                                                           │  │
  │  │  Top-Down:   H̃_x = H_x + CrossAttn(Q=H_x,  K=H_z, V=H_z)│  │
  │  │              macro guides image — "what region tells node"│  │
  │  │  Bottom-Up:  H̃_z = H_z + CrossAttn(Q=H_z, K=H̃_x, V=H̃_x)│  │
  │  │              image updates macro — "what node tells region"│  │
  │  │  FFN residual on both streams                             │  │
  │  └───────────┬───────────────────────┬──────────────────────┘  │
  │              │                       │                          │
  │         H̃_x (node)              H̃_z (region)                  │
  │              │                       │                          │
  │  ┌───────────▼──────────┐  ┌─────────▼──────────────────────┐  │
  │  │  Node Head           │  │  Macro Head                    │  │
  │  │  Linear(d→C_mac)     │  │  Linear(d→C_mac)               │  │
  │  │  last-P slice of H̃_x│  │  all P slots of H̃_z           │  │
  │  │  → node_feat         │  │  → Z_next (B,P,C_mac,64,64)   │  │
  │  │    (B,P,C_mac,64,64) │  │                                │  │
  │  └───────────┬──────────┘  └─────────┬──────────────────────┘  │
  └─────────────┐│────────────────────────│────────────────────────┘
                ││                        │
                ││             ┌──────────▼────────────────────────┐
                ││             │  Scheduled Sampling (training)    │
                ││             │  ss_prob  → use macro_gt (GT)     │
                ││             │  1−ss_prob → use Z_next (pred)    │
                ││             │  → Z_guide for next rollout step  │
                ││             └───────────────────────────────────┘
                ││
                ││  past context update (no_grad):
                ││  MacroEncoder(pred_imgs) → new_mac
                ││  past_feat = cat([past_feat[:,P:], new_mac], dim=1)
                ││
                ▼▼
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 STEP 3 — Decode  (applied to each of the 12 predicted frames)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  node_feat (B·P, C_mac, 64,64)   Z_guide_flat (B·P, C_mac, 64,64)
        │                                  │
        ▼  ImageDecoder                    │ (FiLM conditioning)
        │  ConvTranspose2d(C_mac→C//2, s=2)│
        │  MacroFiLM ◄─────────────────────┘   GAP(Z_guide)→scale+shift
        │  ConvTranspose2d(C//2→C//4, s=2) │
        │  MacroFiLM ◄─────────────────────┘   GAP(Z_guide)→scale+shift
        │  Conv2d(C//4→1)
        ▼
  pred_images (B, T_pred, 1, 256, 256)

        node_feat (B·P, C_mac, 64,64)
        │
        ▼  ScalarHead
        │  GlobalAvgPool → (B·P, C_mac)
        │  Linear(C_mac→C_mac*2) → GELU → Linear(C_mac*2→2)
        ▼
  pred_latlon (B, T_pred, 2)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 OUTPUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  pred_images  (B, 12, 1, 256, 256)   — predicted IR images
  pred_latlon  (B, 12, 2)             — predicted (lat, lon) per step
  macro_pred   (B, 12, C_mac, 64,64)  — Ẑ_next stacked (for L_mac loss)
```

### Module Summary

| Module | Input | Output | Trainable |
|--------|-------|--------|-----------|
| `MacroEncoder` | `(B·T, 1, 256, 256)` + latlon | `(B·T, C_mac, 64, 64)` | **Frozen** (pre-trained) |
| `NeSTCore.proj_x/z` | `(B·HW, T, C_mac)` | `(B·HW, T, d)` | Yes |
| `CrossScaleBlock ×4` | `H_x (BHW,T,d)`, `H_z (BHW,P,d)` | same shapes, updated | Yes |
| `NeSTCore.proj_node` | `H̃_x last-P` | `(B,P,C_mac,64,64)` node_feat | Yes |
| `NeSTCore.proj_mac` | `H̃_z` | `(B,P,C_mac,64,64)` Z_next | Yes |
| `ImageDecoder` | node_feat + Z_guide (FiLM) | `(B·P,1,256,256)` | Yes |
| `ScalarHead` | node_feat (GAP) | `(B·P, 2)` lat/lon | Yes |

### MacroEncoder (detail)

```
(B, 1, 256, 256)   (B, 2) lat/lon
       │                  │
       ▼  Conv2d(1→C//2, k=3, stride=2, pad=1)
       ▼  GELU
       ▼  LatLonFiLM: γ,β = MLP(lat/lon); feat = (1+γ)·feat + β
       │                                           (B, C//2, 128, 128)
       ▼  Conv2d(C//2→C_mac, k=3, stride=2, pad=1)
       ▼  GELU
       ▼  LatLonFiLM: γ,β = MLP(lat/lon); feat = (1+γ)·feat + β
       │                                           (B, C_mac, 64, 64)
```

Weight init: γ≈0, β≈0 at construction → FiLM starts as identity.

### CrossScaleBlock (detail)

```
H_x (B·HW, T_in, d)    H_z (B·HW, P, d)
     │                       │
     ├──LN──┐           ┌──LN──┤
     │      ▼           ▼      │
     │   CrossAttn(Q=H_x, K=H_z, V=H_z)   ← Top-Down: macro→node
     │      │
     H_x + td_out  →  H̃_x
     │
     ├──LN──┐           ┌──LN──┤
     │      ▼           ▼      │
     │   CrossAttn(Q=H_z, K=H̃_x, V=H̃_x)  ← Bottom-Up: node→macro
     │      │
     H_z + bu_out  →  H̃_z
     │                  │
     FFN(H̃_x)         FFN(H̃_z)
     │                  │
  H_x_out            H_z_out
```

---

## NeST Analogy

| NeST (traffic) | This model |
|----------------|------------|
| N sensor nodes | 64 × 64 = 4 096 node token positions (per frame) |
| M = 0.2N region centroids | same 64 × 64 positions — macro tokens share spatial grid |
| Affinity-based spectral clustering | Learned via MacroEncoder conv + LatLonFiLM |
| Cross-scale cross-attention | CrossScaleBlock: bidirectional Top-Down / Bottom-Up attention |
| Boundary decoder (zero cold-start) | Z_guide = zeros at rollout step 0 |
| Scheduled sampling | ss_prob: per-batch Bernoulli, annealed 0 → ss_max |

---

## Training Modes

### `joint` (default)

End-to-end training of all components simultaneously.

```
L = λ_img·MSE(pred_img, tgt_img)
  + λ_ll ·MSE(pred_latlon, tgt_latlon)
  + λ_mac·MSE(macro_pred, macro_gt)    ← macro_gt = encoder(tgt_img)
  + λ_grad·gradient_loss(pred_img, tgt_img)
  + λ_fft ·fft_magnitude_loss(pred_img, tgt_img)
```

### `twostage`

**Stage 1**: train `MacroEncoder` + `MacroTransformer` only, with macro self-supervised loss (`λ_mac` only). This pre-trains a meaningful macro representation before the image decoder is involved.

**Stage 2**: freeze `MacroEncoder`, train `MacroTransformer + ImageDecoder + ScalarHead` with full loss.

---

## Loss Terms

| Term | Formula | Default weight |
|------|---------|----------------|
| `L_img` | `MSE(pred_img, tgt_img)` | `λ_img = 1.0` |
| `L_ll` | `MSE(pred_latlon, tgt_latlon)` | `λ_ll = 1.0` |
| `L_mac` | `MSE(macro_pred, macro_gt)` | `λ_mac = 0.1` |
| `L_grad` | `MSE(∂x pred, ∂x gt) + MSE(∂y pred, ∂y gt)` | `λ_grad = 1.0` |
| `L_fft` | `MSE(\|FFT(pred)\|, \|FFT(gt)\|)` | `λ_fft = 0.1` |

`L_grad` and `L_fft` counteract MSE's tendency to produce blurry predictions.

---

## Normalisation

| Variable | Formula |
|----------|---------|
| Image (brightness temp.) | `(x − 270.0) / 25.0` |
| Latitude | `(lat − 20.3) / 10.6` |
| Longitude | `(lon − 143.0) / 17.3` |
| Pressure | `(p − 975.0) / 20.0` |
| Wind speed | `(w − 35.0) / 25.0` |

All-zero frames (≈ 4.76 % of total, indicating missing satellite data) are detected at dataset build time. Any sliding window containing such a frame is discarded.

---

## Hyperparameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--mode` | `joint` | Training mode: `joint` or `twostage` |
| `--epochs` | 60 | Total training epochs (all stages combined for twostage) |
| `--batch-size` | 4 | Batch size |
| `--lr` | 3e-4 | Learning rate (stage-2 / joint) |
| `--c-mac` | 32 | Macro token channel count (controls macro feature richness) |
| `--d-model` | 128 | Transformer hidden dimension |
| `--n-heads` | 4 | Transformer attention heads |
| `--n-enc` | 3 | Transformer encoder layers |
| `--n-dec` | 3 | Transformer decoder layers |
| `--dropout` | 0.0 | Dropout rate |
| `--ss-max` | 0.5 | Max scheduled sampling probability |
| `--lam-img` | 1.0 | Image MSE weight |
| `--lam-ll` | 1.0 | Lat/lon MSE weight |
| `--lam-mac` | 0.1 | Macro reconstruction weight |
| `--lam-grad` | 1.0 | Gradient loss weight |
| `--lam-fft` | 0.1 | FFT magnitude loss weight |
| `--save-every` | 10 | Save periodic checkpoint every N epochs |
| `--stage1-epochs` | 20 | Stage-1 epochs (twostage only) |
| `--stage1-lr` | 1e-3 | Stage-1 learning rate (twostage only) |

---

## Checkpoints & Logs

```
models/checkpoints/NeST/
  nest_{mode}_best.pt          ← best validation loss
  nest_{mode}_ep{N}.pt         ← periodic saves (every --save-every epochs)
  nest_twostage_stage1.pt      ← end of stage-1 (twostage only)

logs/NeST/
  nest_{mode}_{timestamp}.log  ← per-epoch table with all loss components
```

---

## Usage

```bash
# Joint training (default)
python models/NeST/train.py

# Two-stage training
python models/NeST/train.py --mode twostage --stage1-epochs 20

# Larger macro tokens + deeper transformer
python models/NeST/train.py --c-mac 64 --d-model 256 --n-enc 4 --n-dec 4

# Eval only
python models/NeST/train.py --eval-only --mode joint
```
