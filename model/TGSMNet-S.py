"""TGSMNet-S streaming-student implementation.

Paper-to-code mapping:
    TGSMNet-S              -> Student_Dual_Mamba
    TGSM-S at S4/S8        -> MambaTemporalNeck
    recurrent Mamba update -> MambaTemporalNeck.mamba / Student_Dual_Mamba.step
    projection g_s         -> modulator_proj
    spatial path rho_s     -> spatial_conv
    cached state h_{s,t}   -> inference_params['s4_cache'/'s8_cache']

The class names are retained for checkpoint compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

class InvertedResidual(nn.Module):
    """Lightweight inverted-residual encoder block used by TGSMNet-S."""

    def __init__(self, in_c, out_c, stride=1, expand_ratio=2):
        super().__init__()
        hidden_dim = int(round(in_c * expand_ratio))
        self.use_res_connect = (stride == 1 and in_c == out_c)

        layers = []
        if expand_ratio != 1:
            layers.append(nn.Sequential(
                nn.Conv2d(in_c, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ))
        layers.extend([
            nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ),
            nn.Sequential(
                nn.Conv2d(hidden_dim, out_c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_c)
            )
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        return self.conv(x)

class MambaTemporalNeck(nn.Module):
    """Paper TGSM-S stage: recurrent temporal update and spatial recalibration.

    ``forward`` evaluates a training clip causally. ``Student_Dual_Mamba.step``
    uses the same parameters with persistent states for streaming inference.
    """
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        
        # M_step in the paper; temporal_causal matches the streaming direction.
        self.mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="temporal_causal" 
        )
        
        # Projection g_s; channels contain raw [alpha_{s,t}; beta_{s,t}].
        self.modulator_proj = nn.Sequential(
            nn.Conv2d(dim, dim, 1), 
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim * 2, 1)
        )
        nn.init.zeros_(self.modulator_proj[-1].weight)
        nn.init.zeros_(self.modulator_proj[-1].bias)

        # Lightweight depthwise spatial path rho_s.
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU6(inplace=True)
        )

    def forward(self, x_seq):
        """Run the clip-training form of TGSM-S on [B, T, C, H, W]."""
        B, T, C, H, W = x_seq.shape
        # Fold spatial locations into the batch dimension; T is the sequence.
        x_in = x_seq.permute(0, 3, 4, 1, 2).contiguous().view(B*H*W, T, C)
        
        # LN(u_{s,t}) in the paper's recurrent update.
        x_in = self.norm(x_in)
        
        # Causal temporal scan over the training clip.
        x_mamba_seq = self.mamba(x_in) # [B*H*W, T, C]
        
        # Restore frame-wise feature maps [B*T, C, H, W].
        x_mamba_flat = x_mamba_seq.view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous().view(B*T, C, H, W)
        
        # Q_s = [alpha; beta], the ATMD transfer target.
        mod_params = self.modulator_proj(x_mamba_flat)
        scale, shift = mod_params.chunk(2, dim=1)
        scale = torch.tanh(scale)
        
        # rho_s(u) * (1 + tanh(alpha)) + beta, matching paper Eq. (TSFiLM).
        x_flat = x_seq.view(B*T, C, H, W)
        x_fused = self.spatial_conv(x_flat) * (1 + scale) + shift
        
        return x_fused.view(B, T, C, H, W), mod_params.view(B, T, -1, H, W)

class Student_Dual_Mamba(nn.Module):
    """TGSMNet-S, the lightweight streaming student in the paper."""

    def __init__(self, in_channels=1, num_classes=1, base_c=16):
        super().__init__()
        
        # Full-resolution, S2, and S4 encoder stages.
        self.enc0 = nn.Sequential(
            nn.Conv2d(in_channels, base_c, 3, 1, 1, bias=False),
            nn.BatchNorm2d(base_c), nn.ReLU6(inplace=True)
        )
        self.enc1 = InvertedResidual(base_c, base_c*2, stride=2)    # S2
        self.enc2 = InvertedResidual(base_c*2, base_c*4, stride=2)  # S4
        
        # Paper TGSM-S module at S4.
        self.neck_s4 = MambaTemporalNeck(dim=base_c*4)
        
        # S8 encoder stage and its paper TGSM-S module.
        self.enc3 = InvertedResidual(base_c*4, base_c*8, stride=2)
        self.neck_s8 = MambaTemporalNeck(dim=base_c*8)

        # Paper lightweight decoder: fuse S8 with S4, S2, and full resolution.
        self.up3 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec3 = nn.Sequential(nn.Conv2d(base_c*12, base_c*4, 1, bias=False), nn.BatchNorm2d(base_c*4), nn.ReLU6(inplace=True))
        
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec2 = nn.Sequential(nn.Conv2d(base_c*4 + base_c*2, base_c*2, 1, bias=False), nn.BatchNorm2d(base_c*2), nn.ReLU6(inplace=True))
        
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.dec1 = nn.Sequential(nn.Conv2d(base_c*2 + base_c, base_c, 1, bias=False), nn.BatchNorm2d(base_c), nn.ReLU6(inplace=True))
        
        self.head = nn.Conv2d(base_c, num_classes, 1)

    def forward(self, x, return_feats=False):
        """Clip-training path; optionally return S4/S8 ATMD coefficients."""
        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        
        # Encoder
        c1 = self.enc0(x_flat)
        c2 = self.enc1(c1)
        c3 = self.enc2(c2) # S4
        
        # S4 TGSM-S produces the modulated feature and Q_s^(4).
        c3_seq = c3.view(B, T, -1, H//4, W//4)
        c3_mod, mod_params_s4 = self.neck_s4(c3_seq)
        c3_mod_flat = c3_mod.view(B * T, -1, H//4, W//4)
        
        # S8 TGSM-S produces the modulated feature and Q_s^(8).
        c4 = self.enc3(c3_mod_flat) # S8
        c4_seq = c4.view(B, T, -1, H//8, W//8)
        c4_mod, mod_params_s8 = self.neck_s8(c4_seq)
        c4_mod_flat = c4_mod.view(B * T, -1, H//8, W//8)

        # Decoder
        d3 = self.dec3(torch.cat([self.up3(c4_mod_flat), c3_mod_flat], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), c2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), c1], dim=1))
        
        out = self.head(d1).view(B, T, 1, H, W)
        
        if return_feats:
            # Raw [alpha; beta] tensors are matched by ATMD during training.
            return out, [mod_params_s4, mod_params_s8]
        return out

    def _safe_mamba_step_chunked(self, neck_layer, x_in, cache_params, cache_key, decay=1.0):
        """Run M_step in chunks when the folded spatial batch is large."""
        # Prepare the paper state h_{s,t-1} (convolution and SSM caches).
        B_flat = x_in.shape[0]
        
        # Allocate a state at a scene start.
        if cache_key not in cache_params:
            cache_params[cache_key] = neck_layer.mamba.allocate_inference_cache(B_flat, 1)
            
        conv_state, ssm_state = cache_params[cache_key]
        
        # Reallocate when the spatial resolution changes.
        if conv_state.shape[0] != B_flat:
            conv_state, ssm_state = neck_layer.mamba.allocate_inference_cache(B_flat, 1)
        
        # Apply the inference-only state decay before the recurrent update.
        if decay != 1.0:
            dtype_orig = ssm_state.dtype
            ssm_state = (ssm_state * decay).to(dtype=dtype_orig).contiguous()

        # Chunking changes only execution granularity, not the TGSM-S update.
        CHUNK_LIMIT = 32768
        
        if B_flat <= CHUNK_LIMIT:
            # Direct recurrent update for a sufficiently small folded batch.
            x_out, conv_new, ssm_new = neck_layer.mamba.step(x_in, conv_state, ssm_state)
            cache_params[cache_key] = (conv_new, ssm_new)
        else:
            # Chunked recurrent update for large S4 feature maps.
            xs = x_in.split(CHUNK_LIMIT, dim=0)
            convs = conv_state.split(CHUNK_LIMIT, dim=0)
            ssms = ssm_state.split(CHUNK_LIMIT, dim=0)
            
            out_list = []
            conv_new_list = []
            ssm_new_list = []
            
            for x_c, c_c, s_c in zip(xs, convs, ssms):
                # Contiguous cache chunks are required by the fused kernel.
                x_c_out, c_c_new, s_c_new = neck_layer.mamba.step(
                    x_c, 
                    c_c.contiguous(), 
                    s_c.contiguous()
                )
                out_list.append(x_c_out)
                conv_new_list.append(c_c_new)
                ssm_new_list.append(s_c_new)
            
            # Reassemble z_{s,t} and the updated state h_{s,t}.
            x_out = torch.cat(out_list, dim=0)
            conv_new = torch.cat(conv_new_list, dim=0)
            ssm_new = torch.cat(ssm_new_list, dim=0)
            
            cache_params[cache_key] = (conv_new, ssm_new)
            
        return x_out

    def step(self, x_t, inference_params=None, decay_factor=0.98):
        """Run one paper-defined TGSMNet-S streaming inference step."""
        if inference_params is None: inference_params = {}
        
        # Current frame: [B, 1, C, H, W] -> [B, C, H, W].
        x_curr = x_t.squeeze(1) 
        B, C_in, H, W = x_curr.shape
        
        # Encoder
        c1 = self.enc0(x_curr)
        c2 = self.enc1(c1)
        c3 = self.enc2(c2) 
        
        # TGSM-S streaming update at S4; the cache is h_{s,t} in the paper.
        H4, W4 = H//4, W//4
        # Fold S4 spatial locations into the recurrent batch dimension.
        c3_in_raw = c3.permute(0, 2, 3, 1).contiguous().view(-1, 1, int(c3.shape[1]))
        c3_in = self.neck_s4.norm(c3_in_raw)
        
        # M_step(LN(u_{4,t}), h_{4,t-1}) -> (z_{4,t}, h_{4,t}).
        c3_mamba = self._safe_mamba_step_chunked(
            self.neck_s4, c3_in, inference_params, 's4_cache', decay=decay_factor
        )
        
        # g_4(z_{4,t}) gives Q_s^(4) = [alpha_{4,t}; beta_{4,t}].
        c3_mamba_t = c3_mamba.view(B, H4, W4, -1).permute(0, 3, 1, 2)
        mod_s4 = self.neck_s4.modulator_proj(c3_mamba_t)
        scale4, shift4 = mod_s4.chunk(2, dim=1)
        c3_mod = self.neck_s4.spatial_conv(c3) * (1 + torch.tanh(scale4)) + shift4
        
        # Apply the same paper-defined recurrent update at S8.
        c4 = self.enc3(c3_mod)
        H8, W8 = H//8, W//8
        # Fold S8 spatial locations into the recurrent batch dimension.
        c4_in_raw = c4.permute(0, 2, 3, 1).contiguous().view(-1, 1, int(c4.shape[1]))
        c4_in = self.neck_s8.norm(c4_in_raw)
        
        c4_mamba = self._safe_mamba_step_chunked(
            self.neck_s8, c4_in, inference_params, 's8_cache', decay=decay_factor
        )
        
        c4_mamba_t = c4_mamba.view(B, H8, W8, -1).permute(0, 3, 1, 2)
        # g_8(z_{8,t}) gives Q_s^(8) = [alpha_{8,t}; beta_{8,t}].
        mod_s8 = self.neck_s8.modulator_proj(c4_mamba_t)
        scale8, shift8 = mod_s8.chunk(2, dim=1)
        c4_mod = self.neck_s8.spatial_conv(c4) * (1 + torch.tanh(scale8)) + shift8
        
        # Decoder
        d3 = self.dec3(torch.cat([self.up3(c4_mod), c3_mod], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), c2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), c1], dim=1))
        
        return self.head(d1).unsqueeze(1), inference_params
