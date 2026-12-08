"""TGSMNet teacher implementation.

Paper-to-code mapping:
    TGSMNet              -> DST_MambaNet_Lite
    TGSM at S4/S8        -> ST_Gated_MambaBlock
    temporal/spatial Mamba -> temporal_mamba/spatial_mamba
    TSFiLM projection g_s  -> time_modulator
    IRFFN phi_s            -> Inverted_Residual_Conv_FFN

The class names are retained for checkpoint compatibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from mamba_ssm import Mamba

class BasicConvBlock(nn.Module):
    """Convolutional encoder/decoder block in the TGSMNet backbone."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Inverted_Residual_Conv_FFN(nn.Module):
    """Paper IRFFN: local depthwise refinement with the inner residual."""
    def __init__(self, dim, expansion=2):
        super().__init__()
        hidden_dim = int(dim * expansion)
        
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        return x + self.ffn(x)


class ST_Gated_MambaBlock(nn.Module):
    """Paper TGSM: temporal/spatial Mamba, TSFiLM, and IRFFN.

    The module is inserted at the S4 and S8 stages of TGSMNet. Its input and
    output correspond to F_s and F_s^out in the supplementary formulation.
    """
    def __init__(self, dim, n_frames, d_state=16, d_conv=4, expand=2, seg_num=None):
        super().__init__()
        self.dim = dim
        self.n_frames = n_frames
        self.norm = nn.LayerNorm(dim)

        self.local_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

        self.pre_temporal_adapter = nn.Conv2d(dim, dim, kernel_size=1)
        self.pre_spatial_adapter = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

        # M_temp: bidirectional temporal aggregation at each spatial location.
        self.temporal_mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="temporal",
            nframes=n_frames
        )
        # M_spa: within-frame spatial sequence modeling.
        self.spatial_mamba = Mamba(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            bimamba_type="space",
            nframes=n_frames
        )

        # TSFiLM projection g_s; channels contain raw [alpha_s; beta_s].
        self.time_modulator = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // 2, dim * 2, kernel_size=1)
        )
        nn.init.zeros_(self.time_modulator[-1].weight)
        nn.init.zeros_(self.time_modulator[-1].bias)

        # IRFFN implements F_s^ffn = F_s^mod + phi_s(F_s^mod).
        self.ffn = Inverted_Residual_Conv_FFN(dim, expansion=2)

        # LN and p_s in the outer TGSM residual path.
        self.fusion_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

        self.enable_vis = False
        self.vis_features = {}
        self.vis_prefix = "block"

    def set_vis(self, enable=True, prefix="block"):
        self.enable_vis = enable
        self.vis_prefix = prefix

    def clear_vis(self):
        self.vis_features = {}

    def _maybe_store(self, name, tensor):
        if self.enable_vis:
            key = f"{self.vis_prefix}.{name}"
            self.vis_features[key] = tensor.detach()

    def forward(self, x):
        # Input: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        x_flat = x.view(B*T, C, H, W)

        # Local preprocessing before the two paper-defined branches.
        x_local = self.local_conv(x_flat)
        x_shared = x_flat + x_local

        # Build the temporal and spatial branch inputs F_s^temp and F_s^spa.
        x_t_feat = self.pre_temporal_adapter(x_shared)
        x_s_feat = self.pre_spatial_adapter(x_shared)

        # Z_s^temp = M_temp(F_s^temp).
        x_t_in = x_t_feat.view(B, T, C, H, W).permute(0, 3, 4, 1, 2).contiguous().view(B * H * W, T, C)
        x_t_in = self.norm(x_t_in)
        x_t_out = self.temporal_mamba(x_t_in).view(B, H, W, T, C).permute(0, 3, 4, 1, 2).contiguous()
        self._maybe_store("temporal_mamba", x_t_out)

        # Z_s^spa = M_spa(F_s^spa).
        x_s_in = x_s_feat.permute(0, 2, 3, 1).contiguous().view(B * T, H * W, C)
        x_s_in = self.norm(x_s_in)
        x_s_out = self.spatial_mamba(x_s_in).view(B, T, H, W, C).permute(0, 1, 4, 2, 3).contiguous()
        self._maybe_store("spatial_mamba", x_s_out)

        # [alpha_s; beta_s] = g_s(Z_s^temp), followed by paper Eq. (TSFiLM).
        t_flat = x_t_out.view(B * T, C, H, W)
        s_flat = x_s_out.view(B * T, C, H, W)
        
        mod_params = self.time_modulator(t_flat)
        scale, shift = mod_params.chunk(2, dim=1)
        scale = torch.tanh(scale)
        
        x_fused_flat = s_flat * (1 + scale) + shift
        self._maybe_store("modulated", x_fused_flat.view(B, T, C, H, W))

        # Paper IRFFN inner-residual local refinement.
        x_fused_flat = self.ffn(x_fused_flat)
        self._maybe_store("ffn", x_fused_flat.view(B, T, C, H, W))

        # Paper outer TGSM residual: F_s^out = F_s + p_s(LN(F_s^ffn)).
        x_fused = x_fused_flat.view(B, T, C, H, W).permute(0, 1, 3, 4, 2)
        x_fused = self.fusion_norm(x_fused)
        x_out = self.out_proj(x_fused)
        x_out = x_out.permute(0, 1, 4, 2, 3)

        return x + x_out


class DST_MambaNet_Lite(nn.Module):
    """TGSMNet, the temporal-window teacher described in the paper."""

    def __init__(self, in_channels=1, num_classes=1, base_c=16, n_frames=12, seg_num=None):
        super().__init__()
        self.enc0 = BasicConvBlock(in_channels, base_c)
        self.pool0 = nn.MaxPool2d(2, 2)

        self.enc1 = BasicConvBlock(base_c, base_c * 2)
        self.pool1 = nn.MaxPool2d(2, 2)

        self.enc2 = BasicConvBlock(base_c * 2, base_c * 4)
        # Paper S4 TGSM module (one-quarter spatial resolution).
        self.st_block2 = ST_Gated_MambaBlock(base_c * 4, n_frames=n_frames, seg_num=seg_num)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.bottleneck_conv = BasicConvBlock(base_c * 4, base_c * 8)
        # Paper S8 TGSM module (one-eighth spatial resolution).
        self.bottleneck_mamba = ST_Gated_MambaBlock(base_c * 8, n_frames=n_frames, seg_num=seg_num)

        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up2 = BasicConvBlock(base_c * 8 + base_c * 4, base_c * 4)

        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up1 = BasicConvBlock(base_c * 4 + base_c * 2, base_c * 2)

        self.up0 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_up0 = BasicConvBlock(base_c * 2 + base_c, base_c)

        self.final = nn.Conv2d(base_c, num_classes, 1)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.LayerNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x_seq):
        # Input: [B, T, C, H, W]
        B, T, C, H, W = x_seq.shape
        x_flat = x_seq.view(B * T, C, H, W)

        e0 = self.enc0(x_flat)
        e1 = self.enc1(self.pool0(e0))
        e2 = self.enc2(self.pool1(e1))

        e2_5d = e2.view(B, T, -1, H // 4, W // 4)
        e2_5d = checkpoint.checkpoint(self.st_block2, e2_5d, use_reentrant=False)
        e2 = e2_5d.view(B * T, -1, H // 4, W // 4)

        b = self.bottleneck_conv(self.pool2(e2))

        b_5d = b.view(B, T, -1, H // 8, W // 8)
        b_5d = checkpoint.checkpoint(self.bottleneck_mamba, b_5d, use_reentrant=False)
        b = b_5d.view(B * T, -1, H // 8, W // 8)

        d2 = self.up2(b)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.conv_up2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.conv_up1(d1)

        d0 = self.up0(d1)
        d0 = torch.cat([d0, e0], dim=1)
        d0 = self.conv_up0(d0)

        out = self.final(d0)
        return out.view(B, T, 1, H, W)
