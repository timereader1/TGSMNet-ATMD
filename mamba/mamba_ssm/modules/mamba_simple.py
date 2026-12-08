# mamba.py
# Copyright (c) 2023, Tri Dao, Albert Gu.
# Modified for: (1) bidirectional temporal, (2) bidirectional spatial scan,
# (3) NEW: causal temporal mode for online student (supports step/cache).

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange, repeat

try:
    from causal_conv1d import causal_conv1d_update
except ImportError:
    causal_conv1d_update = None

try:
    from mamba_ssm.ops.selective_scan_interface import (
        mamba_inner_fn_no_out_proj,
    )
except ImportError:
    mamba_inner_fn_no_out_proj = None

try:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update
except ImportError:
    selective_state_update = None

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class Mamba(nn.Module):
    """
    Supports:
      - bimamba_type="temporal"        : bidirectional temporal (teacher, offline)
      - bimamba_type="space"           : bidirectional spatial scan (teacher/offline)
      - bimamba_type="temporal_causal" : NEW single-direction causal temporal (student, online)

    Interface is kept:
      - forward(hidden_states, inference_params=None) -> (B, L, D)
      - step(hidden_states, conv_state, ssm_state) -> (B, 1, D), conv_state, ssm_state
      - allocate_inference_cache(batch_size, max_seqlen, dtype=None) -> conv_state, ssm_state
    """

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,
        layer_idx=None,
        device=None,
        dtype=None,
        bimamba_type="temporal",   # "temporal" | "space" | "temporal_causal"
        nframes=5,
        seg_num=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx

        self.bimamba_type = bimamba_type
        self.nframes = nframes
        self.seg_num = seg_num if seg_num is not None else nframes

        # shared input proj
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.activation = "silu"
        self.act = nn.SiLU()

        def init_dt_proj(proj_layer: nn.Linear):
            dt_init_std = self.dt_rank**-0.5 * dt_scale
            if dt_init == "constant":
                nn.init.constant_(proj_layer.weight, dt_init_std)
            elif dt_init == "random":
                nn.init.uniform_(proj_layer.weight, -dt_init_std, dt_init_std)
            else:
                raise NotImplementedError

            dt = torch.exp(
                torch.rand(self.d_inner, **factory_kwargs)
                * (math.log(dt_max) - math.log(dt_min))
                + math.log(dt_min)
            ).clamp(min=dt_init_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            with torch.no_grad():
                proj_layer.bias.copy_(inv_dt)
            proj_layer.bias._no_reinit = True

        # ========== TEMPORAL (BIDIRECTIONAL) ==========
        if self.bimamba_type == "temporal":
            # forward
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            init_dt_proj(self.dt_proj)
            A = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_log = nn.Parameter(torch.log(A))
            self.A_log._no_weight_decay = True
            self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D._no_weight_decay = True

            # backward
            self.conv1d_b = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            init_dt_proj(self.dt_proj_b)
            A_b = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_b_log = nn.Parameter(torch.log(A_b))
            self.A_b_log._no_weight_decay = True
            self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_b._no_weight_decay = True

        # ========== TEMPORAL (CAUSAL, NEW) ==========
        elif self.bimamba_type == "temporal_causal":
            self.conv1d = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            init_dt_proj(self.dt_proj)
            A = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_log = nn.Parameter(torch.log(A))
            self.A_log._no_weight_decay = True
            self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D._no_weight_decay = True

        # ========== SPACE (BIDIRECTIONAL) ==========
        elif self.bimamba_type == "space":
            self.conv1d_s = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_s = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj_s = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            init_dt_proj(self.dt_proj_s)
            A_s = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_s_log = nn.Parameter(torch.log(A_s))
            self.A_s_log._no_weight_decay = True
            self.D_s = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_s._no_weight_decay = True

            self.conv1d_s_b = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_s_b = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj_s_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            init_dt_proj(self.dt_proj_s_b)
            A_s_b = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_s_b_log = nn.Parameter(torch.log(A_s_b))
            self.A_s_b_log._no_weight_decay = True
            self.D_s_b = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_s_b._no_weight_decay = True
        else:
            raise ValueError(f"Unsupported bimamba_type={self.bimamba_type}")

        # shared output proj
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def _require_fast_kernels(self):
        if mamba_inner_fn_no_out_proj is None:
            raise RuntimeError(
                "mamba_inner_fn_no_out_proj is not available. "
                "Please ensure mamba_ssm is installed with required ops."
            )

    def forward(self, hidden_states, inference_params=None):
        """
        hidden_states: (B, L, D)
        Returns: (B, L, D)
        """
        self._require_fast_kernels()
        batch, seqlen, dim = hidden_states.shape

        # in_proj: (B,L,D) -> (B,2*d_inner,L) in conv-friendly layout via weight matmul
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        # ----- temporal bidirectional -----
        if self.bimamba_type == "temporal":
            A = -torch.exp(self.A_log.float())
            A_b = -torch.exp(self.A_b_log.float())

            out_f = mamba_inner_fn_no_out_proj(
                xz,
                self.conv1d.weight, self.conv1d.bias,
                self.x_proj.weight, self.dt_proj.weight,
                A, None, None, self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )
            out_b = mamba_inner_fn_no_out_proj(
                xz.flip([-1]),
                self.conv1d_b.weight, self.conv1d_b.bias,
                self.x_proj_b.weight, self.dt_proj_b.weight,
                A_b, None, None, self.D_b.float(),
                delta_bias=self.dt_proj_b.bias.float(),
                delta_softplus=True,
            )
            out_final = out_f + out_b.flip([-1])

        # ----- temporal causal (NEW) -----
        elif self.bimamba_type == "temporal_causal":
            A = -torch.exp(self.A_log.float())
            out_final = mamba_inner_fn_no_out_proj(
                xz,
                self.conv1d.weight, self.conv1d.bias,
                self.x_proj.weight, self.dt_proj.weight,
                A, None, None, self.D.float(),
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True,
            )

        # ----- space bidirectional -----
        elif self.bimamba_type == "space":
            A_s = -torch.exp(self.A_s_log.float())
            A_s_b = -torch.exp(self.A_s_b_log.float())

            L_spatial = xz.size(-1)
            
            # 1. 自动 Padding 以适配 seg_num
            # 确保序列长度 L 可以被 seg_num 整除，以便进行重排
            if L_spatial % self.seg_num != 0:
                target_L = ((L_spatial // self.seg_num) + 1) * self.seg_num
                pad_len = target_L - L_spatial
                # 使用序列最后一个像素进行填充
                last_pos = xz[:, :, -1:].repeat(1, 1, pad_len)
                xz_padded = torch.cat([xz, last_pos], dim=-1)
                padded_L = xz_padded.size(-1)
            else:
                xz_padded = xz
                padded_L = L_spatial
                pad_len = 0

            # 2. 交错重排 (Interleave)
            # 将序列切分为 seg_num 个块，并重新排列扫描顺序
            # 例如：L=100, seg_num=5 -> 每个 chunk 长度 20
            # 扫描顺序变为：块1的第1个, 块2的第1个... 块5的第1个; 块1的第2个...
            chunks = xz_padded.chunk(self.seg_num, dim=-1)           # list of (B, d, chunk_len)
            stacked = torch.stack(chunks, dim=-1)                    # (B, d, chunk_len, seg_num)
            xz_s = stacked.flatten(-2)                               # (B, d, L_padded)

            # 3. 双向 SSM 扫描
            # 正向扫描 (遵循重排后的交错顺序)
            out_s = mamba_inner_fn_no_out_proj(
                xz_s,
                self.conv1d_s.weight, self.conv1d_s.bias,
                self.x_proj_s.weight, self.dt_proj_s.weight,
                A_s, None, None, self.D_s.float(),
                delta_bias=self.dt_proj_s.bias.float(),
                delta_softplus=True,
            )
            # 反向扫描 (与正向完全相反)
            out_s_b = mamba_inner_fn_no_out_proj(
                xz_s.flip([-1]),
                self.conv1d_s_b.weight, self.conv1d_s_b.bias,
                self.x_proj_s_b.weight, self.dt_proj_s_b.weight,
                A_s_b, None, None, self.D_s_b.float(),
                delta_bias=self.dt_proj_s_b.bias.float(),
                delta_softplus=True,
            )
            combined = out_s + out_s_b.flip([-1])

            # 4. 还原顺序 (De-interleave)
            # 必须通过 reshape 和 permute 把顺序换回原始序列
            combined = combined.reshape(batch, self.d_inner, padded_L // self.seg_num, self.seg_num)
            combined = combined.permute(0, 1, 3, 2).flatten(-2)       # (B, d, padded_L)

            # 5. 去除 Padding
            out_final = combined[:, :, :L_spatial] if pad_len > 0 else combined

        else:
            raise NotImplementedError

        out = F.linear(rearrange(out_final, "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)
        return out

    def step(self, hidden_states, conv_state, ssm_state):
        """
        Online single-step update for causal temporal mode.

        hidden_states: (B, 1, D_model)
        conv_state: (B, d_inner, d_conv)
        ssm_state:  (B, d_inner, d_state)
        """
        if self.bimamba_type not in ("temporal_causal", "temporal"):
            raise NotImplementedError("step is only supported for temporal/temporal_causal modes.")

        dtype = hidden_states.dtype
        assert hidden_states.shape[1] == 1, "Only support decoding with 1 token at a time."

        # project to inner
        xz = self.in_proj(hidden_states.squeeze(1))  # (B, 2*d_inner)
        x, z = xz.chunk(2, dim=-1)                   # (B, d_inner)

        # conv step (depthwise causal conv)
        if causal_conv1d_update is None:
            conv_state.copy_(torch.roll(conv_state, shifts=-1, dims=-1))
            conv_state[:, :, -1] = x
            x_conv = torch.sum(conv_state * rearrange(self.conv1d.weight, "d 1 w -> d w"), dim=-1)
            if self.conv1d.bias is not None:
                x_conv = x_conv + self.conv1d.bias
            x_conv = self.act(x_conv).to(dtype=dtype)
        else:
            x_conv = causal_conv1d_update(
                x, conv_state,
                rearrange(self.conv1d.weight, "d 1 w -> d w"),
                self.conv1d.bias,
                self.activation,
            )
            x_conv = x_conv.to(dtype=dtype)

        # x_proj to dt, B, C
        x_db = self.x_proj(x_conv)
        dt, B_t, C_t = torch.split(x_db, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.linear(dt, self.dt_proj.weight)  # (B, d_inner)

        A = -torch.exp(self.A_log.float())      # (d_inner, d_state)

        # selective state update
        if selective_state_update is None:
            dt = F.softplus(dt + self.dt_proj.bias.to(dtype=dt.dtype))
            dA = torch.exp(torch.einsum("bd,dn->bdn", dt, A))
            dB = torch.einsum("bd,bn->bdn", dt, B_t)
            ssm_state.copy_(ssm_state * dA + rearrange(x_conv, "b d -> b d 1") * dB)
            y = torch.einsum("bdn,bn->bd", ssm_state.to(dtype), C_t)
            y = y + self.D.to(dtype) * x_conv
            y = y * self.act(z)
        else:
            y = selective_state_update(
                ssm_state, x_conv, dt, A, B_t, C_t, self.D, z=z,
                dt_bias=self.dt_proj.bias, dt_softplus=True
            )

        out = self.out_proj(y)
        return out.unsqueeze(1), conv_state, ssm_state

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        """
        Allocate cache for temporal online step. For spatial mode, returns (None, None).
        """
        if self.bimamba_type not in ("temporal", "temporal_causal"):
            return None, None

        device = self.out_proj.weight.device
        conv_dtype = self.out_proj.weight.dtype if dtype is None else dtype
        ssm_dtype = self.out_proj.weight.dtype if dtype is None else dtype

        conv_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_conv,
            device=device, dtype=conv_dtype
        )
        ssm_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_state,
            device=device, dtype=ssm_dtype
        )
        return conv_state, ssm_state

    def _get_states_from_cache(self, inference_params, batch_size, initialize_states=False):
        """
        Kept for compatibility; mainly used in AR decoding setups.
        """
        assert self.layer_idx is not None
        if self.layer_idx not in inference_params.key_value_memory_dict:
            conv_state = torch.zeros(
                batch_size, self.d_model * self.expand, self.d_conv,
                device=self.out_proj.weight.device,
                dtype=self.out_proj.weight.dtype,
            )
            ssm_state = torch.zeros(
                batch_size, self.d_model * self.expand, self.d_state,
                device=self.out_proj.weight.device,
                dtype=self.out_proj.weight.dtype,
            )
            inference_params.key_value_memory_dict[self.layer_idx] = (conv_state, ssm_state)
        else:
            conv_state, ssm_state = inference_params.key_value_memory_dict[self.layer_idx]

        if initialize_states:
            conv_state.zero_()
            ssm_state.zero_()
        return conv_state, ssm_state


class Block(nn.Module):
    def __init__(
        self,
        dim,
        mixer_cls,
        norm_cls=nn.LayerNorm,
        fused_add_norm=False,
        residual_in_fp32=False,
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection.
        Structure: (Add -> Norm -> Mixer), returning (hidden_states, residual).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)

        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(self.norm, (nn.LayerNorm, RMSNorm)), \
                "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
        self,
        hidden_states: Tensor,
        residual: Optional[Tensor] = None,
        inference_params=None,
    ):
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                hidden_states,
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )

        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
