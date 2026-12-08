"""ATMD objective used to train the paper's TGSMNet-S student."""

import torch
import torch.nn as nn
import torch.nn.functional as F

class ConditionalCorrectionLoss(nn.Module):
    """Asymmetric Temporal Modulation Distillation (ATMD).

    This implementation combines the student ground-truth objective with
    teacher-relative S4/S8 modulation constraints and the prediction-level
    background constraint described in the paper and supplement.
    """

    def __init__(self, base_criterion, alpha=1.0, beta_fg=2.0, beta_bg=4.0,
                 gamma=1.0, mask_downsample='nearest',
                 mod_fg_mode='directional', mod_bg_mode='directional'):
        super().__init__()
        valid_modes = {'directional', 'symmetric', 'off'}
        if mask_downsample not in {'nearest', 'max_pool'}:
            raise ValueError(f"Unsupported mask_downsample: {mask_downsample}")
        if mod_fg_mode not in valid_modes:
            raise ValueError(f"Unsupported foreground modulation mode: {mod_fg_mode}")
        if mod_bg_mode not in valid_modes:
            raise ValueError(f"Unsupported background modulation mode: {mod_bg_mode}")
        self.base_criterion = base_criterion
        self.alpha = alpha
        self.beta_fg = beta_fg
        self.beta_bg = beta_bg
        self.gamma = gamma
        self.mask_downsample = mask_downsample
        self.mod_fg_mode = mod_fg_mode
        self.mod_bg_mode = mod_bg_mode
        self.last_mod_stats = {}

    def _resize_fg_mask(self, fg_mask, output_size):
        if self.mask_downsample == 'max_pool':
            return F.adaptive_max_pool2d(fg_mask, output_size=output_size)
        return F.interpolate(fg_mask, size=output_size, mode='nearest')

    @staticmethod
    def _modulation_gate(student, teacher, region, mode, foreground):
        """Select foreground deficits or background excesses for ATMD."""
        if mode == 'off':
            return torch.zeros_like(region)
        if mode == 'symmetric':
            return region
        violation = student < teacher if foreground else student > teacher
        return violation.to(region.dtype) * region

    @staticmethod
    def _active_ratio(gate, region):
        return gate.sum() / region.sum().clamp_min(1.0)

    def forward(self, s_logits, t_logits, targets, s_mods=None, t_mods=None):
        # Paper L_student^GT: supervised Dice-focal loss.
        loss_gt = self.base_criterion(s_logits, targets)

        # Probabilities and foreground/background masks used by ATMD.
        s_prob = torch.sigmoid(s_logits)
        with torch.no_grad():
            t_prob = torch.sigmoid(t_logits).detach()
            fg_mask = (targets > 0.5).float()
            bg_mask = 1.0 - fg_mask
            num_total = targets.numel()
            
            # Paper modulation foreground weight lambda_fg.
            fg_scale = 500.0 
            
            # Paper prediction-level inner scale eta_bg.
            bg_scale = 20.0  

        # =========================================================
        # 2. Conditional Logits Loss
        # =========================================================
        
        # Prediction-level foreground correction is disabled in ATMD (beta_fg=0).
        mask_boost = (s_prob < t_prob).float() * fg_mask
        loss_fg = (mask_boost * (s_prob - t_prob).pow(2)).sum() / num_total * fg_scale

        # Paper L_pred: penalize student background probabilities above teacher.
        mask_suppress = (s_prob > t_prob).float() * bg_mask
        loss_bg = (mask_suppress * (s_prob - t_prob).pow(2)).sum() / num_total * bg_scale

        loss_soft = self.beta_fg * loss_fg + self.beta_bg * loss_bg

        # =========================================================
        # 3. Conditional Feature Loss
        # =========================================================
        loss_mod = torch.tensor(0., device=s_logits.device)
        mod_stats = {}
        
        if s_mods is not None and t_mods is not None:
            if not isinstance(s_mods, list): s_mods = [s_mods]
            if not isinstance(t_mods, list): t_mods = [t_mods]
            
            for stage, (sm, tm) in zip(('s4', 's8'), zip(s_mods, t_mods)):
                curr_fg = self._resize_fg_mask(fg_mask, sm.shape[-2:])
                curr_bg = 1.0 - curr_fg
                curr_fg_exp = curr_fg.expand_as(sm)
                curr_bg_exp = curr_bg.expand_as(sm)
                curr_total = sm.numel()

                # Paper L_mod,fg^(k): penalize student coefficient deficits.
                mask_feat_boost = self._modulation_gate(
                    sm, tm, curr_fg_exp, self.mod_fg_mode, foreground=True
                )
                l_att_fg = (mask_feat_boost * (sm - tm).pow(2)).sum() / curr_total * fg_scale

                mask_feat_suppress = self._modulation_gate(
                    sm, tm, curr_bg_exp, self.mod_bg_mode, foreground=False
                )
                # Paper L_mod,bg^(k): penalize student coefficient excesses.
                l_att_bg = (mask_feat_suppress * (sm - tm).pow(2)).sum() / curr_total * 10.0

                mod_stats[f'{stage}_fg_loss'] = l_att_fg.detach()
                mod_stats[f'{stage}_bg_loss'] = l_att_bg.detach()
                mod_stats[f'{stage}_fg_active_ratio'] = self._active_ratio(
                    mask_feat_boost, curr_fg_exp
                ).detach()
                mod_stats[f'{stage}_bg_active_ratio'] = self._active_ratio(
                    mask_feat_suppress, curr_bg_exp
                ).detach()
                loss_mod += (l_att_fg + l_att_bg)

        self.last_mod_stats = mod_stats
        total_loss = self.alpha * loss_gt + loss_soft + self.gamma * loss_mod
        
        return total_loss, loss_gt, loss_soft, loss_mod
