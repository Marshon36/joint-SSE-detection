"""
Multi-station deep learning architectures for SSE detection (Phase 0 v2):
  1. GeodeticOnlyNet (Costantino et al., 2023/2024 inspired):
     - Raw + network-median-referenced (CME-suppressed) (E, N) per station
     - Multi-scale dilated TCN (d=1,2,4,8; full 60-day receptive field)
     - Station coordinate positional embedding + 2-layer Spatial Self-Attention
     - Temporal Self-Attention + Multi-Task Head (window logit + day-level slip-rate profile)
  2. JointSeismicGeodeticNet (Proposal Aim 1 v2):
     - Separate per-station Geodetic TCN & per-station Seismic TCN (spatially resolved tremor)
     - Station-and-Day-Aligned Gated Fusion at every (station i, day t)
     - 2-layer Spatial Self-Attention across fused stations + Temporal Self-Attention
     - Multi-Task Head (window logit + day-level slip-rate profile)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DilatedResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, dilation=1, dropout=0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.shortcut(x))


class SpatialTemporalHead(nn.Module):
    """Aggregates per-station temporal features (B, N, D, W) -> (window_logit, day_logits)."""

    def __init__(self, d_model=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.coord_proj = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.sta_attn1 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.sta_attn2 = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.sta_pool = nn.Linear(d_model, 1)

        self.temp_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_t = nn.LayerNorm(d_model)
        self.post_tcn = DilatedResBlock(d_model, d_model, kernel_size=5, dilation=2, dropout=dropout)

        # Dense day-level slip-rate localization head
        self.day_head = nn.Linear(d_model, 1)
        # Window-level SSE detection head
        self.win_pool = nn.Linear(d_model, 1)
        self.win_head = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, feat_sta, sta_coords):
        # feat_sta: (B, N, D, W)
        B, N, D, W = feat_sta.shape
        x = feat_sta.permute(0, 3, 1, 2)  # (B, W, N, D)
        pos = self.coord_proj(sta_coords)  # (N, D)
        x = x + pos[None, None, :, :]

        xf = x.reshape(B * W, N, D)
        a1, _ = self.sta_attn1(xf, xf, xf)
        xf = self.norm1(xf + a1)
        a2, _ = self.sta_attn2(xf, xf, xf)
        xf = self.norm2(xf + a2)

        w_sta = torch.softmax(self.sta_pool(xf), dim=1)
        seq = (xf * w_sta).sum(dim=1).reshape(B, W, D)  # (B, W, D)

        t_out, _ = self.temp_attn(seq, seq, seq)
        seq = self.norm_t(seq + t_out)
        seq = self.post_tcn(seq.permute(0, 2, 1)).permute(0, 2, 1)  # (B, W, D)

        day_logits = self.day_head(seq).squeeze(-1)  # (B, W)
        day_peak = day_logits.max(dim=1, keepdim=True).values  # (B, 1)

        w_t = torch.softmax(self.win_pool(seq), dim=1)
        h_attn = (seq * w_t).sum(dim=1)
        h_max = seq.max(dim=1).values
        win_logit = self.win_head(torch.cat([h_attn, h_max, day_peak], dim=-1)).squeeze(-1)
        return win_logit, day_logits


class GeodeticOnlyNet(nn.Module):
    def __init__(self, d_model=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.geo_tcn = nn.Sequential(
            DilatedResBlock(4, 32, kernel_size=5, dilation=1, dropout=dropout),
            DilatedResBlock(32, d_model, kernel_size=5, dilation=2, dropout=dropout),
            DilatedResBlock(d_model, d_model, kernel_size=5, dilation=4, dropout=dropout),
            DilatedResBlock(d_model, d_model, kernel_size=5, dilation=8, dropout=dropout),
        )
        self.st_head = SpatialTemporalHead(d_model=d_model, n_heads=n_heads, dropout=dropout)

    def forward(self, gnss, sta_coords, tremor_spatial=None):
        B, N, C, W = gnss.shape
        med = gnss.median(dim=1, keepdim=True).values
        x4 = torch.cat([gnss, gnss - med], dim=2)  # (B, N, 4, W)
        g = self.geo_tcn(x4.reshape(B * N, 4, W)).reshape(B, N, -1, W)
        return self.st_head(g, sta_coords)


class JointSeismicGeodeticNet(nn.Module):
    """
    Modality-Balanced Residual Joint Seismic-Geodetic Network (Wang et al., 2020, CVPR):
      - Keeps an explicit Geodetic-only backbone (initialized from or co-trained with
        auxiliary geodetic loss) so the geodetic branch never suffers gradient starvation
        on silent SSEs (p=0).
      - Fuses local geodetic features g(i, t) with local Gaussian-weighted tremor s(i, t)
        at every (station i, day t) via a zero-initialized residual fusion gate, outputting
        win_logit = geo_win_logit + delta_seis_logit.
    """

    def __init__(self, d_model=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.geo_tcn = nn.Sequential(
            DilatedResBlock(4, 32, kernel_size=5, dilation=1, dropout=dropout),
            DilatedResBlock(32, d_model, kernel_size=5, dilation=2, dropout=dropout),
            DilatedResBlock(d_model, d_model, kernel_size=5, dilation=4, dropout=dropout),
            DilatedResBlock(d_model, d_model, kernel_size=5, dilation=8, dropout=dropout),
        )
        self.geo_st_head = SpatialTemporalHead(d_model=d_model, n_heads=n_heads, dropout=dropout)

        self.seis_tcn = nn.Sequential(
            DilatedResBlock(3, 32, kernel_size=5, dilation=1, dropout=dropout),
            DilatedResBlock(32, d_model, kernel_size=5, dilation=2, dropout=dropout),
        )
        # Station-and-day aligned gated fusion
        self.gate = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.Sigmoid(),
        )
        self.fuse_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.joint_st_head = SpatialTemporalHead(d_model=d_model, n_heads=n_heads, dropout=dropout)
        # Learnable residual blend weight (starts balanced so geodetic backbone anchors p=0)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    def load_geodetic_backbone(self, geo_net: GeodeticOnlyNet):
        """Initialize the geodetic branch from a trained GeodeticOnlyNet."""
        self.geo_tcn.load_state_dict(geo_net.geo_tcn.state_dict())
        self.geo_st_head.load_state_dict(geo_net.st_head.state_dict())

    def forward(self, gnss, sta_coords, tremor_spatial):
        B, N, C, W = gnss.shape
        med = gnss.median(dim=1, keepdim=True).values
        x4 = torch.cat([gnss, gnss - med], dim=2)
        g = self.geo_tcn(x4.reshape(B * N, 4, W)).reshape(B, N, -1, W)  # (B, N, D, W)

        # Geodetic-only prediction (prevents modality laziness on silent SSEs)
        geo_win, geo_day = self.geo_st_head(g, sta_coords)

        # Seismic branch + station-and-day aligned gated fusion
        s = self.seis_tcn(tremor_spatial.reshape(B * N, 3, W)).reshape(B, N, -1, W)
        gp = g.permute(0, 1, 3, 2)
        sp = s.permute(0, 1, 3, 2)
        inter = torch.cat([gp, sp, gp * sp], dim=-1)
        fused = self.norm_f(gp + self.gate(inter) * self.fuse_mlp(inter))
        fused = fused.permute(0, 1, 3, 2)  # (B, N, D, W)

        j_win, j_day = self.joint_st_head(fused, sta_coords)
        win_logit = geo_win + self.res_scale * j_win
        day_logits = geo_day + self.res_scale * j_day
        return win_logit, day_logits, geo_win, geo_day
