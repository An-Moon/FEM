import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ==============================
# Patch FFT 频域特征提取
# ==============================

class PatchFrequencyExtractor(nn.Module):
    """
    输入: (B, 3, H, W)
    输出: (B, N_patch, F_dim)
    """

    def __init__(self, patch_size=16):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        P = self.patch_size

        assert H % P == 0 and W % P == 0

        # 转灰度
        x = x.mean(dim=1, keepdim=True)

        # unfold 成 patch
        x = x.unfold(2, P, P).unfold(3, P, P)
        # (B, 1, H/P, W/P, P, P)

        x = x.contiguous().view(B, 1, -1, P, P)
        # (B, 1, N_patch, P, P)

        B, _, N, _, _ = x.shape

        # FFT
        fft = torch.fft.fft2(x, norm='ortho')
        fft = torch.fft.fftshift(fft)
        mag = torch.log1p(torch.abs(fft))
        # Numerical safety (should be finite for normal inputs, but protect training)
        mag = torch.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
        mag = mag.clamp(min=0.0, max=20.0)

        # 计算频带统计
        freq_feat = self._extract_band_features(mag)

        return freq_feat  # (B, N, F_dim)

    def _extract_band_features(self, mag):
        """
        提取每个 patch 的频域统计特征
        """
        B, _, N, P, _ = mag.shape

        cy = P // 2
        cx = P // 2

        # 半径分带
        coords = torch.arange(P, device=mag.device, dtype=torch.float32)
        yy = coords.view(-1, 1)
        xx = coords.view(1, -1)
        radius = torch.sqrt((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)

        r_low = P * 0.15
        r_mid = P * 0.35

        low_mask = (radius <= r_low).float()
        mid_mask = ((radius > r_low) & (radius <= r_mid)).float()
        high_mask = (radius > r_mid).float()

        # 方向性特征（水平 / 垂直）
        y = torch.arange(P, device=mag.device).view(P, 1).expand(P, P)
        x = torch.arange(P, device=mag.device).view(1, P).expand(P, P)
        horizontal_mask = (torch.abs(y - cy) < P * 0.1).float()
        vertical_mask = (torch.abs(x - cx) < P * 0.1).float()

        def band_energy(mask):
            mask = mask.view(1,1,1,P,P)
            area = mask.sum()
            return (mag * mask).sum(dim=(-1,-2)) / (area + 1e-6)

        low = band_energy(low_mask)
        mid = band_energy(mid_mask)
        high = band_energy(high_mask)
        horiz = band_energy(horizontal_mask)
        vert = band_energy(vertical_mask)

        # Use log-ratio instead of raw ratio to avoid extreme values/gradients when low≈0
        ratio = torch.log((high + 1e-6) / (low + 1e-6))
        ratio = torch.nan_to_num(ratio, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=-20.0, max=20.0)

        # (B, 1, N) → (B, N)
        features = torch.cat([low, mid, high, ratio, horiz, vert], dim=1)
        features = features.permute(0, 2, 1)

        return features  # (B, N, 6)
    

# ==============================
# 轻量 Transformer 编码器
# ==============================

class LightweightTransformer(nn.Module):
    def __init__(self, dim=256, depth=2, heads=8):
        super().__init__()
        # Prefer pre-norm + no dropout for numerical stability in small/fresh modules
        try:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=dim*4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation='gelu',
            )
        except TypeError:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=dim*4,
                dropout=0.0,
                batch_first=True
            )
        self.encoder = nn.TransformerEncoder(encoder_layer, depth)

    def forward(self, x):
        return self.encoder(x)


# ==============================
# FEM 主模块
# ==============================

class FrequencyEncoderModule(nn.Module):
    def __init__(
        self,
        patch_size=16,
        embed_dim=256,
        depth=2,
        heads=8,
        num_attributes=4
    ):
        super().__init__()

        self.extractor = PatchFrequencyExtractor(patch_size)

        self.input_proj = nn.Linear(6, embed_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = None  # 可选位置编码

        self.transformer = LightweightTransformer(embed_dim, depth, heads)

        self.norm = nn.LayerNorm(embed_dim)

        # 属性预测头
        self.attr_head = nn.Linear(embed_dim, num_attributes)

    def reset_parameters(self):
        # Important: when loaded via HF `from_pretrained` with meta/low-mem paths,
        # newly-added parameters may end up uninitialized. Provide an explicit
        # reset to (re)initialize them to safe finite values.
        with torch.no_grad():
            nn.init.zeros_(self.cls_token)
        if hasattr(self.input_proj, "reset_parameters"):
            self.input_proj.reset_parameters()
        # TransformerEncoder/LayerNorm/Linear already implement reset_parameters
        if hasattr(self.transformer, "reset_parameters"):
            self.transformer.reset_parameters()
        else:
            self.transformer.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        if hasattr(self.norm, "reset_parameters"):
            self.norm.reset_parameters()
        if hasattr(self.attr_head, "reset_parameters"):
            self.attr_head.reset_parameters()

    def forward(self, x):

        # Patch 频域特征
        freq_patch_feat = self.extractor(x)  # (B, N, 6)

        # 投影到 embedding 维度
        tokens = self.input_proj(freq_patch_feat)
        # Stabilize scale before transformer (no new parameters)
        tokens = torch.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0)
        tokens = F.layer_norm(tokens, (tokens.shape[-1],), eps=1e-6)

        B, N, D = tokens.shape

        # 加 CLS token
        cls_token = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_token, tokens], dim=1)

        # Transformer 编码
        tokens = self.transformer(tokens)

        tokens = torch.nan_to_num(tokens, nan=0.0, posinf=0.0, neginf=0.0)
        tokens = self.norm(tokens)

        # 输出
        F_cls = tokens[:, 0]
        F_tokens = tokens[:, 1:]

        attr_logits = self.attr_head(F_cls)

        return {
            "F_tokens": F_tokens,
            "F_cls": F_cls,
            "attr_logits": attr_logits
        }