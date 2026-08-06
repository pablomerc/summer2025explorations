"""Compact diffusion-style velocity-field UNet (fixed across all runs).

Default config at 64x64: base width 128, channel mults (1, 2, 2, 2)
(resolutions 64/32/16/8), 2 res blocks per stage, self-attention at 16x16 and
8x8, sinusoidal time embedding. ~35M parameters.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim, max_period=10000.0):
    """Sinusoidal embedding of continuous t in [0,1] (scaled by 1000)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) *
                      torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def norm(ch):
    return nn.GroupNorm(32 if ch % 32 == 0 else 8, ch)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, dropout=0.0):
        super().__init__()
        self.norm1 = norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = norm(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(F.silu(emb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch, head_dim=64):
        super().__init__()
        self.heads = max(ch // head_dim, 1)
        self.norm = norm(ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w)
        q, k, v = qkv.unbind(dim=1)
        out = F.scaled_dot_product_attention(
            q.transpose(-2, -1), k.transpose(-2, -1), v.transpose(-2, -1))
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, in_ch=1, base=128, ch_mults=(1, 2, 2, 4),
                 num_res_blocks=2, attn_resolutions=(16, 8), img_size=64,
                 dropout=0.0):
        super().__init__()
        time_dim = base * 4
        self.time_mlp = nn.Sequential(
            nn.Linear(base, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.base = base

        self.in_conv = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base]
        cur = base
        res = img_size
        self.down_blocks = nn.ModuleList()
        for level, mult in enumerate(ch_mults):
            out = base * mult
            for _ in range(num_res_blocks):
                block = nn.ModuleList([
                    ResBlock(cur, out, time_dim, dropout),
                    Attention(out) if res in attn_resolutions else nn.Identity()])
                self.down_blocks.append(block)
                cur = out
                chs.append(cur)
            if level < len(ch_mults) - 1:
                self.down_blocks.append(Downsample(cur))
                chs.append(cur)
                res //= 2

        self.mid1 = ResBlock(cur, cur, time_dim, dropout)
        self.mid_attn = Attention(cur)
        self.mid2 = ResBlock(cur, cur, time_dim, dropout)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(ch_mults))):
            out = base * mult
            for _ in range(num_res_blocks + 1):
                block = nn.ModuleList([
                    ResBlock(cur + chs.pop(), out, time_dim, dropout),
                    Attention(out) if res in attn_resolutions else nn.Identity()])
                self.up_blocks.append(block)
                cur = out
            if level > 0:
                self.up_blocks.append(Upsample(cur))
                res *= 2

        self.out_norm = norm(cur)
        self.out_conv = nn.Conv2d(cur, in_ch, 3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x, t):
        emb = self.time_mlp(timestep_embedding(t, self.base))
        h = self.in_conv(x)
        skips = [h]
        for block in self.down_blocks:
            if isinstance(block, Downsample):
                h = block(h)
            else:
                res_block, attn = block
                h = attn(res_block(h, emb))
            skips.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for block in self.up_blocks:
            if isinstance(block, Upsample):
                h = block(h)
            else:
                res_block, attn = block
                h = attn(res_block(torch.cat([h, skips.pop()], dim=1), emb))
        return self.out_conv(F.silu(self.out_norm(h)))


def build_unet(img_size=64, smoke=False):
    """The fixed architecture used by every run (smoke: tiny CPU-safe net)."""
    if smoke:
        return UNet(base=32, ch_mults=(1, 2), num_res_blocks=1,
                    attn_resolutions=(8,), img_size=img_size)
    return UNet(base=128, ch_mults=(1, 2, 2, 2), num_res_blocks=2,
                attn_resolutions=(16, 8), img_size=img_size)


if __name__ == "__main__":
    m = build_unet()
    n_params = sum(p.numel() for p in m.parameters())
    print(f"params: {n_params/1e6:.1f}M")
    x = torch.randn(2, 1, 64, 64)
    t = torch.rand(2)
    print("out:", m(x, t).shape)
