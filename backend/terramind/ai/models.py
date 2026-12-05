"""Change-detection network architectures.

All models map a pair of co-registered images (B, C, H, W) x2 to change logits (B, 1, H, W).

* FCEF        - Fully-Convolutional Early Fusion (Daudt, Le Saux, Boulch, ICIP 2018).
* FCSiamDiff  - Fully-Convolutional Siamese with difference skip connections (same paper).
* BITLite     - a reduced Bitemporal Image Transformer (Chen, Qi, Shi, TGRS 2021): shared CNN backbone,
                semantic tokenizer, transformer encoder over tokens of both dates, transformer decoder
                back to pixels, absolute feature difference + prediction head. Scaled down for CPU training.

The implementations follow the published architectures; they are written from the papers, not copied.
Dropout layers exist so MC-dropout can be evaluated, but the default uncertainty method is a deep ensemble.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(cin: int, cout: int, n: int, p_drop: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(n):
        layers += [
            nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop),
        ]
    return nn.Sequential(*layers)


def _pad_to(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    dh, dw = ref.shape[-2] - x.shape[-2], ref.shape[-1] - x.shape[-1]
    if dh or dw:
        x = F.pad(x, (0, dw, 0, dh), mode="replicate")
    return x


class _Encoder(nn.Module):
    def __init__(self, cin: int, widths=(16, 32, 64, 128), p_drop: float = 0.2):
        super().__init__()
        self.blocks = nn.ModuleList()
        c = cin
        for i, w in enumerate(widths):
            self.blocks.append(_conv_block(c, w, 2 if i < 2 else 3, p_drop))
            c = w

    def forward(self, x):
        skips = []
        for b in self.blocks:
            x = b(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        return x, skips


class _Decoder(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128), skip_mult: int = 1, p_drop: float = 0.2):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        rev = list(widths)[::-1]
        c = rev[0]
        for i, w in enumerate(rev):
            self.ups.append(nn.ConvTranspose2d(c, c, 3, stride=2, padding=1, output_padding=1))
            nxt = rev[i + 1] if i + 1 < len(rev) else rev[-1]
            self.blocks.append(_conv_block(c + w * skip_mult, nxt, 2 if i >= len(rev) - 2 else 3, p_drop))
            c = nxt
        self.out_ch = c

    def forward(self, x, skips_rev):
        for up, blk, s in zip(self.ups, self.blocks, skips_rev):
            x = _pad_to(up(x), s)[..., : s.shape[-2], : s.shape[-1]]
            x = blk(torch.cat([x, s], 1))
        return x


class FCEF(nn.Module):
    def __init__(self, in_ch: int, p_drop: float = 0.2):
        super().__init__()
        self.enc = _Encoder(2 * in_ch, p_drop=p_drop)
        self.dec = _Decoder(p_drop=p_drop)
        self.head = nn.Conv2d(self.dec.out_ch, 1, 1)

    def forward(self, a, b):
        x, skips = self.enc(torch.cat([a, b], 1))
        return self.head(self.dec(x, skips[::-1]))


class FCSiamDiff(nn.Module):
    def __init__(self, in_ch: int, p_drop: float = 0.2):
        super().__init__()
        self.enc = _Encoder(in_ch, p_drop=p_drop)
        self.dec = _Decoder(p_drop=p_drop)
        self.head = nn.Conv2d(self.dec.out_ch, 1, 1)

    def forward(self, a, b):
        _, sa = self.enc(a)
        xb, sb = self.enc(b)
        skips = [torch.abs(x - y) for x, y in zip(sa, sb)]
        return self.head(self.dec(xb, skips[::-1]))


class _ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = (
            nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
            if stride != 1 or cin != cout
            else nn.Identity()
        )

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(y)) + self.sc(x))


class BITLite(nn.Module):
    """Reduced BIT: ResNet-style backbone (stride 4) -> semantic tokens (L per image) -> transformer."""

    def __init__(self, in_ch: int, dim: int = 32, tokens: int = 4, depth: int = 1, heads: int = 4, p_drop: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.l1 = _ResBlock(32, 32, 1)
        self.l2 = _ResBlock(32, 64, 2)
        self.l3 = _ResBlock(64, 64, 2)
        self.proj = nn.Conv2d(64, dim, 1)
        self.tok_att = nn.Conv2d(dim, tokens, 1)
        self.pos = nn.Parameter(torch.randn(1, 2 * tokens, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, p_drop, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, depth)
        dec_layer = nn.TransformerDecoderLayer(dim, heads, dim * 2, p_drop, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, depth)
        self.head = nn.Sequential(
            nn.Conv2d(dim + 32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop),
            nn.Conv2d(32, 1, 1),
        )
        self.tokens = tokens

    def _backbone(self, x):
        s = self.l1(self.stem(x))
        f = self.proj(self.l3(self.l2(s)))
        return f, s

    def _tokenize(self, f):
        b, c, h, w = f.shape
        att = torch.softmax(self.tok_att(f).flatten(2), dim=-1)  # B,L,HW
        return torch.einsum("blp,bcp->blc", att, f.flatten(2))  # B,L,C

    def forward(self, a, b):
        fa, sa = self._backbone(a)
        fb, sb = self._backbone(b)
        t = torch.cat([self._tokenize(fa), self._tokenize(fb)], 1) + self.pos
        t = self.encoder(t)
        ta, tb = t[:, : self.tokens], t[:, self.tokens :]
        B, C, H, W = fa.shape

        def refine(f, tk):
            q = f.flatten(2).transpose(1, 2)
            return self.decoder(q, tk).transpose(1, 2).reshape(B, C, H, W)

        d = torch.abs(refine(fa, ta) - refine(fb, tb))
        d = F.interpolate(d, size=a.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(torch.cat([d, torch.abs(sa - sb)], 1))


ARCHITECTURES = {"fc_ef": FCEF, "fc_siam_diff": FCSiamDiff, "bit_lite": BITLite}


def build_model(arch: str, in_ch: int) -> nn.Module:
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}; choose from {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[arch](in_ch)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
