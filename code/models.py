"""Three change detectors of different families.

- FCEF: U-Net with early fusion (both dates stacked as channels).
- SiamDiff: shared-weight U-Net encoder, absolute feature differences as skips.
- BITLite: Siamese ResNet-18 + transformer on semantic tokens (in the spirit of BIT).

All take x1, x2 of shape (B, C, H, W) and return change logits (B, 1, H, W).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, cin, widths=(32, 64, 128, 256)):
        super().__init__()
        self.blocks = nn.ModuleList()
        c = cin
        for w in widths:
            self.blocks.append(conv_block(c, w))
            c = w
        self.mid = conv_block(widths[-1], widths[-1] * 2)

    def forward(self, x):
        skips = []
        for b in self.blocks:
            x = b(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        return skips, self.mid(x)


class Decoder(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        self.ups = nn.ModuleList()
        self.convs = nn.ModuleList()
        c = widths[-1] * 2
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.convs.append(conv_block(2 * w, w))
            c = w
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, skips, x):
        for up, conv, s in zip(self.ups, self.convs, reversed(skips)):
            x = up(x)
            x = conv(torch.cat([x, s], dim=1))
        return self.head(x)


class FCEF(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.enc = Encoder(2 * in_ch)
        self.dec = Decoder()

    def forward(self, x1, x2):
        skips, mid = self.enc(torch.cat([x1, x2], dim=1))
        return self.dec(skips, mid)


class SiamDiff(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.enc = Encoder(in_ch)
        self.dec = Decoder()

    def forward(self, x1, x2):
        s1, m1 = self.enc(x1)
        s2, m2 = self.enc(x2)
        return self.dec([torch.abs(a - b) for a, b in zip(s1, s2)], torch.abs(m1 - m2))


class BITLite(nn.Module):
    """Siamese ResNet-18 (to stride 8) + token transformer, BIT-style."""

    def __init__(self, in_ch, dim=64, n_tokens=4, heads=8, pretrained=False):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        conv1 = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        if pretrained:  # spread RGB filters over all input bands
            with torch.no_grad():
                w = r.conv1.weight.mean(dim=1, keepdim=True)
                conv1.weight.copy_(w.repeat(1, in_ch, 1, 1) * 3.0 / in_ch)
        self.stem = nn.Sequential(conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2 = r.layer1, r.layer2       # strides 4, 8
        self.proj = nn.Conv2d(128, dim, 1)
        self.token_attn = nn.Conv2d(dim, n_tokens, 1)
        self.pos = nn.Parameter(torch.randn(1, 2 * n_tokens, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(dim, heads, dim * 2, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, 1)
        dec_layer = nn.TransformerDecoderLayer(dim, heads, dim * 2, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, 1)
        self.head = nn.Sequential(conv_block(dim, 32), nn.Conv2d(32, 1, 1))
        self.n_tokens = n_tokens

    def features(self, x):
        return self.proj(self.layer2(self.layer1(self.stem(x))))

    def tokens(self, f):
        a = self.token_attn(f).flatten(2).softmax(dim=-1)          # B, L, HW
        return torch.einsum("blp,bcp->blc", a, f.flatten(2))       # B, L, C

    def refine(self, f, tok):
        B, C, H, W = f.shape
        q = f.flatten(2).transpose(1, 2)                            # B, HW, C
        return self.decoder(q, tok).transpose(1, 2).reshape(B, C, H, W)

    def forward(self, x1, x2):
        H, W = x1.shape[-2:]
        f1, f2 = self.features(x1), self.features(x2)
        t = torch.cat([self.tokens(f1), self.tokens(f2)], dim=1) + self.pos
        t = self.encoder(t)
        t1, t2 = t[:, :self.n_tokens], t[:, self.n_tokens:]
        d = torch.abs(self.refine(f1, t1) - self.refine(f2, t2))
        return F.interpolate(self.head(d), size=(H, W), mode="bilinear", align_corners=False)


class SSL4EOSiamDiff(nn.Module):
    """Siamese ResNet-50 encoder pretrained on SSL4EO-S12 (13 Sentinel-2 bands, MoCo),
    absolute feature differences at five scales, U-Net decoder. Expects reflectance/10000."""

    pad_to = 32

    def __init__(self, in_ch=13, pretrained=True):
        super().__init__()
        from torchgeo.models import ResNet50_Weights, resnet50
        self.enc = resnet50(weights=ResNet50_Weights.SENTINEL2_ALL_MOCO if pretrained else None,
                            in_chans=in_ch)
        chs = [64, 256, 512, 1024, 2048]
        outs = [64, 128, 256, 512]
        self.ups, self.convs = nn.ModuleList(), nn.ModuleList()
        c = chs[-1]
        for skip, o in zip(reversed(chs[:-1]), reversed(outs)):
            self.ups.append(nn.ConvTranspose2d(c, o, 2, stride=2))
            self.convs.append(conv_block(o + skip, o))
            c = o
        self.final_up = nn.ConvTranspose2d(c, 32, 2, stride=2)
        self.head = nn.Sequential(conv_block(32, 32), nn.Conv2d(32, 1, 1))

    def feats(self, x):
        return self.enc.forward_intermediates(x, intermediates_only=True)

    def forward(self, x1, x2):
        d = [torch.abs(a - b) for a, b in zip(self.feats(x1), self.feats(x2))]
        x = d[-1]
        for up, conv, s in zip(self.ups, self.convs, reversed(d[:-1])):
            x = conv(torch.cat([up(x), s], dim=1))
        return self.head(self.final_up(x))


def build(name: str, in_ch: int, pretrained: bool = False) -> nn.Module:
    if name == "fcef":
        return FCEF(in_ch)
    if name == "siamdiff":
        return SiamDiff(in_ch)
    if name == "bit":
        return BITLite(in_ch, pretrained=pretrained)
    if name == "ssl4eo":
        return SSL4EOSiamDiff(in_ch, pretrained=pretrained)
    raise ValueError(name)
