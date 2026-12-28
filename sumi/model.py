"""Sumi-6: a conditional residual RRDB generator and a spectral PatchGAN."""
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def conv(a, b):
    return nn.Conv2d(a, b, 3, 1, 1)


class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(conv(64+i*32, 32 if i<4 else 64) for i in range(5))
        for layer in self.layers:
            nn.init.kaiming_normal_(layer.weight, a=.2)
            with torch.no_grad():
                layer.weight.mul_(.1)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        features = [x]
        for i in range(4):
            extra = F.leaky_relu(self.layers[i](torch.cat(features, 1)), .2)
            features.append(extra)
        return x + .2*self.layers[-1](torch.cat(features, 1))


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Sequential(*(DenseBlock() for _ in range(3)))

    def forward(self, x):
        return x + .2*self.dense(x)


class Sumi6(nn.Module):
    """Input N,3,H,W in [0,1]. Output N,3,4H,4W. No pretrained components."""
    def __init__(self):
        super().__init__()
        k = torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/4
        self.register_buffer("sobel", torch.stack((k,k.T))[:,None])
        self.color = conv(3, 64)
        self.guide = nn.Sequential(conv(2, 16), nn.LeakyReLU(.2), conv(16, 64))
        self.body = nn.Sequential(*(RRDB() for _ in range(6)))
        self.mix = conv(64, 64)
        self.head = nn.Sequential(conv(64, 4*48), nn.PixelShuffle(2), nn.LeakyReLU(.2),
                                  conv(48, 4*32), nn.PixelShuffle(2), nn.LeakyReLU(.2),
                                  conv(32, 3))
        nn.init.normal_(self.head[-1].weight, 0, .001)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        luma = x[:, :1]*.299 + x[:, 1:2]*.587 + x[:, 2:3]*.114
        edges = F.conv2d(F.pad(luma, (1,1,1,1), mode='replicate'), self.sobel)
        f = self.color(x-.5) + self.guide(edges)
        correction = self.head(f + self.mix(self.body(f)))
        return F.interpolate(x, scale_factor=4, mode="bilinear", align_corners=False) + correction


class Critic(nn.Module):
    """Patch discriminator. Used only in optional stage B."""
    def __init__(self):
        super().__init__()
        layers = []
        cin = 3
        for cout in [48, 96, 128, 192]:
            layers.append(nn.Sequential(spectral_norm(nn.Conv2d(cin,cout,4,2,1)),
                                        nn.LeakyReLU(.2)))
            cin = cout
        self.blocks = nn.ModuleList(layers)
        self.logits = spectral_norm(conv(cin, 1))

    def forward(self, x):
        feats=[]
        for layer in self.blocks:
            x=layer(x)
            feats.append(x)
        return self.logits(x), feats


def reconstruction(pred, ref):
    diff = pred.float() - ref.float()
    edge = diff.diff(dim=2).abs().mean() + diff.diff(dim=3).abs().mean()
    color = diff.mean(dim=(2,3)).abs().mean()
    return diff.abs().mean() + .22*edge + .08*color
