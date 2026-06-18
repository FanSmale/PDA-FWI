# Source reference: https://www.kaggle.com/code/brendanartley/convnext-full-resolution-baseline
from types import MethodType

import torch
import torch.nn as nn

import timm
from monai.networks.blocks import SubpixelUpsample, UpSample
from timm.models.convnext import ConvNeXtBlock


class ConvBnAct2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, norm_layer=nn.Identity, act_layer=nn.ReLU):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.norm = norm_layer(out_channels) if norm_layer != nn.Identity else nn.Identity()
        self.act = act_layer(inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class SCSEModule2d(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.Tanh(),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
            nn.Sigmoid(),
        )
        self.sSE = nn.Sequential(nn.Conv2d(in_channels, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class Attention2d(nn.Module):
    def __init__(self, name, **params):
        super().__init__()
        if name is None:
            self.attention = nn.Identity(**params)
        elif name == "scse":
            self.attention = SCSEModule2d(**params)
        else:
            raise ValueError(f"Attention {name} not implemented")

    def forward(self, x):
        return self.attention(x)


class DecoderBlock2d(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, norm_layer=nn.Identity, attention_type=None, intermediate_conv=False, upsample_mode="deconv", scale_factor=2):
        super().__init__()
        if upsample_mode == "pixelshuffle":
            self.upsample = SubpixelUpsample(spatial_dims=2, in_channels=in_channels, scale_factor=scale_factor)
        else:
            self.upsample = UpSample(spatial_dims=2, in_channels=in_channels, out_channels=in_channels, scale_factor=scale_factor, mode=upsample_mode)

        if intermediate_conv:
            kernel_size = 3
            channels = skip_channels if skip_channels != 0 else in_channels
            self.intermediate_conv = nn.Sequential(
                ConvBnAct2d(channels, channels, kernel_size, kernel_size // 2),
                ConvBnAct2d(channels, channels, kernel_size, kernel_size // 2),
            )
        else:
            self.intermediate_conv = None

        self.attention1 = Attention2d(name=attention_type, in_channels=in_channels + skip_channels)
        self.conv1 = ConvBnAct2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, norm_layer=norm_layer)
        self.conv2 = ConvBnAct2d(out_channels, out_channels, kernel_size=3, padding=1, norm_layer=norm_layer)
        self.attention2 = Attention2d(name=attention_type, in_channels=out_channels)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if self.intermediate_conv is not None:
            if skip is not None:
                skip = self.intermediate_conv(skip)
            else:
                x = self.intermediate_conv(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
            x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        return x


class UnetDecoder2d(nn.Module):
    def __init__(self, encoder_channels, skip_channels=None, decoder_channels=(256, 128, 64, 32), scale_factors=(2, 2, 2, 2), norm_layer=nn.Identity, attention_type=None, intermediate_conv=False, upsample_mode="deconv"):
        super().__init__()
        if len(encoder_channels) == 4:
            decoder_channels = decoder_channels[1:]
        self.decoder_channels = decoder_channels

        if skip_channels is None:
            skip_channels = list(encoder_channels[1:]) + [0]

        in_channels = [encoder_channels[0]] + list(decoder_channels[:-1])
        self.blocks = nn.ModuleList()
        for index, (input_channels, skip_channels_i, decoder_channels_i) in enumerate(zip(in_channels, skip_channels, decoder_channels)):
            self.blocks.append(
                DecoderBlock2d(
                    input_channels,
                    skip_channels_i,
                    decoder_channels_i,
                    norm_layer=norm_layer,
                    attention_type=attention_type,
                    intermediate_conv=intermediate_conv,
                    upsample_mode=upsample_mode,
                    scale_factor=scale_factors[index],
                )
            )

    def forward(self, feats):
        results = [feats[0]]
        feats = feats[1:]
        for index, block in enumerate(self.blocks):
            skip = feats[index] if index < len(feats) else None
            results.append(block(results[-1], skip=skip))
        return results


class SegmentationHead2d(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=(2, 2), kernel_size=3, mode="nontrainable"):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        self.upsample = UpSample(spatial_dims=2, in_channels=out_channels, out_channels=out_channels, scale_factor=scale_factor, mode=mode)

    def forward(self, x):
        return self.upsample(self.conv(x))


def _convnext_block_forward(self, x):
    shortcut = x
    x = self.conv_dw(x)
    if self.use_conv_mlp:
        x = self.norm(x)
        x = self.mlp(x)
    else:
        x = self.norm(x)
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2).contiguous()
    if self.gamma is not None:
        x = x * self.gamma.reshape(1, -1, 1, 1)
    x = self.drop_path(x) + self.shortcut(shortcut)
    return x


class ConvNeXtFWI(nn.Module):
    """ConvNeXt encoder + U-Net decoder for seismic-to-velocity inversion."""

    def __init__(self, backbone: str = "convnext_small.fb_in22k_ft_in1k", pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, in_chans=5, pretrained=pretrained, features_only=True, drop_path_rate=0.0)
        encoder_channels = [info["num_chs"] for info in self.backbone.feature_info][::-1]
        self.decoder = UnetDecoder2d(encoder_channels=encoder_channels)
        self.seg_head = SegmentationHead2d(in_channels=self.decoder.decoder_channels[-1], out_channels=1, scale_factor=1)
        self._update_stem(backbone)
        self.replace_activations(self.backbone)
        self.replace_norms(self.backbone)
        self.replace_forwards(self.backbone)

    def _update_stem(self, backbone):
        if not backbone.startswith("convnext"):
            raise ValueError("Custom striding only implemented for convnext")
        self.backbone.stem_0.stride = (4, 1)
        self.backbone.stem_0.padding = (0, 2)
        with torch.no_grad():
            weight = self.backbone.stem_0.weight
            new_conv = nn.Conv2d(weight.shape[0], weight.shape[0], kernel_size=(4, 4), stride=(4, 1), padding=(0, 1))
            new_conv.weight.copy_(weight.repeat(1, (128 // weight.shape[1]) + 1, 1, 1)[:, : new_conv.weight.shape[1], :, :])
            new_conv.bias.copy_(self.backbone.stem_0.bias)
        self.backbone.stem_0 = nn.Sequential(nn.ReflectionPad2d((1, 1, 80, 80)), self.backbone.stem_0, new_conv)

    def replace_activations(self, module):
        for name, child in module.named_children():
            if isinstance(child, (nn.ReLU, nn.LeakyReLU, nn.Mish, nn.Sigmoid, nn.Tanh, nn.Softmax, nn.Hardtanh, nn.ELU, nn.SELU, nn.PReLU, nn.CELU, nn.GELU, nn.SiLU)):
                setattr(module, name, nn.GELU())
            else:
                self.replace_activations(child)

    def replace_norms(self, module):
        for name, child in module.named_children():
            num_features = None
            if isinstance(child, (nn.BatchNorm2d, nn.InstanceNorm2d)):
                num_features = child.num_features
            elif isinstance(child, nn.GroupNorm):
                num_features = child.num_channels
            elif isinstance(child, nn.LayerNorm):
                num_features = child.normalized_shape[0]
            if num_features is not None:
                setattr(module, name, nn.InstanceNorm2d(num_features, affine=True))
            else:
                self.replace_norms(child)

    def replace_forwards(self, module):
        for _, child in module.named_children():
            if isinstance(child, ConvNeXtBlock):
                child.forward = MethodType(_convnext_block_forward, child)
            else:
                self.replace_forwards(child)

    def _proc_flip(self, x_in):
        x_in = torch.flip(x_in, dims=[-3, -1])
        x = self.backbone(x_in)
        x = x[::-1]
        x = self.decoder(x)
        x_seg = self.seg_head(x[-1])
        x_seg = x_seg[..., 1:-1, 1:-1]
        x_seg = torch.flip(x_seg, dims=[-1])
        x_seg = x_seg * 1500 + 3000
        return x_seg

    def forward(self, batch):
        x_in = batch
        x = self.backbone(batch)
        x = x[::-1]
        x = self.decoder(x)
        x_seg = self.seg_head(x[-1])
        x_seg = x_seg[..., 1:-1, 1:-1]
        x_seg = x_seg * 1500 + 3000
        if self.training:
            return x_seg
        p1 = self._proc_flip(x_in)
        return torch.mean(torch.stack([x_seg, p1]), dim=0)
