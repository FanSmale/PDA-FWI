import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, norm_func="bn", act_func="relu", gn_num_groups=32):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, stride=stride)]
        if norm_func == "bn":
            layers.append(nn.BatchNorm2d(out_channels))
        elif norm_func == "gn":
            layers.append(nn.GroupNorm(gn_num_groups, out_channels))
        else:
            raise ValueError(f"Unknown norm_func: {norm_func}")
        if act_func == "relu":
            layers.append(nn.ReLU(inplace=True))
        elif act_func == "gelu":
            layers.append(nn.GELU())
        else:
            raise ValueError(f"Unknown act_func: {act_func}")
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, norm_func="bn", act_func="relu", gn_num_groups=32):
        super().__init__()
        self.layers = nn.Sequential(
            ConvBlock(in_channels, out_channels, norm_func=norm_func, act_func=act_func, gn_num_groups=gn_num_groups),
            ConvBlock(out_channels, out_channels, norm_func=norm_func, act_func=act_func, gn_num_groups=gn_num_groups),
        )

    def forward(self, x):
        return self.layers(x)


class DoubleDownsample(nn.Module):
    def __init__(self, in_channels, out_channels, norm_func="bn", act_func="relu", gn_num_groups=32):
        super().__init__()
        self.layers = nn.Sequential(
            DoubleConv(in_channels, out_channels, norm_func=norm_func, act_func=act_func, gn_num_groups=gn_num_groups),
            nn.MaxPool2d(2, stride=2, ceil_mode=True),
        )

    def forward(self, x):
        return self.layers(x)


class DoubleUpsampleConvTranspose2d(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1, norm_func="bn", act_func="relu", gn_num_groups=32):
        super().__init__()
        self.layers = nn.Sequential(
            DoubleConv(in_channels, hidden_channels, norm_func=norm_func, act_func=act_func, gn_num_groups=gn_num_groups),
            nn.ConvTranspose2d(hidden_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding),
        )

    def forward(self, x):
        return self.layers(x)


class HSigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class HSwish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.sigmoid = HSigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, inp // reduction)
        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = HSwish()
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        _, _, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_w * a_h


class EnhanceNetTanh(nn.Module):
    def __init__(self, input_channels=1, output_channels=1, base_ch=16):
        super().__init__()
        channels = [base_ch * (2**i) for i in range(4)]

        self.conv1 = DoubleDownsample(input_channels, channels[0], act_func="gelu", norm_func="gn", gn_num_groups=8)
        self.coordatt_en_1 = CoordAtt(channels[0], channels[0])
        self.conv2 = DoubleDownsample(channels[0], channels[1], act_func="gelu", norm_func="gn", gn_num_groups=16)
        self.coordatt_en_2 = CoordAtt(channels[1], channels[1])
        self.conv3 = DoubleDownsample(channels[1], channels[2], act_func="gelu", norm_func="gn")
        self.coordatt_en_3 = CoordAtt(channels[2], channels[2])
        self.conv4 = DoubleDownsample(channels[2], channels[3], act_func="gelu", norm_func="gn")
        self.coordatt_en_4 = CoordAtt(channels[3], channels[3])

        self.bottleneck = DoubleConv(channels[3], channels[3], act_func="gelu", norm_func="gn", gn_num_groups=32)

        self.deconv1 = DoubleUpsampleConvTranspose2d(channels[3] * 2, channels[3] * 2, channels[2], act_func="gelu", norm_func="gn")
        self.coordatt_de_1 = CoordAtt(channels[2], channels[2])
        self.deconv2 = DoubleUpsampleConvTranspose2d(channels[2] * 2, channels[2] * 2, channels[1], act_func="gelu", norm_func="gn")
        self.coordatt_de_2 = CoordAtt(channels[1], channels[1])
        self.deconv3 = DoubleUpsampleConvTranspose2d(channels[1] * 2, channels[1] * 2, channels[0], act_func="gelu", norm_func="gn", gn_num_groups=16)
        self.coordatt_de_3 = CoordAtt(channels[0], channels[0])
        self.deconv4 = DoubleUpsampleConvTranspose2d(channels[0] * 2, channels[0] * 2, channels[0], act_func="gelu", norm_func="gn", gn_num_groups=8)
        self.coordatt_de_4 = CoordAtt(channels[0], channels[0])

        self.deconv_end = DoubleConv(channels[0], channels[0], act_func="gelu", norm_func="gn", gn_num_groups=8)
        self.conv_out = nn.Conv2d(channels[0], output_channels, kernel_size=1)
        self.final_act = nn.Tanh()

    def forward(self, x):
        _, _, height_in, width_in = x.shape
        pad_h = (80 - height_in + 1) // 2
        pad_w = (80 - width_in + 1) // 2
        x_padded = nn.functional.pad(x, (pad_w, 80 - width_in - pad_w, pad_h, 80 - height_in - pad_h), mode="reflect")

        e1 = self.coordatt_en_1(self.conv1(x_padded))
        e2 = self.coordatt_en_2(self.conv2(e1))
        e3 = self.coordatt_en_3(self.conv3(e2))
        e4 = self.coordatt_en_4(self.conv4(e3))
        bottleneck = self.bottleneck(e4)

        d1 = self.coordatt_de_1(self.deconv1(torch.cat([bottleneck, e4], dim=1)))
        d2 = self.coordatt_de_2(self.deconv2(torch.cat([d1, e3], dim=1)))
        d3 = self.coordatt_de_3(self.deconv3(torch.cat([d2, e2], dim=1)))
        d4 = self.coordatt_de_4(self.deconv4(torch.cat([d3, e1], dim=1)))

        out = self.final_act(self.conv_out(self.deconv_end(d4)))

        crop_h = (80 - height_in) // 2
        crop_w = (80 - width_in) // 2
        return out[:, :, crop_h : crop_h + height_in, crop_w : crop_w + width_in]


class EnhanceNetRobustWrapper(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        shape = x.shape
        x_flat = x.view(shape[0], -1)
        min_val = torch.quantile(x_flat, 0.02, dim=1, keepdim=True).view(shape[0], 1, 1, 1)
        max_val = torch.quantile(x_flat, 0.98, dim=1, keepdim=True).view(shape[0], 1, 1, 1)
        scale = max_val - min_val + 1e-8
        x_clamped = torch.clamp(x, min=min_val, max=max_val)
        x_norm = 2.0 * (x_clamped - min_val) / scale - 1.0
        pred_norm = self.model(x_norm)
        return (pred_norm + 1.0) / 2.0 * scale + min_val


def create_enhancenet() -> nn.Module:
    return EnhanceNetRobustWrapper(EnhanceNetTanh())
