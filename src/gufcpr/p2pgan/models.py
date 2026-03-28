import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class DoubleConv(nn.Module):
    """(Conv1d => BN => ReLU) * 2 + optional Dropout"""

    def __init__(self, in_channels, out_channels, dropout_rate=0.0):
        super(DoubleConv, self).__init__()
        layers = [
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        ]
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.double_conv(x)


class UNetGenerator(nn.Module):
    def __init__(self):
        super(UNetGenerator, self).__init__()
        # 输入1通道 x0[batch, 1, 512]
        self.in_conv = DoubleConv(1, 32, dropout_rate=0.0)  # x1[batch, 32, 512]
        self.down1 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(32, 64, dropout_rate=0.0))  # x2[batch, 64, 256]
        self.down2 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(64, 128, dropout_rate=0.1))  # x3[batch, 128, 128]
        self.down3 = nn.Sequential(nn.MaxPool1d(2), DoubleConv(128, 256, dropout_rate=0.1))  # x4[batch, 256, 64]

        self.bottom = nn.Sequential(
            nn.MaxPool1d(2),
            DoubleConv(256, 512, dropout_rate=0.2),  #
            nn.Upsample(scale_factor=2, mode='nearest'),
        )  # x_bottom[batch, 512, 64]

        self.up1 = nn.Sequential(
            DoubleConv(512 + 256, 256),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Dropout(0.1)
        )  # u1[batch, 256, 128]

        self.up2 = nn.Sequential(
            DoubleConv(256 + 128, 128),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Dropout(0.1)
        )  # u2[batch, 128, 256]

        self.up3 = nn.Sequential(
            DoubleConv(128 + 64, 64),
            nn.Upsample(scale_factor=2, mode='nearest'),
        )  # u3[batch, 64, 512]

        self.up_4096_1 = nn.Sequential(
            nn.ConvTranspose1d(64+32, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True)
        )  # [batch, 32, 1024]

        self.up_4096_2 = nn.Sequential(
            nn.ConvTranspose1d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(inplace=True)
        )  # [batch, 16, 2048]

        self.up_4096_3 = nn.Sequential(
            nn.ConvTranspose1d(16, 1, kernel_size=4, stride=2, padding=1),
        )  # [batch, 1, 4096]

        self.final_activation = nn.LeakyReLU(0.2)

    def forward(self, x):
        x0 = x.unsqueeze(1)  # [batch, 1, 512]

        x1 = self.in_conv(x0)    # [batch, 32, 512]
        x2 = self.down1(x1)     # [batch, 64, 256]
        x3 = self.down2(x2)     # [batch, 128, 128]
        x4 = self.down3(x3)     # [batch, 256, 64]

        x_bottom = self.bottom(x4)  # [batch, 512, 64]

        u1 = self.up1(torch.cat([x_bottom, x4], dim=1))  # [batch, 256, 128]
        u2 = self.up2(torch.cat([u1, x3], dim=1))        # [batch, 128, 256]
        u3 = self.up3(torch.cat([u2, x2], dim=1))        # [batch, 64, 512]

        u4096_1 = self.up_4096_1(torch.cat([u3, x1], dim=1))   # [batch, 32, 1024]
        u4096_2 = self.up_4096_2(u4096_1)  # [batch, 16, 2048]
        u4096_3 = self.up_4096_3(u4096_2)  # [batch, 1, 4096]
        out = self.final_activation(u4096_3)  # [batch, 1, 4096]

        return out.squeeze(1)  # [batch, 4096]


# 判别器
class PatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # 多尺度特征分支
        self.branch1 = nn.Sequential(
            spectral_norm(nn.Conv1d(1, 64, 16, 8, 8)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv1d(64, 64, 3, 1, 1)),
            nn.InstanceNorm1d(64)
        )

        self.branch2 = nn.Sequential(
            spectral_norm(nn.Conv1d(1, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv1d(64, 64, 3, 1, 1)),
            nn.InstanceNorm1d(64)
        )

        # 动态权重参数
        self.feat_weights = nn.Parameter(torch.tensor([0.6, 0.4, 0.3]))  # 分支1/分支2/融合层权重

        # 融合层（含特征提取）
        # 输入形状[B,128,512]
        self.main = nn.Sequential(
            spectral_norm(nn.Conv1d(128, 256, 4, 2, 1)),    # [B,256,256]
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv1d(256, 256, 3, 1, 1)),    # 新增特征层，特征精炼
            nn.InstanceNorm1d(256),                         # [B,256,256]
            spectral_norm(nn.Conv1d(256, 1, 3, 1, 1))       # [B,256,256]
        )

    def forward(self, x, return_features=False):
        x = x.unsqueeze(1)
        features = []

        # 分支特征提取
        b1 = self.branch1(x)  # [B,64,512]
        features.append(b1.mean(dim=(2)))  # 全局平均池化->[B,64]

        b2 = self.branch2(x)  # [B,64,2048]
        features.append(F.adaptive_avg_pool1d(b2, 64).mean(dim=2))  # 压缩对齐->[B,64]

        # 特征融合
        fused = torch.cat([b1, F.interpolate(b2, b1.shape[2], mode='nearest')], dim=1)
        fused_feat = self.main[:-2](fused)  # 获取融合层特征 [B,256,256]
        features.append(fused_feat.mean(dim=(2)))  # [B,256]

        # 最终判别输出
        output = self.main[-2:](fused_feat)  # [B,1,256]

        if return_features:
            return output.squeeze(1), (features, [b1, b2, fused_feat])  # 返回统计特征和原始特征
        else:
            return output.squeeze(1)  # [B,256]

    def get_dynamic_weights(self):
        """动态权重计算（可训练参数+自适应调整）"""
        norm_weights = F.softmax(self.feat_weights, dim=0)
        return norm_weights * torch.tensor([1.2, 0.8, 1.0]).to(self.feat_weights.device)  # 人工引导系数
