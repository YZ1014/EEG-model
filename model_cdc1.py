import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemporalCDC(nn.Module):
    """
    时序中心差分卷积 (Temporal Central Difference Convolution)
    针对 1D 时序信号 (实际上是用 Conv2d 处理 (B, C, 1, T))
    """

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False,
                 theta=0.7):
        super(TemporalCDC, self).__init__()
        # 这里的 kernel_size 输入是一个 tuple，例如 (1, 25)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        # x: (B, C, 1, T)

        # 1. 标准卷积结果 (Vanilla Convolution)
        out_normal = self.conv(x)

        if math.isclose(self.theta, 0):
            return out_normal

        # 2. 计算差分项 (CDC)
        # 公式: sum(w * (x_p - x_c)) = sum(w * x_p) - x_c * sum(w)
        # 也就是: out_normal - x_c * sum(w)

        # 获取卷积核权重和: sum(w)
        # self.conv.weight shape: (Out, In/Groups, 1, K)
        kernel_diff = self.conv.weight.sum(2).sum(2)  # Sum over spatial dims (which is 1xK here) -> (Out, In/Groups)
        kernel_diff = kernel_diff[:, :, None, None]  # Reshape to (Out, In/Groups, 1, 1) to match conv kernel format

        # 计算 x_c * sum(w)
        # 我们使用 1x1 卷积来实现 "输入 * 标量权重" 的操作
        # 注意：这里的输入 x 应该是中心像素。
        # 这是一个近似实现：我们不对输入 x 做移位，而是直接对原输入 x 做 1x1 卷积，
        # 但这要求输入 x 的时间维度和输出一致。由于有 padding，这通常是成立的。
        out_diff = out_normal - F.conv2d(input=x, weight=kernel_diff, stride=self.conv.stride, padding=0,
                                         groups=self.conv.groups)

        # 3. 加权融合
        return self.theta * out_diff + (1 - self.theta) * out_normal


class ECABlock(nn.Module):
    """ECA 通道注意力 (保持不变)"""

    def __init__(self, channels, k_size):
        super(ECABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        if x.dim() == 4:
            x = x.squeeze(2)
        y = self.avg_pool(x)
        y = y.permute(0, 2, 1)
        y = self.conv(y)
        y = self.sigmoid(y)
        y = y.permute(0, 2, 1)
        return x * y


class GTCABlock(nn.Module):
    """GTCA 通道注意力 (保持不变)"""

    def __init__(self, channels, time_length, reduction):
        super(GTCABlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Conv1d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w


class Model(nn.Module):
    def __init__(self,
                 classes=2,
                 sampleChannel=30,
                 sampleLength=384,
                 N1=24,
                 d=3,
                 branch_kernel_sizes=(25, 49, 97),  # 建议修改为奇数，便于定义中心点
                 use_eca=True,
                 eca_k_size=3,
                 use_gtca=True,
                 gtca_reduction=2,
                 cdc_theta=0.8):  # 新增 theta 参数
        super(Model, self).__init__()

        # 1) 空间融合 (保持标准卷积，提取空间特征)
        self.spatial_fusion = nn.Conv2d(1, N1, (sampleChannel, 1), bias=True)

        # 2) 多分支深度差分卷积 (CDC)
        # 将标准 Conv2d 替换为 TemporalCDC
        self.branches = nn.ModuleList()
        self.branch_kernel_sizes = list(branch_kernel_sizes)
        self.depth_multiplier = d

        for k in self.branch_kernel_sizes:
            pad = k // 2  # 保证输出时间长度不变
            # 使用 CDC 替换标准卷积
            conv = TemporalCDC(
                in_channels=N1,
                out_channels=N1 * d,
                kernel_size=(1, k),
                groups=N1,
                padding=(0, pad),
                bias=True,
                theta=cdc_theta  # 调节梯度信息的权重
            )
            self.branches.append(conv)

        self.total_channels = N1 * d * len(self.branch_kernel_sizes)
        self.activ = nn.ReLU()
        self.batchnorm = nn.BatchNorm2d(self.total_channels, track_running_stats=False)

        self.use_eca = use_eca
        if self.use_eca:
            self.eca = ECABlock(self.total_channels, k_size=eca_k_size)

        self.use_gtca = use_gtca
        if self.use_gtca:
            self.gtca = GTCABlock(
                self.total_channels,
                time_length=sampleLength,
                reduction=gtca_reduction
            )

        self.GAP = nn.AvgPool2d((1, sampleLength))
        self.fc = nn.Linear(self.total_channels, classes)
        self.softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        # x: (B, 1, C, T)
        x = self.spatial_fusion(x)

        # 并行计算多分支 CDC
        x = [conv(x) for conv in self.branches]
        x = torch.cat(x, dim=1)

        x = self.activ(x)
        x = self.batchnorm(x)

        if self.use_eca:
            x = self.eca(x)
            x = x.unsqueeze(2)

        if self.use_gtca:
            x = x.squeeze(2)
            x = self.gtca(x)
            x = x.unsqueeze(2)

        x = self.GAP(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        output = self.softmax(x)
        return output