import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemporalCDC(nn.Module):
    """时序中心差分卷积 (保持不变)"""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=False,
                 theta=0.7):
        super(TemporalCDC, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        out_normal = self.conv(x)
        if math.isclose(self.theta, 0):
            return out_normal
        kernel_diff = self.conv.weight.sum(2).sum(2)
        kernel_diff = kernel_diff[:, :, None, None]
        out_diff = out_normal - F.conv2d(input=x, weight=kernel_diff, stride=self.conv.stride, padding=0,
                                         groups=self.conv.groups)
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
                 sampleChannel=17,
                 sampleLength=384,
                 N1=24,
                 d=3,
                 # ========== 核心修改：单尺度卷积核（仅保留一个尺度，示例选25） ==========
                 branch_kernel_sizes=(25,),  # 消融实验可替换为 (49,) 或 (97,) 单独测试
                 use_eca=True,
                 eca_k_size=3,
                 use_gtca=True,
                 gtca_reduction=2,
                 cdc_theta=0.8):
        super(Model, self).__init__()

        # 1) 空间融合 (保持不变)
        self.spatial_fusion = nn.Conv2d(1, N1, (sampleChannel, 1), bias=True)

        # 2) 单分支单尺度差分卷积（原多分支→单分支）
        self.branches = nn.ModuleList()
        self.branch_kernel_sizes = list(branch_kernel_sizes)
        self.depth_multiplier = d

        for k in self.branch_kernel_sizes:  # 循环仅执行1次（单尺度）
            pad = k // 2
            conv = TemporalCDC(
                in_channels=N1,
                out_channels=N1 * d,
                kernel_size=(1, k),
                groups=N1,
                padding=(0, pad),
                bias=True,
                theta=cdc_theta
            )
            self.branches.append(conv)

        # 总通道数：单分支 → N1*d*1（原多分支是N1*d*3）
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
        # 前向逻辑完全不变（单分支拼接后通道数自动适配）
        x = self.spatial_fusion(x)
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
