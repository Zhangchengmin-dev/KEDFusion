import torch
import torch.nn as nn


class GroupedRationalBasisFunction(nn.Module):
    def __init__(
            self,
            in_channels: int,
            grid_min: float = -2.,
            grid_max: float = 2.,
            num_grids: int = 4,
            groups: int = 4,
    ):
        super().__init__()
        assert in_channels % groups == 0, "in_channels必须能被groups整除"
        self.in_channels = in_channels
        self.num_grids = num_grids
        self.groups = groups
        self.group_channels = in_channels // groups

        # 基函数中心点 [groups, num_grids]
        self.grid = nn.Parameter(
            torch.linspace(grid_min, grid_max, num_grids).repeat(groups, 1),
            requires_grad=False
        )

        # 可学习参数: (a0, a1, b1) [groups, num_grids, 3]
        self.params = nn.Parameter(torch.randn(groups, num_grids, 3) * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 分组处理 [B, groups, group_channels, H, W]
        x_grouped = x.view(B, self.groups, self.group_channels, H, W)

        # 计算差值 [B, groups, group_channels, H, W, num_grids]
        diff = x_grouped.unsqueeze(-1) - self.grid.view(1, self.groups, 1, 1, 1, self.num_grids)

        # 线性有理函数: (a0 + a1*x) / (1 + b1*|x|)
        # 修正：确保self.params与diff的维度对齐
        a0 = self.params[:, :, 0].view(1, self.groups, 1, 1, 1, self.num_grids)  # [1, groups, 1, 1, 1, num_grids]
        a1 = self.params[:, :, 1].view(1, self.groups, 1, 1, 1, self.num_grids)
        b1 = self.params[:, :, 2].view(1, self.groups, 1, 1, 1, self.num_grids)

        numerator = a0 + a1 * diff  # [B, groups, gc, H, W, num_grids]
        denominator = 1. + b1.abs() * torch.abs(diff)
        rbf = numerator / denominator

        # 合并分组和通道 [B, C, H, W, num_grids] -> [B, C*num_grids, H, W]
        return rbf.permute(0, 1, 2, 5, 3, 4).reshape(B, C * self.num_grids, H, W)


class FastKANConvLayer(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int = 3,
            num_grids: int = 4,
            groups: int = 4,
            stride: int = 1,
            padding: int = None,
    ):
        super().__init__()
        padding = padding if padding is not None else kernel_size // 2

        self.rbf = GroupedRationalBasisFunction(
            in_channels=in_channels,
            num_grids=num_grids,
            groups=groups,
        )

        # 分组卷积 (groups=groups)
        self.conv = nn.Conv2d(
            in_channels * num_grids,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_rbf = self.rbf(x)  # [B, C*num_grids, H, W]
        return self.conv(x_rbf)


# 测试用例
# if __name__ == "__main__":
#     x = torch.randn(2, 64, 32, 32)  # [B, C, H, W]
#     model = FastKANConvLayer(
#         in_channels=64,
#         out_channels=128,
#         num_grids=4,
#         groups=8,  # 64通道分为8组，每组8通道
#     )
#     out = model(x)
#     print(f"输入形状: {x.shape} -> 输出形状: {out.shape}")