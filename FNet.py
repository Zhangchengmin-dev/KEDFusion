#coding:utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import numbers
from torchvision import transforms
from PIL import Image
from einops import rearrange
from math import log

from Attention import AttentionBase
from FastGuidedFilter import GuidedFusion
from KANConv import EdgeLayer



#encoder
class ConvLeakyRelu2d(nn.Module):
    # convolution
    # leaky relu
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(ConvLeakyRelu2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        # self.bn   = nn.BatchNorm2d(out_channels)
    def forward(self,x):
        return F.leaky_relu(self.conv(x), negative_slope=0.01)
#decoder
class ConvBnLeakyRelu2d(nn.Module):
    # convolution
    # batch normalization
    # leaky relu
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(ConvBnLeakyRelu2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self, x):
        return F.leaky_relu(self.conv(x), negative_slope=0.2)

class ConvBnTanh2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dilation=1, groups=1):
        super(ConvBnTanh2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, stride=stride, dilation=dilation, groups=groups)
        self.bn = nn.BatchNorm2d(out_channels)
    def forward(self,x):
        return torch.tanh(self.conv(x))/2+0.5

##########################################################################
## Lite Transformer Block:Layer Norm
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):#沿着维度进行归一化，一般是特征图的通道数
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
##Lite Transformer Block:feedforward
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3,
                                stride=1, padding=1, groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(
            hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = AttentionBase(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,
                              stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x

#LT模块包含2个Lite Transformer Block
class TrM(nn.Module):
    def __init__(self,
                 inp_channels,
                 out_channels,
                 dim=64,
                 num_blocks=2,
                 heads=8,
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias',
                 ):
        super(TrM, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.encoder_level1 = nn.Sequential(
            *[TransformerBlock(dim=dim, num_heads=heads, ffn_expansion_factor=ffn_expansion_factor,
                               bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks)])


    def forward(self, inp_img):
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        return out_enc_level1


class Base_Encoder(nn.Module):
    def __init__(self, ):
        super(Base_Encoder, self).__init__()
        self.vis_conv = ConvLeakyRelu2d(1, 64)
        self.vis_trm = TrM(64, 64)

        self.inf_conv = ConvLeakyRelu2d(1, 64)
        self.inf_trm = TrM(64, 64)

    def forward(self, image_vis,image_ir):
        x_vis_origin = image_vis[:, :1]
        x_ir_origin = image_ir[:, :1]
        x_vis1 = self.vis_conv(x_vis_origin)
        x_vis3 = self.vis_trm(x_vis1)
        x_inf1 = self.inf_conv(x_ir_origin)
        x_inf3 = self.inf_trm(x_inf1)

        out_enc_level1 = x_inf3 + x_vis3
        return x_inf3, x_vis3, out_enc_level1

class Detail_Encoder(nn.Module):
    def __init__(self,
                 inp_channels=1,
                 out_channels=1,
                 ):
        super(Detail_Encoder, self).__init__()

        
        self.edge_enhance = EdgeLayer()
        self.vis_conv = nn.Sequential(nn.Conv2d(8, 8, 1), ConvLeakyRelu2d(8, 8))
        self.inf_conv = nn.Sequential(nn.Conv2d(8, 8, 1), ConvLeakyRelu2d(8, 8), )
        self.out = nn.Conv2d(8, 64, 1)
       
    def forward(self, image_vis,image_ir):
        x_vis_origin = image_vis[:, :1]
        x_ir_origin = image_ir[:, :1]
        x_vis1 = self.edge_enhance(x_vis_origin)
        x_vis2 = x_vis1 + self.vis_conv(x_vis1)
        x_inf1 = self.edge_enhance(x_ir_origin)
        x_inf2 = x_inf1 + self.inf_conv(x_inf1)

        x_inf3 = self.out(x_inf2)
        x_vis3 = self.out(x_vis2)


        out_enc_level2 = x_inf3 + x_vis3
        return x_inf3, x_vis3, out_enc_level2
    
class Decoder(nn.Module):
    def __init__(self,):
        super(Decoder, self).__init__()

        self.decode4 = ConvBnLeakyRelu2d(64, 64)
        self.decode3 = ConvBnLeakyRelu2d(64, 32)
        self.decode2 = ConvBnLeakyRelu2d(32, 16)
        self.decode1 = ConvBnTanh2d(16, 1)

        self.sigmoid = nn.Sigmoid() 
        
    def forward(self, feature):
        x = self.decode4(feature)
        x = self.decode3(x)
        x = self.decode2(x)
        x = self.decode1(x)
        return x
       

class FusionNet(nn.Module):
    def __init__(self,):
        super(FusionNet, self).__init__()

        # 定义自定义的层

        self.edge_enhance = EdgeLayer()
        self.vis_conv = nn.Sequential(nn.Conv2d(8, 8, 1), ConvLeakyRelu2d(8, 64))
        self.vis_trm = TrM(64,64)

        self.inf_conv = nn.Sequential(nn.Conv2d(8, 8, 1),ConvLeakyRelu2d(8, 64),)
        self.inf_trm = TrM(64,64)
        self.guided_fusion = GuidedFusion()




        self.decode4 = ConvBnLeakyRelu2d(64, 64)
        self.decode3 = ConvBnLeakyRelu2d(64, 32)
        self.decode2 = ConvBnLeakyRelu2d(32, 16)
        self.decode1 = ConvBnTanh2d(16, 1)

    def forward(self, image_vis,image_ir,r=0.2):

        x_vis_origin = image_vis[:, :1]  # x_vis_origin 将是一个形状为 (N, 1, H, W) 的张量，它只包含 image_vis 的第一个通道
        x_ir_origin = image_ir[:, :1]
        # encoder
        x_vis1 = self.edge_enhance(x_vis_origin)
        x_vis2 = self.vis_conv(x_vis1)
        x_vis3 = self.vis_trm(x_vis2)

        x_inf1 = self.edge_enhance(x_ir_origin)
        x_inf2 = self.inf_conv(x_inf1)
        x_inf3 = self.inf_trm(x_inf2)

        #x = x_inf3 + x_vis3
        #x = self.guided_fusion(x_inf3, x_vis3)

        # decode
        x = self.decode4(x)
        x = self.decode3(x)
        x = self.decode2(x)
        x = self.decode1(x)
        return x


