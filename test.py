# coding:utf-8
import os
import torch.nn as nn
import argparse
# from utils.others import *
import torch
from torch.utils.data import DataLoader
from utils.GetDataset import Fusion_dataset
from net.FNet import Base_Encoder, Detail_Encoder,Decoder
from tqdm import tqdm
from torchvision import transforms
from PIL import Image
import numpy as np
import imageio
import time

def RGB2YCrCb(rgb_image):
    R = rgb_image[:, 0:1]
    G = rgb_image[:, 1:2]
    B = rgb_image[:, 2:3]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = Y.clamp(0.0,1.0)
    Cr = Cr.clamp(0.0,1.0).detach()
    Cb = Cb.clamp(0.0,1.0).detach()
    return Y, Cb, Cr

def YCbCr2RGB(Y, Cb, Cr):
    ycrcb = torch.cat([Y, Cr, Cb], dim=1)
    B, C, W, H = ycrcb.shape
    im_flat = ycrcb.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    mat = torch.tensor([[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).to(device)
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).to(device)
    temp = (im_flat + bias).mm(mat)
    out = temp.reshape(B, W, H, C).transpose(1, 3).transpose(2, 3)
    out = out.clamp(0,1.0)
    return out

def RGB2YCrCb1(input_im):
    im_flat = input_im.transpose(1, 3).transpose(
        1, 2).reshape(-1, 3)  # (nhw,c)
    R = im_flat[:, 0]
    G = im_flat[:, 1]
    B = im_flat[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = torch.unsqueeze(Y, 1)
    Cr = torch.unsqueeze(Cr, 1)
    Cb = torch.unsqueeze(Cb, 1)
    temp = torch.cat((Y, Cr, Cb), dim=1).to(device)
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out


def main(save_dir, ckpt_path):
    print('module load done!')
    transform = transforms.ToTensor()
    test_dataset = Fusion_dataset('val', ir_path='MSRS/test/ir', vi_path='MSRS/test/vi',transform=transform)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    test_loader.n_iter = len(test_loader)
    test_bar = tqdm(test_loader)
    with torch.no_grad():
        tic = time.time()
        for it, (data_VIS, data_IR, name) in enumerate(test_bar):
            data_VIS = data_VIS.to(device)
            data_IR = data_IR.to(device)
            vi_Y, vi_Cb, vi_Cr = RGB2YCrCb(data_VIS)
            data_VIS_ycrcb = RGB2YCrCb1(data_VIS).to(device)

            vi_Y = vi_Y.to(device)
            vi_Cb = vi_Cb.to(device)
            vi_Cr = vi_Cr.to(device)
            #fused_img = fusionmodel(vi_ycrcb, img_ir)
            # feature_V_B, feature_I_B, base_feature = Base_Encoder(vi_ycrcb, data_IR)
            # feature_V_D, feature_I_D, detail_feature = Detail_Encoder(vi_ycrcb, data_IR)
            # feature = base_feature + detail_feature
            # data_Fuse = Decoder(feature)
            # fusion_ycrcb = torch.cat((data_Fuse, data_VIS_ycrcb[:, 1:2, :, :], data_VIS_ycrcb[:, 2:, :, :]), dim=1, )
            # fused_image = YCrCb2RGB(fusion_ycrcb)
            # fused_img = YCbCr2RGB(fused_img, vi_Cb, vi_Cr)
            feature_V_B, feature_I_B, base_feature = Base_Encoder(data_VIS_ycrcb, data_IR)
            feature_V_D, feature_I_D, detail_feature = Detail_Encoder(data_VIS_ycrcb, data_IR)
            feature = base_feature + detail_feature
            data_Fuse = Decoder(feature)
            fused_img = YCbCr2RGB(data_Fuse, vi_Cb, vi_Cr)
            # fusion_ycrcb = torch.cat((data_Fuse, data_VIS_ycrcb[:, 1:2, :, :], data_VIS_ycrcb[:, 2:, :, :]), dim=1, )
            # fused_image = YCrCb2RGB(fusion_ycrcb)

            fused_image = fused_img.cpu().numpy()
            fused_image = fused_image.transpose((0, 2, 3, 1))
            fused_image = (fused_image - np.min(fused_image)) / (
                    np.max(fused_image) - np.min(fused_image)
            )
            fused_img = np.uint8(255.0 * fused_image)

            for k in range(len(name)):
                img_name = name[k]
                save_path = os.path.join(save_dir, img_name)
                imageio.imwrite(save_path, fused_img[k])
                test_bar.set_description('Fusion {0} Sucessfully!'.format(name[k]))
        toc = time.time()
        print('Average time:{}'.format((toc - tic) / 44.0))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Fusiuon with pytorch')
    parser.add_argument('--ckpt_path', '-M', type=str, default='KANmodel/models/DDFuse_09-25-15-45.pth')
    parser.add_argument('--save_dir', '-save_dir', type=str, default='./Fusion_results/test-MSRS-RS')
    parser.add_argument('--batch_size', '-B', type=int, default=1)
    parser.add_argument('--gpu', '-G', type=int, default=0)
    parser.add_argument('--num_workers', '-j', type=int, default=1)
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    print('| testing %s on GPU #%d with pytorch' % ('KANFusion', args.gpu))

    device = torch.device("cuda:{}".format(args.gpu) if torch.cuda.is_available() else "cpu")
    Base_Encoder = nn.DataParallel(Base_Encoder()).to(device)
    Decoder = nn.DataParallel(Decoder()).to(device)
    Detail_Encoder = nn.DataParallel(Detail_Encoder()).to(device)

    Base_Encoder.load_state_dict(torch.load(args.ckpt_path)['Base_Encoder'])
    Decoder.load_state_dict(torch.load(args.ckpt_path)['Decoder'])
    Detail_Encoder.load_state_dict(torch.load(args.ckpt_path)['Detail_Encoder'])

    Base_Encoder.eval()
    Decoder.eval()
    Detail_Encoder.eval()
    main(save_dir=args.save_dir, ckpt_path=args.ckpt_path)

