# -*- coding: utf-8 -*-

from PIL import Image
import numpy as np
from torch.autograd import Variable
from net.FNet import Base_Encoder, Detail_Encoder,Decoder
from utils.GetDataset import Fusion_dataset
import argparse
import datetime
import time
import logging
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import sys
from utils.logger import setup_logger
from utils.loss import Fusionloss, FusionSurfaceLoss
from utils.utils import RGB2YCrCb, YCrCb2RGB
import torch
import warnings
from datetime import datetime as dt

from torchvision import transforms
from torch.utils.data import DataLoader
import imageio
import torch.nn as nn
import torchvision
import kornia
'''
------------------------------------------------------------------------------
Configure our network
------------------------------------------------------------------------------
'''


model_str = 'DDFuse'


num_epochs = 120  # total epoch
epoch_gap = 40  # epoches of Phase I

lr = 1e-4
weight_decay = 0
batch_size = 8
# Coefficients of the loss function
coeff_mse_loss_VF = 1.  # alpha1
coeff_mse_loss_IF = 1.
coeff_decomp = 2.  # alpha2 and alpha4
coeff_tv = 5.
bo = 2

clip_grad_norm_value = 0.01
optim_step = 20
optim_gamma = 0.5

# Model
os.environ['CUDA_VISIBLE_DEVICES'] = '0'#分布式训练，主机为GPU 0


device = 'cuda' if torch.cuda.is_available() else 'cpu'

Base_Encoder = nn.DataParallel(Base_Encoder()).to(device)
Decoder = nn.DataParallel(Decoder()).to(device)
Detail_Encoder = nn.DataParallel(Detail_Encoder()).to(device)




# optimizer, scheduler and loss function
optimizer1 = torch.optim.Adam(
    Base_Encoder.parameters(), lr=lr, weight_decay=weight_decay)
optimizer2 = torch.optim.Adam(
    Decoder.parameters(), lr=lr, weight_decay=weight_decay)
optimizer3 = torch.optim.Adam(
    Detail_Encoder.parameters(), lr=lr, weight_decay=weight_decay)


scheduler1 = torch.optim.lr_scheduler.StepLR(optimizer1, step_size=optim_step, gamma=optim_gamma)
scheduler2 = torch.optim.lr_scheduler.StepLR(optimizer2, step_size=optim_step, gamma=optim_gamma)
scheduler3 = torch.optim.lr_scheduler.StepLR(optimizer3, step_size=optim_step, gamma=optim_gamma)


MSELoss = nn.MSELoss()
L1Loss = nn.L1Loss()
Loss_ssim = kornia.losses.SSIM(11, reduction='mean')
criteria_fusion = Fusionloss()
boundaryLoss = FusionSurfaceLoss()

# data loader
transform = transforms.ToTensor()
crop_size = 256
train_dataset = Fusion_dataset(
            split='train',
            ir_path='MSRS/train/Train_ir',
            vi_path='MSRS/train/Train_vi',
            transform=transform,
            crop_size=crop_size
        )
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)


timestamp = datetime.datetime.now().strftime("%m-%d-%H-%M")

'''
------------------------------------------------------------------------------
Train
------------------------------------------------------------------------------
'''

step = 0
torch.backends.cudnn.benchmark = True
prev_time = time.time()

for epoch in range(num_epochs):
    ''' train '''
    for i, (data_VIS, data_IR, name) in enumerate(train_loader):
        data_VIS = Variable(data_VIS).to(device)
        data_VIS_ycrcb = RGB2YCrCb(data_VIS)
        data_IR = Variable(data_IR).to(device)
        Base_Encoder.train()
        Decoder.train()
        Detail_Encoder.train()

        Base_Encoder.zero_grad()
        Decoder.zero_grad()
        Detail_Encoder.zero_grad()

        optimizer1.zero_grad()
        optimizer2.zero_grad()
        optimizer3.zero_grad()
        

        if epoch < epoch_gap:  # Phase I
            feature_V_B, feature_I_B, _ = Base_Encoder(data_VIS_ycrcb,data_IR)
            Base_hat = Decoder(feature_V_B + feature_I_B)
            fusion_ycrcb = torch.cat((Base_hat, data_VIS_ycrcb[:, 1:2, :, :], data_VIS_ycrcb[:, 2:, :, :]),dim=1,)
            fusion_image = YCrCb2RGB(fusion_ycrcb)
            # ones = torch.ones_like(fusion_image)
            # zeros = torch.zeros_like(fusion_image)
            # fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
            # fusion_image = torch.where(fusion_image < zeros, zeros, fusion_image)

            mse_loss_V = 5 * Loss_ssim(data_VIS, fusion_image) + MSELoss(data_VIS, fusion_image)
            mse_loss_I = 5 * Loss_ssim(data_IR, fusion_image) + MSELoss(data_IR, fusion_image)

            Gradient_loss = L1Loss(kornia.filters.SpatialGradient()(data_VIS),
                                   kornia.filters.SpatialGradient()(fusion_image))
            fusion_loss,_, _ = criteria_fusion(data_VIS_ycrcb, data_IR, Base_hat)

            loss = fusion_loss + coeff_mse_loss_VF * mse_loss_V + coeff_mse_loss_IF * \
                   mse_loss_I + coeff_tv * Gradient_loss

            loss.backward()
            nn.utils.clip_grad_norm_(
                Base_Encoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
            nn.utils.clip_grad_norm_(
                Decoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
            optimizer1.step()
            optimizer2.step()
        else:  # Phase II
            feature_V_B, feature_I_B, base_feature = Base_Encoder(data_VIS_ycrcb, data_IR)
            feature_V_D, feature_I_D,  detail_feature = Detail_Encoder(data_VIS_ycrcb, data_IR)
            feature = base_feature + detail_feature
            data_Fuse = Decoder(feature)
            fusion_ycrcb = torch.cat((data_Fuse, data_VIS_ycrcb[:, 1:2, :, :], data_VIS_ycrcb[:, 2:, :, :]), dim=1, )
            fusion_image = YCrCb2RGB(fusion_ycrcb)
            fusion_image = torch.sigmoid(fusion_image) 

            mse_loss_V = 5 * Loss_ssim(data_VIS, fusion_image) + MSELoss(data_VIS, fusion_image)
            mse_loss_I = 5 * Loss_ssim(data_IR, fusion_image) + MSELoss(data_IR, fusion_image)

            Gradient_loss = L1Loss(kornia.filters.SpatialGradient()(data_VIS),
                                   kornia.filters.SpatialGradient()(fusion_image))
            fusion_loss, _, _ = criteria_fusion(data_VIS_ycrcb, data_IR, data_Fuse)
            boundary_loss = boundaryLoss(fusion_image, data_IR, data_VIS)

            loss = fusion_loss + coeff_tv * Gradient_loss + bo * boundary_loss

            loss.backward()


            nn.utils.clip_grad_norm_(
                Base_Encoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
            nn.utils.clip_grad_norm_(
                Decoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)
            nn.utils.clip_grad_norm_(
                Detail_Encoder.parameters(), max_norm=clip_grad_norm_value, norm_type=2)

            optimizer1.step()
            optimizer2.step()
            optimizer3.step()


        # Determine approximate time left
        batches_done = epoch * len(train_loader) + i
        batches_left = num_epochs * len(train_loader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [loss: %f] ETA: %.10s"
            % (
                epoch,
                num_epochs,
                i,
                len(train_loader),
                loss.item(),
                time_left,
            )
        )

    # adjust the learning rate

    scheduler1.step()
    scheduler2.step()
    if not epoch < epoch_gap:
        scheduler3.step()


    if optimizer1.param_groups[0]['lr'] <= 1e-6:
        optimizer1.param_groups[0]['lr'] = 1e-6
    if optimizer2.param_groups[0]['lr'] <= 1e-6:
        optimizer2.param_groups[0]['lr'] = 1e-6
    if optimizer3.param_groups[0]['lr'] <= 1e-6:
        optimizer3.param_groups[0]['lr'] = 1e-6


if True:
    checkpoint = {
        'Base_Encoder': Base_Encoder.state_dict(),
        'Decoder': Decoder.state_dict(),
        'Detail_Encoder': Detail_Encoder.state_dict(),
    }
    torch.save(checkpoint, os.path.join("KANmodel/models/DDFuse_" + timestamp + '.pth'))


