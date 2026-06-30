"""Stage 1: Train 3D Motion RVQ-VAE with 2D Prior regularization.

The VQ-VAE encodes 2D bone vectors + 3D trajectory into discrete tokens,
and decodes them back to 3D bone vectors + trajectory.
A frozen 2D Prior model provides multi-view consistency regularization.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import argparse
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from configs.config_humanml3d import cfg_vq as cfg
from datasets.humanml3d_vq import Datasets, Datasets_test
from utils.helpers import load_state, euler_angles_to_matrix, rotate_motion_vec3D
from models.vq.model import RVQVAE
from models.prior2d.rvq.model import RVQVAE as RVQVAE_Prior

smooth_l1_loss = nn.SmoothL1Loss(beta=0.1, reduction='mean')


def vec3D_2_vec2D(motion_vec_data, motion_2D_mean=None, motion_2D_std=None, max_normalize=True):
    motion_vec_data_tmp = motion_vec_data.view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1, 3)
    motion_vec_data_2D = motion_vec_data_tmp[:, :, :, :2].clone()
    vec_length = torch.norm(motion_vec_data_2D, p=2, dim=3, keepdim=True)
    if max_normalize:
        max_vec_length = torch.max(vec_length, dim=2, keepdim=True)[0]
        motion_vec_data_2D = motion_vec_data_2D / (max_vec_length + 1e-8)
    else:
        motion_vec_data_2D = motion_vec_data_2D / (vec_length + 1e-8)
    motion_vec_data_2D = motion_vec_data_2D.contiguous().view(motion_vec_data.shape[0], motion_vec_data.shape[1], -1)
    if motion_2D_mean is not None and motion_2D_std is not None:
        motion_vec_data_2D = (motion_vec_data_2D - motion_2D_mean) / (motion_2D_std + 1e-8)
    return motion_vec_data_2D


def pose3D_2_skeleton_length_batch(pose3d):
    skeleton = [[0,1],[0,2],[0,3],[1,4],[2,5],[3,6],[4,7],
                [5,8],[6,9],[7,10],[8,11],[9,12],[9,13],[9,14],
                [12,15],[13,16],[14,17],[16,18],[17,19],[18,20],[19,21]]
    batch_skeleton_length = []
    for b in range(pose3d.shape[0]):
        pose3d_tmp = pose3d[b]
        skeleton_length = []
        for i in range(len(skeleton)):
            joint1 = pose3d_tmp[:, skeleton[i][0], :]
            joint2 = pose3d_tmp[:, skeleton[i][1], :]
            length = torch.norm(joint2 - joint1, p=2, dim=1, keepdim=True).numpy()
            skeleton_length.append(length)
        batch_skeleton_length.append(np.concatenate(skeleton_length, axis=1))
    return np.array(batch_skeleton_length)


def main():
    parser = argparse.ArgumentParser(description="Train VQ-VAE")
    parser.add_argument('--prior_ckpt', type=str, required=True, help='Path to frozen 2D Prior checkpoint')
    parser.add_argument('--vq_ckpt', type=str, default=None, help='Resume from VQ checkpoint')
    parser.add_argument('--save_dir', type=str, default='./saved_checkpoints/vq/')
    args = parser.parse_args()

    train_dataset = Datasets(cfg, mode='train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_threads, drop_last=True
    )

    class opt:
        dim_pose = 45
        nb_code = 512
        code_dim = 512
        down_t = 2
        stride_t = 2
        width = 512
        depth = 3
        dilation_growth_rate = 3
        output_emb_width = 512
        vq_act = 'relu'
        vq_norm = None
        num_quantizers = 6
        quantize_dropout_prob = 0.2
        mu = 0.99
        shared_codebook = False

    model_vq = RVQVAE(
        opt, opt.dim_pose, opt.nb_code, opt.code_dim, opt.code_dim,
        opt.down_t, opt.stride_t, opt.width, opt.depth,
        opt.dilation_growth_rate, opt.vq_act, opt.vq_norm
    ).to(cfg.device)

    if args.vq_ckpt:
        load_state(model_vq, torch.load(args.vq_ckpt, map_location=cfg.device))
        print(f'Loaded VQ checkpoint: {args.vq_ckpt}')

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model_vq.parameters()),
        lr=cfg.base_lr, betas=(0.9, 0.999)
    )

    # Load frozen 2D Prior
    class Prior_opt:
        dim_pose = 42
        nb_code = 512
        code_dim = 512
        down_t = 2
        stride_t = 2
        width = 512
        depth = 3
        dilation_growth_rate = 3
        output_emb_width = 512
        vq_act = 'relu'
        vq_norm = None
        num_quantizers = 6
        quantize_dropout_prob = 0
        mu = 0.99
        shared_codebook = False

    prior_model = RVQVAE_Prior(
        Prior_opt, Prior_opt.dim_pose, Prior_opt.nb_code, Prior_opt.code_dim, Prior_opt.code_dim,
        Prior_opt.down_t, Prior_opt.stride_t, Prior_opt.width, Prior_opt.depth,
        Prior_opt.dilation_growth_rate, Prior_opt.vq_act, Prior_opt.vq_norm
    ).to(cfg.device)
    load_state(prior_model, torch.load(args.prior_ckpt, map_location=cfg.device))
    prior_model.eval()
    for p in prior_model.parameters():
        p.requires_grad = False

    os.makedirs(args.save_dir, exist_ok=True)
    iteration = 0
    model_vq.train()
    print('---------------------Start Training VQ-VAE-----------------------')

    while True:
        bar = tqdm(enumerate(train_loader), total=len(train_loader))
        for i, batch in bar:
            motion_2D = batch['motion_2D'].to(cfg.device)
            mask = batch['mask'].to(cfg.device)
            trajectory_3D = batch['trajectory_3D'].to(cfg.device)
            mask_traj = batch['mask_traj'].to(cfg.device)
            motion_2D_mean = batch['motion_2D_mean'].to(cfg.device).unsqueeze(1)
            motion_2D_std = batch['motion_2D_std'].to(cfg.device).unsqueeze(1)
            motion_3D_mean = batch['motion_3D_mean'].to(cfg.device).unsqueeze(1)
            motion_3D_std = batch['motion_3D_std'].to(cfg.device).unsqueeze(1)
            motion_3D = batch['motion_3D']

            motion_input = torch.cat((trajectory_3D, motion_2D), dim=2)

            iteration += 1
            optimizer.zero_grad()

            B, T, _ = motion_input.shape
            (pred_traj, pred_vec_3D_norm), commit_loss, perplexity, _ = model_vq(motion_input)

            pred_vec_3D = pred_vec_3D_norm * motion_3D_std + motion_3D_mean
            pred_vec_3D = pred_vec_3D.view(B, T, 21, 3)
            output_len = torch.norm(pred_vec_3D, dim=3, keepdim=True)
            pred_vec_3D = pred_vec_3D / (output_len + 1e-8)

            skel_length = torch.tensor(pose3D_2_skeleton_length_batch(motion_3D)).to(cfg.device)
            skel_max = skel_length.max(dim=2, keepdim=True)[0]
            skel_length = skel_length / (skel_max + 1e-8)
            pred_vec_3D = pred_vec_3D * skel_length.unsqueeze(-1)
            pred_vec_3D = pred_vec_3D.view(B, T, -1).contiguous()

            # L_traj: trajectory reconstruction
            pred_traj_m = pred_traj * mask_traj
            traj_gt = trajectory_3D * mask_traj
            loss_traj = smooth_l1_loss(pred_traj_m, traj_gt) + smooth_l1_loss(
                pred_traj_m[:, 1:] - pred_traj_m[:, :-1], traj_gt[:, 1:] - traj_gt[:, :-1])

            # L_ori: orientation consistency
            orientation = torch.cross(pred_vec_3D[:, :, 3:6], pred_vec_3D[:, :, 0:3], dim=-1)
            orientation = orientation / (torch.norm(orientation, dim=-1, keepdim=True) + 1e-8)
            loss_ori = (
                torch.relu(-torch.sum(pred_vec_3D[:, :, 42:45] * orientation, dim=-1)).mean()
                + torch.relu(-torch.sum(pred_vec_3D[:, :, 27:30] * orientation, dim=-1)).mean()
                + torch.relu(-torch.sum(pred_vec_3D[:, :, 30:33] * orientation, dim=-1)).mean()
            )

            # L_rec: 2D reconstruction
            pred_2D = vec3D_2_vec2D(pred_vec_3D, motion_2D_mean, motion_2D_std, max_normalize=True) * mask
            motion_2D_m = motion_2D * mask
            loss_rec = smooth_l1_loss(pred_2D, motion_2D_m) + smooth_l1_loss(
                pred_2D[:, 1:] - pred_2D[:, :-1], motion_2D_m[:, 1:] - motion_2D_m[:, :-1])

            # L_feat: feature consistency (encode-decode cycle)
            motion_fake = torch.cat((pred_traj, pred_2D), dim=2)
            _, _, _, code_idx_fake = model_vq(motion_fake)
            _, _, _, code_idx_real = model_vq(motion_input)
            loss_rec += smooth_l1_loss(code_idx_real, code_idx_fake)

            # L_prior: 2D prior regularization (multi-view)
            x_ang = torch.rand((B, 1), device=cfg.device) * 2 * np.pi / 8
            y_ang = torch.rand((B, 1), device=cfg.device) * 2 * np.pi / 2
            z_ang = torch.zeros((B, 1), device=cfg.device)
            Ry = euler_angles_to_matrix(torch.cat((z_ang, y_ang, z_ang), dim=1), 'XYZ')
            Rx = euler_angles_to_matrix(torch.cat((x_ang, z_ang, z_ang), dim=1), 'XYZ')
            rotated = rotate_motion_vec3D(rotate_motion_vec3D(pred_vec_3D, Ry), Rx)
            rotated_2D = vec3D_2_vec2D(rotated, max_normalize=True)

            with torch.no_grad():
                prior_out, prior_commit, _ = prior_model(rotated_2D)
            loss_prior = (
                smooth_l1_loss(prior_out * mask, rotated_2D * mask)
                + 0.2 * prior_commit
                + smooth_l1_loss(
                    prior_out[:, 1:] * mask[:, 1:] - prior_out[:, :-1] * mask[:, :-1],
                    rotated_2D[:, 1:] * mask[:, 1:] - rotated_2D[:, :-1] * mask[:, :-1])
            )

            loss = loss_rec + loss_traj + commit_loss + loss_ori + loss_prior
            loss.backward()
            optimizer.step()

            lr = optimizer.param_groups[0]["lr"]
            bar.set_description(
                f"iter {iteration} | rec: {loss_rec.item():.4f} | traj: {loss_traj.item():.4f} | "
                f"ori: {loss_ori.item():.4f} | prior: {loss_prior.item():.4f} | "
                f"commit: {commit_loss.item():.4f} | ppl: {perplexity.item():.1f}")

            if iteration % cfg.sample_freq == 0:
                path = os.path.join(args.save_dir, f'checkpoint_vq_{iteration}.pth')
                torch.save({'state_dict': model_vq.state_dict()}, path)
                print(f'Saved: {path}')

            if iteration >= cfg.max_iter:
                print("Training finished!")
                return


if __name__ == '__main__':
    main()
