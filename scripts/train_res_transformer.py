"""Stage 3: Train ResidualTransformer for residual VQ layers prediction.

The ResidualTransformer predicts tokens for VQ layers 2-6, conditioned on
the cumulative sum of previous layer embeddings and CLIP text features.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import argparse
import torch
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

from configs.config_humanml3d import cfg
from datasets.humanml3d_transformer import Datasets
from utils.helpers import load_state
from models.vq.model import RVQVAE
from models.transformer.transformer import MaskTransformer, ResidualTransformer


def main():
    parser = argparse.ArgumentParser(description="Train ResidualTransformer")
    parser.add_argument('--vq_ckpt', type=str, required=True)
    parser.add_argument('--transformer_ckpt', type=str, required=True, help='Frozen MaskTransformer checkpoint')
    parser.add_argument('--res_ckpt', type=str, default=None, help='Resume from checkpoint')
    parser.add_argument('--save_dir', type=str, default='./saved_checkpoints/res_transformer/')
    args = parser.parse_args()

    train_dataset = Datasets(cfg, mode='train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_threads, drop_last=True
    )
    test_dataset = Datasets(cfg, mode='test')
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_threads, drop_last=True
    )

    class vq_opt:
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
        quantize_dropout_prob = 0.1
        mu = 0.99
        shared_codebook = False

    # Load frozen VQ
    model_vq = RVQVAE(
        vq_opt, vq_opt.dim_pose, vq_opt.nb_code, vq_opt.code_dim, vq_opt.code_dim,
        vq_opt.down_t, vq_opt.stride_t, vq_opt.width, vq_opt.depth,
        vq_opt.dilation_growth_rate, vq_opt.vq_act, vq_opt.vq_norm
    ).to(cfg.device)
    load_state(model_vq, torch.load(args.vq_ckpt, map_location=cfg.device))
    model_vq.eval()
    for p in model_vq.parameters():
        p.requires_grad = False

    class opt:
        latent_dim = 384
        ff_size = 1024
        n_layers = 8
        n_heads = 6
        dropout = 0.2
        cond_drop_prob = 0.2
        share_weight = True
        device = cfg.device
    opt.num_tokens = vq_opt.nb_code
    opt.num_quantizers = vq_opt.num_quantizers

    codebook = model_vq.quantizer.codebooks

    model = ResidualTransformer(
        code_dim=vq_opt.code_dim, cond_mode='text',
        latent_dim=opt.latent_dim, ff_size=opt.ff_size,
        num_layers=opt.n_layers, num_heads=opt.n_heads,
        dropout=opt.dropout, clip_dim=512,
        shared_codebook=vq_opt.shared_codebook,
        cond_drop_prob=opt.cond_drop_prob,
        share_weight=opt.share_weight,
        clip_version='ViT-B/32',
        codebook=codebook, opt=opt
    ).to(cfg.device)

    if args.res_ckpt:
        load_state(model, torch.load(args.res_ckpt, map_location=cfg.device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.base_lr, betas=(0.9, 0.999))
    w_iters, w_fac = cfg.warm_up_iters, cfg.warm_up_factor
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda it: (
        w_fac + (1 - w_fac) * it / w_iters if it < w_iters
        else 1 - (it - w_iters) / (cfg.max_iter - w_iters)
    ))

    os.makedirs(args.save_dir, exist_ok=True)
    iteration = 0
    model.train()
    print('---------------------Start Training ResidualTransformer-----------------------')

    while True:
        bar = tqdm(enumerate(train_loader), total=len(train_loader))
        for i, batch in bar:
            text = batch['text']
            motion_2D = batch['motion_2D'].to(cfg.device)
            trajectory_3D = batch['trajectory_3D'].to(cfg.device)
            m_lens = batch['m_len'].detach().long().to(cfg.device) // 4

            motion_input = torch.cat((trajectory_3D, motion_2D), dim=2)

            iteration += 1
            optimizer.zero_grad()

            with torch.no_grad():
                code_idx, all_codes = model_vq.encode(motion_input)

            ce_loss, pred_ids, acc = model(code_idx, text, m_lens)

            ce_loss.backward()
            optimizer.step()
            scheduler.step()

            bar.set_description(f"iter {iteration} | acc: {acc:.4f} | loss: {ce_loss.item():.4f}")

            if iteration % cfg.sample_freq == 0:
                model.eval()
                val_loss, val_acc = [], []
                with torch.no_grad():
                    for batch_t in test_loader:
                        text_t = batch_t['text']
                        m2d = batch_t['motion_2D'].to(cfg.device)
                        t3d = batch_t['trajectory_3D'].to(cfg.device)
                        ml = batch_t['m_len'].detach().long().to(cfg.device) // 4
                        inp = torch.cat((t3d, m2d), dim=2)
                        ci, _ = model_vq.encode(inp)
                        loss_t, _, acc_t = model(ci, text_t, ml)
                        val_loss.append(loss_t.item())
                        val_acc.append(acc_t)
                print(f'Val acc: {np.mean(val_acc):.4f}, Val loss: {np.mean(val_loss):.4f}')

                path = os.path.join(args.save_dir, f'checkpoint_res_{iteration}.pth')
                torch.save({'state_dict': model.state_dict()}, path)
                print(f'Saved: {path}')
                model.train()

            if iteration >= cfg.max_iter:
                print("Training finished!")
                return


if __name__ == '__main__':
    main()
