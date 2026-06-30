"""Stage 0: Train 2D Motion Prior (RVQ-VAE on 2D projected skeleton vectors)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))

import argparse
import torch
from tqdm import tqdm
from datasets.prior2d import Datasets
from models.prior2d.rvq.model import RVQVAE
import warnings
warnings.filterwarnings('ignore')


def main():
    parser = argparse.ArgumentParser(description="Train 2D Motion Prior")
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--max_iter', type=int, default=100000)
    parser.add_argument('--save_freq', type=int, default=3000)
    parser.add_argument('--save_dir', type=str, default='./saved_checkpoints/prior/')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    class cfg:
        dataset_file_path = os.path.join(args.data_root, 'new_joints/')
        text_file_path = os.path.join(args.data_root, 'texts/')
        train_txt = os.path.join(args.data_root, 'train.txt')
        test_txt = os.path.join(args.data_root, 'test.txt')
        joint_num = 22
        n_frame_pre = 196
        batch_size = args.batch_size
        num_threads = 2
        base_lr = args.lr
        weight_decay = 0
        warm_up_iters = 0
        warm_up_factor = 0.001
        max_iter = args.max_iter
        device = args.device
        save_freq = args.save_freq

    train_dataset = Datasets(cfg, mode='train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_threads
    )

    class opt:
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

    model = RVQVAE(
        opt, opt.dim_pose, opt.nb_code, opt.code_dim, opt.code_dim,
        opt.down_t, opt.stride_t, opt.width, opt.depth,
        opt.dilation_growth_rate, opt.vq_act, opt.vq_norm
    ).to(cfg.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.base_lr, betas=(0.9, 0.999), weight_decay=0)

    os.makedirs(args.save_dir, exist_ok=True)
    iteration = 0
    model.train()
    print('---------------------Start Training 2D Prior-----------------------')

    while True:
        for batch in tqdm(train_loader, desc=f'iter {iteration}'):
            motion_2D = batch['motion_2D'].to(cfg.device)
            valid = batch['mask'].to(cfg.device)

            iteration += 1
            optimizer.zero_grad()

            out, commit_loss, perplexity = model(motion_2D)
            loss_rec = (
                (out * valid - motion_2D * valid).square().mean()
                + ((out[:, 1:] * valid[:, 1:] - out[:, :-1] * valid[:, :-1])
                   - (motion_2D[:, 1:] * valid[:, 1:] - motion_2D[:, :-1] * valid[:, :-1])).square().mean()
            )
            loss = loss_rec + 0.2 * commit_loss

            loss.backward()
            optimizer.step()

            if iteration % 100 == 0:
                print(f"iter {iteration} | loss: {loss.item():.4f} | rec: {loss_rec.item():.4f} | "
                      f"commit: {commit_loss.item():.4f} | perplexity: {perplexity.item():.1f}")

            if iteration % cfg.save_freq == 0:
                path = os.path.join(args.save_dir, f'checkpoint_prior_{iteration}.pth')
                torch.save({'state_dict': model.state_dict()}, path)
                print(f'Saved: {path}')

            if iteration >= cfg.max_iter:
                print("Training finished!")
                return


if __name__ == "__main__":
    main()
