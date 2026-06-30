# ------------------------------------------------------------
# LaxMotion Inference Script: Text -> Motion Generation
# ------------------------------------------------------------

import numpy as np
import torch
import argparse
import warnings
warnings.filterwarnings("ignore")

from configs.config_humanml3d import cfg
from utils.helpers import load_state
from utils.visualization import plot_3d_motion

from models.vq.model import RVQVAE_MOMASK
from models.transformer.transformer import MaskTransformer

import sys
import os


# ------------------------------------------------------------
# Args
# ------------------------------------------------------------

parser = argparse.ArgumentParser(description="LaxMotion Inference")

parser.add_argument('--vq_ckpt', type=str, required=True, help='Path to VQ-VAE checkpoint')
parser.add_argument('--transformer_ckpt', type=str, required=True, help='Path to Transformer checkpoint')
parser.add_argument('--text', type=str, default="A person walks around an area in a circle and eventually circles back to the starting point.")
parser.add_argument('--motion_length', type=int, default=196)
parser.add_argument('--num_samples', type=int, default=10)
parser.add_argument('--output_dir', type=str, default='./results/')
parser.add_argument('--eval_meta_dir', type=str, default=None, help='Path to eval meta dir containing mean.npy and std.npy')

args = parser.parse_args()

# ------------------------------------------------------------
# Load mean/std for denormalization
# ------------------------------------------------------------
if args.eval_meta_dir:
    mean = np.load(os.path.join(args.eval_meta_dir, 'mean.npy'))
    std = np.load(os.path.join(args.eval_meta_dir, 'std.npy'))
else:
    print("[WARNING] --eval_meta_dir not set. Using identity normalization.")
    mean = np.zeros(263)
    std = np.ones(263)

# ------------------------------------------------------------
# VQ Config
# ------------------------------------------------------------

class vq_opt:
    dim_pose = 263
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
    quantize_dropout_prob = 0.0
    mu = 0.99
    shared_codebook = False

# ------------------------------------------------------------
# Build VQ-VAE
# ------------------------------------------------------------

model_vq = RVQVAE_MOMASK(
    vq_opt, vq_opt.dim_pose, vq_opt.nb_code, vq_opt.code_dim, vq_opt.code_dim,
    vq_opt.down_t, vq_opt.stride_t, vq_opt.width, vq_opt.depth,
    vq_opt.dilation_growth_rate, vq_opt.vq_act, vq_opt.vq_norm
).to(cfg.device)

checkpoint = torch.load(args.vq_ckpt, map_location=cfg.device)
load_state(model_vq, checkpoint)

# ------------------------------------------------------------
# Transformer Config
# ------------------------------------------------------------

class opt:
    latent_dim = 384
    ff_size = 1024
    n_layers = 8
    n_heads = 6
    dropout = 0.2
    cond_drop_prob = 0.2
    share_weight = False
    device = cfg.device

opt.num_tokens = vq_opt.nb_code
opt.num_quantizers = vq_opt.num_quantizers

# ------------------------------------------------------------
# Build Transformer
# ------------------------------------------------------------

model = MaskTransformer(
    code_dim=vq_opt.code_dim, cond_mode='text',
    latent_dim=opt.latent_dim, ff_size=opt.ff_size,
    num_layers=opt.n_layers, num_heads=opt.n_heads,
    dropout=opt.dropout, clip_dim=512,
    cond_drop_prob=opt.cond_drop_prob,
    clip_version='ViT-B/32', opt=opt
).to(cfg.device)

checkpoint = torch.load(args.transformer_ckpt, map_location=cfg.device)
load_state(model, checkpoint)

# ------------------------------------------------------------
# Generate
# ------------------------------------------------------------

model.eval()
model_vq.eval()

os.makedirs(args.output_dir, exist_ok=True)

with torch.no_grad():
    text = [args.text] * args.num_samples
    m_lens = torch.LongTensor([args.motion_length] * args.num_samples).to(cfg.device)
    m_lens = m_lens // 4

    print(f'Generating {args.num_samples} motions...')
    print(f'Text: {args.text}')

    mids = model.generate(text, m_lens, timesteps=18, cond_scale=4, temperature=1, force_mask=False)
    mids.unsqueeze_(-1)
    x_out = model_vq.forward_decoder(mids)
    motion_pred = x_out.cpu().numpy()
    motion_pred = motion_pred * std[None, None, :] + mean[None, None, :]

kinematic_chain = [
    [0, 2, 5, 8, 11], [0, 1, 4, 7, 10],
    [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]
]

for i in range(motion_pred.shape[0]):
    motion = motion_pred[i]
    npy_path = os.path.join(args.output_dir, f'generated_motion_{i}.npy')
    gif_path = os.path.join(args.output_dir, f'generated_motion_{i}.gif')
    np.save(npy_path, motion)
    print(f'  Saved: {npy_path} ({motion.shape})')

print('Done!')
