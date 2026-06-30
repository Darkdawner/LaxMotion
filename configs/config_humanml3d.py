import os

class cfg:
    # Data paths (modify these according to your data location)
    data_root = os.environ.get('LAXMOTION_DATA_ROOT', '../../datasets/HumanML3D')
    dataset_file_path = os.path.join(data_root, 'new_joints/')
    text_file_path = os.path.join(data_root, 'texts/')
    train_txt = os.path.join(data_root, 'train.txt')
    test_txt = os.path.join(data_root, 'test.txt')

    # Normalization statistics (set via environment or override)
    stats_dir = os.environ.get('LAXMOTION_STATS_DIR', './datasets')

    # Motion
    joint_num = 22
    n_frame_pre = 196

    # Network
    num_layers = 8
    num_heads = 8
    latent_dims = 512
    dropout = 0.1

    # Training (Transformer stage)
    batch_size = 128
    num_threads = 2
    base_lr = 2e-4
    weight_decay = 0
    warm_up_iters = 0
    warm_up_factor = 0.001
    max_iter = 250000
    device = 'cuda:0'
    sample_freq = 1000
    save_freq = 1000
    text_dropout_prob = 0.5
    guidance_scale = 5.0
    ema = True

    # Paths
    checkpoint_dir = './saved_checkpoints/'


class cfg_vq(cfg):
    """Override for VQ training stage (smaller lr, larger batch)."""
    batch_size = 256
    base_lr = 2e-5
    max_iter = 500000
    sample_freq = 3000
