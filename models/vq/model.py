import random
import torch
import torch.nn as nn
from models.vq.encdec import Encoder, Decoder, Decoder_two_stages, Decoder_MOMASK
from models.vq.residual_vq import ResidualVQ

from collections import Counter
 
def calculate_top_k_code_usage(code_idx, top_k=10, verbose=True):
    """
    计算前 top_k 个码字的使用占比，并分析码字分布情况。
    
    参数:
        code_idx (list/np.array): 码字索引序列（如 [1, 5, 5, 2, ...]）
        top_k (int): 统计前 top_k 个码字的使用占比
        verbose (bool): 是否打印详细统计信息
    
    返回:
        dict: 包含以下字段:
            - top_k_usage_ratio: 前 top_k 个码字的使用占比
            - top_k_codes: 前 top_k 个码字及其使用次数
            - total_usage: 总使用次数
            - nb_unique_codes: 唯一码字数量
    """
    code_counts = Counter(code_idx)
    unique_codes = list(code_counts.keys())
    total_usage = sum(code_counts.values())
    nb_unique_codes = len(unique_codes)
    
    sorted_codes = sorted(code_counts.items(), key=lambda x: x[1], reverse=True)
    top_k_codes = sorted_codes[:top_k]
    top_k_usage = sum(count for _, count in top_k_codes)
    top_k_usage_ratio = top_k_usage / total_usage
    
    if verbose:
        print(f"总使用次数: {total_usage}")
        print(f"唯一码字数量: {nb_unique_codes}")
        print(f"前 {top_k} 个码字的使用占比: {top_k_usage_ratio*100:.2f}%")
        print("\n前 {} 个码字详情:".format(top_k))
        for code, count in top_k_codes:
            print(f"  码字 {code}: {count} 次 ({count/total_usage*100:.2f}%)")
    
    return {
        "top_k_usage_ratio": top_k_usage_ratio,
        "top_k_codes": top_k_codes,
        "total_usage": total_usage,
        "nb_unique_codes": nb_unique_codes
    }

class RVQVAE(nn.Module):
    def __init__(self,
                 args,
                 input_width=263,
                 nb_code=1024,
                 code_dim=512,
                 output_emb_width=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):

        super().__init__()
        assert output_emb_width == code_dim
        self.code_dim = code_dim
        self.num_code = nb_code
        self.encoder = Encoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.decoder = Decoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm, final_out_dim=66) #for 2d-3d
        rvqvae_config = {
            'num_quantizers': args.num_quantizers,
            'shared_codebook': args.shared_codebook,
            'quantize_dropout_prob': args.quantize_dropout_prob,
            'quantize_dropout_cutoff_index': 0,
            'nb_code': nb_code,
            'code_dim':code_dim, 
            'args': args,
        }
        self.quantizer = ResidualVQ(**rvqvae_config)

    def preprocess(self, x):
        x = x.permute(0, 2, 1).float()
        return x

    def postprocess(self, x):
        x = x.permute(0, 2, 1)
        return x

    def encode(self, x):
        N, T, _ = x.shape
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        code_idx, all_codes = self.quantizer.quantize(x_encoder, return_latent=True)
        return code_idx, all_codes

    def forward(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)

        #                                                                 force_dropout_index=0) #TODO hardcode
        x_quantized, code_idx, commit_loss, perplexity, quantizer_index_0 = self.quantizer(x_encoder, sample_codebook_temp=0.5)
        x_out = self.decoder(x_quantized)
        return x_out, commit_loss, perplexity, x_encoder

    def forward_decoder(self, x):
        x_d = self.quantizer.get_codes_from_indices(x)
        x = x_d.sum(dim=0).permute(0, 2, 1)

        x_out = self.decoder(x)
        return x_out
    
    def encoder_only(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        return x_encoder
    
class RVQVAE_no_share(nn.Module):
    def __init__(self,
                 args,
                 input_width=263,
                 nb_code=1024,
                 code_dim=512,
                 output_emb_width=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):

        super().__init__()
        assert output_emb_width == code_dim
        self.code_dim = code_dim
        self.num_code = nb_code
        self.encoder = Encoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.encoder_new = Encoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.decoder = Decoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm, final_out_dim=input_width//2*3)
        rvqvae_config = {
            'num_quantizers': args.num_quantizers,
            'shared_codebook': args.shared_codebook,
            'quantize_dropout_prob': args.quantize_dropout_prob,
            'quantize_dropout_cutoff_index': 0,
            'nb_code': nb_code,
            'code_dim':code_dim, 
            'args': args,
        }
        self.quantizer = ResidualVQ(**rvqvae_config)

    def preprocess(self, x):
        x = x.permute(0, 2, 1).float()
        return x

    def postprocess(self, x):
        x = x.permute(0, 2, 1)
        return x

    def encode(self, x):
        N, T, _ = x.shape
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        code_idx, all_codes = self.quantizer.quantize(x_encoder, return_latent=True)
        return code_idx, all_codes

    def forward(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        x_encoder_new = self.encoder_new(x_in)

        #                                                                 force_dropout_index=0) #TODO hardcode
        x_quantized, code_idx, commit_loss, perplexity, quantizer_index_0 = self.quantizer(x_encoder, sample_codebook_temp=0.5)
        x_out = self.decoder(x_quantized)
        return x_out, commit_loss, perplexity, x_encoder, x_encoder_new

    def forward_decoder(self, x):
        x_d = self.quantizer.get_codes_from_indices(x)
        x = x_d.sum(dim=0).permute(0, 2, 1)

        x_out = self.decoder(x)
        return x_out
    
    def encoder_only(self, x):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        return x_encoder
    
class LengthEstimator(nn.Module):
    def __init__(self, input_size, output_size):
        super(LengthEstimator, self).__init__()
        nd = 512
        self.output = nn.Sequential(
            nn.Linear(input_size, nd),
            nn.LayerNorm(nd),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Dropout(0.2),
            nn.Linear(nd, nd // 2),
            nn.LayerNorm(nd // 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Dropout(0.2),
            nn.Linear(nd // 2, nd // 4),
            nn.LayerNorm(nd // 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(nd // 4, output_size)
        )

        self.output.apply(self.__init_weights)

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, text_emb):
        return self.output(text_emb)
    
class MotionDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )
        
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)
        
        mlp_layers = []
        in_dim = hidden_dim * 4  # 双向 GRU 输出
        for _ in range(num_layers):
            mlp_layers.append(nn.Linear(in_dim, hidden_dim))
            mlp_layers.append(nn.LeakyReLU(0.2))
            in_dim = hidden_dim
        mlp_layers.append(nn.Linear(hidden_dim, 1))
        mlp_layers.append(nn.Sigmoid())  # 输出真假概率
        
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x):
        B, T, C = x.shape

        feat = self.conv(x.transpose(1, 2))  # (B, hidden_dim, T)
        feat = feat.transpose(1, 2)  # (B, T, hidden_dim)

        feat, _ = self.gru(feat)  # (B, T, hidden_dim*2)

        mean_feat = feat.mean(dim=1)  # (B, hidden_dim*2)
        max_feat, _ = feat.max(dim=1) # (B, hidden_dim*2)
        pooled = torch.cat([mean_feat, max_feat], dim=-1)  # (B, hidden_dim*4)

        out = self.mlp(pooled)  # (B, 1)
        return out
    
class RVQVAE_MOMASK(nn.Module):
    def __init__(self,
                 args,
                 input_width=263,
                 nb_code=1024,
                 code_dim=512,
                 output_emb_width=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):

        super().__init__()
        assert output_emb_width == code_dim
        self.code_dim = code_dim
        self.num_code = nb_code
        self.encoder = Encoder(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.decoder = Decoder_MOMASK(input_width, output_emb_width, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        rvqvae_config = {
            'num_quantizers': args.num_quantizers,
            'shared_codebook': args.shared_codebook,
            'quantize_dropout_prob': args.quantize_dropout_prob,
            'quantize_dropout_cutoff_index': 0,
            'nb_code': nb_code,
            'code_dim':code_dim, 
            'args': args,
        }
        self.quantizer = ResidualVQ(**rvqvae_config)

    def preprocess(self, x):
        x = x.permute(0, 2, 1).float()
        return x

    def postprocess(self, x):
        x = x.permute(0, 2, 1)
        return x

    def encode(self, x, code_idx_real=None):
        N, T, _ = x.shape
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        if code_idx_real is not None:
            x_encoder += code_idx_real
        code_idx, all_codes = self.quantizer.quantize(x_encoder, return_latent=True)
        return code_idx, all_codes

    def forward(self, x, code_idx_real=None):
        x_in = self.preprocess(x)
        x_encoder = self.encoder(x_in)
        if code_idx_real is not None:
            x_encoder += code_idx_real

        #                                                                 force_dropout_index=0) #TODO hardcode
        x_quantized, code_idx, commit_loss, perplexity,_ = self.quantizer(x_encoder, sample_codebook_temp=0.5)

        x_out = self.decoder(x_quantized)
        return x_out, commit_loss, perplexity

    def forward_decoder(self, x):
        x_d = self.quantizer.get_codes_from_indices(x)
        x = x_d.sum(dim=0).permute(0, 2, 1)

        x_out = self.decoder(x)
        return x_out