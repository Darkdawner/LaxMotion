import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

def make_fc_layer(in_feature, out_feature, with_relu=True, with_bn=True):
    modules = OrderedDict()
    fc = torch.nn.Linear(in_feature, out_feature)
    torch.nn.init.xavier_normal_(fc.weight)
    modules['fc'] = fc
    bn = torch.nn.LayerNorm(out_feature)
    relu = torch.nn.LeakyReLU(negative_slope=0.2)

    if with_bn is True:
        modules['bn'] = bn

    if with_relu is True:
        modules['relu'] = relu

    return torch.nn.Sequential(modules)

class Pose_Distribution(torch.nn.Module):
    def __init__(self, input_size, hidden_size, z_size):
        super(Pose_Distribution, self).__init__()
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, hidden_size)
        self.fc3 = torch.nn.Linear(hidden_size, z_size)
        self.fc4 = torch.nn.Linear(z_size, hidden_size)
        self.fc5 = torch.nn.Linear(hidden_size, hidden_size)
        self.fc6 = torch.nn.Linear(hidden_size, input_size)

    def forward(self, x):
        B,T,_ = x.size()
        x = x.view(B, -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        z = F.relu(self.fc3(x))
        x = F.relu(self.fc4(z))
        x = F.relu(self.fc5(x))
        out = self.fc6(x)

        return out.view(B, T, -1)
    
class Pose_Distribution_ST(torch.nn.Module):
    def __init__(self, frames_num, vec_num):
        super(Pose_Distribution_ST, self).__init__()
        
        self.spatial_fc1 = make_fc_layer(vec_num*2, 10, with_bn=True, with_relu=True)
        self.spatial_fc2 = make_fc_layer(10, 10, with_bn=True, with_relu=True)
        self.spatial_fc3 = make_fc_layer(10, vec_num*2, with_bn=False, with_relu=False)

        self.temporal_fc1 = make_fc_layer(frames_num, 64, with_bn=True, with_relu=True)
        self.temporal_fc2 = make_fc_layer(64, 64, with_bn=True, with_relu=True)
        self.temporal_fc3 = make_fc_layer(64, frames_num, with_bn=False, with_relu=False)

    def forward(self, x):
        
        x1 = self.spatial_fc1(x)
        x1 = self.spatial_fc2(x1)
        x1 = self.spatial_fc3(x1)

        x2 = self.temporal_fc1(x.permute(0,2,1))
        x2 = self.temporal_fc2(x2)
        x2 = self.temporal_fc3(x2).permute(0,2,1)

        return x1, x2

class ResidualFC(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.bn2 = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.fc1(x)
        x = x.permute(0,2,1)  # (batch, dim, seq_len)
        x = self.bn1(x)
        x = x.permute(0,2,1)  # 恢复顺序
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = x.permute(0,2,1)
        x = self.bn2(x)
        x = x.permute(0,2,1)
        
        return F.relu(x + residual)  # 残差连接

class ResidualConv1D(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, kernel_size=3, stride=1, dropout=0.1):
        super().__init__()
        self.pad = nn.ConstantPad1d((kernel_size//2, kernel_size//2), 0)  # 保持长度不变
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size, stride)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = nn.Conv1d(hidden_channels, out_channels, kernel_size, stride)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1, stride) if in_channels != out_channels else nn.Identity()
        
    def forward(self, x):
        residual = self.shortcut(x)
        x = self.pad(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.pad(x)
        x = self.conv2(x)
        x = self.bn2(x)
        
        return F.relu(x + residual)

class TemporalAttention(nn.Module):
    def __init__(self, seq_len, channel_dim, hidden_dim=64):
        super().__init__()
        self.query = nn.Linear(channel_dim, hidden_dim)
        self.key = nn.Linear(channel_dim, hidden_dim)
        self.value = nn.Linear(channel_dim, channel_dim)  # 输出维度保持为序列长度
        self.scale = torch.sqrt(torch.tensor(hidden_dim, dtype=torch.float32))
        
    def forward(self, x):
        x = x.permute(0, 2, 1)
        batch_size = x.size(0)
        
        q = self.query(x)  # (batch, seq_len, hidden_dim)
        k = self.key(x)    # (batch, seq_len, hidden_dim)
        v = self.value(x)  # (batch, channel_dim, channel_dim)
        
        attn_scores = torch.matmul(q, k.transpose(1, 2)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        output = torch.matmul(attn_weights, v)
        return output.permute(0, 2, 1)  # 恢复为 (batch, channels, seq_len)

class Pose_Distribution_ST_New(nn.Module):
    def __init__(self, frames_num=196, vec_num=21, dropout=0.1):
        super().__init__()
        self.vec_dim = vec_num * 2  # 42维（21*2）
        self.frame_num = frames_num  # 196
        
        self.spatial_branch = nn.Sequential(
            ResidualFC(self.vec_dim, 96, 128, dropout),
            ResidualFC(128, 128, 128, dropout),
            ResidualFC(128, 160, 160, dropout),
            ResidualFC(160, 96, 64, dropout),
            ResidualFC(64, 48, self.vec_dim, dropout)  # 输出与输入维度一致（42）
        )
        
        self.temporal_branch = nn.Sequential(
            ResidualConv1D(self.vec_dim, 96, 128, kernel_size=5, dropout=dropout),
            ResidualConv1D(128, 128, 128, kernel_size=3, dropout=dropout),
            ResidualConv1D(128, 160, 160, kernel_size=7, dropout=dropout),
            TemporalAttention(seq_len=frames_num, channel_dim=160),
            ResidualConv1D(160, 96, 64, kernel_size=3, dropout=dropout),
            ResidualConv1D(64, 48, self.vec_dim, kernel_size=1, dropout=dropout)
        )
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.vec_dim,
            num_heads=6,  # 42维可被6整除
            dropout=dropout,
            batch_first=True
        )
        
        self.final_proj = nn.Linear(self.vec_dim, self.vec_dim)

    def forward(self, x):
        
        spatial_out = self.spatial_branch(x)  # (B, 196, 42)
        
        x_temporal = x.permute(0, 2, 1)  # (B, 42, 196)
        temporal_out = self.temporal_branch(x_temporal)  # (B, 42, 196)
        temporal_out = temporal_out.permute(0, 2, 1)  # 恢复为 (B, 196, 42)
        
        fused_out, _ = self.cross_attention(
            query=spatial_out,
            key=temporal_out,
            value=temporal_out
        )  # (B, 196, 42)
        
        final_out = self.final_proj(fused_out)
        
        return spatial_out, temporal_out, final_out
    
class Pose_Distribution_ST_TextCond(nn.Module):
    def __init__(self, frames_num=196, vec_num=21, text_feat_dim=512, dropout=0.1):
        super().__init__()
        self.motion_dim = vec_num * 6  # 126
        self.text_feat_dim = text_feat_dim
        self.frame_num = frames_num
        self.concat_dim = self.motion_dim * 2 + 3  # 126 + 126 = 252 after cat

        self.text_mapper = nn.Sequential(
            nn.Linear(text_feat_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.motion_dim)  # -> (B, 126)
        )

        self.spatial_branch = nn.Sequential(
            ResidualFC(self.concat_dim, 128, 128, dropout),
            ResidualFC(128, 128, 160, dropout),
            ResidualFC(160, 160, 128, dropout),
            ResidualFC(128, 64, 64, dropout),
            ResidualFC(64, 48, self.motion_dim, dropout)  # 输出重建motion
        )

        self.temporal_branch = nn.Sequential(
            ResidualConv1D(self.concat_dim, 128, 128, kernel_size=5, dropout=dropout),
            ResidualConv1D(128, 128, 160, kernel_size=3, dropout=dropout),
            ResidualConv1D(160, 160, 160, kernel_size=7, dropout=dropout),
            TemporalAttention(seq_len=frames_num, channel_dim=160),
            ResidualConv1D(160, 64, 64, kernel_size=3, dropout=dropout),
            ResidualConv1D(64, 48, self.motion_dim, kernel_size=1, dropout=dropout)
        )

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.motion_dim,
            num_heads=3,
            dropout=dropout,
            batch_first=True
        )

        self.final_proj = nn.Linear(self.motion_dim, self.motion_dim)

    def forward(self, x, text_feat, trajectory_3D=None):
        """
        x: (B, 196, 126) - motion
        text_feat: (B, 512) - text encoding
        """
        B, T, D = x.size()

        text_embed = self.text_mapper(text_feat)  # (B, 126)
        text_broadcast = text_embed.unsqueeze(1).repeat(1, T, 1)  # (B, 196, 126)

        x_cat = torch.cat([x, text_broadcast, trajectory_3D], dim=-1)  # (B, 196, 252+3)

        spatial_out = self.spatial_branch(x_cat)  # (B, 196, 126)

        x_temporal = x_cat.permute(0, 2, 1)  # (B, 252, 196)
        temporal_out = self.temporal_branch(x_temporal)  # (B, 126, 196)
        temporal_out = temporal_out.permute(0, 2, 1)  # (B, 196, 126)

        fused_out, _ = self.cross_attention(
            query=spatial_out,
            key=temporal_out,
            value=temporal_out
        )  # (B, 196, 126)

        final_out = self.final_proj(fused_out)  # (B, 196, 126)

        return final_out