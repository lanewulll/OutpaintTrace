import math
import torch
import torch.nn as nn

# 把图片分割成patch，同时做简单的线性映射
class PatchEmbedding(nn.Module):
    def __init__(self, in_channels=3, embed_dim=128, patch_size=16):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        # 用卷积将图片划分成小块，并把每个小块投影到 embed_dim 维度
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        x = self.proj(x)  # 输出形状：(B, embed_dim, H/patch_size, W/patch_size)
        B, E, H, W = x.shape
        x = x.flatten(2)  # 展平成 (B, embed_dim, N)
        x = x.transpose(1, 2)  # 调整成 (B, N, embed_dim)
        return x, (H, W)


# 生成位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=10000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, embed_dim)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 算位置编码缩放因子
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, embed_dim)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        # x: (B, N, E)，直接加上预计算的位置信息
        N = x.size(1)
        x = x + self.pe[:, :N]
        return x


# 融合Transformer：做全局分类&局部分割
class FusionTransformer(nn.Module):
    def __init__(self, in_channels=3, embed_dim=128, patch_size=16, num_layers=4, num_heads=4, num_classes=2):
        super(FusionTransformer, self).__init__()
        self.patch_embed = PatchEmbedding(in_channels, embed_dim, patch_size)
        # 分类token，给 Transformer 用来做全局分类
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = PositionalEncoding(embed_dim)
        
        # 用标准的 Transformer Encoder 层堆叠
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # 最后用全连接层做全局分类
        self.classifier = nn.Linear(embed_dim, num_classes)
        
        # 分割头：把每个token映射到一个局部区域的异常评分，后续重排成完整热图
        self.seg_head = nn.Linear(embed_dim, patch_size * patch_size)
    
    def forward(self, x):
        B = x.size(0)
        # 将输入划分为patch并映射，每个patch变成一个token
        tokens, (H_p, W_p) = self.patch_embed(x)  # tokens: (B, N, embed_dim)
        # 添加一个分类token到最前面
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        tokens = torch.cat((cls_tokens, tokens), dim=1)  # (B, 1+N, embed_dim)
        tokens = self.pos_embed(tokens)  # 加上位置编码
        
        # 调整形状---Transformer要求输入 (S, B, E)
        tokens = tokens.transpose(0, 1)  # (1+N, B, embed_dim)
        encoded = self.transformer_encoder(tokens)  # (1+N, B, embed_dim)
        encoded = encoded.transpose(0, 1)  # (B, 1+N, embed_dim)
        
        # 全局分类：只用第一个分类token
        cls_encoded = encoded[:, 0, :]  # (B, embed_dim)
        class_logits = self.classifier(cls_encoded)  # (B, num_classes)
        
        # 分割部分：剩余的token用于生成局部异常评分热图
        seg_tokens = encoded[:, 1:, :]  # (B, N, embed_dim)
        # 用seg_head映射到每个patch内部的评分
        seg_scores = self.seg_head(seg_tokens)  # (B, N, patch_size*patch_size)
        # 把评分重塑成 (B, N, patch_size, patch_size)
        seg_scores = seg_scores.view(B, seg_tokens.size(1), self.patch_embed.patch_size, self.patch_embed.patch_size)
        seg_heatmap = seg_scores.view(B, H_p, self.patch_embed.patch_size, W_p, self.patch_embed.patch_size)
        seg_heatmap = seg_heatmap.permute(0, 1, 3, 2, 4).contiguous()
        seg_heatmap = seg_heatmap.view(B, H_p * self.patch_embed.patch_size, W_p * self.patch_embed.patch_size)
        
        # 在输出前加个channel维度，保证分割热图形状为 (B, 1, H, W)
        return class_logits, seg_heatmap.unsqueeze(1)





if __name__ == '__main__':
    # 测试代码
    import torch
    texture_anomaly = torch.rand(1, 256, 256)  # 模拟边界纹理异常热图
    light_anomaly = torch.rand(1, 256, 256)      # 模拟光影异常热图
    high_freq = torch.rand(1, 256, 256)            # 模拟高频能量分布图
    # 把三个异常热图叠成3通道
    # 假设你只想用纹理异常热图，那你可以这么做：
    
    fused_features = torch.cat([texture_anomaly], dim=0).unsqueeze(0)  # (1, 3, 256, 256)
    #fused_features = torch.cat([texture_anomaly, light_anomaly, high_freq], dim=0).unsqueeze(0)  # (1, 3, 256, 256)
    
    model = FusionTransformer(in_channels=1, embed_dim=128, patch_size=16, num_layers=4, num_heads=4, num_classes=2)
    class_logits, seg_heatmap = model(fused_features)
    print("Classification logits shape:", class_logits.shape)  # 应该是 (1, 2)
    print("Segmentation heatmap shape:", seg_heatmap.shape)      # 应该是 (1, 1, 256, 256)
