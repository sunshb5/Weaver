"""
StormerVarFirst（方案 A）：双线循环 变量→空间→变量 + naive 71×71 + K-query 桥2

stormer.py 原样不动，本文件独立实现方案 A 的改动：
  1. 每层循环顺序：变量注意力 → 桥2 → 空间注意力 → 桥1（最后一层跳过桥1）
     - 桥1 在层尾用【本层刚传播完】的 z_agg 广播，下一层变量注意力拿到新鲜空间上下文
  2. 变量注意力：channel_k=None → naive ChannelBlock（每位置全 71×71），去掉 K=9 gather
  3. 桥2：ChannelPoolK（K 个固定可学习 query 交叉注意力 71→K，proj K·d_ch→hidden）+ 零初始化门
  4. 桥1：共享投影 down_proj(1024→128) × 每变量标量 per_var_scale（init=1，初始退化为纯广播）

与原始双线 Stormer 共用：嵌入 WeatherEmbedding、空间块 blocks、变量块 channel_blocks、
桥1 投影 down_proj、输出头 head。
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .stormer import Stormer, ChannelPool, CrossAttn


class ChannelPoolK(nn.Module):
    """桥2 的 K-query 版：K 个固定可学习 query 交叉注意力聚合（71→K），proj 到 hidden_size。

    相比 ChannelPool（K=1），K 个 query 得到 K 个摘要（K·d_ch），proj 输入更宽，
    注入 z_agg 的 rank 更大（≤K·d_ch），保留更多变量信息。K=4 → proj(512→1024)。
    """
    def __init__(self, d_ch, hidden_size, num_heads, K=4):
        super().__init__()
        self.K = K
        self.queries = nn.Parameter(torch.randn(K, d_ch) * 0.02)  # K 个固定可学习 query（小、互异）
        self.agg = CrossAttn(d_ch, num_heads)
        self.proj = nn.Linear(K * d_ch, hidden_size)

    def forward(self, X):
        """X: (B, L, C, d_ch) → (B, L, hidden_size)"""
        B, L, C, D = X.shape
        x = X.reshape(B * L, C, D)                              # (B*L, 71, 128)
        q = self.queries.unsqueeze(0).expand(B * L, self.K, D)  # (B*L, K, 128)
        out = self.agg(q, x)                                    # (B*L, K, 128)
        out = out.reshape(B, L, self.K * D)                     # (B, L, K*128)
        out = self.proj(out)                                    # (B, L, hidden_size)
        return out


class StormerVarFirst(Stormer):
    """
    方案 A：双线循环（变量注意力→桥2→空间→桥1）+ naive 71×71 + K-query 桥2。

    继承 Stormer 的嵌入/空间块/变量块/down_proj/head，只做三处改动：
      - channel_pool → ChannelPoolK（pool_k>1 时）
      - 新增 gate_pool（桥2 零初始化门）、per_var_scale（桥1 每变量标量）
      - 重写 _dual_stage 为新循环顺序
    """

    def __init__(
        self,
        in_img_size,
        variables,
        patch_size=2,
        hidden_size=1024,
        depth=16,
        num_heads=16,
        mlp_ratio=4.0,
        use_gated_mlp=False,
        d_ch=128,
        channel_num_heads=4,
        use_activation_checkpointing=False,
        channel_k=None,          # 方案 A 应为 None（naive ChannelBlock 每位置 71×71）
        pool_k=4,                # 桥2 的 query 数（K 个固定可学习 query）
    ):
        # 构建原始 Stormer（channel_k=None → naive ChannelBlock）
        super().__init__(
            in_img_size=in_img_size,
            variables=variables,
            patch_size=patch_size,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            use_gated_mlp=use_gated_mlp,
            d_ch=d_ch,
            channel_num_heads=channel_num_heads,
            use_activation_checkpointing=use_activation_checkpointing,
            channel_k=channel_k,
        )
        self.depth = depth
        self.pool_k = pool_k

        # 桥2：换成 K-query 版（pool_k>1）
        if pool_k is not None and pool_k > 1:
            self.channel_pool = ChannelPoolK(d_ch, hidden_size, channel_num_heads, K=pool_k)

        # 桥2 零初始化门：变量先时 pool 输出直接喂空间块，保证 init 不污染主线
        self.gate_pool = nn.Parameter(torch.zeros(1, 1, hidden_size))
        # 桥1 每变量标量：每变量缩放共享投影，init=1（初始退化为纯广播，训练中学习区分吸收强度）
        self.per_var_scale = nn.Parameter(torch.ones(len(variables), 1))

    def _dual_stage(self, z_agg, X, c, i):
        """方案 A 循环：变量注意力 → 桥2 → 空间 → 桥1（最后一层跳过桥1）"""
        if self.use_activation_checkpointing:
            # 通道阶段（变量注意力 naive 71×71 + 桥2）是显存大头，反传重算前向以省显存，保住 batch=4
            X, z_agg = checkpoint(self._var_stage, X, z_agg, c, i, use_reentrant=False)
        else:
            X, z_agg = self._var_stage(X, z_agg, c, i)
        z_agg = self.blocks[i](z_agg, c)                              # ③ 空间注意力（不检查点）
        if i < self.depth - 1:                                        # ④ 桥1: 用本层刚传播完的 z_agg
            X = X + self.down_proj(z_agg).unsqueeze(2) * self.per_var_scale
        return z_agg, X

    def _var_stage(self, X, z_agg, c, i):
        """① 变量注意力 naive 71×71 + ② 桥2（K query + 零初始化门）"""
        X = self.channel_blocks[i](X, c)
        z_agg = z_agg + self.gate_pool * self.channel_pool(X)
        return X, z_agg
