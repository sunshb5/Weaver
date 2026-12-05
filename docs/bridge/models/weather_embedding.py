"""
气象数据嵌入层

本文件实现了气象数据的嵌入处理，是 Stormer 模型的数据预处理核心。

功能概述：
  1. 变量 Token 化 (Variable Tokenization):
     为每个气象变量（如温度、风速、气压等）使用独立的 PatchEmbed 层，
     将 2D 气象场分割成 patch 并嵌入为 token。

  2. 变量嵌入 (Variable Embedding):
     为每个 token 添加变量标识嵌入，告诉模型这个 token 属于哪个变量。
     使用正弦余弦位置编码的变体。

  3. 位置编码 (Positional Embedding):
     使用 2D 正弦余弦位置编码，编码 patch 在气象场中的空间位置。

  4. 变量聚合 (Variable Aggregation):
     使用可学习的查询向量和交叉注意力机制，将同一空间位置的不同
     变量 token 聚合为一个统一的表示。

设计思想：
  - 每个变量使用独立的嵌入层，因为不同变量的物理含义和数值范围差异很大
  - 变量聚合使用注意力机制而非简单拼接，让模型自动学习变量间的交互关系
  - 使用正弦余弦位置编码而非可学习位置编码，具有更好的外推能力

数据流：
  输入 (B, V, H, W) -> 各变量独立 patch 化 -> (B, V, L, D)
  -> 添加变量嵌入 + 位置编码 -> 变量聚合 -> (B, L, D)
"""

from functools import lru_cache

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import PatchEmbed, trunc_normal_

from stormer.utils.pos_embed import get_2d_sincos_pos_embed, get_1d_sincos_pos_embed_from_grid


class WeatherEmbedding(nn.Module):
    """
    气象数据嵌入层

    将多变量气象场转换为 Transformer 可处理的 token 序列。

    核心组件：
      - token_embeds: 每个变量独立的 PatchEmbed 层
      - channel_embed: 变量标识嵌入
      - channel_query + channel_agg: 变量聚合的注意力机制
      - pos_embed: 2D 空间位置编码

    输入输出：
      输入: (B, V, H, W) 的气象场张量 + 变量名称列表
      输出: (z_agg, X)
        - z_agg: (B, L, D) 聚合 token 序列（供空间注意力），L = H/p * W/p
        - X:     (B, L, V, d_ch) 通道旁支（供 71×71 跨通道注意力）
    """
    def __init__(
        self,
        variables,      # 气象变量名称列表
        img_size,       # 输入图像尺寸 (H, W)
        patch_size=2,   # patch 大小
        embed_dim=1024, # 嵌入维度
        num_heads=16,   # 注意力头数（用于变量聚合）
        d_ch=128,       # 通道旁支维度（供 TSA 的 71×71 跨通道注意力使用）
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.variables = variables

        # === 变量 Token 化 ===
        # 为每个气象变量创建独立的 PatchEmbed 层
        # 这是因为不同变量（如温度 vs 风速）的物理含义和数值范围差异很大
        # 独立的嵌入层让每个变量学习适合自己的 patch 表示
        self.token_embeds = nn.ModuleList(
            [PatchEmbed(None, patch_size, 1, embed_dim) for i in range(len(variables))]
        )
        # === 变量 Token 化（方案 B：128 维通道旁支独立卷积）===
        # TSA 变量注意力线 X 直接从独立卷积提取 128 维，替代 channel_proj 的 1024→128 压缩
        # 每个变量一个独立的 128 维 PatchEmbed（卷积核变量特异）
        self.token_embeds_128 = nn.ModuleList(
            [PatchEmbed(None, patch_size, 1, d_ch) for i in range(len(variables))]
        )
        # 计算 patch 数量：L = (H/p) * (W/p)
        self.num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)

        # === 变量嵌入 ===
        # 为每个 token 添加变量标识，告诉模型这个 token 属于哪个变量
        # 这对于后续的变量聚合非常重要
        self.channel_embed, self.channel_map = self.create_var_embedding(embed_dim)

        # === 变量聚合 ===
        # 使用可学习的查询向量和交叉注意力机制聚合同一位置的不同变量
        # channel_query: 可学习的查询向量，形状为 (1, 1, D)
        # channel_agg: 多头交叉注意力层
        self.channel_query = nn.Parameter(torch.zeros(1, 1, embed_dim), requires_grad=True)
        self.channel_agg = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)


        # === 变量嵌入（方案 B：128 维通道旁支独立变量嵌入）===
        # 与 1024 维变量嵌入分开，128 维线用自己的一套变量身份向量
        self.channel_embed_128, _ = self.create_var_embedding(d_ch)

        # === 空间位置编码 ===
        # 使用可学习的位置编码（实际初始化为正弦余弦编码）
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, embed_dim), requires_grad=True)
        # 方案 B：128 维通道旁支独立位置编码（空间坐标对变量线同样重要）
        self.pos_embed_128 = nn.Parameter(torch.zeros(1, self.num_patches, d_ch), requires_grad=True)

        # 初始化权重
        self.initialize_weights()

    def initialize_weights(self):
        """
        初始化权重

        初始化策略：
          1. 位置编码：使用 2D 正弦余弦编码初始化
          2. 变量嵌入：使用 1D 正弦余弦编码初始化
          3. PatchEmbed 层：使用截断正态分布初始化
          4. 其他线性层和 LayerNorm：标准初始化
        """
        # 初始化 2D 空间位置编码
        # 正弦余弦编码能更好地表示空间关系，且具有外推能力
        pos_embed = get_2d_sincos_pos_embed(
            self.pos_embed.shape[-1],
            int(self.img_size[0] / self.patch_size),  # 高度方向的 patch 数
            int(self.img_size[1] / self.patch_size),  # 宽度方向的 patch 数
            cls_token=False,
        )
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # 初始化 1D 变量嵌入
        # 使用正弦余弦编码为每个变量分配唯一的嵌入向量
        channel_embed = get_1d_sincos_pos_embed_from_grid(self.channel_embed.shape[-1], np.arange(len(self.variables)))
        self.channel_embed.data.copy_(torch.from_numpy(channel_embed).float().unsqueeze(0))
        # 方案 B：128 维变量嵌入同样用 1D sincos 初始化
        channel_embed_128 = get_1d_sincos_pos_embed_from_grid(self.channel_embed_128.shape[-1], np.arange(len(self.variables)))
        self.channel_embed_128.data.copy_(torch.from_numpy(channel_embed_128).float().unsqueeze(0))

        # 初始化 2D 位置编码（方案 B：128 维线）
        pos_embed_128 = get_2d_sincos_pos_embed(
            self.pos_embed_128.shape[-1],
            int(self.img_size[0] / self.patch_size),
            int(self.img_size[1] / self.patch_size),
            cls_token=False,
        )
        self.pos_embed_128.data.copy_(torch.from_numpy(pos_embed_128).float().unsqueeze(0))

        # 初始化 PatchEmbed 的投影层
        for i in range(len(self.token_embeds)):
            w = self.token_embeds[i].proj.weight.data
            trunc_normal_(w.view([w.shape[0], -1]), std=0.02)
        # 方案 B：128 维卷积同样截断正态初始化
        for i in range(len(self.token_embeds_128)):
            w = self.token_embeds_128[i].proj.weight.data
            trunc_normal_(w.view([w.shape[0], -1]), std=0.02)

        # 初始化其他线性层和 LayerNorm
        self.apply(self._init_weights)

    def _init_weights(self, m):
        """
        单个模块的权重初始化

        Args:
            m: 待初始化的模块
        """
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def create_var_embedding(self, dim):
        """
        创建变量嵌入参数和变量名到索引的映射

        Args:
            dim: 嵌入维度

        Returns:
            var_embed: 可学习的变量嵌入参数，形状为 (1, num_vars, dim)
            var_map: 变量名到索引的字典映射
        """
        var_embed = nn.Parameter(torch.zeros(1, len(self.variables), dim), requires_grad=True)
        var_map = {}
        idx = 0
        for var in self.variables:
            var_map[var] = idx
            idx += 1
        return var_embed, var_map

    @lru_cache(maxsize=None)
    def get_var_ids(self, vars, device):
        """
        获取变量名称对应的索引 ID

        使用 lru_cache 缓存结果，避免重复计算。

        Args:
            vars: 变量名称元组
            device: 目标设备

        Returns:
            变量索引张量
        """
        ids = np.array([self.channel_map[var] for var in vars])
        return torch.from_numpy(ids).to(device)

    def get_var_emb(self, var_emb, vars):
        """
        根据变量名称获取对应的变量嵌入

        Args:
            var_emb: 所有变量的嵌入参数，形状为 (1, num_vars, D)
            vars: 变量名称元组

        Returns:
            选中的变量嵌入，形状为 (1, len(vars), D)
        """
        ids = self.get_var_ids(vars, var_emb.device)
        return var_emb[:, ids, :]

    def aggregate_variables(self, x: torch.Tensor):
        """
        聚合同一空间位置的不同变量 token

        使用可学习的查询向量通过交叉注意力机制，
        将 V 个变量 token 聚合为 1 个统一表示。

        设计思想：
          - 查询向量是可学习的，学习"如何聚合变量信息"
          - 键和值来自同一位置的不同变量 token
          - 注意力权重自动学习变量间的重要性和交互关系

        Args:
            x: 变量 token 序列，形状为 (B, V, L, D)

        Returns:
            聚合后的 token 序列，形状为 (B, L, D)
        """
        b, _, l, _ = x.shape
        # 重排维度：(B, V, L, D) -> (B, L, V, D)
        x = torch.einsum("bvld->blvd", x)
        # 展平 batch 和 spatial 维度：(B*L, V, D)
        x = x.flatten(0, 1)

        # 准备查询向量：(1, 1, D) -> (B*L, 1, D)
        var_query = self.channel_query.repeat_interleave(x.shape[0], dim=0)
        # 交叉注意力：查询为可学习向量，键值为变量 token
        # 输出形状：(B*L, 1, D)
        x, _ = self.channel_agg(var_query, x, x)
        x = x.squeeze()  # (B*L, D)

        # 恢复 batch 和 spatial 维度：(B*L, D) -> (B, L, D)
        x = x.unflatten(dim=0, sizes=(b, l))
        return x

    def forward(self, x: torch.Tensor, variables):
        """
        前向传播：将气象场转换为 token 序列

        完整流程：
          1. 变量 Token 化：每个变量独立 patch 化 -> (B, V, L, D)
          2. 添加变量嵌入：标识每个 token 属于哪个变量
          3. 添加位置编码：编码 patch 的空间位置
          4. 变量聚合：将同一位置的 V 个变量 token 聚合为 1 个

        Args:
            x: 输入气象场，形状为 (B, V, H, W)
            variables: 变量名称列表或元组

        Returns:
            z_agg: 聚合后的 token 序列，形状为 (B, L, D)，L = H/p * W/p
            X: 通道旁支，形状为 (B, L, V, d_ch)，供 TSA 的 71×71 跨通道注意力使用
        """
        # 确保 variables 是元组（用于 lru_cache）
        if isinstance(variables, list):
            variables = tuple(variables)

        # 保留原始输入（方案 B 的 128 维独立卷积也要从原始场切 patch）
        x_orig = x

        # === Step 1: 变量 Token 化 ===
        # 为每个变量使用对应的 PatchEmbed 层进行 patch 化
        embeds = []
        var_ids = self.get_var_ids(variables, x.device)

        for i in range(len(var_ids)):
            id = var_ids[i]
            # 提取单个变量 (B, 1, H, W)，通过对应的 PatchEmbed 层
            # 输出形状：(B, L, D)
            embed_variable = self.token_embeds[id](x[:, i : i + 1])
            embeds.append(embed_variable)
        # 堆叠所有变量：(B, V, L, D)
        x = torch.stack(embeds, dim=1)

        # === Step 2: 添加变量嵌入 ===
        # 告诉模型每个 token 属于哪个变量
        var_embed = self.get_var_emb(self.channel_embed, variables)
        # (1, V, 1, D) 广播到 (B, V, L, D)
        x = x + var_embed.unsqueeze(2)

        # === Step 3: 添加空间位置编码 ===
        # (1, 1, L, D) 广播到 (B, V, L, D)
        x = x + self.pos_embed.unsqueeze(1)

        # === Step 4: 变量聚合 + 通道旁支 ===
        per_channel = x  # (B, V, L, D)
        # 变量聚合：将同一位置的 V 个变量 token 聚合为 1 个，作为空间注意力的工作表示
        z_agg = self.aggregate_variables(per_channel)  # (B, L, D)

        # === Step 5 (方案 B): 通道旁支从独立 128 卷积提取 ===
        # 每个变量用自己的 128 维 PatchEmbed 直接切 patch → (B, V, L, d_ch)
        embeds_128 = []
        for i in range(len(var_ids)):
            id = var_ids[i]
            embed_128 = self.token_embeds_128[id](x_orig[:, i : i + 1])
            embeds_128.append(embed_128)
        X = torch.stack(embeds_128, dim=1)  # (B, V, L, d_ch)
        # 加 128 维变量嵌入 + 128 维位置编码（信息注入与 1024 线各自独立）
        var_embed_128 = self.get_var_emb(self.channel_embed_128, variables)
        X = X + var_embed_128.unsqueeze(2)
        X = X + self.pos_embed_128.unsqueeze(1)
        # (B, L, V, d_ch) 位置在外，变量在中间
        X = torch.einsum("bvld->blvd", X)

        return z_agg, X

    def get_per_channel(self, x: torch.Tensor, variables):
        """
        只返回 per_channel（含 var_embed + pos_embed，不聚合），
        供 StormerTSAAlt 使用（聚合和变量注意力的顺序与原始 Stormer 不同）。

        Args:
            x: 输入气象场 (B, V, H, W)
            variables: 变量名称列表

        Returns:
            per_channel (B, L, V, D)，位置在外、变量在中间
        """
        if isinstance(variables, list):
            variables = tuple(variables)
        var_ids = self.get_var_ids(variables, x.device)

        # 逐变量 PatchEmbed
        embeds = []
        for i in range(len(var_ids)):
            id = var_ids[i]
            embed_variable = self.token_embeds[id](x[:, i : i + 1])
            embeds.append(embed_variable)
        per_ch = torch.stack(embeds, dim=1)  # (B, V, L, D)

        # 加变量嵌入 + 位置编码
        var_embed = self.get_var_emb(self.channel_embed, variables)
        per_ch = per_ch + var_embed.unsqueeze(2)
        per_ch = per_ch + self.pos_embed.unsqueeze(1)

        # (B, V, L, D) → (B, L, V, D)  位置在外，变量在中间
        per_ch = torch.einsum("bvld->blvd", per_ch)
        return per_ch