"""
Stormer 模型核心架构

本文件实现了 Stormer 气象预报模型的核心网络结构。
Stormer 基于 Vision Transformer (ViT) 架构，结合 AdaLN-Zero 条件化机制，
通过时间间隔嵌入来控制模型的预报行为。

核心设计思想：
  1. AdaLN-Zero 条件化：通过自适应层归一化（Adaptive Layer Normalization）
     将时间间隔信息注入到 Transformer 的每一层，使模型能根据不同的
     时间间隔调整其行为。
  2. 差值预测：模型预测的是相邻时间步之间的状态差值，而非直接预测绝对值。
  3. Patch 化处理：将气象场分割成固定大小的 patch，作为 Transformer 的输入 token。

架构概览：
  输入气象场 -> WeatherEmbedding (patch化+变量聚合) ->
  N 层 AdaLN-Zero Transformer Block -> FinalLayer -> unpatchify -> 差值预测

关键组件：
  - modulate: AdaLN 的核心操作，对特征进行缩放和平移
  - TimestepEmbedder: 将标量时间间隔嵌入为向量
  - MemEffAttention: 使用 xformers 的高效注意力实现
  - Block: AdaLN-Zero Transformer 块
  - FinalLayer: 最终输出层，将特征映射回像素空间
  - Stormer: 完整的模型类
"""

import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_, Mlp
from torch.utils.checkpoint import checkpoint
from xformers.ops import memory_efficient_attention, unbind
from .weather_embedding import WeatherEmbedding


class GatedMlp(nn.Module):
    """门控 MLP（SwiGLU 风格）：act(gate(x)) * up(x) -> down

    相比标准 Mlp 多了 gate/up/down 三个独立投影，表达能力更强。
    参数量约为标准 MLP 的 1.5 倍。
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.gate_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=False)
        self.act_fn = act_layer()
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        x = self.drop(x)
        x = self.down_proj(x)
        return x


def modulate(x, shift, scale):
    """
    AdaLN 的核心操作：对特征进行自适应缩放和平移

    这是 DiT (Diffusion Transformer) 中引入的条件化机制。
    公式：y = x * (1 + scale) + shift
    其中 scale 和 shift 由条件信号（如时间间隔）生成。

    Args:
        x: 输入特征，形状为 (B, N, D)
        shift: 平移量，形状为 (B, D)
        scale: 缩放量，形状为 (B, D)

    Returns:
        调制后的特征，形状为 (B, N, D)
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    时间间隔嵌入器

    将标量的时间间隔值（如 6h、12h）嵌入为高维向量表示。
    这个嵌入向量会被注入到 Transformer 的每一层，作为条件信号。

    设计思想：
      使用简单的线性层将标量映射到高维空间。
      虽然简单，但对于时间间隔这种连续值已经足够有效。
    """
    def __init__(self, hidden_size):
        """
        Args:
            hidden_size: 嵌入向量的维度
        """
        super().__init__()
        self.mlp = nn.Linear(1, hidden_size)

    def forward(self, t):
        """
        Args:
            t: 时间间隔张量，形状为 (B,)

        Returns:
            时间间隔嵌入，形状为 (B, hidden_size)
        """
        # unsqueeze(-1) 将 (B,) 变为 (B, 1)，然后通过线性层映射到高维
        return self.mlp(t.unsqueeze(-1))


class MemEffAttention(nn.Module):
    """
    内存高效的多头自注意力模块

    使用 xformers 库的 memory_efficient_attention 实现，
    相比标准 PyTorch 实现，能显著减少内存占用并提升速度。

    设计思想：
      - 标准注意力的内存复杂度为 O(N^2)，对于高分辨率气象场来说开销很大
      - xformers 使用 FlashAttention 等优化技术，在不损失精度的情况下减少内存使用
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        proj_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        """
        Args:
            dim: 输入特征维度
            num_heads: 注意力头数
            qkv_bias: 是否为 QKV 投影添加偏置
            proj_bias: 是否为输出投影添加偏置
            attn_drop: 注意力权重的 dropout 率
            proj_drop: 输出投影的 dropout 率
        """
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads  # 每个头的维度
        self.scale = head_dim**-0.5  # 注意力缩放因子 (1/sqrt(d_k))

        # 将输入投影到 Q、K、V 三个空间
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        # 输出投影
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_bias=None):
        """
        Args:
            x: 输入特征，形状为 (B, N, C)，N 为 token 数量
            attn_bias: 可选的注意力偏置（如相对位置编码）

        Returns:
            注意力输出，形状为 (B, N, C)
        """
        B, N, C = x.shape
        # 一次性计算 Q、K、V，然后 reshape 为多头形式
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        # 拆分 Q、K、V：每个形状为 (B, N, num_heads, head_dim)
        q, k, v = unbind(qkv, 2)

        # 使用 xformers 的高效注意力计算
        x = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        x = x.reshape([B, N, C])  # 合并多头

        x = self.proj(x)       # 输出投影
        x = self.proj_drop(x)  # Dropout
        return x


class Block(nn.Module):
    """
    AdaLN-Zero Transformer 块

    这是 Stormer 的核心构建单元。与标准 Transformer 块不同，
    它使用 AdaLN-Zero 机制将条件信息（时间间隔）注入到每一层。

    AdaLN-Zero 的工作原理：
      1. 从条件信号 c 生成 6 个调制参数：shift_msa, scale_msa, gate_msa,
         shift_mlp, scale_mlp, gate_mlp
      2. 对注意力层：先用 shift/scale 调制 LayerNorm 输出，再用 gate 控制输出强度
      3. 对 MLP 层：同样的调制方式

    为什么用 AdaLN-Zero：
      - 比简单的条件拼接更有效
      - gate 机制让模型学会根据条件选择性地激活/抑制某些层
      - 初始化时 gate=0，相当于恒等映射，有助于训练稳定性
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0,
                 use_gated_mlp=False, **block_kwargs):
        """
        Args:
            hidden_size: 隐藏层维度
            num_heads: 注意力头数
            mlp_ratio: MLP 隐藏层维度与输入维度的比值
            use_gated_mlp: 是否使用 GatedMlp（SwiGLU 风格）替代标准 Mlp
        """
        super().__init__()
        # LayerNorm 不使用可学习的仿射参数（由 AdaLN 提供）
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MemEffAttention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        # 使用近似 GELU 激活函数（tanh 近似，计算更快）
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if use_gated_mlp:
            self.mlp = GatedMlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                                act_layer=approx_gelu, drop=0)
        else:
            self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        # AdaLN 调制网络：从条件信号生成 6 个调制参数
        # 6 个参数分别对应：注意力的 shift/scale/gate + MLP 的 shift/scale/gate
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),  # 激活函数
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)  # 映射到 6 倍维度
        )

    def forward(self, x, c):
        """
        Args:
            x: 输入特征，形状为 (B, N, D)
            c: 条件信号（时间间隔嵌入），形状为 (B, D)

        Returns:
            输出特征，形状为 (B, N, D)
        """
        # 从条件信号生成 6 个调制参数，每个形状为 (B, D)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        # 自注意力子层：AdaLN 调制 + 门控残差连接
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        # MLP 子层：AdaLN 调制 + 门控残差连接
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class ChannelBlock(nn.Module):
    """
    TSA 的 Stage B：跨通道注意力（71×71）

    对通道旁支 X (B, L, C, d_ch) 在变量轴 C 上做自注意力：
    每个位置的 71 个变量互相参考（71×71），变量身份保留。
    与空间 Block 一样使用 AdaLN-Zero 时间条件化。

    与 Stage A（空间注意力）的区别：
      - Stage A: 在 L 轴（位置）上注意力，8192 个 token，跑在 z_agg 上
      - Stage B: 在 C 轴（变量）上注意力，71 个 token/位置，跑在 X 上
    """
    def __init__(self, d_ch, num_heads, hidden_size, mlp_ratio=4.0, **block_kwargs):
        """
        Args:
            d_ch: 通道旁支维度
            num_heads: 71×71 注意力的头数（需整除 d_ch）
            hidden_size: 时间条件嵌入维度（用于 adaLN 调制）
            mlp_ratio: MLP 隐藏层维度与 d_ch 的比值
        """
        super().__init__()
        # LayerNorm 不使用可学习的仿射参数（由 AdaLN 提供）
        self.norm1 = nn.LayerNorm(d_ch, elementwise_affine=False, eps=1e-6)
        self.attn = MemEffAttention(d_ch, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(d_ch, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(d_ch * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=d_ch, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        # AdaLN 调制网络：从时间条件 c 生成 6 个调制参数
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * d_ch, bias=True)
        )

    def forward(self, X, c):
        """
        Args:
            X: 通道旁支，形状为 (B, L, C, d_ch)，C 为变量数
            c: 时间条件嵌入，形状为 (B, hidden_size)

        Returns:
            更新后的通道旁支，形状为 (B, L, C, d_ch)
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        B, L, C, D = X.shape

        # AdaLN 调制（4D 版，不能直接复用 modulate——那个只处理 3D (B,N,D)）
        # shift/scale/gate 都是 (B, d_ch)，需要 unsqueeze 到 (B,1,1,D) 才能在 (B,L,C,D) 上广播
        shift_msa = shift_msa.unsqueeze(1).unsqueeze(2)   # (B,1,1,D)
        scale_msa = scale_msa.unsqueeze(1).unsqueeze(2)
        shift_mlp = shift_mlp.unsqueeze(1).unsqueeze(2)
        scale_mlp = scale_mlp.unsqueeze(1).unsqueeze(2)
        gate_msa = gate_msa.unsqueeze(1).unsqueeze(2)
        gate_mlp = gate_mlp.unsqueeze(1).unsqueeze(2)

        # 注意力子层：AdaLN 调制 + 门控残差（在 C 轴做 71×71 自注意力）
        h = self.norm1(X) * (1 + scale_msa) + shift_msa  # (B, L, C, D)
        h = h.reshape(B * L, C, D)  # 每位置一个"71 token 的小序列"，打包批量算
        h = self.attn(h)  # 在 C 轴上自注意力（71×71）
        h = h.reshape(B, L, C, D)
        X = X + gate_msa * h

        # MLP 子层：AdaLN 调制 + 门控残差
        h = self.norm2(X) * (1 + scale_mlp) + shift_mlp  # (B, L, C, D)
        h = h.reshape(B * L * C, D)
        h = self.mlp(h)
        h = h.reshape(B, L, C, D)
        X = X + gate_mlp * h

        return X


class CrossAttn(nn.Module):
    """交叉注意力：query 来自 q，key/value 来自 kv（用 xformers flash attention）

    用于 ChannelBlockGather 的聚合/分发两步：
      - 聚合: query = K 个可学习 query, kv = 某变量的 L 个 patch
      - 分发: query = 各 patch, kv = 更新后的 K 个 token
    """
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, kv):
        """q: (B, Nq, D), kv: (B, Nk, D) → (B, Nq, D)"""
        B, Nq, D = q.shape
        _, Nk, _ = kv.shape
        H, hd = self.num_heads, self.head_dim
        q = self.q(q).reshape(B, Nq, H, hd)
        k = self.k(kv).reshape(B, Nk, H, hd)
        v = self.v(kv).reshape(B, Nk, H, hd)
        out = memory_efficient_attention(q, k, v)
        out = out.reshape(B, Nq, D)
        return self.proj(out)


class ChannelBlockGather(nn.Module):
    """
    变量注意力（交叉注意力聚合版，K 个可学习 query）

    与 ChannelBlock（每位置 71×71）的区别：
      - ChannelBlock: 每个位置用本地的 71 个变量混合 → 处理 B·L·C = 233 万向量
      - 本版本: 先把每个变量的 L 个 patch 交叉注意力聚合到 K 个 token（B·C·K 向量），
        再做 71×71 变量注意力，再分发回所有 patch → 线性层开销大幅降低

    三步:
      ① 聚合(gather): K 个共享可学习 query，对每个变量的 L 个 patch 做交叉注意力 → (B, C, K, D)
      ② 变量注意力: 在每个 K 潜在 token 上，71 个变量互看(71×71) + MLP
      ③ 分发(distribute): 每个 patch 从 K 个 token 取回更新后的信息
    """
    def __init__(self, d_ch, num_heads, hidden_size, K=9, mlp_ratio=4.0):
        super().__init__()
        self.K = K
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        # ① 聚合: K 个共享可学习 query（所有变量共用）
        self.region_query = nn.Parameter(torch.zeros(K, d_ch))
        self.gather_norm = nn.LayerNorm(d_ch, elementwise_affine=False)
        self.gather = CrossAttn(d_ch, num_heads)
        # ② 变量注意力 + MLP（在 K 个 token 上做 71×71，开销极小）
        self.norm1 = nn.LayerNorm(d_ch, elementwise_affine=False)
        self.var_attn = MemEffAttention(d_ch, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(d_ch, elementwise_affine=False)
        self.mlp = Mlp(in_features=d_ch, hidden_features=int(d_ch * mlp_ratio),
                       act_layer=approx_gelu, drop=0)
        # ③ 分发
        self.dist_norm_q = nn.LayerNorm(d_ch, elementwise_affine=False)
        self.dist_norm_v = nn.LayerNorm(d_ch, elementwise_affine=False)
        self.distribute = CrossAttn(d_ch, num_heads)
        # AdaLN 时间条件 + 输出门控（零初始化 → 训练初期通道块≈恒等）
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * d_ch))
        self.out_gate = nn.Parameter(torch.zeros(1, 1, 1, d_ch))

    def forward(self, X, c):
        """
        Args:
            X: 通道旁支 (B, L, C, d_ch)
            c: 时间条件 (B, hidden_size)

        Returns:
            更新后的 X (B, L, C, d_ch)
        """
        B, L, C, D = X.shape
        K = self.K
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        def _exp(p):
            # (B, D) → (B*K, D)：同一 batch 的 K 个 token 共享时间条件
            return p.unsqueeze(1).expand(B, K, D).reshape(B * K, D)

        # ① 聚合: 每变量 L → K
        X_c = X.permute(0, 2, 1, 3).reshape(B * C, L, D)   # (B·C, L, D) 每变量一"batch"
        q = self.region_query.unsqueeze(0).expand(B * C, K, D)  # (B·C, K, D)
        V = self.gather(q, self.gather_norm(X_c))           # (B·C, K, D)
        V = V.reshape(B, C, K, D).permute(0, 2, 1, 3).reshape(B * K, C, D)  # (B·K, C, D)

        # ② 变量注意力 + MLP（71×71 over C，在 K 个潜在 token 上）
        V = V + _exp(gate_msa).unsqueeze(1) * self.var_attn(
                modulate(self.norm1(V), _exp(shift_msa), _exp(scale_msa)))
        V = V + _exp(gate_mlp).unsqueeze(1) * self.mlp(
                modulate(self.norm2(V), _exp(shift_mlp), _exp(scale_mlp)))

        # ③ 分发: K → L，更新每个 patch
        V = V.reshape(B, K, C, D).permute(0, 2, 1, 3).reshape(B * C, K, D)  # (B·C, K, D)
        out = self.distribute(self.dist_norm_q(X_c), self.dist_norm_v(V))   # (B·C, L, D)
        out = out.reshape(B, C, L, D).permute(0, 2, 1, 3)   # (B, L, C, D)
        X = X + self.out_gate * out
        return X


class ChannelPool(nn.Module):
    """
    TSA 的 pool-back 桥：把通道旁支 X 聚合回空间视图 z_agg

    用可学习 query 注意力（71→1）聚合每位置的变量，再投影到 hidden_size。
    与 WeatherEmbedding.aggregate_variables 同款机制，但在 d_ch 维度上做，
    用于每层把 Stage B 的通道新信息"回写"到聚合视图。
    """
    def __init__(self, d_ch, hidden_size, num_heads):
        """
        Args:
            d_ch: 通道旁支维度
            hidden_size: 输出维度（聚合视图 z_agg 的维度）
            num_heads: 聚合注意力的头数
        """
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, d_ch), requires_grad=True)
        self.agg = CrossAttn(d_ch, num_heads)  # 用 xformers 交叉注意力替代 nn.MultiheadAttention（更快）
        self.proj = nn.Linear(d_ch, hidden_size)

    def forward(self, X):
        """
        Args:
            X: 通道旁支，形状为 (B, L, C, d_ch)

        Returns:
            聚合后的空间视图增量，形状为 (B, L, hidden_size)
        """
        B, L, C, D = X.shape
        X = X.reshape(B * L, C, D)
        q = self.query.repeat_interleave(B * L, dim=0)  # (B*L, 1, D)
        out = self.agg(q, X)  # 71→1，每位置聚合成 1 个向量
        out = out.reshape(B, L, D)
        out = self.proj(out)  # (B, L, hidden_size)
        return out


class FinalLayer(nn.Module):
    """
    最终输出层

    将 Transformer 的隐藏特征映射回像素空间（patch 空间），
    用于预测气象场的差值。

    设计思想：
      - 使用 AdaLN 调制保持条件一致性
      - 线性层将特征维度映射到 patch_size^2 * out_channels
      - 初始化为零，确保训练初期输出接近零（差值预测的理想初始状态）
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        """
        Args:
            hidden_size: 隐藏层维度
            patch_size: patch 大小
            out_channels: 输出通道数（变量数量）
        """
        super().__init__()
        self.norm_final = nn.Identity()  # 恒等映射（原始代码中注释掉了 LayerNorm）
        # 将特征映射到 patch 展开后的维度
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        # AdaLN 调制网络：生成 2 个参数（shift 和 scale）
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        """
        Args:
            x: 输入特征，形状为 (B, N, D)
            c: 条件信号，形状为 (B, D)

        Returns:
            输出特征，形状为 (B, N, patch_size^2 * out_channels)
        """
        # 生成调制参数
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        # AdaLN 调制
        x = modulate(self.norm_final(x), shift, scale)
        # 线性映射到输出空间
        x = self.linear(x)
        return x


class Stormer(nn.Module):
    """
    Stormer 气象预报模型

    基于 Vision Transformer 架构的核心模型，用于预测气象场的差值。

    架构设计：
      1. WeatherEmbedding: 将多变量气象场 patch 化并聚合变量信息
      2. N 层 AdaLN-Zero Transformer Block: 使用时间间隔作为条件进行特征提取
      3. FinalLayer: 将特征映射回 patch 空间
      4. unpatchify: 将 patch 重组回原始图像尺寸

    关键特性：
      - 使用 AdaLN-Zero 条件化：时间间隔信息通过自适应层归一化注入
      - 零初始化策略：AdaLN 调制层和输出层初始化为零，确保训练初期输出接近零
      - 高效注意力：使用 xformers 的 memory_efficient_attention

    数据流（TSA 双线）：
      输入 (B, V, H, W) -> WeatherEmbedding 返回 (z_agg, X)
        - z_agg (B, L, D): 聚合视图, 走 Stage A 空间注意力（现有 backbone）
        - X (B, L, C, d_ch): 通道旁支, 走 Stage B 71×71 跨通道注意力
      每层两个桥互喂 -> 头从 z_agg 出预测 -> unpatchify (B, V, H, W)
    """
    def __init__(self,
        in_img_size,        # 输入图像尺寸 (H, W)
        variables,          # 气象变量名称列表
        patch_size=2,       # patch 大小
        hidden_size=1024,   # 隐藏层维度
        depth=24,           # Transformer 层数
        num_heads=16,       # 注意力头数
        mlp_ratio=4.0,      # MLP 隐藏层维度倍数
        use_gated_mlp=False,# 使用 GatedMlp（SwiGLU）替代标准 Mlp
        d_ch=128,           # 通道旁支维度（TSA Stage B 的 71×71 注意力）
        channel_num_heads=4,# 71×71 注意力的头数（需整除 d_ch）
        use_activation_checkpointing=False,  # 通道分支是否开启激活检查点
        channel_k=None,     # 变量注意力聚合的 K：None=每位置71×71(ChannelBlock)；int=交叉注意力聚合到K个token(ChannelBlockGather)
    ):
        super().__init__()

        # 如果高度不能被 patch_size 整除，则进行填充
        if in_img_size[0] % patch_size != 0:
            pad_size = patch_size - in_img_size[0] % patch_size
            in_img_size = (in_img_size[0] + pad_size, in_img_size[1])
        self.in_img_size = in_img_size
        self.variables = variables
        self.patch_size = patch_size

        # === 嵌入层 ===
        # WeatherEmbedding 负责将多变量气象场转换为 token 序列
        # 返回 (z_agg, X)：z_agg 给空间注意力，X 通道旁支给 71×71 跨通道注意力
        self.embedding = WeatherEmbedding(
            variables=variables,
            img_size=in_img_size,
            patch_size=patch_size,
            embed_dim=hidden_size,
            num_heads=num_heads,
            d_ch=d_ch,
        )
        self.embed_norm_layer = nn.LayerNorm(hidden_size)  # 嵌入后的层归一化

        # === 时间间隔嵌入 ===
        # 将标量时间间隔嵌入为向量，作为 Transformer 的条件信号
        self.t_embedder = TimestepEmbedder(hidden_size)

        # === Transformer 骨干网络 ===
        # 由 N 个 AdaLN-Zero Block 组成（Stage A: 空间注意力，跑在 z_agg 上）
        self.blocks = nn.ModuleList([
            Block(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                  use_gated_mlp=use_gated_mlp) for _ in range(depth)
        ])

        # === TSA 跨通道旁支（Stage B） ===
        # 每层一个通道块，与空间 Block 一一对应
        #   channel_k=None  → ChannelBlock（每位置 71×71，处理 B·L·C 向量）
        #   channel_k=int    → ChannelBlockGather（交叉注意力聚合到 K 个 token，处理 B·C·K 向量）
        # down_proj: 桥1，把 z_agg 空间信息广播回每个变量（1024→d_ch）
        # channel_pool: 桥2，把通道新信息聚合回 z_agg（d_ch→1024）
        self.down_proj = nn.Linear(hidden_size, d_ch)
        if channel_k is not None and channel_k > 0:
            self.channel_blocks = nn.ModuleList([
                ChannelBlockGather(d_ch, channel_num_heads, hidden_size,
                                   K=channel_k, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ])
        else:
            self.channel_blocks = nn.ModuleList([
                ChannelBlock(d_ch, channel_num_heads, hidden_size, mlp_ratio=mlp_ratio)
                for _ in range(depth)
            ])
        self.channel_pool = ChannelPool(d_ch, hidden_size, channel_num_heads)
        self.use_activation_checkpointing = use_activation_checkpointing

        # === 预测头 ===
        # 将隐藏特征映射回 patch 空间
        self.head = FinalLayer(hidden_size, patch_size, len(variables))

        # 初始化权重
        self.initialize_weights()

    def initialize_weights(self):
        """
        初始化模型权重

        采用特殊的零初始化策略：
          1. 线性层使用截断正态分布初始化
          2. AdaLN 调制层初始化为零（使 gate=0，初始时相当于恒等映射）
          3. 输出层初始化为零（使初始预测接近零差值）

        这种初始化策略来自 DiT 论文，有助于训练稳定性。
        """
        # 基础初始化：所有线性层使用截断正态分布
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # 时间间隔嵌入 MLP 初始化
        trunc_normal_(self.t_embedder.mlp.weight, std=0.02)

        # 关键：将所有 AdaLN 调制层的最后一个线性层初始化为零
        # 这样 gate=0，初始时残差连接不生效，模型相当于恒等映射
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # TSA 通道块（Stage B）的 AdaLN 同样零初始化：初始时 71×71 通道注意力不生效
        for block in self.channel_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
            # ChannelBlockGather 专用：聚合 query 用截断正态，输出门控零初始化（恒等）
            if hasattr(block, "region_query"):
                trunc_normal_(block.region_query, std=0.02)
            if hasattr(block, "out_gate"):
                nn.init.constant_(block.out_gate, 0)

        # FinalLayer 的 AdaLN 和线性层也初始化为零
        nn.init.constant_(self.head.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.head.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.head.linear.weight, 0)
        nn.init.constant_(self.head.linear.bias, 0)

    def unpatchify(self, x: torch.Tensor, h=None, w=None):
        """
        将 patch 序列重组回图像格式

        patch 化的逆操作。将 (B, L, V * patch_size^2) 的 token 序列
        重组为 (B, V, H, W) 的图像张量。

        Args:
            x: patch 序列，形状为 (B, L, V * patch_size^2)
               L = H/p * W/p，每个 token 包含一个 patch 的所有变量信息
            h: 可选的高度（patch 数量），默认使用 self.in_img_size[0]
            w: 可选的宽度（patch 数量），默认使用 self.in_img_size[1]

        Returns:
            imgs: 重组后的图像，形状为 (B, V, H, W)
        """
        p = self.patch_size
        v = len(self.variables)
        # 计算 patch 网格的尺寸
        h = self.in_img_size[0] // p if h is None else h // p
        w = self.in_img_size[1] // p if w is None else w // p
        assert h * w == x.shape[1]  # 验证 token 数量是否匹配

        # 重组维度：(B, L, V*p*p) -> (B, h, w, p, p, v)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, v))
        # 重排维度：(B, h, w, p, q, v) -> (B, v, h, p, w, q)
        # 这里用 einsum 实现维度转置
        x = torch.einsum("nhwpqv->nvhpwq", x)
        # 合并 patch 维度：(B, v, h*p, w*p) = (B, V, H, W)
        imgs = x.reshape(shape=(x.shape[0], v, h * p, w * p))
        return imgs

    def _dual_stage(self, z_agg, X, c, i):
        """
        单个 TSA 层的完整双阶段（Stage A 空间 + Stage B 跨通道 + 两个桥）

        独立成方法，是为了能用 torch.utils.checkpoint 整体包裹：
        反传时重算整个双阶段，避免 24 层的 X 链全部驻留显存（X 是显存大头）。

        Args:
            z_agg: 聚合视图 (B, L, hidden_size)
            X: 通道旁支 (B, L, C, d_ch)
            c: 时间条件嵌入 (B, hidden_size)
            i: 层索引

        Returns:
            z_agg, X: 更新后的双线表示
        """
        # --- Stage A: 空间注意力（现有 backbone，跑在 z_agg 上；不检查点，与原始 Stormer 一致） ---
        z_agg = self.blocks[i](z_agg, c)
        # --- 通道相关（桥1 + Stage B + 桥2）整体检查点 ---
        # 空间块是计算大头但显存可接受；通道块/池化的 gather/distribute 产生 (B·L,C,D) 中间张量，
        # 若不检查点会驻留显存（batch=2 下 ~77GB 临界，正式训练 2 节点 OOM）。
        # 整体包检查点后反传重算，显存降到 ~45GB；重算成本 ≈ 通道部分 ~10% forward（空间块不重算）。
        if self.use_activation_checkpointing:
            X, z_agg = checkpoint(self._channel_stage, X, z_agg, c, i, use_reentrant=False)
        else:
            X, z_agg = self._channel_stage(X, z_agg, c, i)
        return z_agg, X

    def _channel_stage(self, X, z_agg, c, i):
        """桥1 + Stage B + 桥2（通道相关，显存大头，可被激活检查点整体包裹）"""
        # 桥1: 空间信息广播回每个变量
        X = X + self.down_proj(z_agg).unsqueeze(2)
        # Stage B: K=9 跨通道注意力（gather → 71×71 → distribute）
        X = self.channel_blocks[i](X, c)
        # 桥2: 通道新信息池化回聚合视图
        z_agg = z_agg + self.channel_pool(X)
        return X, z_agg

    def forward(self, x, variables, time_interval):
        """
        前向传播

        完整的数据流（TSA 双线）：
          1. WeatherEmbedding -> (z_agg, X)
             - z_agg (B, L, D): 聚合视图，走空间注意力（Stage A）
             - X (B, L, C, d_ch): 通道旁支，走跨通道注意力（Stage B）
          2. LayerNorm 归一化 (z_agg)
          3. 时间间隔嵌入
          4. N 层 _dual_stage：空间注意力(z_agg) + 桥1 + K=9 跨通道注意力(X) + 桥2
          5. FinalLayer 从 z_agg 映射到 patch 空间
          6. unpatchify 重组为图像

        Args:
            x: 输入气象场，形状为 (B, V, H, W)
            variables: 变量名称列表
            time_interval: 时间间隔，形状为 (B,)

        Returns:
            预测的差值，形状为 (B, V, H, W)
        """
        # Step 1: 嵌入 - 返回 (z_agg, X)
        #   z_agg (B, L, D)  给空间注意力（Stage A）
        #   X     (B, L, C, d_ch) 通道旁支，给 71×71 跨通道注意力（Stage B）
        z_agg, X = self.embedding(x, variables)
        z_agg = self.embed_norm_layer(z_agg)  # 层归一化

        # Step 2: 时间间隔嵌入
        time_interval_emb = self.t_embedder(time_interval)

        # Step 3: TSA 双线特征提取（每一层 = 空间 Stage A + 跨通道 Stage B）
        for i in range(len(self.blocks)):
            z_agg, X = self._dual_stage(z_agg, X, time_interval_emb, i)

        # Step 4: 输出映射（头仍从聚合视图 z_agg 出预测）
        x = self.head(z_agg, time_interval_emb)
        # Step 5: 重组为图像格式
        x = self.unpatchify(x)

        return x
    
# variables = [
#     "2m_temperature",
#     "10m_u_component_of_wind",
#     "10m_v_component_of_wind",
#     "mean_sea_level_pressure",
#     "geopotential_50",
#     "geopotential_100",
#     "geopotential_150",
#     "geopotential_200",
#     "geopotential_250",
#     "geopotential_300",
#     "geopotential_400",
#     "geopotential_500",
#     "geopotential_600",
#     "geopotential_700",
#     "geopotential_850",
#     "geopotential_925",
#     "geopotential_1000",
#     "u_component_of_wind_50",
#     "u_component_of_wind_100",
#     "u_component_of_wind_150",
#     "u_component_of_wind_200",
#     "u_component_of_wind_250",
#     "u_component_of_wind_300",
#     "u_component_of_wind_400",
#     "u_component_of_wind_500",
#     "u_component_of_wind_600",
#     "u_component_of_wind_700",
#     "u_component_of_wind_850",
#     "u_component_of_wind_925",
#     "u_component_of_wind_1000",
#     "v_component_of_wind_50",
#     "v_component_of_wind_100",
#     "v_component_of_wind_150",
#     "v_component_of_wind_200",
#     "v_component_of_wind_250",
#     "v_component_of_wind_300",
#     "v_component_of_wind_400",
#     "v_component_of_wind_500",
#     "v_component_of_wind_600",
#     "v_component_of_wind_700",
#     "v_component_of_wind_850",
#     "v_component_of_wind_925",
#     "v_component_of_wind_1000",
#     "temperature_50",
#     "temperature_100",
#     "temperature_150",
#     "temperature_200",
#     "temperature_250",
#     "temperature_300",
#     "temperature_400",
#     "temperature_500",
#     "temperature_600",
#     "temperature_700",
#     "temperature_850",
#     "temperature_925",
#     "temperature_1000",
#     "specific_humidity_50",
#     "specific_humidity_100",
#     "specific_humidity_150",
#     "specific_humidity_200",
#     "specific_humidity_250",
#     "specific_humidity_300",
#     "specific_humidity_400",
#     "specific_humidity_500",
#     "specific_humidity_600",
#     "specific_humidity_700",
#     "specific_humidity_850",
#     "specific_humidity_925",
#     "specific_humidity_1000",
# ]
# from torch.utils.flop_counter import FlopCounterMode
# import numpy as np
# from stormer.utils.metrics import lat_weighted_mse
# from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
# import torch.distributed as dist
# import os

# # # Mock environment variables for single-node distributed training
# # os.environ['RANK'] = '0'
# # os.environ['WORLD_SIZE'] = '1'
# # os.environ['MASTER_ADDR'] = 'localhost'
# # os.environ['MASTER_PORT'] = '12355'

# # dist.init_process_group(backend='nccl')

# device = 'cuda'
# patch_size = 8

# model = ViTAdaLN(
#     in_img_size=(721,1440),
#     variables=variables,
#     patch_size=patch_size,
#     embed_norm=True,
#     hidden_size=1024,
#     depth=24,
#     num_heads=16,
#     mlp_ratio=4.0,
# ).to(device).half()
# # model = FSDP(
# #     model, 
# #     sharding_strategy="SHARD_GRAD_OP",
# #     # activation_checkpointing_policy={Block, ClimaXEmbedding},
# #     # auto_wrap_policy=Block
# # )

# x = torch.randn((1, 69, 721, 1440)).to(device, dtype=torch.half)
# y = torch.rand_like(x)
# pad_size = patch_size - 721 % patch_size
# padded_x = torch.nn.functional.pad(x, (0, 0, pad_size, 0), 'constant', 0)
# lat = np.random.randn(721)
# time_interval = torch.tensor([6]).to(dtype=x.dtype).to(device)

# flop_counter = FlopCounterMode(model, depth=2)
# with flop_counter:
#     # lat_weighted_mse(model(padded_x, variables, time_interval)[:, :, pad_size:], y, variables, lat)["w_mse_aggregate"].backward()
#     model(padded_x, variables, time_interval)