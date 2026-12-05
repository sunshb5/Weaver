"""
Stormer-TSA Alt: 变量-空间交替循环架构

核心思路（与设计 B 旁支补救不同）：
  变量注意力放在聚合之前——先让每个 patch 的 71 个变量互相交流修
  正关系，再融合成综合状态做空间传播，最后展开回变量注入变量记忆。
  变量身份通过残差旁通保留（h1 = x1 + expand），聚合只压缩"空间线"。

每层流程（除最后一层）：
  ① 降维    x2 = down_proj(x1)              (B,L,V,C1→C2)
  ② 变量注意力 x2' = x2 + ChannelBlock(x2,c)  (B,L,V,C2)
  ③ 聚合    h2 = Aggregate(x2')             (B,L,C2)
  ④ 升维    h1 = up_proj(h2)                (B,L,C2→C1)
  ⑤ 空间注意力 h2' = h1 + Block(h1,c)         (B,L,C1)
  ⑥ 展开    delta = Expand(h2')             (B,L,V,C1)
  ⑦ 变量记忆 new_x1 = x1 + delta             (B,L,V,C1)

最后一层：
  ②~⑤ 同上 → h2' → FinalLayer → unpatchify → 输出
"""

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import trunc_normal_, Mlp
from torch.utils.checkpoint import checkpoint
from xformers.ops import memory_efficient_attention

from .stormer import Stormer, GatedMlp


# ---- 基础模块 ----

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-np.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t.float()[:, None] * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding.to(t.device, dtype=t.dtype)

    def forward(self, t):
        t_freq = self.timestep_embedding(t * 10.0, self.frequency_embedding_size)
        return self.mlp(t_freq)


class MemEffAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, proj_bias=True,
                 attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attn_bias=None):
        B, N, D = x.shape
        H, hd = self.num_heads, self.head_dim
        qkv = self.qkv(x).reshape(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = memory_efficient_attention(q, k, v, attn_bias=attn_bias)
        out = out.reshape(B, N, D)
        out = self.proj(out)
        return self.proj_drop(out)


class Block(nn.Module):
    """AdaLN-Zero 空间注意力 Block"""
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, use_gated_mlp=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MemEffAttention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        if use_gated_mlp:
            self.mlp = GatedMlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                                act_layer=approx_gelu, drop=0)
        else:
            self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim,
                           act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class ChannelBlock(nn.Module):
    """逐 patch 71×71 变量注意力 + MLP（AdaLN-Zero）"""
    def __init__(self, d_ch, num_heads, hidden_size, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_ch, elementwise_affine=False, eps=1e-6)
        self.attn = MemEffAttention(d_ch, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(d_ch, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(d_ch * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=d_ch, hidden_features=mlp_hidden_dim,
                       act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 6 * d_ch, bias=True))

    def forward(self, X, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)
        B, L, C, D = X.shape
        s_msa = shift_msa[:, None, None, :]; sc_msa = scale_msa[:, None, None, :]
        g_msa = gate_msa[:, None, None, :]
        s_mlp = shift_mlp[:, None, None, :]; sc_mlp = scale_mlp[:, None, None, :]
        g_mlp = gate_mlp[:, None, None, :]
        # 注意力 (71×71 over C axis, 每位置独立)
        h = self.norm1(X) * (1 + sc_msa) + s_msa
        h = h.reshape(B * L, C, D)
        h = self.attn(h)
        h = h.reshape(B, L, C, D)
        X = X + g_msa * h
        # MLP
        h = self.norm2(X) * (1 + sc_mlp) + s_mlp
        h = h.reshape(B * L * C, D)
        h = self.mlp(h)
        h = h.reshape(B, L, C, D)
        X = X + g_mlp * h
        return X


class CrossAttn(nn.Module):
    """交叉注意力：query 来自 q，key/value 来自 kv"""
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, kv):
        Bq, Nq, D = q.shape
        _, Nk, _ = kv.shape
        H, hd = self.num_heads, self.head_dim
        q = self.q(q).reshape(Bq, Nq, H, hd)
        k = self.k(kv).reshape(Bq, Nk, H, hd)
        v = self.v(kv).reshape(Bq, Nk, H, hd)
        out = memory_efficient_attention(q, k, v)
        return self.proj(out.reshape(Bq, Nq, D))


class VariableAggregate(nn.Module):
    """变量聚合：71→1 交叉注意力（C2=128 维度，便宜）"""
    def __init__(self, dim, num_heads):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        self.agg = CrossAttn(dim, num_heads)

    def forward(self, x):
        """x: (B*L, V, D) → (B*L, 1, D)"""
        q = self.query.repeat_interleave(x.shape[0], dim=0)
        return self.agg(q, x).squeeze(1)  # (B*L, D)


class VariableExpand(nn.Module):
    """变量展开：综合状态 → 每变量增量（C2 维度便宜）"""
    def __init__(self, spatial_dim, var_dim, num_vars):
        super().__init__()
        # 压缩到变量空间
        self.compress = nn.Linear(spatial_dim, var_dim)
        # 每个变量独立的 var_dim→var_dim 投影（变量特异性）
        self.per_var = nn.ModuleList([
            nn.Linear(var_dim, var_dim) for _ in range(num_vars)
        ])
        # 升维回空间维度
        self.up_proj = nn.Linear(var_dim, spatial_dim)
        # 输出门控（零初始化，训练初期展开不注入）
        self.out_gate = nn.Parameter(torch.zeros(1, 1, 1, spatial_dim))

    def forward(self, h2_prime):
        """h2_prime: (B, L, spatial_dim) → delta: (B, L, V, spatial_dim)"""
        B, L, D = h2_prime.shape
        h_compressed = self.compress(h2_prime)  # (B, L, var_dim)
        outs = [self.per_var[i](h_compressed) for i in range(len(self.per_var))]
        h_var = torch.stack(outs, dim=2)  # (B, L, V, var_dim)
        delta = self.up_proj(h_var)       # (B, L, V, spatial_dim)
        return self.out_gate * delta


class FinalLayer(nn.Module):
    """输出头：综合状态 → patch 像素预测"""
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.Identity()
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


# ---- 主模型 ----

class StormerTSAAlt(Stormer):
    """
    Stormer-TSA Alt: 变量-空间交替循环

    每层（除最后一层）：变量注意力 → 聚合 → 升维 → 空间注意力 → 展开 → 变量记忆
    最后一层：          变量注意力 → 聚合 → 升维 → 空间注意力 → FinalLayer → 输出
    """

    def __init__(
        self,
        in_img_size,
        variables,
        patch_size=2,
        hidden_size=1024,       # C1: 空间注意力维度
        depth=16,
        num_heads=16,           # 空间注意力头数
        mlp_ratio=4.0,
        use_gated_mlp=False,
        d_ch=128,               # C2: 变量注意力维度
        channel_num_heads=4,    # 变量注意力头数
        use_activation_checkpointing=False,
        share_non_attention=False,  # True: down_proj/聚合/up_proj/展开 共享一套，两个注意力仍逐层
    ):
        # 直接初始化 nn.Module，跳过 Stormer.__init__（避免重复建 embedding/blocks）
        nn.Module.__init__(self)
        self.use_activation_checkpointing = use_activation_checkpointing
        self.share_non_attention = share_non_attention
        if in_img_size[0] % patch_size != 0:
            pad_size = patch_size - in_img_size[0] % patch_size
            in_img_size = (in_img_size[0] + pad_size, in_img_size[1])
        self.in_img_size = in_img_size
        self.variables = variables
        self.patch_size = patch_size
        self.depth = depth
        V = len(variables)

        # === 嵌入 ===
        from .weather_embedding import WeatherEmbedding
        self.embedding = WeatherEmbedding(
            variables=variables,
            img_size=in_img_size,
            patch_size=patch_size,
            embed_dim=hidden_size,
            num_heads=num_heads,
            d_ch=d_ch,
        )
        # Alt 只用 get_per_channel（C1 路径），删除未使用的聚合/128d 旁支模块，
        # 否则这些参数不进计算图，DDP 会报 unused-parameters 错误
        for _name in ("channel_query", "channel_agg", "token_embeds_128",
                      "channel_embed_128", "pos_embed_128"):
            if hasattr(self.embedding, _name):
                delattr(self.embedding, _name)
        # 独立 norm（per_channel 出来的形状是 (B,L,V,D)，按最后一维归一化）
        self.embed_norm = nn.LayerNorm(hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)

        # === 每层模块 ===
        # 两个注意力（channel_blocks / blocks）始终逐层独立；
        # 其余（down_proj / 聚合 / up_proj / 展开）可按 share_non_attention 共享一套。
        self.channel_blocks = nn.ModuleList([
            ChannelBlock(d_ch, channel_num_heads, hidden_size, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        self.blocks = nn.ModuleList([
            Block(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                  use_gated_mlp=use_gated_mlp)
            for _ in range(depth)
        ])
        if share_non_attention:
            self.down_projs = nn.Linear(hidden_size, d_ch)
            self.aggregates = VariableAggregate(d_ch, channel_num_heads)
            self.up_projs = nn.Linear(d_ch, hidden_size)
            # 展开模块（仅前 depth-1 层用），最后一层不展开走 FinalLayer
            self.expands = VariableExpand(hidden_size, d_ch, V)
        else:
            self.down_projs = nn.ModuleList([
                nn.Linear(hidden_size, d_ch) for _ in range(depth)
            ])
            self.aggregates = nn.ModuleList([
                VariableAggregate(d_ch, channel_num_heads) for _ in range(depth)
            ])
            self.up_projs = nn.ModuleList([
                nn.Linear(d_ch, hidden_size) for _ in range(depth)
            ])
            self.expands = nn.ModuleList([
                VariableExpand(hidden_size, d_ch, V) for _ in range(depth - 1)
            ])

        # === 输出头 ===
        self.head = FinalLayer(hidden_size, patch_size, V)

        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)
        # t_embedder.mlp 是 nn.Sequential（Linear→SiLU→Linear），逐层初始化
        for _layer in self.t_embedder.mlp:
            if isinstance(_layer, nn.Linear):
                trunc_normal_(_layer.weight, std=0.02)
                if _layer.bias is not None:
                    nn.init.constant_(_layer.bias, 0)

        # 零初始化 AdaLN gate (Block / ChannelBlock)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        for block in self.channel_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # head 零初始化
        nn.init.constant_(self.head.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.head.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.head.linear.weight, 0)
        nn.init.constant_(self.head.linear.bias, 0)

    def _down(self, i):
        """down_proj：共享模式返回同一实例，否则按层索引。"""
        return self.down_projs[i] if isinstance(self.down_projs, nn.ModuleList) else self.down_projs

    def _agg(self, i):
        return self.aggregates[i] if isinstance(self.aggregates, nn.ModuleList) else self.aggregates

    def _up(self, i):
        return self.up_projs[i] if isinstance(self.up_projs, nn.ModuleList) else self.up_projs

    def _expand(self, i):
        return self.expands[i] if isinstance(self.expands, nn.ModuleList) else self.expands

    def _layer(self, x1, c, i):
        """单层：降维 → 变量注意力 → 聚合 → 升维 → 空间注意力 → (展开)"""
        B, L, V, _ = x1.shape

        # ① 降维 (B,L,V,C1) → (B,L,V,C2)
        x2 = self._down(i)(x1)

        # ② 变量注意力 71×71
        x2_prime = self.channel_blocks[i](x2, c)  # (B,L,V,C2)

        # ③ 聚合 71→1: (B,L,V,C2) → (B*L, V, C2) → (B*L, C2) → (B,L,C2)
        x2_flat = x2_prime.reshape(B * L, V, -1)
        h2 = self._agg(i)(x2_flat)  # (B*L, C2)
        h2 = h2.reshape(B, L, -1)  # (B, L, C2)

        # ④ 升维 (B,L,C2) → (B,L,C1)
        h1 = self._up(i)(h2)

        # ⑤ 空间注意力
        h2_prime = self.blocks[i](h1, c)  # (B, L, C1)

        # ⑥ 最后一层不展开，直接返回
        if i == self.depth - 1:
            return None, h2_prime

        # ⑥ 展开 (B,L,C1) → (B,L,V,C1)
        delta = self._expand(i)(h2_prime)

        # ⑦ 变量记忆
        new_x1 = x1 + delta
        return new_x1, None

    def unpatchify(self, x):
        p = self.patch_size
        V = len(self.variables)
        h = self.in_img_size[0] // p
        w = self.in_img_size[1] // p
        x = x.reshape(x.shape[0], h, w, p, p, V)
        x = torch.einsum("nhwpqv->nvhpwq", x)
        return x.reshape(x.shape[0], V, h * p, w * p)

    def forward(self, x, variables, time_interval):
        # Step 1: embedding → per_channel (B, L, V, C1)
        x1 = self.embedding.get_per_channel(x, variables)
        # LayerNorm 按最后一维
        x1 = self.embed_norm(x1)

        # Step 2: 时间嵌入
        c = self.t_embedder(time_interval)

        # Step 3: depth 层循环（激活检查点：逐层重算前向换显存，反向不再缓存全部激活）
        for i in range(self.depth):
            if self.use_activation_checkpointing and self.training:
                x1, h2_prime = checkpoint(self._layer, x1, c, i)
            else:
                x1, h2_prime = self._layer(x1, c, i)

        # Step 4: 输出（最后一层的 h2_prime → FinalLayer）
        x = self.head(h2_prime, c)
        x = self.unpatchify(x)
        return x
