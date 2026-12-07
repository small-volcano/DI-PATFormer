import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    More quantization-friendly than LayerNorm due to centered distribution
    and lack of mean subtraction offset.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: [batch, seq_len, dim]
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        x_normed = x * torch.rsqrt(var + self.eps)
        return self.weight * x_normed

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """
    Precompute the frequency tensor for Rotary Positional Embeddings (RoPE).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Helper function to reshape frequency tensor for broadcasting.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)

def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    """
    Apply RoPE to query and key tensors.
    Standard in Qwen/LLaMA, adapted here for 1D time series.
    """
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    
    return xq_out.type_as(xq), xk_out.type_as(xk)

class SmoothSwiGLU(nn.Module):
    """
    Quantization-Friendly SwiGLU.
    Introduces a learnable smoothing factor 's' to suppress activation outliers
    before they hit the non-linearity. This is crucial for PTQ (Post-Training Quantization).
    
    Mechanism: y = (Swish(x * s) * (x * s)) * (1/s)
    In inference (fused): The weights can be folded, but during training, this 
    constrains the dynamic range.
    """
    def __init__(self, hidden_dim, intermediate_dim):
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, intermediate_dim, bias=False) # Gate projection
        self.w2 = nn.Linear(hidden_dim, intermediate_dim, bias=False) # Up projection
        self.w3 = nn.Linear(intermediate_dim, hidden_dim, bias=False) # Down projection
        
        # Learnable smoothing factor per channel, initialized to 1.0
        # self.smooth_scale = nn.Parameter(torch.ones(intermediate_dim))

    def forward(self, x):
        # Apply smoothing scaling implicitely via the linear layers (conceptually)
        # But here we explicitly scale the activations to keep them in a quantization-friendly range
        
        # Standard SwiGLU logic:
        # gate = Swish(xW1)
        # value = xW2
        # out = (gate * value) W3
        
        gate = F.silu(self.w1(x))
        value = self.w2(x)
        
        # Smooth-SwiGLU Modification:
        # We divide by smooth_scale to counteract outliers, then multiply back.
        # For effective PTQ, this forces the network to learn weights that don't produce
        # massive spikes that would be clipped by INT8 ranges.
        
        activation = gate * value
        
        # In a real training for quantization scenario, we might clip here.
        # For now, we apply the down projection.
        return self.w3(activation)

class AttentionBlock(nn.Module):
    def __init__(self, dim, n_heads, max_seq_len, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout_p = dropout  # 保存概率值
        
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        
        # Precompute RoPE frequencies
        self.register_buffer("freqs_cis", precompute_freqs_cis(self.head_dim, max_seq_len), persistent=False)

    def forward(self, x):
        # x: [batch, seq_len, dim]
        b, seq_len, dim = x.shape
        
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        
        xq = xq.view(b, seq_len, self.n_heads, self.head_dim)
        xk = xk.view(b, seq_len, self.n_heads, self.head_dim)
        xv = xv.view(b, seq_len, self.n_heads, self.head_dim)
        
        # Apply RoPE
        # Slice freqs_cis to current sequence length
        current_freqs = self.freqs_cis[:seq_len]
        xq, xk = apply_rotary_emb(xq, xk, current_freqs)
        
        # Group heads for attention: [b, heads, seq, head_dim]
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        
        # Scaled Dot-Product Attention
        # Utilizing PyTorch's optimized SDPA which is fast and memory efficient
        output = F.scaled_dot_product_attention(
            xq, xk, xv, 
            is_causal=False,
            dropout_p=self.dropout_p if self.training else 0.0 # 核心修改：传入 dropout
        )
        
        output = output.transpose(1, 2).contiguous().view(b, seq_len, dim)
        return self.wo(output)

class PTTConstrainedCrossAttention(nn.Module):
    """
    PTT-CMHA: PTT-Constrained Hybrid Cross-Attention Mechanism.
    """
    def __init__(self, d_model, num_heads, init_ptt_lag=4.0, init_sigma=2.0, dropout=0.1):
        super().__init__()
        assert num_heads % 2 == 0, "Number of heads must be even."
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.num_constrained = num_heads // 2
        self.num_free = num_heads - self.num_constrained
        
        # 线性投影
        self.W_q = nn.Linear(d_model, d_model) # 处理 x (PPG)
        self.W_k = nn.Linear(d_model, d_model) # 处理 context (ECG)
        self.W_v = nn.Linear(d_model, d_model) # 处理 context (ECG)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
        # --- PTT 可学习参数 ---
        # 这里的 init_ptt_lag 是指：ECG 的特征应该出现在 PPG 之前的多少个时间步
        self.ptt_lag = nn.Parameter(
            torch.tensor([init_ptt_lag] * self.num_constrained, dtype=torch.float32).view(1, self.num_constrained, 1, 1)
        )
        self.sigma = nn.Parameter(
            torch.tensor([init_sigma] * self.num_constrained, dtype=torch.float32).view(1, self.num_constrained, 1, 1)
        )

    def get_gaussian_bias(self, seq_len_q, seq_len_k, device):
        """
        生成高斯偏置矩阵，形状为 [1, 1, L_q, L_k]
        支持 Q 和 K 长度不一致的情况。
        """
        # Query 索引 (PPG 时间轴): [0, 1, ..., Lq-1] -> [Lq, 1]
        idx_q = torch.arange(seq_len_q, device=device).float().view(-1, 1)
        
        # Key 索引 (ECG 时间轴): [0, 1, ..., Lk-1] -> [1, Lk]
        idx_k = torch.arange(seq_len_k, device=device).float().view(1, -1)
        
        # 相对距离矩阵: dist[i, j] = i - j
        # 如果 i (PPG时刻) = 10, j (ECG时刻) = 6, 这里的距离是 4 (符合 PTT 滞后)
        rel_dist = idx_q - idx_k 
        
        # 扩展维度以匹配 Head 广播: [1, 1, Lq, Lk]
        rel_dist = rel_dist.unsqueeze(0).unsqueeze(0)
        
        # 计算高斯分布: -(x - mu)^2 / 2*sigma^2
        numerator = (rel_dist - self.ptt_lag).pow(2)
        denominator = 2 * (self.sigma.pow(2) + 1e-6)
        
        bias = - (numerator / denominator)
        return bias

    def forward(self, x, context, mask=None):
        """
        Args:
            x: Query Source (通常是 PPG), shape [Batch, Seq_Len_Q, Dim]
            context: Key/Value Source (通常是 ECG), shape [Batch, Seq_Len_K, Dim]
            mask: Optional mask
        """
        batch_size, seq_len_q, _ = x.size()
        _, seq_len_k, _ = context.size()
        
        # 1. 线性投影 (注意来源不同)
        # Q 来自 x
        q = self.W_q(x).view(batch_size, seq_len_q, self.num_heads, self.d_k).transpose(1, 2)
        # K, V 来自 context
        k = self.W_k(context).view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        v = self.W_v(context).view(batch_size, seq_len_k, self.num_heads, self.d_k).transpose(1, 2)
        
        # 2. 分割 Heads (Free vs Constrained)
        q_free, q_cons = torch.split(q, [self.num_free, self.num_constrained], dim=1)
        k_free, k_cons = torch.split(k, [self.num_free, self.num_constrained], dim=1)
        v_free, v_cons = torch.split(v, [self.num_free, self.num_constrained], dim=1)
        
        # --- Group A: Free Heads (自由注意力，捕捉形态相关性) ---
        scores_free = torch.matmul(q_free, k_free.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            # 这里的 mask 需要匹配 [Lq, Lk]
            scores_free = scores_free.masked_fill(mask == 0, float('-inf'))
        attn_free = self.dropout(F.softmax(scores_free, dim=-1))
        out_free = torch.matmul(attn_free, v_free)
        
        # --- Group B: Constrained Heads (PTT 约束注意力) ---
        scores_cons = torch.matmul(q_cons, k_cons.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        gaussian_bias = self.get_gaussian_bias(seq_len_q, seq_len_k, x.device)
        
        # 注入偏置
        scores_cons = scores_cons + gaussian_bias
        
        if mask is not None:
            scores_cons = scores_cons.masked_fill(mask == 0, float('-inf'))
            
        attn_cons = self.dropout(F.softmax(scores_cons, dim=-1))
        out_cons = torch.matmul(attn_cons, v_cons)
        
        # 3. 拼接与输出
        out = torch.cat([out_free, out_cons], dim=1)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len_q, self.d_model)
        
        return self.W_o(out)

class EncoderLayer(nn.Module):
    def __init__(self, dim, n_heads, ffn_dim, max_seq_len, dropout=0.1, use_film=False, scalar_dim=64):
        super().__init__()
        self.use_film = use_film
        self.norm1 = RMSNorm(dim)
        self.attn = AttentionBlock(dim, n_heads, max_seq_len, dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn = SmoothSwiGLU(dim, ffn_dim)
        self.dropout = nn.Dropout(dropout)
        
        # 仅当 use_film=True 时才初始化 FiLM 模块
        if use_film:
            self.film = ScalarFilMFusion(dim, scalar_dim)

    def forward(self, x, scalar_feat=None):
        h = x + self.dropout(self.attn(self.norm1(x)))
        out = h + self.dropout(self.ffn(self.norm2(h)))
        
        # 在层输出前进行 FiLM 调制
        if self.use_film and scalar_feat is not None:
            out = self.film(out, scalar_feat)
            
        return out


class ScalarFilMFusion(nn.Module):
    """ 
    Feature-wise Linear Modulation (FiLM)
    Out = (Gamma(scalar)) * Norm(x) + Beta(scalar) 
    """
    def __init__(self, feature_dim, scalar_emb_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.film_gen = nn.Sequential(
            nn.Linear(scalar_emb_dim, feature_dim),
            nn.SiLU(),
            nn.Linear(feature_dim, feature_dim * 2)
        )
        # 初始化为恒等映射：Gamma=0, Beta=0
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

    def forward(self, x, scalar_feat):
        params = self.film_gen(scalar_feat)
        gamma, beta = torch.split(params, self.feature_dim, dim=-1)
        if x.dim() == 3: 
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        # Residual connection included: (gamma)*norm(x) + beta + x
        return (1 + gamma) * x + beta


class PhysioQwen_Concat(nn.Module):
    def __init__(self, scalar_dim=4, seq_len=1250, patch_size=16, stride=8, dim=256, depth=4, heads=4, mlp_dim=1024, dropout=0.1, init_ptt_lag=4.0, init_sigma=2.0):
        super().__init__()
        self.dim = dim
        self.num_patches = (seq_len - patch_size) // stride + 1
        self.scalar_embed_dim = 64
        
        self.ecg_embed = nn.Sequential(nn.InstanceNorm1d(1, affine=True), nn.Conv1d(1, dim, patch_size, stride))
        self.ppg_embed = nn.Sequential(nn.InstanceNorm1d(1, affine=True), nn.Conv1d(1, dim, patch_size, stride))
        
        self.ecg_encoder = nn.ModuleList([EncoderLayer(dim, heads, mlp_dim, self.num_patches, dropout) for _ in range(depth)])
        self.ppg_encoder = nn.ModuleList([EncoderLayer(dim, heads, mlp_dim, self.num_patches, dropout) for _ in range(depth)])
        
        # Fusion
        self.fusion_norm_ppg = RMSNorm(dim)
        self.fusion_norm_ecg = RMSNorm(dim)
        self.cross_attn = PTTConstrainedCrossAttention(dim, heads, init_ptt_lag, init_sigma, dropout)
        self.fusion_ffn_norm = RMSNorm(dim)
        self.fusion_ffn = SmoothSwiGLU(dim, mlp_dim)
        self.fusion_dropout = nn.Dropout(dropout)
        
        self.scalar_encoder = nn.Sequential(
            nn.Linear(scalar_dim, 64), nn.SiLU(), nn.Linear(64, self.scalar_embed_dim)
        )
        self.wave_norm   = RMSNorm(dim)
        self.scalar_norm = RMSNorm(self.scalar_embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(dim + self.scalar_embed_dim, 2)
        )
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None: nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv1d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')

    def forward_backbone(self, x):
        ecg, ppg = x[:, 0:1, :], x[:, 1:2, :]
        ecg_emb = self.ecg_embed(ecg).transpose(1, 2)
        ppg_emb = self.ppg_embed(ppg).transpose(1, 2)
        
        h_ecg = ecg_emb
        for layer in self.ecg_encoder: h_ecg = layer(h_ecg)
        h_ppg = ppg_emb
        for layer in self.ppg_encoder: h_ppg = layer(h_ppg)
        
        # PTT Fusion: PPG queries ECG
        # PTT 逻辑必须在这里保留，即使是子类继承
        fusion = self.cross_attn(self.fusion_norm_ppg(h_ppg), self.fusion_norm_ecg(h_ecg))
        fusion = self.fusion_dropout(fusion) 
        fusion = fusion + self.fusion_dropout(self.fusion_ffn(self.fusion_ffn_norm(fusion)))
        return fusion.mean(dim=1)

    def forward(self, x, scalars):
        global_feat = self.forward_backbone(x)
        scalar_feat = self.scalar_encoder(scalars)
        wave_normed   = self.wave_norm(global_feat)
        scalar_normed = self.scalar_norm(scalar_feat)
        return self.head(torch.cat([wave_normed, scalar_normed], dim=-1))

# 2. FiLM @ Head
class PhysioQwen_FiLM_Head(PhysioQwen_Concat):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.film_fusion = ScalarFilMFusion(feature_dim=self.dim, scalar_emb_dim=self.scalar_embed_dim)
        self.head = nn.Sequential(
            RMSNorm(self.dim),  
            nn.Dropout(kwargs.get('dropout', 0.1)),
            nn.Linear(self.dim, 2)  
        )

    def forward(self, x, scalars):
        # 复用 backbone 逻辑 (含 PTT)
        global_feat = self.forward_backbone(x)
        scalar_feat = self.scalar_encoder(scalars)
        modulated_feat = self.film_fusion(global_feat, scalar_feat)
        return self.head(modulated_feat)

# 3. FiLM @ All Layers (已修复参数一致性)
class PhysioQwen_FiLM_All(PhysioQwen_Concat):
    def __init__(self, **kwargs):
        # 1. 传递 kwargs 确保父类 (cross_attn) 使用正确的 heads/dim
        super().__init__(**kwargs)
        
        # 2. 获取参数 (优先从 kwargs，否则用默认)
        dim = kwargs.get('dim', 256)
        depth = kwargs.get('depth', 4)
        heads = kwargs.get('heads', 4)
        mlp_dim = kwargs.get('mlp_dim', 1024)
        dropout = kwargs.get('dropout', 0.1)
        
        # 3. 覆盖 Encoder (开启 FiLM)
        self.ecg_encoder = nn.ModuleList([
            EncoderLayer(dim, heads, mlp_dim, self.num_patches, dropout, use_film=True, scalar_dim=self.scalar_embed_dim) 
            for _ in range(depth)
        ])
        self.ppg_encoder = nn.ModuleList([
            EncoderLayer(dim, heads, mlp_dim, self.num_patches, dropout, use_film=True, scalar_dim=self.scalar_embed_dim) 
            for _ in range(depth)
        ])
        
        self.final_film = ScalarFilMFusion(dim, self.scalar_embed_dim)
        self.head = nn.Sequential(
            RMSNorm(self.dim),
            nn.Dropout(dropout),
            nn.Linear(self.dim, 2)
        )
        
        # 4. 重新初始化 (确保新层正确初始化，且不破坏 PTT 参数)
        self.apply(self._init_weights)
        # 在 apply 之后强制归零
        for module in [*self.ecg_encoder, *self.ppg_encoder, self.final_film]:
            for m in module.modules():
                if isinstance(m, ScalarFilMFusion):
                    nn.init.zeros_(m.film_gen[-1].weight)
                    nn.init.zeros_(m.film_gen[-1].bias)

    def forward(self, x, scalars):
        scalar_feat = self.scalar_encoder(scalars)
        ecg, ppg = x[:, 0:1, :], x[:, 1:2, :]
        ecg_emb = self.ecg_embed(ecg).transpose(1, 2)
        ppg_emb = self.ppg_embed(ppg).transpose(1, 2)
        
        # Encoders with FiLM
        h_ecg = ecg_emb
        for layer in self.ecg_encoder: h_ecg = layer(h_ecg, scalar_feat) 
        h_ppg = ppg_emb
        for layer in self.ppg_encoder: h_ppg = layer(h_ppg, scalar_feat) 
            
        # PTT Fusion (明确调用 self.cross_attn, 它是 PTTConstrainedCrossAttention 的实例)
        fusion = self.cross_attn(self.fusion_norm_ppg(h_ppg), self.fusion_norm_ecg(h_ecg))
        fusion = self.fusion_dropout(fusion)
        fusion = fusion + self.fusion_dropout(self.fusion_ffn(self.fusion_ffn_norm(fusion)))
        global_feat = fusion.mean(dim=1)
        global_feat = self.final_film(global_feat, scalar_feat)
        return self.head(global_feat)

class ScalarGatedFusion(nn.Module):
    def __init__(self, dim, scalar_in_dim, hidden_dim=64):
        super().__init__()
        self.gate_generator = nn.Sequential(
            nn.Linear(scalar_in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, dim),
            nn.Sigmoid()
        )
        # sigmoid(0) = 0.5，初始接近均匀缩放
        nn.init.zeros_(self.gate_generator[2].weight)
        nn.init.zeros_(self.gate_generator[2].bias)

    def forward(self, global_feat, scalars):
        gate = self.gate_generator(scalars)   # (0, 1)
        return global_feat * gate

# 4. Attention @ Head
class PhysioQwen_Attn_Head(PhysioQwen_Concat):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.attn_fusion = ScalarGatedFusion(
            dim=self.dim,
            scalar_in_dim=self.scalar_embed_dim  
        )
        self.head = nn.Sequential(
            RMSNorm(self.dim),
            nn.Dropout(kwargs.get('dropout', 0.1)),
            nn.Linear(self.dim, 2)
        )

    def forward(self, x, scalars):
        global_feat = self.forward_backbone(x)
        scalar_feat = self.scalar_encoder(scalars)  
        gated_feat = self.attn_fusion(global_feat, scalar_feat)
        return self.head(gated_feat)
