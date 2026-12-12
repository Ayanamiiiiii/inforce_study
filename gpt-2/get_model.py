import torch
import torch.nn as nn
import torch.nn.functional as F
from torchgen import context

class LayerNorm(nn.Module):
    '''层归一化'''
    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5
        # 使用nn.parameter保证后续可经反向传播更新参数
        self.scare = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 针对[B,T,E]的最后一个维度做归一化
        mean_x = torch.mean(x, dim=-1, keepdim=True)
        var_x = torch.var(x, dim=-1, keepdim=True, unbiased=False) #最后除以len(x[2])而不是len(x[2])-1，和论文一致
        x_norm = (x-mean_x) / torch.sqrt(var_x+self.eps)
        return x_norm * self.scare + self.shift

class FeedForward(nn.Module):
    '''前馈神经网络'''
    def __init__(self, cfg):
        super().__init__()
        self.l1 = nn.Linear(cfg['emb_dim'], 4*cfg['emb_dim'])
        self.l2 = nn.Linear(4*cfg['emb_dim'], cfg['emb_dim'])

    def forward(self, x):
        x = self.l1(x)
        x = F.gelu(x)
        x = self.l2(x)
        return x

class MultiHeadAttention(nn.Module):
    '''多头自注意力机制'''
    def __init__(
            self,
            d_in, 
            d_out,
            context_length,
            dropout,
            num_heads,
            qkv_bias=False
        ):
        super().__init__()
        assert d_out % num_heads == 0 ,'d_out must be divisible by num_heads'
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out//num_heads

        # 定义qkv投影
        self.w_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.w_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.w_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        # 定义输出投影和dropout
        self.outproj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        # 定义因果掩码
        self.register_buffer(
            'mask',
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal=1
            )
        )
    def forward(self, x):
        batch, seq_len, embed = x.shape

        key = self.w_key(x)
        query = self.w_query(x)
        value = self.w_value(x)

        # 拆分为多头
        key = key.view(batch, seq_len, self.num_heads, self.head_dim) # [B, T, H, d]
        query = query.view(batch, seq_len, self.num_heads, self.head_dim) # [B, T, H, d]
        value = value.view(batch, seq_len, self.num_heads, self.head_dim) # [B, T, H, d]

        # 交换维度,对每个注意力头独立做矩阵乘法
        key:torch.Tensor = key.transpose(1, 2) # [B, H, T, d]
        query:torch.Tensor = query.transpose(1, 2) # [B, H, T, d]
        value:torch.Tensor = value.transpose(1, 2) # [B, H, T, d]

        attn_scores:torch.Tensor = query @ key.transpose(2, 3) # [B, H, T, T]
        # 掩码处理
        mask_bool = self.mask.bool()[:seq_len, :seq_len] # 如果当前token的数目小于可输入的上下文最大值，这个时候就把之前在self中定义的上三角矩阵截断
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        #要除以根号下d
        attn_weights = torch.softmax(attn_scores/torch.sqrt(key[-1]), dim=-1)
        context_vec = (attn_weights @ value).transpose(1, 2) # [B, T, H, d]

        # 合并多头
        context_vec = context_vec.reshape(batch, seq_len, embed)
        context_vec = self.outproj(context_vec)

        return context_vec
    
class TransformerBlock(nn.Module):
    '''transformer块'''
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.att = MultiHeadAttention()
        self.ff = FeedForward(cfg)
        self.drop_resid = nn.Dropout(cfg['drop_rate'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, E]
        # 注意力模块的残差连接
        shortcut = x # 留一个备份后面用于残差连接
        x = self.norm1(x) # 层归一化
        x = self.att(x) # [B, T, E]
        x = self.drop_resid(x) 
        x = shortcut + x

        # 前馈网络的残差连接
        shortcut = x
        x = self.norm2(x) # 两个层各自更新自己的参数
        x = self.ff(x)
        x = self.drop_resid(x)
        x = shortcut + x

        return x

class GPT_Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg['vacab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context-lenght'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg['n_layers'])] # 解包给sequential，它不接受列表
        )
        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(
            cfg['emv_dim'], cfg['vocab_size'], bias=False
        )

    def forward(self, in_idx: torch.Tensor) :
        batch_size, seq_length = in_idx.shape # [B, T]
        token_embed = self.tok_emb(in_idx) #[B, T, E]
        pos_embed = self.pos_emb(torch.arange(seq_length, device=in_idx.device)) #[T, E]
        x = token_embed + pos_embed # [B, T, E]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        last_hidden_state = x #直接保留输出
        logits = self.out_head(x) # 线性层映射到词表大小
        return {
            'logits': logits, # [B, T, vocab_size]
            'last_hidden_state': last_hidden_state # [B, T, E]
        }
        



