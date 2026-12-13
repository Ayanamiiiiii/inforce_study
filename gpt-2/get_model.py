import torch
import torch.nn as nn
import torch.nn.functional as F

class LayerNorm(nn.Module):
    '''层归一化'''
    def __init__(self, emb_dim: int):
        super().__init__()
        self.eps = 1e-5
        # 使用nn.parameter保证后续可经反向传播更新参数
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 针对[B,T,E]的最后一个维度做归一化
        mean_x = torch.mean(x, dim=-1, keepdim=True)
        var_x = torch.var(x, dim=-1, keepdim=True, unbiased=False) #最后除以len(x[2])而不是len(x[2])-1，和论文一致
        x_norm = (x-mean_x) / torch.sqrt(var_x+self.eps)
        return x_norm * self.scale + self.shift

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
        attn_weights = torch.softmax(attn_scores/(self.head_dim**0.5), dim=-1) # torch.tensor()要求传入的是tensor而self.head_dim是一个python整数
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ value).transpose(1, 2) # [B, T, H, d]

        # 合并多头
        context_vec = context_vec.reshape(batch, seq_len, self.d_out)
        context_vec = self.outproj(context_vec)

        return context_vec
    
class TransformerBlock(nn.Module):
    '''transformer块'''
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.att = MultiHeadAttention(
            d_in=cfg['emb_dim'],
            d_out=cfg['emb_dim'],
            context_length=cfg['context_length'],
            dropout=cfg['drop_rate'],
            num_heads=cfg['n_heads'],
            qkv_bias=cfg['qkv_bias']
        )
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
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg['n_layers'])] # 解包给sequential，它不接受列表
        )
        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(
            cfg['emb_dim'], cfg['vocab_size'], bias=False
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

def generate(model, max_new_token, idx, context_size, temperature, top_k=None, eoc_id=None):
    # 循环生成token，每次只使用最后一个时间步的 logits
    for _ in range(max_new_token):
        # 如果生成的token比预先设定好的最大上下文长，预先保留尾部
        idx_cond = idx[:, -context_size:]
        # 推理过程不需要保留计算图
        with torch.no_grad():
            outputs = model(idx_cond) #这里的model就是GPT_Model
            # 取出其中的logits
            logits = outputs['logits']
        # 只关心最后一个token的分值
        logits = logits[:, -1, :] # logits的维度[B, vocab_size]
        # logtis = logits[:, -1:, :] # logits的维度[B, 1, vocab_size]

        # 使用top-k过滤logits
        if top_k is not None:
            values, indices = torch.topk(logits, top_k, dim=-1)
            # 找到最小的数值作为标准
            min_value = values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_value, torch.tensor(float('-inf')).to(logits.device), logits)# 这里是tensor张量，必须加上.to(logits.device)
            # 等价：
            # mask = logits < min_value
            # logits = logits.masked_fill(mask, float('-inf'))

        # 应用温度缩放
        if temperature > 0:
            # 如果temp大于1，则更加富有创造力，如果小于1大于零则变得更加极端
            logits = logits / temperature
            #保证数值的稳定性，softmax分子分母的e肩都要减去一个最大值
            logits = logits - logits.max(dim=-1, keepdim=True).values # .max()最后返回的是一个元组（values,indices序号)
            probs = torch.softmax(logits, dim=-1) # [batch_size, vocab_size]
            # 从probs概率中采样
            idx_next = torch.multinomial(probs, num_samples=1) # [batch_size, 1]

        # 否则选择logits最大的词表id，也就是贪心搜索
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True) # [Batch_size, 1]

        # 如果碰到结束符，就提前停止
        if eoc_id is not None and (idx_next==eoc_id).all(): # .all
            break

        idx = torch.cat((idx, idx_next), dim=-1)# [Batch_size, nums_token + 1]

    return idx

def text_to_tokenid(text, tokenizer):# 输入的文本，分词器
    encoded = tokenizer.encode(text, add_special_tokens=False)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) #增加batch维度
    return encoded_tensor


def token_id_to_text(token_id, tokenizer):
    flat = token_id.squeeze(0) # 去掉batch维度
    return tokenizer.decode(flat.tolist(), skip_special_tokens=True) #如果里面只有一个数字用.item()这里是一串用.tolist()
