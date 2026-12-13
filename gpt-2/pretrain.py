import enum
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
# 从本地文件导入
from get_model import GPT_Model
from gpt_tokenizer import ChineseGPT2Tokenizer
from get_model import generate

PRETRAIN_MODEL_PATH = Path('./gpt2-chinese-cluecorpussmall')

class GPTDatasetV1(Dataset):
    '''把一整篇长篇小说（长文本），切成一段段固定长度的数据块，
    并让每一块都自动生成“题目（Input）”和“答案（Target）”，
    用来训练 GPT 模型学会“接龙”'''
    def __init__(self, text, tokenizer, max_lenght, stride):
        super().__init__()
        # 分词器
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        # 记录输入和目标token
        self.input_ids = []
        self.target_ids = []
        # 对整个文本进行分词
        # 使用滑动窗口将文本分割成重叠的、长度为max_length的序列
        for i in range(0, len(token_ids)-max_lenght, stride):
            input_chunks = token_ids[i: i+max_lenght]
            # 目标和输入错开1个位置
            target_chunks = token_ids[i+1: i+max_lenght+1]

            self.input_ids.append(torch.tensor(input_chunks))
            self.target_ids.append(torch.tensor(target_chunks))


    def __len__(self, ):
        return len(self.input_ids)

    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]

def create_dataloader_v1(text, max_length=256, stride=128, batch_size=8, shuffle=True, drop_last=True, num_workers=0):
    '''把零散的数据样本打包成批次（Batch）、打乱顺序，并用多线程加速，源源不断地高效喂给模型训练。'''
    # 初始化分词器
    tokenizer = ChineseGPT2Tokenizer(PRETRAIN_MODEL_PATH)
    # 创建数据集
    dataset = GPTDatasetV1(text, tokenizer, max_length=max_length, stride=stride)
    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)

    return dataloader # dataloader是一个可迭代对象,无法通过dataloader[0]取值
    #在后面得用for input_batch, target_batch in data_loader:

#=====================================================================================================#

def text_to_tokenid(text, tokenizer):# 输入的文本，分词器
    encoded = tokenizer.encode(text, add_special_tokens=False)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0) #增加batch维度
    return encoded_tensor

def token_id_to_text(token_id, tokenizer):
    flat = token_id.squeeze(0) # 去掉batch维度 这里的token_id前面的batch就是1
    return tokenizer.decode(flat.tolist(), skip_special_tokens=True) #如果里面只有一个数字用.item()这里是一串用.tolist()

#=====================================================================================================#
# 算的是一个批次的数据
def calc_loss_batch(input_batch, target_batch, model, device):
    # 从数据加载器(create_dataloader_v1)中拿到input_batch和target_batch
    # 因为进行数据切分的时候已经把答案和输入错开1位了，在这就不需要移位了
    # 全部放在同一个device上
    input_batch, target_batch = input_batch.to(device), target_batch.to(device) # [B, T], [B, T]
    # input_batch进入模型,从字典中拿到logits
    logits = model(input_batch)['logits'] #[B, T, vocab_size]
    # 计算交叉熵损失
    #预测值 (Input)：必须是二维的 [样本总数, 类别总数]。
    #真实标签 (Target)：必须是一维的 [样本总数]。
    loss = F.cross_entropy(logits.flatten(0, 1), target_batch.flatten())

    return loss

# 算整个数据集的数据的loss
def calc_loss_loader(data_loader, model, device, num_batchs=None):
    #做一个防御
    if len(data_loader) == 0: # len(data_loader) 返回的是批次
        return float('nan')
    elif num_batchs is None:
        num_batchs = len(data_loader)
    else:
        num_batchs = min(len(data_loader), num_batchs)
    # 在循环中从data_loader中提取input_batch和target_batch
    '''enumerate 是 Python 里的“自动计数器”。它可以在你遍历一个列表（或数据加载器）时，同时给你提供“当前是第几个”的序号（索引）和“里面的具体内容”。'''
    # 切换到评估模式（关掉 Dropout，锁定 BatchNorm 等）
    model.eval() 
    total_loss = 0
    # for i, name in enumerate(fruit)：类似这种
    with torch.no_grad():
        for i, (input_batchs, target_batchs) in enumerate(data_loader):
            if i < num_batchs:
                loss = calc_loss_batch(input_batchs, target_batchs, model, device)
                total_loss += loss.item() #loss是一个0维张量，需要把他变成普通的python浮点数
            else:
                break
    # 切回训练模式
    model.train()
    return total_loss / num_batchs # 求一个平均值

# 大模型训练过程中的“仪表盘”,看loss是欠拟合还是过拟合
def model_evaluate(model, train_loader, val_loader, device, eval_iter):
    # 切换到评估模式
    model.eval()
    # 不需要保留梯度
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batchs=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batchs=eval_iter)
    # 切换到训练模式
    model.train()
    return train_loss, val_loss

#=====================================================================================================#

def generate_and_print_sample(model, start_text, tokenizer, device):
    '''在模型训练的过程中，拿一个固定的提示词（start_context），让当前模型续写一段话，并打印出来给人看。'''
    # 切换到评估模式
    model.eval()
    # 拿到上下文的长度
    context_size = model.pos_emb.weight.shape[0]
    # 编码
    encoded = text_to_tokenid(start_text, tokenizer).to(device)
    # 不需要保留梯度
    with torch.no_grad():
        token_ids = generate(model, max_new_token=128, idx=encoded, context_size=context_size)
        decoded_text = token_id_to_text(token_ids, tokenizer)
        print(decoded_text.replace('\n', '')) #把换行符换成空格
    # 切换到训练模式
    model.train()

#=====================================================================================================#
# 训练主循环
def train_model_simple(model, train_loader, val_loader, num_epoch, optimizer, tokenizer, eval_freq, start_context, device):
    # 初始化用于跟踪损失和已见token数的列表
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    #如果你把初始值设为 0，你的第一次评估要等到训练了 50 个 eval_freq 之后才会发生。万一你代码写错了，你得干等好几十分钟才能看到第一行报错日志。
    global_step = -1

    # 主训练循环
    for epoch in range(num_epoch):
        # 开启训练模式
        model.train()
        # 用训练集训练参数
        for input_batch, target_batch in train_loader:
            # 更新梯度
            optimizer.zero_grad()
            # 计算loss
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            # 计算损失梯度
            loss.backward()
            # 使用损失梯度更新模型权重
            optimizer.step()
            tokens_seen += input_batch.numel()# .numel() 不管这个张量（Tensor）是几维的，它会把所有维度的大小乘起来,返回元素总个数
            global_step += 1

            # 评估内容
            if global_step % eval_freq == 0:
                train_loss, val_loss = model_evaluate(model, train_loader, val_loader, device, eval_iter=5)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f'Ep {epoch+1} (Step: {global_step: 06d})' #06d 的意思是“将这个数字格式化输出为宽度为 6 的十进制整数，不够 6 位就在左边补 0”
                      f'Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}'
                      )

        # 每一个epoch后面打印一段样本
        generate_and_print_sample(model, start_context, tokenizer, device)

    return train_losses, val_losses, track_tokens_seen




    

    

