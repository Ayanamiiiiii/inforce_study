from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
# 从本地文件导入
from get_model import GPT_Model
from gpt_tokenizer import ChineseGPT2Tokenizer
from get_model import generate


BASE_DIR = Path(__file__).resolve().parent
PRETRAIN_MODEL_PATH = BASE_DIR / 'gpt2-chinese-cluecorpussmall'

class GPTDatasetV1(Dataset):
    '''把一整篇长篇小说（长文本），切成一段段固定长度的数据块，
    并让每一块都自动生成“题目（Input）”和“答案（Target）”，
    用来训练 GPT 模型学会“接龙”'''
    def __init__(self, text, tokenizer, max_length, stride):
        super().__init__()
        # 分词器
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        # 记录输入和目标token
        self.input_ids = []
        self.target_ids = []
        # 对整个文本进行分词
        # 使用滑动窗口将文本分割成重叠的、长度为max_length的序列
        for i in range(0, len(token_ids)-max_length, stride):
            input_chunks = token_ids[i: i+max_length]
            # 目标和输入错开1个位置
            target_chunks = token_ids[i+1: i+max_length+1]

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
        token_ids = generate(model, max_new_token=128, temperature=0.8, idx=encoded, context_size=context_size)
        decoded_text = token_id_to_text(token_ids, tokenizer)
        print(decoded_text.replace('\n', '')) #把换行符换成空格
    # 切换到训练模式
    model.train()

#=====================================================================================================#
# 训练主循环
def train_model_simple(model, train_loader, val_loader, num_epoch, optimizer, tokenizer, start_context, device, eval_freq, eval_iter=5):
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
                train_loss, val_loss = model_evaluate(model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f'Ep {epoch+1} (Step: {global_step: 06d})' #06d 的意思是“将这个数字格式化输出为宽度为 6 的十进制整数，不够 6 位就在左边补 0”
                      f'Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}'
                      )

        # 每一个epoch后面打印一段样本
        generate_and_print_sample(model, start_context, tokenizer, device)

    return train_losses, val_losses, track_tokens_seen

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots()

    # 绘制训练和验证损失随epoch变化的曲线
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    # 创建第二个x轴用于标记已见token数
    ax2 = ax1.twiny()  # 创建共享同一y轴的第二个x轴 twinx()是共享x轴
    # 用于对齐刻度的不可见绘图
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout() # 调整布局以留出空间
    # plt.show()

# 训练
def main(gpt_config, settings):

    torch.manual_seed(123) #固定随机种子保证实验可复现
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 初始化模型
    model = GPT_Model(gpt_config)
    '''在 PyTorch 里model.to(device) 是原地修改的。
    它直接把模型内部的权重搬到了显存里，并返回 self。所以不需要写 model = model.to(device)。
    (注意：这跟张量不同，有些张量的 .to() 会生成副本，但 nn.Module 默认是原地修改)。'''

    # 检查是否存在之前训练好了的模型
    # model_path = BASE_DIR / 'model.pth'
    
    # if model_path.exists():
    #     #加载之前训练好的参数（填充血肉）
    #     model.load_state_dict(
    #         torch.load(model_path, map_location='cpu', weights_only=True)
    #     )
        
    model.to(device) #把模型内部的权重搬到了显存里

    # 初始化优化器
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings['learning_rate'], weight_decay=settings['weight_decay']
    )

    with open(BASE_DIR / '祝福.txt', 'r', encoding='utf-8') as f:
        text_data = f.read()
        '''如果以后遇到了大文本
    with open('祝福.txt', 'r', encoding='utf-8') as f:
    textdata = []  # 准备一个空列表装每一行
    for line in f:
        textdata.append(line) # 把当前这一行放进去
        
    # 最后如果需要变回一整段长字符串，用 join 拼起来
    final_text = "".join(textdata) 但注意join里面不接受数字 ''.join(str(x) for x in textdata)
    '''

    # 设置数据加载器
    # 训练集/验证集的比例
    train_ratio = 0.9
    split_idx = int(train_ratio * len(text_data))

    # 训练集
    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        max_length=gpt_config['context_length'],
        batch_size=settings['batch_size'],
        stride=64,
        drop_last=True,
        shuffle=True,
        num_workers=0
        )
    
    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        max_length=gpt_config['context_length'],
        batch_size=settings['batch_size'],
        stride=128,
        drop_last=False,
        shuffle=False,
        num_workers=0
        )
    # 训练模型
    # 初始化分词器
    tokenizer = ChineseGPT2Tokenizer(PRETRAIN_MODEL_PATH)

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, 
        train_loader=train_loader, 
        val_loader=val_loader, 
        num_epoch=settings['num_epochs'],
        optimizer=optimizer,
        tokenizer=tokenizer,
        eval_freq=5,
        eval_iter=1,
        start_context='旧历的年底毕竟最像年底，村镇上不必说，就在天空中',
        device=device
    )
    torch.save(model.state_dict(), BASE_DIR / "model.pth")

    return train_losses, val_losses, tokens_seen

#=====================================================================================================#


if __name__ == '__main__':
    # 配置
    tokenizer = ChineseGPT2Tokenizer(PRETRAIN_MODEL_PATH)

    GPT_CONFIG_124M = {
    "vocab_size": 21135,     # 词表大小 len(tokenizer)
    "context_length": 128,   # 上下文窗口长度（原版GPT2是1024，这里缩短到256）
    "emb_dim": 256,         # token嵌入维度
    "n_heads": 4,           # 多头注意力头数量
    "n_layers": 4,         # Transformer解码器层数
    "drop_rate": 0.1,       # Dropout概率
    "qkv_bias": False       # QKV线性层是否使用偏置（GPT2原版关闭bias）
}

    OTHER_SETTINGS = {
    "learning_rate": 3e-4,  # 学习率：0.0003
    "num_epochs": 30,        # 训练轮数
    "batch_size": 8,        # 批次大小
    "weight_decay": 0.1     # 权重衰减（L2正则）
}
    # 开始训练
    train_losses, val_losses, tokens_seen = main(GPT_CONFIG_124M, OTHER_SETTINGS)

    # 训练完成后
    # 绘制结果
    epochs_tensor = torch.linspace(
        0, OTHER_SETTINGS["num_epochs"], len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
    plt.savefig(BASE_DIR / "loss.pdf")
    '''
    torch.linspace(0, 总轮数, len(train_losses))：
    这是一个“等距生成器”。它在 0 到 num_epochs（比如 10 轮）之间，均匀地生成 len(train_losses) 个数字。
    '''
    # # 加载模型
    # model = GPT_Model(GPT_CONFIG_124M) #造骨头
    # model.load_state_dict(
    # torch.load(BASE_DIR / "model.pth", weights_only=True)) # 输入血肉



    

