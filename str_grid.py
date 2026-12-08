import gymnasium as gym
import random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical
from pydantic import BaseModel, ConfigDict, Field

class PolicyConfig(BaseModel):
    # frozen=True: 禁止运行时篡改; extra="forbid": 禁止传入未定义的字段（专治字段名拼写错误）
    model_config = ConfigDict(frozen=True, extra="forbid")

    state_dim: int = Field(default=4, gt=0, description="状态空间维度")
    action_dim: int = Field(default=2, gt=0, description="动作空间维度")
    hidden_dim: int = Field(default=128, gt=0, description="隐藏层神经元数量")

# agent配置
class AgentConfig(BaseModel):
    gamma: float = Field(default=0.98, gt=0, lt=1, description="折扣因子")
    lr : float = Field(default=2e-4, gt=0, description="学习率")
    action_size : int = Field(default=2, gt=0, description="动作空间维度")
    policy : PolicyConfig = Field(default_factory=PolicyConfig, description="策略网络配置")


class PolicyNet(nn.Module):
    def __init__(self,cfg: PolicyConfig):
        super().__init__()
        # 兼容字典入参并执行严格格式校验
        if isinstance(cfg, dict):
            cfg = PolicyConfig.model_validate(cfg)
        if not isinstance(cfg, PolicyConfig):
            raise TypeError(f"cfg 必须是 PolicyConfig 类型，实际收到: {type(cfg).__name__}")
        
        self.cfg = cfg
        self.l1 = nn.Linear(cfg.state_dim, cfg.hidden_dim)
        self.l2 = nn.Linear(cfg.hidden_dim,cfg.action_dim)

    def forward(self, x) -> torch.Tensor:
        x = F.relu(self.l1(x))
        x = self.l2(x)
        return F.softmax(x, dim=-1) # 输出动作概率分布

class Agent:
    def __init__(self, cfg: AgentConfig):
        super().__init__()  
        if not isinstance(cfg, AgentConfig):
            raise TypeError(f"cfg 必须是 AgentConfig 类型，实际收到: {type(cfg).__name__}")
        
        self.cfg = cfg
        self.policy_net = PolicyNet(cfg.policy)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.lr)    

    def get_action(self, state) -> int:
        probs = self.policy_net(torch.tensor(state).unsqueeze(0)).squeeze(0) # 将状态转换为张量并添加批次维度
        m = Categorical(probs) # 创建一个类别分布对象
        action = m.sample() # 从分布中采样动作  

        return action.item(), probs # (采样的动作, [想左推的概率，想右推的概率])


def main():
    # 执行一步动作然后反向传播，观察结果
    env =  gym.make('CartPole-v1')
    state, _ = env.reset()
    cfg = AgentConfig()
    agent = Agent(cfg)

    action, probs = agent.get_action(state)
    print(f'动作: {action}, 动作概率分布: {probs[action].item()}')

    G = 1
    J = - G * probs[action].log()
    print(f'损失: {J.item()}')

    J.backward() # 反向传播计算梯度 
    agent.optimizer.step() # 更新策略网络参数

    _, probs_after = agent.get_action(state)
    print(f'动作: {action}, 动作的频率: {probs_after[action].item()}') # 观察动作概率分布是否发生变化


if __name__ == "__main__":
    main()