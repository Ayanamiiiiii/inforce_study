import gymnasium as gym
import random
import numpy as np
import matplotlib.pyplot as plt 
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

# 定义策略网络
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
        #实例化策略网络和优化器
        self.policy_net = PolicyNet(cfg.policy)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=cfg.lr)    

    def get_action(self, state) -> tuple[int, torch.Tensor]:
        probs = self.policy_net(torch.tensor(state).unsqueeze(0)).squeeze(0) # 将状态转换为张量并添加批次维度
        m = Categorical(probs) # 创建一个类别分布对象
        action = m.sample() # 从分布中采样动作  

        return action.item(), probs # (采样的动作, [想左推的概率，想右推的概率])

    def roll_out(self, env) -> tuple[list, list, list]:
        '''采集轨迹'''
        state, _ = env.reset()
        done = False
        state_list, actions_list, rewards_list = [], [], []

        while not done:
            action, _ = self.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state_list.append(state)
            actions_list.append(action)
            rewards_list.append(reward)

            state = next_state
        return state_list, actions_list, rewards_list

    def update(self, trajectory):
        '''策略网络更新'''
        states, actions, rewards = trajectory
        # 逆序计算
        rewards_list = []
        G = 0
        for r in reversed(rewards):
            G = r + self.cfg.gamma * G # gt = r + γ * g(t+1)
            rewards_list.append(G)
        rewards_list.reverse() # 反转回正序 

        state_tensor = torch.tensor(states) # [num_steps, state_dim]
        actions_tensor = torch.tensor(actions).view(-1, 1) # 将动作张量调整为列向量 [num_steps, 1]  
        rewards_tensor = torch.tensor(rewards_list).view(-1, 1) # [num_steps, 1]   

        log_probs = self.policy_net(state_tensor).gather(1, actions_tensor).clamp(min=1e-8).log() # 计算每个状态对应动作的概率 [num_steps, 1]
        loss = -(log_probs * rewards_tensor).sum() # 累加损失

        # loss = 0
        # for s, a in zip(states, actions):
        #     probs = self.policy_net(torch.tensor(s).unsqueeze(0)).squeeze(0) # 将状态转换为张量并添加批次维度
        #     log_prob = torch.log(probs[a]) # 计算动作的对数概率
        #     loss += -log_prob * G # 累加损失
        # '''并行版本'''
        # states_tensor = torch.tensor(states) # [num_steps, state_dim]
        # actions_tensor = torch.tensor(actions).view(-1, 1) # 将动作张量调整为列向量 [num_steps, 1]
        # log_probs = torch.log(self.policy_net(states_tensor)).gather(1, actions_tensor) # 计算每个状态对应动作的对数概率[num_steps, 1]
        # loss = -log_probs.sum() * G # 累加损失

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()  



def main():
    # 执行一步动作然后反向传播，观察结果
    env =  gym.make('CartPole-v1')
    state, _ = env.reset()
    cfg = AgentConfig()
    agent = Agent(cfg)

    return_list, epoch_list = [], []
    for epoch in range(3000):
        trajectory = agent.roll_out(env)
        reward_list = trajectory[2]
        return_list.append(sum(reward_list))
        epoch_list.append(epoch)

        agent.update(trajectory)

        if epoch % 100 == 0:
            print(f"Epoch: {epoch}, Return: {sum(reward_list)}")

    def plot_loss(episode_list, return_list, filename):
        f = plt.figure()
        plt.plot(episode_list, return_list)
        plt.xlabel("Episodes")
        plt.ylabel("Returns")
        plt.title("CartPole-v0")
        f.savefig(filename, bbox_inches="tight")
        plt.show()

    plot_loss(epoch_list, return_list, "pg-loss.pdf")



if __name__ == "__main__":
    main()