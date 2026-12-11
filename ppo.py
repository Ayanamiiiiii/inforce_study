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
    lr: float = Field(default=2e-4, gt=0, description="策略网络的学习率")

# 定义价值函数网络配置  
class ValueConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    state_dim: int = Field(default=4, gt=0, description='状态空间维度')
    hidden_dim: int = Field(default=128, gt=0, description='隐藏层神经元数量')
    lr: float = Field(default=5e-3, gt=0, description='价值网络的学习率')

# agent配置
class AgentConfig(BaseModel):
    gamma: float = Field(default=0.98, gt=0, lt=1, description="折扣因子")
    action_size : int = Field(default=2, gt=0, description="动作空间维度")
    derta : float = Field(default=0.2, gt=0, lt=1, description='clip侧的超参数' )
    policy : PolicyConfig = Field(default_factory=PolicyConfig, description="策略网络配置")
    value : ValueConfig = Field(default_factory=ValueConfig, description="价值网络配置")

# 定义策略网络
class PolicyNet(nn.Module):
    def __init__(self, cfg: PolicyConfig):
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
        return F.softmax(x, dim=-1) # 作用的是x的最后一维 [, 2]

# 定义价值函数网络
class ValueNet(nn.Module):
    def __init__(self, cfg: ValueConfig):
        super().__init__()

        # 兼容字典入参并执行严格格式校验
        if isinstance(cfg, dict):
            cfg = ValueConfig.model_validate(cfg)   
        if not isinstance(cfg, ValueConfig):
            raise TypeError(f"cfg 必须是 ValueConfig 类型，实际收到: {type(cfg).__name__}")

        self.cfg = cfg
        self.l1 = nn.Linear(cfg.state_dim, cfg.hidden_dim)
        self.l2 = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, x) -> torch.Tensor:
        x = F.relu(self.l1(x))
        x = self.l2(x)
        return x    


class Agent:
    def __init__(self, cfg: AgentConfig):
        super().__init__()  

        if not isinstance(cfg, AgentConfig):
            raise TypeError(f"cfg 必须是 AgentConfig 类型，实际收到: {type(cfg).__name__}")
        
        self.cfg = cfg
        #实例化策略网络和优化器
        self.policy_net = PolicyNet(cfg.policy) # 策略网络
        self.value_net = ValueNet(cfg.value) # 价值网络
        self.optimizer_pi = optim.Adam(self.policy_net.parameters(), lr=cfg.policy.lr)
        self.optimizer_v = optim.Adam(self.value_net.parameters(), lr=cfg.value.lr)

    def get_action(self, state) -> tuple[int, torch.Tensor]:# 输入状态，输出（动作，对应的概率）
        probs = self.policy_net(torch.tensor(state).unsqueeze(0)).squeeze(0) # 将状态转换为张量并添加批次维度
        m = Categorical(probs) # 创建一个类别分布对象
        action = m.sample().item() # 从分布中采样动作  .item()把tensor转为int

        return action, probs # (采样的动作, [想左推的概率，想右推的概率])

    def roll_out(self, env) -> tuple[list, list, list, list, list]:
        '''采集轨迹'''
        state, _ = env.reset()
        done = False
        state_list, next_state_list, actions_list, action_probs_list, rewards_list, done_list = [], [], [], [], [], []

        while not done:
            action, probs = self.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            state_list.append(state) # S_t [S0, S1, ..., S_(T-1)]
            actions_list.append(action) # A_t   [A0, A1, ..., A_(T-1)]
            action_probs_list.append(probs[action].item()) # pi(at|st)     [pi(at0|st0) ... pi(at_T-1|st_T-1)] 输出为对应动作的概率
            rewards_list.append(reward) # R_t   [R0, R1, ..., R_(T-1)]
            next_state_list.append(next_state) # S_(t+1)    [S1, S2, ..., ST]
            done_list.append(terminated) # done_t     #[false, ..., true]
            
            state = next_state
        return state_list, next_state_list, actions_list, action_probs_list, rewards_list, done_list

    def update(self, trajectory):
        """整条轨迹的actor-critic更新"""
        states, next_states, actions, action_probs, rewards, dones = trajectory
        # 更新策略网络
        states_tensor = torch.tensor(states) # [num_steps, state_dim]
        actions_tensor = torch.tensor(actions).view(-1, 1) # 将动作张量调整为列向量 [num_steps, 1]  
        rewards_tensor = torch.tensor(rewards).view(-1, 1) # [num_steps, 1]   
        next_states_tensor = torch.tensor(next_states)
        dones_tensor = torch.tensor(dones, dtype=torch.float32).view(-1, 1)

        with torch.no_grad():
            v_t = self.value_net(states_tensor) # v_t
            v_next_t = self.value_net(next_states_tensor)  # v_(t+1)
            td_target = rewards_tensor + self.cfg.gamma * v_next_t * (1-dones_tensor)
            td_error = td_target - v_t
            gae = compute_gae(self.cfg.gamma, td_error.cpu())# numpy存储只能在cpu上运行
            old_probs = torch.tensor(action_probs).view(-1, 1)
            log_old_probs = torch.log(old_probs)

        # 更新网络
        for _ in range(15):
            # 新策略采取动作的对数概率
            log_new_probs = torch.log(self.policy_net(states_tensor).gather(1, actions_tensor))
            ratio = torch.exp(log_new_probs-log_old_probs)

            sur1 = ratio * gae
            sur2 = torch.clamp(ratio, 1-self.cfg.derta, 1+self.cfg.derta) * gae
            pi_loss = torch.mean(-torch.min(sur1,sur2))

            v_loss = torch.mean(F.mse_loss(self.value_net(states_tensor), gae+v_t))

            self.optimizer_pi.zero_grad()
            self.optimizer_v.zero_grad()
            v_loss.backward()
            pi_loss.backward()
            self.optimizer_v.step()
            self.optimizer_pi.step()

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

        # self.optimizer_pi.zero_grad()
        # loss.backward()
        # self.optimizer.step()  
def compute_gae(gamma, td_delta):
    lmbda = 0.95
    gae_list = []
    td_delta = td_delta.numpy()
    last_gae = 0
    for delta in reversed(td_delta):
        last_gae = delta + gamma * lmbda * last_gae
        gae_list.append(last_gae)
    gae_list.reverse()
    return torch.tensor(gae_list)
    

def main():
    # 执行一步动作然后反向传播，观察结果
    env =  gym.make('CartPole-v1')
    cfg = AgentConfig(
        policy=PolicyConfig(lr=2e-4),
        value=ValueConfig(lr=5e-3)
    )
    agent = Agent(cfg)

    return_list, epoch_list = [], []
    for epoch in range(2000):
        trajectory = agent.roll_out(env)
        agent.update(trajectory)
        reward_list = trajectory[4]
        return_list.append(sum(reward_list))
        epoch_list.append(epoch)


        if epoch % 100 == 0:
            print(f"Epoch(回合): {epoch}, Return(回报): {sum(reward_list)}")

    def plot_loss(episode_list, return_list, filename):
        f = plt.figure()
        plt.plot(episode_list, return_list)
        plt.xlabel("Episodes")
        plt.ylabel("Returns")
        plt.title("CartPole-v1")
        f.savefig(filename, bbox_inches="tight")
        plt.show()

    plot_loss(epoch_list, return_list, "pg-loss(ppo-actor-critic).pdf")



if __name__ == "__main__":
    main()