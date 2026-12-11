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

# agent配置
class AgentConfig(BaseModel):
    gamma: float = Field(default=0.98, gt=0, lt=1, description="折扣因子")
    action_size : int = Field(default=2, gt=0, description="动作空间维度")
    g : int = Field(default=8, gt=0, description='每组采样的轨迹数量Group Size')
    derta : float = Field(default=0.2, gt=0, lt=1, description='clip侧的超参数' )
    policy : PolicyConfig = Field(default_factory=PolicyConfig, description="策略网络配置")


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


class Agent:
    def __init__(self, cfg: AgentConfig):
        super().__init__()  

        if not isinstance(cfg, AgentConfig):
            raise TypeError(f"cfg 必须是 AgentConfig 类型，实际收到: {type(cfg).__name__}")
        
        self.cfg = cfg
        #实例化策略网络和优化器
        self.policy_net = PolicyNet(cfg.policy) # 策略网络
        self.optimizer_pi = optim.Adam(self.policy_net.parameters(), lr=cfg.policy.lr)

    def get_action(self, state) -> tuple[int, torch.Tensor]:# 输入状态，输出（动作，对应的概率）
        probs = self.policy_net(torch.tensor(state).unsqueeze(0)).squeeze(0) # 将状态转换为张量并添加批次维度
        m = Categorical(probs) # 创建一个类别分布对象
        action = m.sample().item() # 从分布中采样动作  .item()把tensor转为int

        return action, probs # (采样的动作, [想左推的概率，想右推的概率])

    def roll_out(self, env) -> tuple[list, list, list, int]:
        '''采集一条轨迹'''
        state, _ = env.reset()
        done = False
        state_list,  actions_list, action_log_probs_list = [], [], [] # 状态、 动作、 动作的对数概率

        epoch_reward = 0

        while not done:
            action, probs = self.get_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            state_list.append(state) # S_t [S0, S1, ..., S_(T-1)]
            actions_list.append(action) # A_t   [A0, A1, ..., A_(T-1)]
            action_log_probs_list.append(torch.log(probs[action]).item()) # pi(at|st)     [log(pi(at0|st0)) ... log(pi(at_T-1|st_T-1))] 输出为对应动作的概率

            epoch_reward += reward # 一条轨迹的总奖励
            state = next_state
        return state_list, actions_list, action_log_probs_list, epoch_reward

    def calc_advantages_with_grpo(self, trajectories) -> list[float]:
        '''使用一组轨迹计算某条轨迹的组内优势'''
        # [轨迹0的奖励， 轨迹1的奖励 ...]
        rewards = [r for _, _, _, r in trajectories]
        mean_reward = sum(rewards)/len(rewards)
        std_reward = np.std(rewards) + 1e-8
        advantages = [(r-mean_reward)/std_reward for r in rewards]

        return advantages

    def update(self, trajectories):
        advantages = self.calc_advantages_with_grpo(trajectories)
        """整条轨迹的actor-critic更新"""
        for _ in range(20):
            loss = 0
            for traj, advantage in zip(trajectories, advantages):
                states, actions, action_log_probs, _ = traj
                # 更新策略梯度网络
                states_tensor = torch.tensor(states)
                actions_tensor = torch.tensor(actions).view(-1, 1)
                old_log_action_probs = torch.tensor(action_log_probs).view(-1, 1)
                new_log_action_probs = torch.log(self.policy_net(states_tensor).gather(1,actions_tensor))
                rou = torch.exp(new_log_action_probs - old_log_action_probs)
                clip_rou = torch.clamp(rou, 1-self.cfg.derta, 1+self.cfg.derta)

                train_pi_loss = torch.mean(-torch.min(
                    rou * advantage, clip_rou * advantage
                ))

                loss += train_pi_loss
            loss = loss/len(trajectories)

            self.optimizer_pi.zero_grad()
            loss.backward()
            self.optimizer_pi.step()

        return None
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

def plot_loss(episode_list, return_list, filename):
    f = plt.figure()
    plt.plot(episode_list, return_list)
    plt.xlabel("Episodes")
    plt.ylabel("Returns")
    plt.title("CartPole-v1")
    f.savefig(filename, bbox_inches="tight")
    plt.show()

def main():
    # 执行一步动作然后反向传播，观察结果
    env =  gym.make('CartPole-v1')
    cfg = AgentConfig(
        policy=PolicyConfig(lr=1e-3),
    )
    agent = Agent(cfg)
    # 记录列表放在最外层的循环里面
    epoch_list, reward_list = [], []
    for epoch in range(200):
        trajectory = []
        # 内层循环，每一组要采满8条轨迹
        for _ in range(cfg.g):
            trajectory.append(agent.roll_out(env))
        # 采满了一组，再用一组进行策略网络更新
        agent.update(trajectory)

        group_rewards = [r[3] for r in trajectory]
        mean_reward = sum(group_rewards)/len(group_rewards)

        epoch_list.append(epoch)
        reward_list.append(mean_reward)
        

        if epoch % 10 == 0:
            print(f"Epoch(回合): {epoch}, Return(平均回报): {mean_reward}")

    plot_loss(epoch_list, reward_list, "grpo-loss(actor).pdf")




if __name__ == "__main__":
    main()