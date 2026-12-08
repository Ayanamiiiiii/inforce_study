import gymnasium as gym
import random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

import matplotlib.pyplot as plt
from matplotlib import animation, rc

def show_animation(images):
    rc('animation', html='jshtml') # 设置动画显示为HTML格式 
    fig, ax = plt.subplots(1, 1, figsize=(5, 3)) # 创建一个5x3的图形窗口
    frames = []

    for i, img in enumerate(images):
        frame = [ax.imshow(img, animated=True)] # 将图像添加到动画帧中
        frame.append(ax.text(10, 20, f'step:{i+1}', animated=True)) # 在图像上添加文本，显示当前步数   
        frames.append(frame) # 将当前帧添加到帧列表中
    ax.axis('off') # 关闭坐标轴显示 

    # interval 单位为毫秒，调大此数值（如 200）可放慢播放速度
    ani = animation.ArtistAnimation(fig, frames, interval=150, blit=True)

    # 若本地未安装 ffmpeg，可注释掉下面这行 mp4 保存代码
    # ani.save("cartpole.mp4", writer="ffmpeg")
    ani.save("cartpole.gif", writer="pillow")

    plt.close(fig)
    return ani

def main():
    env = gym.make('CartPole-v1', render_mode='rgb_array')  # 创建CartPole环境
    # 重置环境的状态S0
    state, _ = env.reset()
    print(f"Initial state: {state}") # 返回（小车位置，速度，杆角度，杆角速度）
    spaceaction = env.action_space
    print(f"Action space: {spaceaction}")# 返回动作空间的类型和范围

    action = 0
    next_step, reward, terminated, truncated, _ = env.step(action)  
    done = terminated or truncated # 任务自然终止 外部条件截断
    print(f"Next state: {next_step}, Reward: {reward}, Done: {done}") # 返回下一状态，奖励，是否结束   

    episode_rewards = [] # 保存每一回合的奖励
    total_rewards = 0 # 记录总奖励
    frames = [] # 保存每一帧的图像数据，用于后续生成视频或GIF
    gamma = 0.95 # 折扣因子，用于计算未来奖励的现值

    # done = Ture 时结束
    while not done:
        frames.append(env.render())  # 渲染当前帧并保存图像数据
        action = random.choice([0, 1])  # 随机选择动作（0或1）
        next_state, reward, terminated, truncated, _ = env.step(action)  # �执行动作并获取下一状态、奖励和是否结束
        done = terminated or truncated  #
        episode_rewards.append(reward)  # 保存当前回合的奖励

        # 逆序计算 G_t = r_t + γ * G_{t+1} 递归
        for r in reversed(episode_rewards): #reversed() 返回的是一个迭代器,只能被迭代1次（逆序）
            total_rewards = r + gamma * total_rewards  # 累加折扣奖励
    print(f'total_rewards:{total_rewards}') # 输出总奖励
    env.close()  # 关闭环境，释放资源
    show_animation(frames)  # 显示动画
if __name__ == "__main__":
    main()
