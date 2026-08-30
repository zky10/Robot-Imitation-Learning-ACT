# 01 Reproduction
> 本复现基于 https://github.com/tonyzhaozh/act
## 1. 复现目的

* 理解 ACT 官方实现
* 验证论文中的方法能够实际运行
* 建立从 demonstration → training → rollout → evaluation 的完整 pipeline
## 2. 实验条件

### Hardware

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- VRAM: 8 GB

### Environment

- OS: Ubuntu
- Python: 3.9.25
- PyTorch: 2.7.1+cu128
- PyTorch CUDA: 12.8
- MuJoCo: 2.3.7
- DM Control: installed



> 本项目未使用真实机器人硬件，复现基于官方提供的仿真环境进行。


## 3. 仓库结构

本项目的主要代码位于 `act/` 根目录下，各文件功能如下：

| 文件/目录 | 功能 |
|---|---|
| `sim_env.py` | 定义 MuJoCo 仿真环境以及仿真中的机器人、物体和任务逻辑 |
| `ee_sim_env.py` | 定义基于末端执行器（End-Effector）控制的仿真环境 |
| `scripted_policy.py` | 提供脚本策略，用于在仿真环境中自动生成 demonstration |
| `record_sim_episodes.py` | 调用 scripted policy 生成并保存仿真 demonstration 数据 |
| `imitate_episodes.py` | ACT 的主要训练与评估入口，负责模型训练、验证和 rollout |
| `policy.py` | 提供策略模型的统一接口，并负责连接训练、推理流程与具体模型 |
| `utils.py` | 提供数据加载、归一化等训练所需的工具函数 |
| `constants.py` | 定义任务及机器人相关的常量和配置 |
| `visualize_episodes.py` | 用于可视化和检查采集得到的 episode 数据 |
| `detr/` | ACT 使用的 Transformer/DETR 相关模型实现 |
| `assets/` | MuJoCo 仿真所需的 XML 场景、机器人模型和 STL 等资源文件 | 

## 4. Pipeline 介绍
```
            scripted_policy.py
                   │
                   ▼
          record_sim_episodes.py
                   │
                   ▼
        MuJoCo / dm_control
                   │
                   ▼
       demonstration 数据
        （episode_*.hdf5）
                   │
                   ▼
          imitate_episodes.py
                   │
                   ▼
             policy.py
                   │
                   ▼
             ACT Training
                   │
                   ▼
          policy_best.ckpt
                   │
                   ▼
          imitate_episodes.py
              --eval
                   │
                   ▼
          MuJoCo Rollout
                   │
                   ▼
       Success Rate / Video
```


## 5. Key Steps

### Step 1 — Environment Setup
```bash
conda create -n act python=3.9.25
conda activate act
pip install torchvision
pip install torch
pip install pyquaternion
pip install pyyaml
pip install rospkg
pip install pexpect
pip install mujoco==2.3.7
pip install dm_control==1.0.14
pip install opencv-python
pip install matplotlib
pip install einops
pip install packaging
pip install h5py
pip install ipython
cd act/detr && pip install -e .
```
### Step 2 — Generate Demonstrations

```python
python3 record_sim_episodes.py \
--task_name sim_transfer_cube_scripted \
--dataset_dir sim_transfer_cube_scripted \
--num_episodes 50
```

### Step 3 — Visualize Demonstrations
<video controls src="../figures/episode0h264.mp4" title="Title"></video>
### Step 4 — Train ACT
```python
python3 imitate_episodes.py \
--task_name sim_transfer_cube_scripted \
--ckpt_dir checkpoints/sim_transfer_cube \
--policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 \
--num_epochs 2000  --lr 1e-5 \
--seed 0
```
输出结果如下：

![alt text](../figures/image.png)

训练耗时一小时
### Step 5 — Evaluation
```python
python3 imitate_episodes.py \
--eval
--task_name sim_transfer_cube_scripted \
--ckpt_dir checkpoints/sim_transfer_cube \
--policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 --batch_size 8 --dim_feedforward 3200 \
--num_epochs 2000  --lr 1e-5 \
--seed 0
```
<video controls src="../figures/episode_0_video_h264-1.mp4" title="Title"></video>

| Metric             |            Result |
| ------------------ | ----------------: |
| Number of rollouts |                50 |
| Success rate       | **84.0% (42/50)** |
| Average return     |        **514.44** |
| Reward ≥ 1         |     94.0% (47/50) |
| Reward ≥ 2         |     90.0% (45/50) |
| Reward ≥ 3         |     84.0% (42/50) |
| Reward ≥ 4         | **84.0% (42/50)** |

 ACT 官方仓库在相同仿真任务上的实验结果显示，成功率约为 90%。本次复现得到 84.0%，与原作者结果相差约 6 个百分点，整体结果较为接近，说明本次实验基本复现了 ACT 在该仿真任务上的性能。由于成功率基于 50 次 rollout 统计，单次测试结果即可造成 2 个百分点的变化，因此当前结果与官方约 90% 的结果存在一定差异是可以接受的。

## 6. 结果分析


### 6.1 训练过程与Loss曲线分析
![alt text](../figures/train_val_loss_seed_0.png)

- 约 1250 epoch 后，Loss 的下降速度明显减缓，但仍存在一定程度的下降。例如，约 1200 epoch 时 Loss 为 0.3，而训练至 2000 epoch 后进一步下降至约 0.1，说明模型在后期仍在持续学习，只是优化幅度相较训练前期明显减小
- 虽然loss在后期下降幅度较小，但不能简单的认为模型性能已经停止提升。原仓库中也指出“Success rate and smoothness can improve way after loss plateaus.“
可见不能仅靠Loss曲线判断最佳训练epoch

### 6.2 当前无Temporal Ensemble的策略推理分析

- 在未启用 Temporal Ensemble 的情况下，ACT 在 50 次 rollout 中取得了 84.0% 的任务成功率，说明模型已经能够较好地学习并执行 demonstration 中的操作流程
- 从成功完成任务的 rollout 视频来看，虽然模型能够完成目标操作，但部分轨迹中机械臂仍存在较明显的动作抖动和局部不平滑现象
- 在部分失败案例中，机械臂在初始抓取阶段未能成功抓取目标，但随后仍按照原有动作序列继续执行，而没有明显的重新定位或重新抓取行为。这表明当前策略对于执行过程中出现的状态偏差具有一定的敏感性，其错误恢复和扰动适应能力仍有提升空间

