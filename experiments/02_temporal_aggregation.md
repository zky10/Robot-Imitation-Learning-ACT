# Temporal Aggregation 实验

## 1. 实验目的

研究 ACT 中 Temporal Aggregation 对策略执行效果的影响。

在保持模型、训练数据、checkpoint、推理环境等条件一致的情况下，
分别进行：

- 不使用 Temporal Aggregation
- 使用 Temporal Aggregation

两组 rollout，对比任务成功率、平均回报以及实际动作表现，
分析 Temporal Aggregation 对动作平滑性和任务执行稳定性的影响。


## 2. 实验设置

### 2.1 固定条件

| 项目 | 设置 |
|---|---|
| Task | `sim_transfer_cube_scripted` |
| Policy | ACT |
| Checkpoint | `policy_best.ckpt` |
| Best checkpoint epoch | 1995 |
| Dataset | `sim_transfer_cube_scripted` |
| Rollout 数量 | 50 |
| Chunk size | 100 |
| Hidden dim | 512 |
| Dim feedforward | 3200 |
| Seed | 0 |

> 两组实验除 Temporal Aggregation 外，其余条件保持一致。


### 2.2 实验变量

| 实验组 | Temporal Aggregation |
|---|---|
| Baseline | ❌ 不使用 |
| Experiment | ✅ 使用 |

---


## 3. 实验结果
### 3.1 定量结果

| 指标             | 无 Temporal Aggregation | 使用 Temporal Aggregation |
| -------------- | ---------------------: | ----------------------: |
| Success Rate   |                    84% |                     92% |
| Average Return |                 514.44 |                  427.82 |
| Reward ≥ 0     |                   100% |                    100% |
| Reward ≥ 1     |                    94% |                     98% |
| Reward ≥ 2     |                    90% |                     98% |
| Reward ≥ 3     |                    84% |                     92% |
| Reward ≥ 4     |                    84% |                     92% |

### 3.2 Rollout 视频
<video controls src="../figures/episode_0_video_h264-2.mp4" title="Title"></video>

## 4. 结果分析
### 4.1 Success Rate

实验结果显示，加入 Temporal Aggregation 后：
Success Rate 从 84% 提升至 92%，提高了 8 个百分点。
初步说明 Temporal Aggregation 对策略的任务执行效果具有一定的提升作用。

### 4.2 动作平滑性

总体来看，加入 Temporal Aggregation 后，机械臂动作明显更加平滑，
原先较明显的动作抖动有所减弱。

### 4.3 失败案例分析

在观察 rollout 视频的过程中发现，Temporal Aggregation
虽然提高了程序统计的 Success Rate，但仍存在一些明显的失败案例。
其中一个较为典型的失败模式出现在双臂交接阶段：
<video controls src="../figures/episode_1_video_h264.mp4" title="Title"></video>

>右侧机械臂在向左侧机械臂交接 cube 时，交接位置存在偏高的现象，
导致左侧机械臂无法稳定接住 cube，最终出现掉落。

进一步观察多个 rollout 后发现，该现象具有一定的重复性，
并非完全随机的单次失败。


## 5. 实验结论

本实验表明，在相同 ACT checkpoint 和推理条件下，
加入 Temporal Aggregation 后：

1. 程序统计的 Success Rate 从 84% 提升至 92%
2. 机械臂动作的平滑性明显改善
3. 部分原先较明显的动作抖动得到缓解
4. 双臂交接阶段仍存在一定的空间位置偏差,说明时间聚合可能导致需要精细定位的时候出现偏差
>因此，Temporal Aggregation 能够在一定程度上改善 ACT 的执行稳定性和动作平滑性，但并不能完全解决策略执行过程中的任务失败与恢复问题。

## 6. 后续思考

具体为什么加入时间聚合后，动作行为模式会发生变化，即交接时候普通偏高，姿态相比于baseline很不同，或许和超参数m的设置有关；另一方面，程序认定的成功有时和人认定的成功有偏差，需要去看代码中程序是如何定义的。并且我们发现有实验组的average return比对照组低，说明成功率并不和reward成正比，这些都需要后续仔细看代码定义，进一步实验探究原因。