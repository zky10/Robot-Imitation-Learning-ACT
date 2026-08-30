# 基于 ACT 的机器人模仿学习策略探索

> 本报告包含选题原因，资料梳理，学习目标，个人认识，后续计划。具体理解梳理，代码复现实验详见 notes/experiments

## 1. 选题背景与研究问题

### 1.1 具身智能与机器人 Manipulation

我对具身智能中比较感兴趣的是机器人操作。我希望机器人能够真正进入人的生活环境，完成拿取，整理，收拾等服务于人的任务。因此想借着这个机会，进一步了解机器人如何通过视觉和学习获得操作物体的能力

### 1.2 为什么关注 Robot Learning

之前接触过LeRobot，也切身的采集过数据，了解过采集数据->训练policy->推理部署这个闭环，但其实还没有机会自己真正的走过这个闭环。并不知道中间这个policy到底是如何学习出来的。非常好奇机器人是如何通过学习获得更好的泛化性以及是怎么在复杂的物理世界中学习的。

### 1.3 为什么选择 Imitation Learning

之前在学习LeRobot的时候就已经接触过IL的概念，我认为这也是一种很自然的学习方法，通过学习人类的示范数据，自然而然的学习出好的策略。

### 1.4 为什么选择 ACT

我希望在有限的五天内，不停留在具身智能的大概念层面，而是选择一个具体的机器人策略学习方法深入理解。ACT 位于模仿学习和机器人策略学习的交叉位置，同时使用 Transformer 和 Action Chunking，因此既能让我理解 policy learning，也能和我之前接触的 LeRobot 建立联系。

### 1.5 ACT 在具身智能系统中的作用
```
机器人要完成任务
        ↓
   Manipulation
   （问题/任务领域）
        ↓
   Robot Learning
   （让机器人通过学习获得能力）
        ↓
   Imitation Learning
   （一种学习范式：从人类示范学习）
        ↓
   Policy Learning
   （学习一个策略 π：观察 → 动作）
        ↓
      ACT
   （一个具体的 Policy 方法）
        ↓
   Transformer + Action Chunking
   （ACT内部的核心技术）
```
---
ACT是一个经典的策略baseline，负责学习“根据当前观察应该采取什么动作”的策略。

## 2. 相关资料与领域梳理

### 2.1 Embodied-AI-Guide 中的相关内容

本项目首先以 Embodied-AI-Guide 的“算法篇”作为导航，
从具身智能的整体算法能力栈中定位本专题的学习方向。

参考资料：

- Embodied-AI-Guide - 算法篇
  https://github.com/TianxingChen/Embodied-AI-Guide/blob/main/topics/algorithm.md

Guide 将具身智能算法能力从工程工具、视觉基础模型，进一步延伸到 Robot Learning、以及 VLA 等学习与决策方法。其中 Robot Learning 是本项目进一步深入的入口。

学习目标：

- 了解 Robot Learning 在具身智能中的位置
- 从 Robot Learning 进一步聚焦 Imitation Learning
- 最终选择 ACT 作为具体方法进行深入学习

学习路径：

Embodied AI
→ Robot Learning
→ Imitation Learning
→ Policy Learning
→ ACT

### 2.2 Robot Learning

Embodied-AI-Guide中指出机器人学习并不是单一方向，而是一条从**经典控制（PID / MPC）到学习型策略（RL / IL）**的连续谱，本项目重点聚焦于学习型策略。

学习重点：

- Robot Learning 的基本问题是什么？
- 什么是 robot policy？
- RL 和 IL 分别如何让机器人获得策略？
- 为什么在机器人操作任务中可以通过数据学习策略？

完成本阶段后，希望能够回答：

> 一个机器人“学习一个任务”，究竟意味着什么？

### 2.3 Imitation Learning

在 Robot Learning 的基础上，本项目进一步聚焦 Imitation Learning。

主要参考资料：

- 《模仿学习简洁教程》南京大学机器学习与应用实验室 
https://www.lamda.nju.edu.cn/xut/Imitation_Learning.pdf

选择该资料的原因：

该资料从策略（Policy）、MDP 和模仿学习问题设定出发，
介绍 Behavior Cloning、对抗式模仿学习等基本方法，
能够帮助建立从“专家示范”到“学习策略”的理论基础。

本项目重点学习：

1. Imitation Learning 的基本问题定义
2. State / Observation / Action / Policy
3. Expert Demonstration
4. Behavior Cloning
5. 从示范数据学习 Policy 的基本过程

暂不重点学习：

- 对抗式模仿学习
- 环境模仿

因为本项目后续选择 ACT 作为具体机器人模仿学习方法，
当前最需要建立的是基于示范数据进行策略学习的基础认识。

核心问题：

> 如何从专家示范数据中学习一个能够执行机器人任务的 Policy？

### 2.4 ACT

在完成 Robot Learning、Imitation Learning 和 Robot Policy
的基础学习后，本项目选择 ACT（Action Chunking with Transformers）
作为具体的机器人策略学习方法进行深入研究。

主要资料：

1. ACT 原论文
   Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
   https://arxiv.org/pdf/2304.13705

2. ACT 官方代码
   https://github.com/tonyzhaozh/act

3. ALOHA Project
   https://tonyzhaozh.github.io/aloha/

资料用途：

- ACT 论文：理解方法提出的问题、核心思想和模型结构
- ACT GitHub：理解实际实现、训练和推理流程
- ALOHA：了解 ACT 所应用的真实机器人操作系统和实验背景

重点学习：

- ACT 要解决什么问题？
- ACT 的输入和输出是什么？
- ACT 如何利用示范数据学习 Policy？
- Transformer 在其中承担什么作用？
- 什么是 Action Chunking？
- ACT 如何进行训练？
- ACT 如何进行推理？
- ACT 与一般 Behavior Cloning 的关系是什么？

最终希望建立：
```
Expert Demonstration
        ↓
Imitation Learning
        ↓
ACT Policy
        ↓
Action Chunk
        ↓
Robot Manipulation
```
---

## 3. 实践与实验

### 3.1 复现

完成 ACT 原理学习后，我基于官方代码仓库在 MuJoCo 仿真环境中进行了复现。由于当前不具备真实机器人硬件条件，本项目主要验证 ACT 在官方仿真环境中的训练与推理流程
> 详细复现过程 → experiments/01_reproduction
 
### 3.2 实验
通过对照实验分析 Temporal Aggregation 对策略成功率、动作平滑性及失败模式的影响。

> 详细实验过程 → experiments/02_temporal_aggregation

## 4. 总结与后续计划

### 4.1 本次学习得到的认识

五天的集中学习让我第一次完整经历了基础学习 → 论文精读 → 代码复现 → 实验探究的过程，也让我对 Robot Learning 和科研有了更具体的认识。

我逐渐认识到，科研并不是一次性解决一个大问题，而是从具体问题出发，提出想法并通过实验验证，在结果中发现新的问题，再不断迭代的过程。同时，本次实践也让我更加认识到数据的重要性：高质量的示范数据、模型、训练和评估，每一个环节都可能影响最终效果。

### 4.2 ACT 的局限

ACT 更适合完成目标明确的单一操作任务。虽然 Action Chunking 能够预测连续动作，但其核心仍是从 observation 到 action 的策略学习，并不具备真正的高层任务规划能力。

同时，ACT 的错误恢复能力有限。当执行过程中出现失败或环境发生变化时，它难以重新规划并调整后续行为。

因此，对于复杂的长程任务，仅依靠 ACT 这样的底层策略仍然存在局限。

### 4.3 后续计划

后续首先需要继续补充 Transformer、时序建模等基础知识，并深入阅读 ACT 的代码实现，加深对模型和训练过程的理解。

同时，希望通过更多的实验与论文阅读培养发现问题、思考问题和解决问题的能力。

长期来看，希望进一步探索长程机器人任务中的规划与策略学习，例如结合高层规划或 VLA 等方法，并最终将所学习的方法应用到真实机器人场景中，解决实际的机器人操作与服务问题。
>从“让机器人学会一个动作”，进一步走向“让机器人理解并完成一个任务”
