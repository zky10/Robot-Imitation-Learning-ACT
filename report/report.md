# 基于 ACT 的机器人模仿学习策略探索

> TODO: 本报告目前仅包含结构骨架。后续根据阅读、代码分析和实验结果逐步补充内容。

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
- 机器人学习与传统控制/规划有什么区别？
- 什么是 robot policy？
- RL 和 IL 分别如何让机器人获得策略？
- 为什么在机器人操作任务中可以通过数据学习策略？

本阶段暂不深入强化学习的数学推导，
重点建立 Robot Learning → Policy Learning 的整体认识。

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

### 2.4 Robot Policy

Policy 是连接 Robot Learning、Imitation Learning 与 ACT 的核心概念。

学习重点：

- 什么是 Policy？
- Policy 的输入是什么？
- Policy 的输出是什么？
- 如何从 Expert Demonstration 学习 Policy？
- ACT 中的 Policy 与普通 Behavior Cloning Policy 有什么联系和区别？

希望最终形成如下理解：

Observation / Robot State
        ↓
      Policy
        ↓
      Action

在本项目中，ACT 可以进一步理解为一种用于学习机器人操作策略的具体方法

### 2.5 ACT

### 2.5 ACT

在完成 Robot Learning、Imitation Learning 和 Robot Policy
的基础学习后，本项目选择 ACT（Action Chunking with Transformers）
作为具体的机器人策略学习方法进行深入研究。

主要资料：

1. ACT 原论文
   Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
   [论文链接]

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

Expert Demonstration
        ↓
Imitation Learning
        ↓
ACT Policy
        ↓
Action Chunk
        ↓
Robot Manipulation

---

## 3. ACT 原理

### 3.1 问题定义

TODO

### 3.2 输入与输出

TODO

### 3.3 整体架构

TODO

### 3.4 Transformer 在 ACT 中的作用

TODO

### 3.5 Action Chunking

TODO

### 3.6 Training

TODO

### 3.7 Inference

TODO

---

## 4. 实践与实验

### 4.1 实验目标

TODO

### 4.2 实验环境

TODO

### 4.3 数据与代码

TODO

### 4.4 实验过程

TODO

### 4.5 实验结果

TODO: 当前尚未进行实验，不填写结果。

### 4.6 结果分析

TODO: 当前尚未进行实验，不填写分析。

---

## 5. 学习过程中的个人认识与问题

### 5.1 对 Robot Policy 的理解

TODO

### 5.2 对 Imitation Learning 的理解

TODO

### 5.3 对 ACT 的理解

TODO

### 5.4 学习过程中遇到的问题

TODO

### 5.5 当前仍然存在的问题

TODO

---

## 6. 总结与后续计划

### 6.1 本次学习得到的认识

TODO

### 6.2 ACT 的局限

TODO

### 6.3 后续研究计划

TODO

### 6.4 从 Robot Learning 到 VLA

TODO
