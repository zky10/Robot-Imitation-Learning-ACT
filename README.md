# Robot Imitation Learning with ACT

Exploring robot imitation learning and policy learning through ACT (Action Chunking with Transformers).

## 1. 项目动机

我对具身智能中的机器人操作（Robot Manipulation）方向比较感兴趣，希望理解机器人如何通过学习获得实际的操作能力。

之前我接触过 LeRobot 和模仿学习，对数据采集、训练、推理等基本流程有初步认识。但目前的理解更多停留在“会使用工具”的层面，还没有真正理解机器人 Policy 是如何从示范数据中学习出来的。

因此，这个小专题选择 ACT（Action Chunking with Transformers）作为具体切入点，通过阅读资料、梳理概念、代码阅读和简单实验，逐步理解机器人模仿学习中的策略学习问题。

## 2. 研究问题

- 什么是 Robot Learning？
- 什么是 Imitation Learning？
- 什么是 Robot Policy？
- ACT 如何学习机器人操作策略？
- ACT 为什么使用 Transformer？
- 什么是 Action Chunking？
- 示范数据如何用于训练？
- ACT 的优势和局限是什么？

## 3. 研究主线

```text
Robot Manipulation
        ↓
Robot Learning
        ↓
Imitation Learning
        ↓
Policy Learning
        ↓
ACT
        ↓
Transformer + Action Chunking
        ↓
Code / Experiments
        ↓
Analysis & Reflection
```

## 4. 项目结构

- `README.md`：项目首页，说明项目动机、研究问题、研究主线和当前进度。
- `report/`：最终报告，用于整理完整学习过程、实验记录和分析。
- `notes/`：学习笔记，用于记录核心概念、阅读资料和暂时没有搞懂的问题。
- `experiments/`：实验记录，用于保存每次实验的问题、配置、结果和分析。
- `code/`：代码阅读记录、实验代码、自己修改的代码和最小可运行示例。
- `figures/`：项目中使用的图片，例如 pipeline 图、ACT 架构图、数据流程图和实验结果图。
- `references/`：参考资料，包括论文、文档、教程和相关项目链接。

## 5. 当前进度

- [ ] 理解 Robot Learning
- [ ] 理解 Imitation Learning
- [ ] 理解 Robot Policy
- [ ] 阅读 ACT 论文
- [ ] 理解 ACT 整体架构
- [ ] 理解 Transformer 在 ACT 中的作用
- [ ] 理解 Action Chunking
- [ ] 阅读 ACT 相关实现
- [ ] 完成一个可复现实验
- [ ] 分析实验结果
- [ ] 完成项目报告
- [ ] 整理并完善 GitHub 仓库

## 6. 后续方向

后续可能进一步探索 VLA（Vision-Language-Action），理解更通用的视觉语言条件机器人策略。


                 Embodied AI
                      │
                      ↓
             Embodied-AI-Guide
                      │
                      ↓
                Robot Learning
                      │
              ┌───────┴───────┐
              ↓               ↓
             RL              IL
                              │
                              ↓
                    Imitation Learning
                              │
                              ↓
                        Behavior Cloning
                              │
                              ↓
                         Robot Policy
                              │
                              ↓
                             ACT
                              │
                 ┌────────────┴───────────┐
                 ↓                        ↓
            ACT Paper                ACT Code
                                          │
                                          ↓
                                      Experiments