# ACT Paper Note

> Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
   https://arxiv.org/pdf/2304.13705

---

# 1. Paper Overview：我如何理解这篇论文

## 1.1 这篇论文要解决什么问题？

### 研究背景

- 这篇论文研究的任务是什么？
用较低的成本采集高质量的数据，并通过改进算法架构提高精细操作的成功率
- 传统方法在真实机器人任务中面临什么问题？
每一步都需要高精度的感知，手眼标定，细微的误差都会导致任务失败

### 核心问题

我认为这篇论文主要解决：

1. 误差的累积造成“Compounding Error"
2. 人类示范数据不够稳定"non-stationary"

---

## 1.2 为什么简单的 Behavior Cloning 不够？

基本形式：

`observation → policy → action`


1. 输入一个确定的observation预测一个固定的action，每走一步都都要进行决策，会导致误差累积
2. 人类示范数据中，同样的observation可能对应不同的合理运动轨迹，而BC采取的MSE损失函数方式会让模型为了降低loss学习到不合理的运动方式。

---

## 1.3 ACT 的整体解决思路

| 问题 | ACT 的设计 |
|---|---|
| 行为具有多模态性 | CVAE | 
| 单步 Action Prediction 的问题 | Action Chunking |
| 不同 Action Chunk 之间的不一致 | Temporal Ensemble | 

### 我用自己的话概括 ACT

> ACT基于transfomer强大的时序数据处理能力，预测一组action chunks，减少policy有效决策次数以缓解compounding error,并且通过聚合相同时间步预测，提高预测运动轨迹的准确性和平滑性。内部算法设计采用CVAE的结构，合理学习人类示范数据中的噪声以及应对行为具有多模态性的问题。

---


# 2. Core Mechanisms：核心机制拆解


## 2.1 CVAE：为什么需要 Latent Variable？

## 2.1.1 Problem：普通 Behavior Cloning 的问题

普通 BC：

$o_t \rightarrow a_t$ 一次映射，一个obseration只能对应一个action


> 人类在精度要求不高的地方往往动作具有更多的随机性，可能采取多种合理的方式

## 2.1.2 如果直接使用 MSE

为了降低loss，policy倾向学习中间的策略，而往往这种策略在物理世界是不可行的

---

## 2.1.3 Key Idea：引入 Latent Variable z

CVAE：

$(o, a) \rightarrow z,\ (o, z) \rightarrow a$

### z 到底代表什么？

> 用来表示当前 observation 和 action sequence 之间那些不能仅靠 observation 唯一确定的变化，引入latent ariable，可以在训练时候做到同一种observation对应不同的action，避免普通BC使用MSE造成的“平均行为”


## 2.1.4 CVAE 为什么叫 CVAE？

### C：Conditional

CVAE的encorder的输入是有条件的，基于当前的observation

### V：Variational

z 不是一个固定向量，而是从概率分布中采样。encorder学习到的是
$$
  q(z \mid o, a) = \mathcal{N}(\mu, \Sigma)
  $$

最终输出均值 μ，方差 σ²; 希望 latent space 具有连续、结构化的概率分布，而不是让每条 demonstration 都死记成一个独立的 latent code

### AE：Autoencoder
保留了Autoencorder的基本思想
```text
输入
 ↓
Encoder
 ↓
Latent representation
 ↓
Decoder
 ↓
重建原始数据
```
## 2.1.5 CVAE 的训练过程

```text
Observation + Demonstration Action
                ↓
          CVAE Encoder
                ↓
             μ, σ
                ↓
           Sample z
                ↓
        Observation + z
                ↓
             Decoder
                ↓
        Predicted Action
```

### Encoder 学到了什么？

如何根据 observation 和 demonstration 中真实的 action，提取能够解释这次行为的 latent information

### Decoder / Policy 学到了什么？

给定 observation 和 latent variable z，应该如何生成对应的 action sequence

## 2.1.6 KL Loss
### 为什么希望：
$$
q(z \mid o, a) \approx \mathcal{N}(0, I)
$$

> 把 Encoder 学出来的 latent distribution 约束到一个统一、规整的 latent space 中。也为了训练的时候防止策略走捷径直接提取正确答案，同时让推理的时候Z是decorder熟悉的区域

### Reconstruction Loss 和 KL Loss 分别在做什么？

| Loss | 作用 |
|---|---|
| Reconstruction Loss |希望 Predicted Action ≈ Demonstration Action|
| KL Loss |希望 $q(z \mid o, a) \approx \mathcal{N}(0, I)$|


---

## 2.1.7 Sampling 与 z

### 重参数化：

 $$z = \mu + \sigma \odot \epsilon,\ \epsilon \sim \mathcal{N}(0, I)$$

为了更好的反向传播，采样步骤给了模型表达多种合理行为的能力

## 2.1.8 CVAE 的推理

### Inference

```text
o + z
 ↓
Policy / Decoder
 ↓
Action Chunk
```

### z = 0 / 使用 prior 应该如何理解？

> 在没有额外行为信息时，使用 latent space 中的一个默认位置，从而产生一种稳定的默认行为。可以理解为模型内部认可的比较稳定的行为模式

---

## 2.1.9 CVAE 的 Trade-off

通过将复杂的行为变化压缩到latent ariable中，能够表达多模态行为；但是latent ariable的具体语义通常并不明确，推理时候的行为选择并不显式规划出来

---

# 2.2 Action Chunking：为什么一次预测一整段 Action？

## 2.2.1 Problem

普通 Policy：

$o_t \rightarrow a_t$

1. 单步预测容易造成误差累积，让机器掉入一个训练时候没有出现过的状态，导致后续动作进一步偏离
2. 每一步重新预测动作，也容易使相邻动作之间出现不一致，造成机器人动作的抖动

---

## 2.2.2 Key Idea：Action Chunking

ACT 预测：

$a_t, a_{t+1}, \ldots, a_{t+k}$

而不是只预测：

$a_t$

policy不再只关注瞬时动作，而是直接学习一段具有连续性的行为。
>一方面，可以减少有效决策的数量，缓解compounding error的问题；另一方面，输出action chunks代表学习的就是一段时间的动作序列，可以更好的学习如停顿等带有序列特质的行为，而不是是仅依赖一个时间步

## 2.2.3 Action Chunking 的 Trade-off

如果预测一次就执行一个动作序列。一方面，下一次观察的画面变化较大，预测的动作学列可能变化较大，导致action chunk之间衔接欠缺，造成机器人动作抖动；另一方面，policy对环境变化的响应也会不够迅速。


# 2.3 Temporal Ensemble：为什么还需要 Action 融合？

## 2.3.1 Problem

不同时间的 Policy 都会预测未来 Action：

```text
t₁ → [a₁, a₂, a₃, a₄]

t₂ →     [a₂', a₃', a₄', a₅']

t₃ →           [a₃'', a₄'', a₅'', a₆'']
```

## 2.3.2 Key Idea：Temporal Ensemble

> 对于同一个时间步，不只使用某一次policy的预测，而是融合来自不同时间的多个预测，可以解决单次预测执行带来的不连贯的问题。

### 多个预测如何融合？

$$a_t = \frac{\sum_i w_i A_t[i]}{\sum_i w_i}, \quad w_i = \exp(-m \ast i)$$

越老的 prediction 权重越大，越新的 prediction 权重越小；m 决定新 prediction 进入最终结果的速度

## 2.3.3 Temporal Ensemble 的 Trade-off

优点是减少action prediction的不一致，使机器人动作更加平滑，降低单次policy prediction error对最终动作的影响；过度平滑可能降低对突发变化的响应速度。需要调整w权衡灵活性和稳定性


# 3. Training vs Inference：ACT 到底怎么工作？

## 3.1 Training

![alt text](../figures/Algorithm1.png)

## 3.2 Inference

![alt text](../figures/Algorithm2.png)

### 推理时为什么没有 CVAE Encoder？

encorder是为了训练decorder而存在的：训练时他负责从“标准答案action”中提取z；训练完成后，机器人只需要 observation + z → action，所以 Encoder 就不需要了。

### 既然推理的时候要时间聚合，为什么训练的时候不进行时间聚合，让m成为一个可学习的参数？

训练的目标是让policy学会准确预测一整段合理的action，需要加强本身预测正确的基本能力；而推理的时间聚合是为了解决action chunk对同一个时间步产生不同预测的问题。况且，如果在训练阶段这样子做可能会掩盖模型本身能力不足的问题，增加模型复杂度计算量，m学出来也未必比手工设计的好

# 5. My Understanding：我真正理解了什么？

## 5.1 Latent Variable：原来“行为模式”也可以被隐式表示

以前我更习惯把模型理解成 `observation → action` 的直接映射。ACT 中引入的 latent variable `z` 让我意识到，当同一个 observation 可能对应多种合理行为时，可以通过一个隐藏变量来表示不同的行为模式。更有意思的是，`z` 并不是人为定义的标签，而是模型从数据中自己学习出来的内部表示。

> 模型不仅可以学习输入与输出之间的映射，也可以通过隐藏变量表示我们无法直接观测的变化因素。


## 5.2 Training vs. Inference：训练和推理可以服务于不同目的

ACT 让我第一次明显意识到，训练过程和最终推理过程并不需要完全相同。训练时可以利用 demonstration 中的真实 action，通过 CVAE Encoder 学习 latent representation；而推理时真实 action 不存在，因此只保留真正用于生成动作的部分，并将 `z` 固定为 0。

这让我认识到：

> 训练阶段可以引入额外机制帮助模型学习，而推理阶段只需要保留完成任务所必需的部分。


## 5.3 对 End-to-End Learning 的新理解

以前我容易把端到端理解为“更多数据 + 更大的网络”，但 ACT 让我发现，端到端模型中仍然存在大量有针对性的人为设计：针对多模态行为设计 CVAE，针对动作连续性设计 Action Chunking 和 Temporal Ensemble，并通过实验选择 loss、action 表示和超参数。

因此我现在认为：

> 端到端并不是把所有问题都交给神经网络，而是通过人为设计合适的结构和训练方式，让网络学习原本需要多个人工模块完成的映射。

这也让我意识到，传统机器人方法中的数据质量、感知精度和参数设计并没有消失，只是换了一种形式进入了端到端系统。

# 6. Limitations：ACT 没有解决什么？

| 局限        | 具体表现                    | 本质问题                    |
| --------- | ----------------------- | ----------------------- |
| **数据依赖**  | 仍需要大量高质量真实机器人示范，采集成本仍较高 | 没有摆脱对 demonstration 的依赖 |
| **精细操作**  | 对高频、高精度的示范和感知要求较高       | 数据与控制精度仍是瓶颈             |
| **长序列任务** | 更擅长局部动作生成，复杂多阶段任务缺乏长期规划 | 缺少任务级 memory / planning |
| **泛化能力**  | 环境、物体、位置明显超出训练分布时性能可能下降 | 仍受训练数据分布限制              |


# 7. Research Insights：这篇论文给我的科研启发

## 7.1 模型是怎么被提出的？

### 我之前的理解

人为很严谨的想出整套架构，通过实验加以验证并稍加调整

### 现在的理解

往往从一个小问题出发，为了解决这个小问题设计出合理的组件，通过实验验证猜想，并且不断迭代，在实验中发现新的问题，再提出新的解决方法，是一个闭环的过程

### 我认为一个模型可能经历的过程

```text
发现问题
   ↓
提出假设
   ↓
设计方法
   ↓
实验
   ↓
发现问题 / 失败
   ↓
修改方法
   ↓
再次实验
   ↓
Ablation / Comparison
   ↓
形成最终方法
```

### 我的认识

> 一个好的模型不是“凭空想出来的”，而是从问题出发；实验不只是“证明模型有效”，也是发现问题的重要手段；“复杂”不等于“高效”，关键是每个设计是否有明确的问题对应




