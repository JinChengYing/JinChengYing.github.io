---
layout: post
title: "分位数回归与分布强化学习"
description: "从 Pinball Loss、经验风险最小化到分布式 Bellman 方程与分位数 Critic。"
date: 2026-12-02
tags: [强化学习, 分布式强化学习, 分位数回归, 研究笔记]
post_workflow: v1
---

> 根据手写笔记整理。主线保留原笔记的顺序：分位数回归 → Pinball Loss → ERM → 实际训练 → Distributional RL。  

## 一、分位数回归（Quantile Regression）

### 1. OLS 与 QR 的区别

给定输入特征 $X=x$：

- 普通最小二乘回归（OLS）主要刻画条件均值：
  $$
  x\longmapsto \mathbb E[Y\mid X=x].
  $$
- 分位数回归（Quantile Regression, QR）刻画 $Y$ 的条件分位数：
  $$
  (x,\tau)\longmapsto Q_Y(\tau\mid X=x),\qquad \tau\in(0,1).
  $$

因此：

- OLS 回答：给定 $X=x$，$Y$ 的条件平均水平是多少？
- QR 回答：给定 $X=x$，$Y$ 的条件分布处于第 $\tau$ 个分位位置时，对应的取值是多少？

例如，对同一组特征 $x$，可以预测：

$$
Q_Y(0.1\mid x),\quad Q_Y(0.5\mid x),\quad Q_Y(0.9\mid x).
$$

它们分别描述条件分布的下部、中位位置和上部，而不是只给出一个均值。

### 2. CDF 与分位数定义

随机变量 $Y$ 的累积分布函数（CDF）：

$$
F_Y(y)=\mathbb P(Y\leq y).
$$

给定分位数水平 $\tau\in(0,1)$，广义分位数定义为：

$$
\boxed{
Q_Y(\tau)=\inf\{y\in\mathbb R:F_Y(y)\geq\tau\}.
}
$$

例如：

- $Q_Y(0.1)$：10% 分位数；
- $Q_Y(0.5)$：中位数；
- $Q_Y(0.9)$：90% 分位数。

回归问题关注条件分位数：

$$
\boxed{
Q_Y(\tau\mid X=x)
=\inf\{y:F_{Y\mid X=x}(y)\geq\tau\}.
}
$$

其中 $F_{Y\mid X=x}$ 是给定 $X=x$ 后 $Y$ 的条件分布函数。

### 3. Pinball Loss（Check Loss）

令模型预测的条件分位数为 $\widehat q_\tau(x)$，定义残差：

$$
u=y-\widehat q_\tau(x),
$$

其中 $y$ 是真实观测值。Pinball Loss 定义为：

$$
\boxed{
\rho_\tau(u)=
\begin{cases}
\tau u,&u\geq0,\\
(\tau-1)u,&u<0.
\end{cases}
}
$$

等价形式：

$$
\rho_\tau(u)
=\tau\max(u,0)+(1-\tau)\max(-u,0).
$$

**非对称惩罚：**

- $u>0$：真实值高于预测值，模型低估，损失斜率为 $\tau$；
- $u<0$：真实值低于预测值，模型高估，损失斜率的绝对值为 $1-\tau$。

例如，$\tau=0.9$：

$$
\rho_{0.9}(u)=
\begin{cases}
0.9u,&u\geq0,\\
-0.1u,&u<0.
\end{cases}
$$

低估惩罚相对更大，因此模型会倾向于将预测值推向较高的分位位置。对于 $\tau=0.1$，高估惩罚相对更大。

### 4. 为什么 Pinball Loss 的最优解是分位数？

先考虑不含输入变量的情形。寻找常数 $q$，使期望损失最小：

$$
q_\tau^*
=\arg\min_{q\in\mathbb R}
\mathbb E[\rho_\tau(Y-q)].
$$

假设 $Y$ 的分布连续且相关期望存在。对 $q$ 求导：

$$
\begin{aligned}
\frac{\partial}{\partial q}
\mathbb E[\rho_\tau(Y-q)]
&=(1-\tau)\mathbb P(Y<q)
-\tau\mathbb P(Y>q)\\
&=F_Y(q)-\tau.
\end{aligned}
$$

一阶最优条件：

$$
F_Y(q_\tau^*)-\tau=0.
$$

因此：

$$
F_Y(q_\tau^*)=\tau,
$$

从而：

$$
\boxed{
q_\tau^*=F_Y^{-1}(\tau)=Q_Y(\tau).
}
$$

**结论：最小化 Pinball Loss，得到的总体最优解就是对应的分位数。**

严格来说，当分布连续且严格递增时，可以使用通常的反函数 $F_Y^{-1}$；一般分布应使用广义分位数定义。若分布含离散概率质量，最优条件需要用次梯度表述，不一定满足严格等式 $F_Y(q)=\tau$。

条件版本为：

$$
\boxed{
Q_Y(\tau\mid X=x)
\in
\arg\min_q
\mathbb E[\rho_\tau(Y-q)\mid X=x].
}
$$

### 5. 经验风险最小化（ERM）与实际训练

给定样本：

$$
\mathcal D=\{(x_i,y_i)\}_{i=1}^n.
$$

使用参数化模型 $\widehat q_\tau(x)=f_\theta(x,\tau)$，经验风险最小化目标为：

$$
\boxed{
\widehat\theta
=\arg\min_\theta
\frac{1}{n}\sum_{i=1}^n
\rho_\tau\left(y_i-f_\theta(x_i,\tau)\right).
}
$$

两种训练方式：

1. **固定 $\tau$**：训练一个指定分位数的模型。
2. **输入多个 $\tau_i$**：使用同一个模型学习多个分位数：
   $$
   \boxed{
   \mathcal L_n(\theta)
   =\frac{1}{n}\sum_{i=1}^n
   \rho_{\tau_i}\left(y_i-f_\theta(x_i,\tau_i)\right).
   }
   $$

在线性分位数回归中：

$$
\widehat q_\tau(x)=x^\top\beta_\tau,
$$

$$
\widehat\beta_\tau
=\arg\min_{\beta\in\mathbb R^p}
\sum_{i=1}^n\rho_\tau(y_i-x_i^\top\beta).
$$

每个 $\tau$ 一般对应一组回归系数 $\beta_\tau$。

**注意：Quantile Crossing（分位数交叉）**

理论上，如果 $\tau_1<\tau_2$，应有：

$$
Q_Y(\tau_1\mid x)\leq Q_Y(\tau_2\mid x).
$$

但多个模型分别训练时，有限样本预测可能违反这一顺序。可考虑单调参数化、排序约束或惩罚项。

---

## 二、Distributional Reinforcement Learning

### 1. 从期望 Return 到 Return 分布

标准强化学习中，给定策略 $\pi$，状态—动作价值函数为：

$$
Q^\pi(s,a)
=\mathbb E_\pi[G_t\mid S_t=s,A_t=a],
$$

其中折扣 Return：

$$
G_t=\sum_{k=0}^{\infty}\gamma^kR_{t+k+1},
\qquad 0\leq\gamma<1.
$$

标准 Critic 主要学习 Return 的条件期望。Distributional RL 则进一步研究给定 $(s,a)$ 时 Return 的条件分布。

定义：

$$
\boxed{
Z^\pi(s,a)
\overset{D}{=}
G_t\mid(S_t=s,A_t=a).
}
$$

这里 $\overset D=$ 表示按分布相等。于是：

$$
\boxed{
Q^\pi(s,a)=\mathbb E[Z^\pi(s,a)].
}
$$

要区分：

- $Z^\pi(s,a)$：Return 的随机变量或其条件分布；
- $Q^\pi(s,a)$：该随机变量的期望，是一个标量。

### 2. Distributional Bellman Equation

令：

$$
S'\sim P(\cdot\mid s,a),\qquad
A'\sim\pi(\cdot\mid S').
$$

在奖励由转移确定的记号下：

$$
\boxed{
Z^\pi(s,a)
\overset D=
R(s,a,S')+\gamma Z^\pi(S',A').
}
$$

右侧表示：先采样下一状态 $S'$，再按策略采样下一动作 $A'$，并从对应的后续 Return 分布中采样。

如果奖励本身也随机，需要将奖励随机性一起纳入联合采样。

对两边取期望，可以得到标准 Bellman expectation equation：

$$
Q^\pi(s,a)
=
\mathbb E\left[
R(s,a,S')+\gamma Q^\pi(S',A')
\mid s,a
\right].
$$

因此，标准价值函数 Bellman 方程只描述分布 Bellman 方程的均值关系；Distributional RL 保留了更丰富的分布信息。

### 3. Quantile Regression 如何训练 Distributional Critic？

一种常见方式是用有限个分位数近似 Return 分布。设：

$$
\tau_i\in(0,1),\qquad i=1,\ldots,N.
$$

网络输出：

$$
\theta_i(s,a)
\approx Q_{Z^\pi(s,a)}(\tau_i).
$$

这里的 $\theta_i(s,a)$ 是 Return 分布在 $\tau_i$ 位置的取值，不是概率。

根据 Distributional Bellman Equation 构造目标。给定转移样本 $(s,a,r,s')$，按策略采样 $a'\sim\pi(\cdot\mid s')$，从目标 Critic 取得目标分位数：

$$
y_j=r+\gamma\theta_j^-(s',a'),
\qquad j=1,\ldots,N.
$$

其中 $\theta_j^-$ 是目标网络的第 $j$ 个分位数估计。

将预测分位数 $\theta_i(s,a)$ 与目标样本 $y_j$ 配对，得到：

$$
\boxed{
\mathcal L_{\mathrm{QR}}
=
\frac{1}{N^2}
\sum_{i=1}^N\sum_{j=1}^N
\rho_{\tau_i}\left(y_j-\theta_i(s,a)\right).
}
$$

这是 pairwise quantile regression 目标。实际算法中常使用 Quantile Huber Loss 替代纯 Pinball Loss，以获得更平滑的优化目标。

一种常见的分位数水平设置是：

$$
\tau_i=\frac{i-\frac12}{N},
\qquad i=1,\ldots,N.
$$

例如 $N=4$ 时：

$$
\{\tau_i\}_{i=1}^4
=\{0.125,0.375,0.625,0.875\}.
$$

网络输出的是这些分位位置上的 Return 值估计，而不是概率。

