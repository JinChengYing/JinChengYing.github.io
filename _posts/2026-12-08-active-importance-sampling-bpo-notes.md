---
layout: post
title: "Policy Gradient with Active Importance Sampling：AIS / BPO 数学笔记"
description: "梳理主动重要性采样的最小方差分布、行为策略优化与防御性重要性采样。"
date: 2026-12-08
tags: [强化学习, 策略梯度, 重要性采样, Agentic RL, 研究笔记]
post_workflow: v1
---

## AIS / BPO 数学笔记

依据三页手写笔记整理。记号统一为目标策略 $\pi_\theta$、行为策略 $\pi_\phi$，对应轨迹分布分别为 $p_\theta$ 和 $p_\phi$。

## 1. Motivation：主动重要性采样

**核心思想：** 修改采样分布，实现更准确的策略梯度估计。主动设计行为策略，使 rollout 得到的数据能够最小化当前目标策略的梯度估计方差。

### 1.1 经典 Policy Gradient

设 $R(\tau)$ 为轨迹回报，$T$ 为时域长度。经典策略梯度为

$$
\nabla_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
$$

定义单轨迹梯度贡献

$$
g_\theta(\tau):=R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

Monte Carlo 估计为

$$
\widehat g_{\mathrm{on}}=\frac1N\sum_{i=1}^N g_\theta(\tau_i),\qquad \tau_i\overset{\mathrm{iid}}{\sim}p_\theta.
$$

### 1.2 整体框架

$$
\pi_\theta\longrightarrow g_\theta\longrightarrow \mathrm{BPO}\longrightarrow\pi_\phi
$$

$$
\pi_\phi\longrightarrow \mathrm{IS}\longrightarrow\widehat g\longrightarrow(\theta\to\theta')\longrightarrow\pi_{\theta'}.
$$

目标策略负责回报优化，行为策略负责采样；通过重要性采样（IS）估计目标策略的梯度，再更新目标策略。

## 2. Behavioral Policy Optimization（BPO）

### 2.1 最小方差问题

固定 $\theta$，简记 $p=p_\theta$、$g=g_\theta$，令

$$
\mu=\mathbb E_p[g(\tau)]=\nabla_\theta J(\theta).
$$

从候选分布 $q$ 采样，构造 IS 估计量

$$
X_q(\tau)=\frac{p(\tau)}{q(\tau)}g(\tau),\qquad \tau\sim q.
$$

在 $q$ 覆盖 $p\Vert g\Vert _2$ 的支撑集且相关矩存在时，$\mathbb E_q[X_q]=\mu$。优化目标为

$$
q^*=\arg\min_q\operatorname{Tr}(\operatorname{Cov}_q[X_q]).
$$

由于

$$
\begin{aligned}
V(q)&:=\operatorname{Tr}(\operatorname{Cov}_q[X_q])\\
&=\mathbb E_q\Vert X_q\Vert _2^2-\Vert \mu\Vert _2^2\\
&=\int_{\mathcal T}\frac{p(\tau)^2\Vert g(\tau)\Vert _2^2}{q(\tau)}\,d\tau-\Vert \mu\Vert _2^2,
\end{aligned}
$$

问题等价于

$$
\begin{aligned}
\min_q\quad &\int_{\mathcal T}\frac{p(\tau)^2\Vert g(\tau)\Vert _2^2}{q(\tau)}\,d\tau\\
\mathrm{s.t.}\quad &\int_{\mathcal T}q(\tau)\,d\tau=1,\qquad q(\tau)\geq0.
\end{aligned}
$$

### 2.2 Theorem 1：最优采样分布

令 $Z_\theta=\mathbb E_{p_\theta}\Vert g_\theta(\tau)\Vert _2$，假设 $0<Z_\theta<\infty$。最优分布为

$$
\boxed{q^*(\tau)=\frac{p_\theta(\tau)\Vert g_\theta(\tau)\Vert _2}{Z_\theta}.}
$$

补充推导（Cauchy–Schwarz 不等式）：

$$
Z_\theta^2=\left(\int\frac{p_\theta\Vert g_\theta\Vert _2}{\sqrt q}\sqrt q\,d\tau\right)^2\leq\int\frac{p_\theta^2\Vert g_\theta\Vert _2^2}{q}\,d\tau.
$$

等号成立当且仅当 $q\propto p_\theta\Vert g_\theta\Vert _2$（几乎处处）。

### 2.3 方差缩减收益

$$
\begin{aligned}
V_{\mathrm{optimal}}&=Z_\theta^2-\Vert \nabla_\theta J(\theta)\Vert _2^2,\\
V_{\mathrm{on}}&=\mathbb E_{p_\theta}\Vert g_\theta(\tau)\Vert _2^2-\Vert \nabla_\theta J(\theta)\Vert _2^2.
\end{aligned}
$$

因此

$$
\boxed{V_{\mathrm{on}}-V_{\mathrm{optimal}}=\operatorname{Var}_{p_\theta}(\Vert g_\theta(\tau)\Vert _2).}
$$

**结论：** AIS 的理想方差缩减收益取决于不同轨迹间梯度范数的异质性。差异越大，潜在收益越大；这一结论不代表实际拟合的行为策略必然达到该收益。

## 3. 构造最优行为策略

### 3.1 理想分布的实现困难

$$
q^*(\tau)\propto p_\theta(\tau)\Vert g_\theta(\tau)\Vert _2.
$$

- 归一化常数未知。
- 完整轨迹的梯度范数在 rollout 完成后才能计算。
- 理想轨迹分布不一定能由可执行策略实现。

### 3.2 Forward KL Projection

通过参数化行为策略 $\pi_\phi$ 诱导的轨迹分布 $p_\phi$ 逼近 $q^*$：

$$
\begin{aligned}
\phi^*&=\arg\min_\phi D_{\mathrm{KL}}(q^*\Vert p_\phi)\\
&=\arg\max_\phi\mathbb E_{p_\theta}\left[\Vert g_\theta(\tau)\Vert _2\sum_{t=0}^{T-1}\log\pi_\phi(a_t\mid s_t)\right].
\end{aligned}
$$

这里省略了与 $\phi$ 无关的归一化常数、初始状态分布和环境转移概率项。取训练集

$$
\mathcal D_{\mathrm{BPO}}=\{\tau_i\}_{i=1}^{N_{\mathrm{BPO}}},\qquad \tau_i\overset{\mathrm{iid}}{\sim}p_\theta.
$$

加权最大似然损失为

$$
\boxed{\widehat{\mathcal L}_{\mathrm{BPO}}(\phi)=-\frac1{N_{\mathrm{BPO}}}\sum_{i=1}^{N_{\mathrm{BPO}}}\Vert g_\theta(\tau_i)\Vert _2\sum_{t=0}^{T-1}\log\pi_\phi(a_{i,t}\mid s_{i,t}).}
$$

### 3.3 Defensive Importance Sampling

为避免 $p_\theta$ 与 $p_\phi$ 差异过大导致 IS 权重爆炸，构造轨迹级混合分布（$0<\beta\leq1$）：

$$
q_\beta(\tau)=\beta p_\theta(\tau)+(1-\beta)p_\phi(\tau).
$$

$$
w_\beta(\tau)=\frac{p_\theta(\tau)}{\beta p_\theta(\tau)+(1-\beta)p_\phi(\tau)}\leq\frac1\beta.
$$

### 3.4 梯度估计与策略更新

拟合行为策略后，从混合分布采集独立的新轨迹，构造

$$
\widehat g_k=\frac1N\sum_{i=1}^N\frac{p_{\theta_k}(\tau_i)}{q_\beta(\tau_i)}g_{\theta_k}(\tau_i),\qquad \tau_i\sim q_\beta.
$$

$$
\boxed{\theta_{k+1}=\theta_k+\alpha\widehat g_k.}
$$

## 4. 补充：与 Distribution Matching 的关系

本节为此前讨论的补充，并非手写笔记原有内容。

由 $p_\theta\Vert g_\theta\Vert _2=Z_\theta q^*$ 可得

$$
\begin{aligned}
V(q)-V(q^*)&=Z_\theta^2\left(\int\frac{q^*(\tau)^2}{q(\tau)}\,d\tau-1\right)\\
&=Z_\theta^2D_{\chi^2}(q^*\Vert q).
\end{aligned}
$$

因此，在目标策略固定时，最小化方差与 Pearson $\chi^2$ 分布匹配严格等价：

$$
\arg\min_\phi V(p_\phi)=\arg\min_\phi D_{\chi^2}(q^*\Vert p_\phi).
$$

BPO 实际采用 Forward KL 作为替代目标，通过加权最大似然逼近理想分布；若模型族不能精确表达 $q^*$，两种投影的最优解一般不同。

另一种表示为

$$
q^*(\tau)\propto p_\theta(\tau)\exp\{\log\Vert g_\theta(\tau)\Vert _2\},
$$

其中零梯度范数对应 $\log 0=-\infty$。这表明目标分布是基于梯度范数的分布倾斜，为进一步探索其他 distribution matching 方法提供统一入口。

