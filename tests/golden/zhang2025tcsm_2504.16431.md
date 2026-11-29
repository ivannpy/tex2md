---
title: "Target Concrete Score Matching: A Holistic Framework for Discrete Diffusion"
authors: ["Ruixiang Zhang", "Shuangfei Zhai", "Yizhe Zhang", "James Thornton", "Zijing Ou", "Joshua Susskind", "Navdeep Jaitly"]
year: 2025
arxiv: "2504.16431"
arxiv_version: "v1"
source: "arXiv LaTeX, tex2md 0.1"
converted: 2026-11-29
---

# Target Concrete Score Matching: A Holistic Framework for Discrete Diffusion

**Autores:** Ruixiang Zhang; Shuangfei Zhai; Yizhe Zhang; James Thornton; Zijing Ou; Joshua Susskind; Navdeep Jaitly

> arXiv:2504.16431v1 · https://arxiv.org/abs/2504.16431
> Convertido desde la fuente LaTeX de arXiv con tex2md (pandoc). Numeración de secciones, figuras, tablas y ecuaciones tomada de la compilación del artículo; las figuras se reducen a su leyenda. Ante cualquier duda, el PDF es la referencia.

## Abstract

Discrete diffusion is a promising framework for modeling and generating discrete data. In this work, we present Target Concrete Score Matching (`TCSM`), a novel and versatile objective for training and fine-tuning discrete diffusion models. `TCSM` provides a general framework with broad applicability. It supports pre-training discrete diffusion models directly from data samples, and many existing discrete diffusion approaches naturally emerge as special cases of our more general `TCSM` framework. Furthermore, the same `TCSM` objective extends to post-training of discrete diffusion models, including fine-tuning using reward functions or preference data, and distillation of knowledge from pre-trained autoregressive models. These new capabilities stem from the core idea of `TCSM`, estimating the concrete score of the target distribution, which resides in the original  (clean) data space. This allows seamless integration with reward functions and pre-trained models, which inherently only operate in the clean data space rather than the noisy intermediate spaces of diffusion processes. Our experiments on language modeling tasks demonstrate that `TCSM` matches or surpasses current methods. Additionally, `TCSM` is versatile, applicable to both pre-training and post-training scenarios, offering greater flexibility and sample efficiency.

Apple

### 1 Introduction

Discrete diffusion models have emerged as a transformative paradigm in generative modeling, achieving remarkable success across diverse domains. Despite their advancements in closing the performance gap with autoregressive (AR) models through innovative training techniques, these models still face fundamental limitations that impede their broader adoption and practical use.

The current landscape of discrete diffusion models reveals two critical shortcomings. First, existing approaches are fragmented in their theoretical foundations and training methodologies. Methods such as SEDD (Lou et al., 2024) employ denoising score entropy, while CTMC (Campbell et al., 2022) derives objectives from continuous-time Markov chains, and approaches like those in (Shi et al., 2024; Sahoo et al., 2024; Xu et al., 2024a) specialize in absorbing state diffusion models with specific assumptions. This fragmentation creates a barrier to developing unified and theoretically grounded approaches.

Second, and perhaps more significantly, current discrete diffusion models predominantly focus on pre-training, largely neglecting the crucial post-training phase that has proven essential for downstream task optimization in autoregressive models. While AR models benefit from well-established post-training techniques such as reinforcement learning with human feedback (Ziegler et al., 2019; Ouyang et al., 2022; Bai et al., 2022), direct preference optimization (Rafailov et al., 2023), and knowledge distillation (Gu et al., 2024), discrete diffusion models lack comparable capabilities. This limitation significantly restricts their practical applicability and prevents them from achieving performance parity with AR counterparts in many real-world scenarios.

**Contributions**  We introduce Target Concrete Score Matching (`TCSM`), a novel framework for discrete diffusion models based on the concrete score (Meng et al., 2022). By operating in the clean data space, `TCSM` seamlessly integrates reward functions and pre-trained models while integrating pre-training and post-training. Our key contributions are:

- We develop the general `TCSM` framework for discrete diffusion models (Sec. 3), which provides flexibility across various diffusion formulations and model parameterization.

- We showcase the effectiveness of `TCSM` in pre-training contexts (Sec. 4). This includes the development of efficient Monte Carlo estimation techniques for training discrete diffusion models directly from data samples (Sec. 4.1), methods to expedite training through the use of parametric target distribution models (Sec. 4.2), and offers a perspective for contextualizing several existing discrete diffusion methods within our framework.

- We explore the application of `TCSM` in various post-training scenarios (Sec. 5). This encompasses reward-guided fine-tuning for optimizing downstream tasks (Sec. 5.2), preference-based fine-tuning (Sec. 5.3), and the distillation of knowledge from pre-trained autoregressive models (Sec. 5.4).

### 2 Preliminaries

**Notation** Let $\mathcal{S} = \mathcal{X}^L$ be our discrete state space, where $\mathcal{X} = \{1,\ldots,V\}$ is the vocabulary, and $L$ is the sequence length. $\mathbf{x} \coloneqq \left[x^1, \ldots, x^L\right] \in \mathcal{S}$, where $x^i \in \mathcal{X}$ is the $i$-th token in the sequence. The notation ${\mathbf{x}}^{\neq i}$ is used to indicate all tokens in the sequence except for the one at position $i$. When referring to a sequence with a specific token $y_i$ at position $i$, we write $[y^i, {\mathbf{x}}^{\neq i}] = [x^1, \ldots, x^{i-1}, y^i, x^{i+1}, \ldots, x^L]$. For any token $x \in \mathcal{X}$, we denote its one-hot vector representation as ${\mathbf{e}}_x \in \mathbb{R}^V$. The function $\delta(x, y)$ returns $1$ if $x = y$ and $0$ otherwise. Additionally, we designate a special mask token ${\small \textsf{M}}\in \mathcal{X}$ to serve as an absorbing state in the discrete diffusion model.

**Continuous Time Markov Chains Model**  The Continuous Time Markov Chain (CTMC) model is an $\mathcal{S}$-valued time-dependent family of random variables $({\mathbf{x}}_t)_{t\in[0,1]}$ that form a Markov chain characterized by the probability transition kernel $p_{t+\Delta t|t}({\mathbf{y}}|{\mathbf{x}}) =\delta({\mathbf{y}},{\mathbf{x}})+u_t({\mathbf{y}},{\mathbf{x}})\Delta t + o(\Delta t)$ with the initial distribution of the process at time $t = 0$ as $p_0({\mathbf{x}}_0)$. $u_t({\mathbf{y}}, {\mathbf{x}}): \mathcal{S} \times \mathcal{S} \to \mathbb{R}$ is called the velocity or the rate matrix, which indicate the speed at which the probability transitions between states. To make sure the transition probabilities $p_{t+\Delta t|t}({\mathbf{y}}|{\mathbf{x}})$ are normalized, $u_t({\mathbf{y}}, {\mathbf{x}})$ need to satisfy $u_t({\mathbf{y}}, {\mathbf{x}}) \geq 0 \text{ for all } {\mathbf{y}}\neq {\mathbf{x}}$ and $\sum_{{\mathbf{y}}} u_t({\mathbf{y}}, {\mathbf{x}}) = 0$.

**Discrete Flow Matching**  We use the discrete flow matching (Campbell et al., 2024; Gat et al., 2024) as a general framework to introduce the discrete diffusion models. Our goal is to transfer samples ${\mathbf{x}}_0 \sim p_0({\mathbf{x}}_0)$ from a *source* distribution $p_0$ to samples ${\mathbf{x}}_1 \sim p_1({\mathbf{x}}_1)$ from a *target* distribution $p_1$. Source and target samples can be related by means of the independent coupling $({\mathbf{x}}_0, {\mathbf{x}}_1) \sim p_0({\mathbf{x}}_0)p_1({\mathbf{x}}_1)$, or associate by means of a general coupling $\pi_{0,1}({\mathbf{x}}_0, {\mathbf{x}}_1)$. For independent coupling, common choices for the source distribution is either $p_0^{\text{unif}}({\mathbf{x}}_0) = \prod_{i=1}^L \frac{1}{V}$, a uniform distribution over $\mathcal{S}$; and (ii) $p_0^{\text{mask}}({\mathbf{x}}_0) = \prod_{i=1}^L \delta \{ {\small \textsf{M}}, x_0^i \}$, a delta measure concentrated on the absorbing state ${\small \textsf{M}}$.

Similar to the continuous flow matching model (Lipman et al., 2023; Liu et al., 2023), we construct a probability path $p_t({\mathbf{x}}_t)$ interpolating between $p_0$ and $p_1$. By conditioning on ${\mathbf{x}}_1$, we build a probability path $p_{t}({\mathbf{x}}_t) = \mathbb{E}_{p_1({\mathbf{x}}_1)} p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$. The marginal velocity $u_t({\mathbf{y}}, {\mathbf{x}})$ generating probability path $p_{t}(x_t)$ can be computed by $\label{eq:marginal_velocity_to_posterior} u_t({\mathbf{y}}_t, {\mathbf{x}}_t) = \mathbb{E}_{p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} u_t({\mathbf{y}}_t, {\mathbf{x}}_t | {\mathbf{x}}_1),$ where $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = \frac{p_{1}({\mathbf{x}}_1)p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)}{p_t({\mathbf{x}}_t)}$ is the true conditional distribution predicting clean data ${\mathbf{x}}_1$ from noisy data ${\mathbf{x}}_t$, and $u_t({\mathbf{y}}_t, {\mathbf{x}}_t | {\mathbf{x}}_1)$ is the conditional velocity generating $p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$.

**Training**  The goal is to approximate the velocity $u_t({\mathbf{y}}, {\mathbf{x}})$ using a neural network. We can parameterize the velocity $u_t^\theta({\mathbf{y}}, {\mathbf{x}})$ directly, and optimize the conditional flow matching loss $\label{eq:cfm_vel_loss} \mathcal{L}_{\text{CFM}}^{\texttt{vel}} = \mathbb{E}_{\omega(t) p_1({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)} \mathcal{D}_{F}^{}\left(u_t({\mathbf{y}}_t, {\mathbf{x}}_t) \, , \, u_t^\theta({\mathbf{y}}_t, {\mathbf{x}}_t)\right),$ where we sample time $t$ from distribution $\omega(t)$, and $\mathcal{D}_{F}^{}\left({\mathbf{u}} \, , \, {\mathbf{v}}\right) = F({\mathbf{u}}) - F({\mathbf{v}}) - \langle \nabla F({\mathbf{v}}), {\mathbf{u}}- {\mathbf{v}}\rangle$ is the Bregman divergence with respect to the strictly convex function $F$. We also need to make sure that $u_t^\theta({\mathbf{y}}_t, {\mathbf{x}}_t)$ satisfies the rate conditions.

As shown above, the velocity is governed by the true denoising distribution $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$, so instead of parameterizing the velocity directly, we can use a model $p_{1|t}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t)$ to approximate $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$ by minimizing the loss

$$\begin{equation}
\tag{1}
 \hspace{-0.25cm}\mathcal{L}_{\text{CFM}}^{\texttt{d}} = \mathbb{E}_{\omega(t) p_1({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)} \mathbb{D}_{}\left(p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \, \|\, p_{1|t}^\theta({\mathbf{x}}_1 | {\mathbf{x}}_t)\right),
\end{equation}$$

where $\mathbb{D}_{}\left( \, \|\, \cdot\right){\cdot}$ is some statistical divergence. For example (Campbell et al., 2024) uses the KL divergence which gives rise to the cross-entropy loss $\mathbb{E}_{t,{\mathbf{x}}_1,{\mathbf{x}}_t} -\log p_{1|t}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t)$ , which has been shown to be a upper bound on the negative model log-likelihood of the target data distribution. $\mathcal{L}_{\text{CFM}}^{\texttt{d}}$ is often called the *data-prediction* loss, as the model $p_{1|t}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t)$ is trained to predicts the clean data ${\mathbf{x}}_1$ from the noisy data ${\mathbf{x}}_t$ by aligning to the true denoising distribution $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$.

**Tabla 1.** Comparison of score matching objectives across continuous and discrete domains. The key distinction lies in whether the target quantity is derived from the clean data distribution ($p_1$) or the forward noising kernel ($p_{t|1}$). SM = Score Matching, CSM = Concrete Score Matching.

| **Domain** | **Approach** | **Target Object** | **Target Quantity** |
|:---|:---|:---|:---|
| Discrete | *Target* CSM (Ours) | Concrete Score of $p_1$ | $\left[ \frac{p_1({\mathbf{y}}_1)}{p_1({\mathbf{x}}_1)} \right]_{{\mathbf{y}}_1 \neq{\mathbf{x}}_1}$ |
| Discrete | Denoising CSM(Lou et al., 2024; Meng et al., 2022) | Concrete Score of $p_{t\vert 1}(\cdot\vert {\mathbf{x}}_1)$ | $\left[ \frac{p_{t\vert 1}({\mathbf{y}}_t\vert {\mathbf{x}}_1)}{p_{t\vert 1}({\mathbf{x}}_t\vert {\mathbf{x}}_1)} \right]_{{\mathbf{y}}_t \neq {\mathbf{x}}_t }$ |
| Continuous | *Target* SM (Bortoli et al., 2024) | Score of $p_1$ | $\nabla_{{\mathbf{x}}_1} \log p_1({\mathbf{x}}_1)$ |
| Continuous | Denoising SM (Vincent, 2011; Song et al., 2021) | Score of $p_{t\vert 1}(\cdot\vert {\mathbf{x}}_1)$ | $\nabla_{{\mathbf{x}}_t} \log p_{t\vert 1}({\mathbf{x}}_t\vert {\mathbf{x}}_1)$ |

### 3 Target Concrete Score Matching

In this section, we introduce Target Concrete Score Matching (`TCSM`), a novel framework for training discrete diffusion models. We first present the general formulation before exploring specific instantiations in subsequent sections.

At the heart of our approach lies the concrete score (Meng et al., 2022), which serves as a discrete analog to the continuous score function $\nabla_{{\mathbf{x}}} \log p({\mathbf{x}})$ used in continuous diffusion models.

**Definition 1** (Concrete Score (Meng et al., 2022)). *Let $p(\mathbf{x})$ be any discrete distribution over $\mathcal{S}$. We denote $\mathcal{N} : \mathcal{S} \to \mathcal{S}^{K_{{\mathbf{x}}}}$ as the function mapping each example $\mathbf{x} \in \mathcal{S}$ to a (multi)set of neighbors, such that $\mathcal{N}(\mathbf{x}) = \{\mathbf{x}_{n_1}, \ldots, \mathbf{x}_{n_k}\}$ and $K_{{\mathbf{x}}} = |\mathcal{N}(\mathbf{x})|$. The neighborhood-induced graph $G$ is the directed graph which results from adding a directed edge from $\mathbf{x}$ to each node in its neighborhood set $\mathbf{x}_n \in \mathcal{N}(\mathbf{x})$, for all $\mathbf{x} \in \text{supp}(p(\mathbf{x}))$. The concrete score for a given distribution $p(\mathbf{x})$ evaluated at $\mathbf{x}$ is $\left[ \frac{p(\mathbf{x}_{n_1})}{p(\mathbf{x})} - 1, \ldots, \frac{p(\mathbf{x}_{n_k})}{p(\mathbf{x})} - 1 \right]^{\top}.$ We define ${\mathbf{c}}_{p}(\mathbf{x}; \mathcal{N}) : \mathcal{S} \rightarrow \mathbb{R}^{|\mathcal{N}(\mathbf{x})|}$ by a constant shift of $\mathbf{1}$, for notational convenience.*

$$\begin{equation}
{\mathbf{c}}_{p}(\mathbf{x}; \mathcal{N}) \coloneqq \left[ \frac{p(\mathbf{x}_{n_1})}{p(\mathbf{x})}, \ldots, \frac{p(\mathbf{x}_{n_k})}{p(\mathbf{x})} \right]^{\top}.
\tag{2}
\end{equation}$$

Our approach builds upon the discrete flow matching framework (Campbell et al., 2024; Gat et al., 2024) by adopting the *data-prediction* objective in Eq. (1). This objective offers crucial flexibility, remaining valid for various model architectures and naturally supporting different probability paths without structural changes.

**Target Concrete Score Matching**  We now introduce the target concrete score matching (`TCSM`) objective, which aims to align our model denoising distribution $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ with the true denoising distribution $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$, by matching their respective concrete scores, ${\mathbf{c}}_{p^{\theta}_{1|t}}({\mathbf{x}}_1; \mathcal{N} | {\mathbf{x}}_t)$ and ${\mathbf{c}}_{p_{1|t}}({\mathbf{x}}_1; \mathcal{N} | {\mathbf{x}}_t)$. The general `TCSM` objective function is given by:

$$\begin{equation}
\tag{3}
\mathcal{L}_{\textsf{TCSM}}\left(\theta;{\mathcal{N}},{\mathcal{D}},h\right) = \mathbb{E}_{\omega(t)p({\mathbf{x}}_t)h({\mathbf{x}}_1|{\mathbf{x}}_t)} \mathcal{D}_{}^{}\left({\mathbf{c}}_{p_{1|t}} \, , \, {\mathbf{c}}_{p^{\theta}_{1|t}}\right),
\end{equation}$$

where $h({\mathbf{x}}_1 | {\mathbf{x}}_t)$ serves as a proposal distribution - a probability mass function that ensures $\text{supp}(p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)) \subseteq \text{supp}(h({\mathbf{x}}_1 | {\mathbf{x}}_t))$. The term $\mathcal{D}$ represents a general divergence measure that quantifies the discrepancy between the concrete scores.

**Proposition 1** (). *Let $\mathcal{N}$ define a neighborhood structure that induces a weakly connected graph $G$ over the support of $p_{1|t}(\cdot|{\mathbf{x}}_t)$. Assuming mild regularity conditions on the divergence measure $\mathcal{D}$, the global minimum of the `TCSM` objective $\mathcal{L}_{\textsf{TCSM}}$ in Eq. (3) guarantees that $p_{1|t}^{\theta}(\cdot|{\mathbf{x}}_t)$ equals $p_{1|t}(\cdot|{\mathbf{x}}_t)$ almost everywhere with respect to $p({\mathbf{x}}_t)$.*

*Proof.* Please refer to Sec. B.1. ◻

The effectiveness of our approach fundamentally relies on the connectivity of the graph $G$ induced by the neighborhood definition $\mathcal{N}$. To satisfy this requirement while offering flexible levels of granularity, we introduce a family of neighborhood structures based on Hamming distance.

**Definition 2** ($k$-Hamming Neighborhood). *For any sequence ${\mathbf{x}}\in \mathcal{S}$ and integer $k \geq 1$, the $k$-Hamming neighborhood is defined as $\mathcal{N}^k({\mathbf{x}}) \coloneqq \{{\mathbf{y}}\in \mathcal{S} \mid \text{Hamming-distance}({\mathbf{x}}, {\mathbf{y}}) \leq k\},$ comprising all sequences that differ from ${\mathbf{x}}$ in at most $k$ positions.*

This family of neighborhood structures provides a flexible framework for `TCSM`, as $\mathcal{N}^k$ induces a weakly connected graph for any $1 \leq k \leq L$. By varying $k$, we can create a spectrum of `TCSM` objectives that balance local and global perspectives. The smallest neighborhood $\mathcal{N}^1$ focuses on immediate neighbors with single token differences, while $\mathcal{N}^{\text{full}} \coloneqq \mathcal{N}^L$ encompasses the entire sequence space.

**`TCSM` with $1$-Hamming Neighborhood**  When applying the `TCSM` framework to the $1$-Hamming neighborhood - where sequences differ by at most one token - we can represent the concrete score $c_{p}({\mathbf{x}}; \mathcal{N}^1 | {\mathbf{x}}_t)$ as a $V \times L$ matrix by replicating the original sequence ${\mathbf{x}}$ $L$ times, with each column $i$ defined as: $\left[\frac{p(x_1^i=j, {\mathbf{x}}^{\neq i} \mid {\mathbf{x}}_t)}{p({\mathbf{x}}\mid {\mathbf{x}}_t)}\right]_{1\le j \le V}^\top$ . By decomposing the `TCSM` objective in Eq. (3) into $L$ groups based on their sequence positions, the `TCSM` objective can be expressed as:

$$\begin{align}
\tag{4}
&\hspace{-0.1cm}\mathcal{L}_{\texttt{score}}\left(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h\right) \!=\! \mathbb{E}_{\omega(t) p({\mathbf{x}}_t) h({\mathbf{x}}_1 | {\mathbf{x}}_t)} \sum_{i=1}^L \ell^i_{\texttt{score}}, \\[-0.5em]
&\hspace{-0.1cm}\ell^i_{\texttt{score}} = \mathcal{D}\left( \left[{\small \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}}\right]_{y_1^i=1}^V, \left[{\small \frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}}\right]_{y_1^i=1}^V \right). \nonumber
\end{align}$$

This objective is termed the *score-based* `TCSM`($\mathcal{L}_{\texttt{score}}$) as it directly operates on concrete scores. Alongside the score-based objective, we propose another objective centered on distribution matching:

$$\begin{align}
&\hspace{-0.3cm}\mathcal{L}_{\texttt{distrib}}(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h) = \mathbb{E}_{\omega(t) p({\mathbf{x}}_t)} \sum_{i=1}^L \mathbb{E}_{h({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \ell^i_{\texttt{distrib}}, \tag{5} \\[-0.4em]
&\hspace{-0.3cm}\ell^i_{\texttt{distrib}} = \mathbb{D}_{}\left(\small {p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \, \|\, \small {p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}\right) \nonumber
\end{align}$$

The $\mathcal{L}_{\texttt{distrib}}$ objective transitions from matching joint distributions ${\mathbf{c}}_{p_{1|t}}({\mathbf{x}}_1|{\mathbf{x}}_t)$ via concrete score matching to aligning conditional distributions $p_{1|t}(\cdot|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. This objective uses a statistical divergence $\mathbb{D}_{}\left(\cdot \, \|\, \cdot\right)$ to quantify differences in probability distribution space, setting it apart from the score-based method.

The following theorem demonstrates that both $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ are effective for aligning the concrete score between the true distribution and the model distribution.

**Proposition 2** (). *Assuming the divergence measures $\mathcal{D}$ used in Eq. (4) and $\mathbb{D}$ used in Eq. (5) are strictly proper, the score-based objective $\mathcal{L}_{\texttt{score}}$ Eq. (4) achieves its global minimum if and only if the distribution-based objective $\mathcal{L}_{\texttt{distrib}}$ Eq. (5) achieves its global minimum. Both minima correspond to the condition where the general `TCSM` objective Eq. (3) is minimized, implying $p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_t) = p_{1|t}(\cdot | {\mathbf{x}}_t)$ almost everywhere w.r.t. $p({\mathbf{x}}_t)$.*

*Proof.* Please refer to Sec. B.2. ◻

Practical implementation of $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ requires choosing two essential elements: the divergence metrics $\mathcal{D}_{}^{}\left(\cdot \, , \, \cdot\right)$ (or $\mathbb{D}_{}\left(\cdot \, \|\, \cdot\right)$) and the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t)$. We’ll explore a specific example of these choices to better understand how the score-based and distribution-based objectives are implemented and connected.

**Example: `TCSM` with Gen KL**  Let us employ the generalized KL divergence, a specific instance of the Bregman divergence $\mathcal{D}_{F}^{}\left(\cdot \, , \, \cdot\right)$ with function $F({\mathbf{u}}) = \sum_j u_j \log u_j$, which takes the form $\mathcal{D}_{F}^{}\left({\mathbf{u}} \, , \, {\mathbf{v}}\right) = \sum_j u_j \log \frac{u_j}{v_j} - u_j + v_j$. To streamline our notation, let us define the ratio of conditional probabilities as $w^i_{1|t}(y) \coloneqq {p_{1|t}(x_1^i=y, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}/{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}$ and $w^{i,\theta}_{1|t}(y) \coloneqq {p_{1|t}^\theta(x_1^i=y, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}/{p_{1|t}^\theta(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}$. Using this notation, we can express the objective $\ell_{\texttt{score}}$ in Eq. (4) as:

$$\begin{equation}
\hspace{-0.4cm}\ell_{\texttt{score}}^i = \sum_{y}\left( {\small w^i_{1|t}(y) \left[\log \frac{w^i_{1|t}(y)}{w^{i,\theta}_{1|t}(y)} \right] - w^i_{1|t}(y) + w^{i,\theta}_{1|t}(y)} \right)
\tag{6}
\end{equation}$$

**Proposition 3** (). *Under the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$, the score-based objective with generalized KL divergence is equivalent to the distribution-based objective with a weighted combination of forward KL and Itakura-Saito (IS) divergences:*

$$\begin{align*}
&\mathcal{L}_{\texttt{score}}(\theta; h = p_{1|t}, \mathcal{D} = \mathcal{D}_{\texttt{GKL}}^{}\left( \, , \, \right)) \equiv \\
&\mathcal{L}_{\texttt{distrib}}(\theta; h = p_{1|t}, \mathbb{D} = V\mathbb{D}_{\texttt{KL}} + \mathbb{D}_{\texttt{IS}})
\end{align*}$$

*where $\mathbb{D}_{\texttt{KL}}$ represents the forward KL divergence, and $\mathbb{D}_{\texttt{IS}}$ denotes the Itakura-Saito divergence.*

*Proof.* Please refer to Sec. B.3. ◻

This equivalence demonstrates that the score-based and distribution-based approaches yield identical optimization objective when using the true conditional distribution as the proposal and appropriate divergence measures.

**Target Concrete Score**  To gain more insights into the $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ objectives, we examine their respective targets: the concrete score ratio $\left[ \frac{p_{1|t}({\mathbf{y}}_1|{\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)} \right]$ and the conditional distribution $p_{1|t}(\cdot|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$.

For the score-based objective, we can decompose the target as $\left[ \frac{p_{1|t}({\mathbf{y}}_1|{\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)} = \frac{p_1({\mathbf{y}}_1)}{p_1({\mathbf{x}}_1)} \frac{p_{t|1}({\mathbf{x}}_t|{\mathbf{y}}_1)}{p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)} \right]$. This shows that $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$’s concrete score is a weighted version of $p_1({\mathbf{x}}_1)$’s concrete score, with weights from the probability path $p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$:

$$\begin{equation}
  \left[{\mathbf{c}}_{p_{1|t}}({\mathbf{x}}_1|{\mathbf{x}}_t)\right]_{{\mathbf{y}}_1} = \left[{\mathbf{c}}_{p_1}({\mathbf{x}}_1)\right]_{{\mathbf{y}}_1} \frac{p_{t|1}({\mathbf{x}}_t|{\mathbf{y}}_1)}{p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)}
\tag{7}
\end{equation}$$

Here, $\left[{\mathbf{c}}\right]_{{\mathbf{y}}_1}$ indexes the concrete score ${\mathbf{c}}$ at position ${\mathbf{y}}_1$. The distribution-based objective reveals an analogous relationship:

$$\begin{align}
\tag{8}
  &p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \propto p_1(x_1^i|{\mathbf{x}}_1^{\neq i}) p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1) \\
  &p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \texttt{Cat} \left(x_1^i;\mathop{\mathrm{\operatorname{softmax}}}\left( \log {\mathbf{c}}_{p_{1|t}}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \right) \right) \nonumber
\end{align}$$

Thus $p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ constitutes a weighted transformation of $p_1(\cdot |{\mathbf{x}}_1^{\neq i})$ within the target distribution space. The conditional distribution $p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ can be interpreted as a probability-normalized instance of the concrete score ${\mathbf{c}}_{p_{1|t}}$.

These highlight a crucial distinction between our *target* concrete score matching (`TCSM`) framework and traditional denoising score matching approaches (Song et al., 2021; Lou et al., 2024). Unlike denoising score matching, which operates through the lens of the noising process $p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$, `TCSM` directly engages with the clean data distribution $p_1$. `TCSM` aligns with established methodologies in continuous diffusion models (Bortoli et al., 2024). We summarize the relationships and the contrast with conventional denoising score matching objectives across both discrete and continuous domains in ??.

**Tabla 2.** Existing discrete diffusion models under the `TCSM` framework with different choices of source distribution (M=Mask, U=Uniform), divergence measure, proposal ($p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ for all), and parameterization (Fact.=Factorized, Fact.+=Factorized with carry-over, EBM=Energy-Based Model).

| **Type**                         | **Source** | **Div.** | **Param.** | **Model** |
|:---------------------------------|:----------:|:--------:|:----------:|:---------:|
| $\mathcal{L}_{\texttt{distrib}}$ |     M      |    KL    |   Fact.+   | MD4/MDLM  |
| $\mathcal{L}_{\texttt{distrib}}$ |    M/U     |    KL    |   Fact.    |    DFM    |
| $\mathcal{L}_{\texttt{distrib}}$ |     M      | $f$-div  |    EBM     |   EDLM    |

### 4 Pre-training with `TCSM`

Building upon the general `TCSM` framework in Sec. 3, we present two approaches for pre-training discrete diffusion models. First, in Sec. 4.1, we develop Monte Carlo estimation methods for the $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ objectives using only empirical data samples from the target distribution $p_1$. Second, in Sec. 4.2, we demonstrate how `TCSM` allows one to incorporate parametric models of $p_1$ to significantly accelerate the training of discrete diffusion models.

#### 4.1 `TCSM` with Data Samples ${\mathbf{x}}_1 \sim p_1$

**Problem setting** The target distribution is the true data distribution $p_1({\mathbf{x}}_1) \coloneqq p_{\rm{data}}({\mathbf{x}}_1)$, and we only have an empirical dataset sampled from $p_{\rm{data}}({\mathbf{x}}_1)$. We want to match $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ to $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ with the `TCSM` objective.

**Score based `TCSM`**  We begin with the score-based $\mathcal{L}_{\texttt{score}}$ objective introduced in Eq. (4).

**Proposition 4** (). *When using forward generalized KL divergence as the discrepancy measure and setting the proposal distribution to the true conditional distribution $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$, the score-based $\mathcal{L}_{\texttt{score}}$ objective in Eq. (4) can be expressed as:*

$$\begin{align}
&\ell_{\texttt{score}}^i = [\ell^i_{\text{pseudo}} + \ell^i_{\text{entropy}}] + C \notag \\[-0.5em]
&\ell^i_{\text{pseudo}} = \left( -\log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) + \frac{1}{V p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right) \nonumber \\[-0.5em]
&\ell^i_{\text{entropy}} = \sum_{y_1^i} \frac{1}{V} \log p_{1|t}^{\theta}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \nonumber
\end{align}$$

*Proof.* Please refer to Sec. B.4. ◻

Analysis of the Objective  The objective consists of two additive terms that serve distinct purposes. The first term, $\ell_{\text{pseudo}}$, maximizes the pseudo-likelihood of the denoising model $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ with respect to the data distribution. The second term, $\ell_{\text{entropy}}^i = -\mathbb{H}(\text{Uniform}(\cdot), p_{1|t}^{\theta}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t))$, guides the denoising model toward making more precise and confident predictions through cross-entropy maximization for $p_{1|t}^{\theta}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. This objective provides a practical optimization objective that relies solely on samples from the joint distribution $p({\mathbf{x}}_1, {\mathbf{x}}_t)$.

**Distribution based `TCSM`**  For the distribution-based $\mathcal{L}_{\texttt{distrib}}$ objective in Eq. (5), it is straightforward to derive a simple objective when using forward KL divergence and $p_{1|t}$ as the proposal distribution. After dropping constant terms, this yields a cross-entropy based objective:

$$\begin{equation}
\tag{9}
  \ell_{\texttt{distrib}}^i = -\mathbb{E}_{p_{1|t}}\log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) + C,
\end{equation}$$

where $C$ is a constant term. In contrast to the objective in Eq. (1), which maximizes the conditional joint data likelihood $\log p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$, our approach maximizes the *pseudo-likelihood* of the denoising model $\sum_i \log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$.

**Flexible Model Parameterization**  The $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ objectives are versatile and can be applied regardless of the specific parameterization of $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. The only requirement is the efficient estimation of the conditional distribution $p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ during training.

Factorized Parameterization  Following established discrete diffusion models (Gat et al., 2024; Lou et al., 2024; Shi et al., 2024; Sahoo et al., 2024), we can further simplify our objectives by adopting a factorized parameterization: $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) = \prod_{i=1}^L p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_t)$. This leads to the following simplified $\mathcal{L}_{\texttt{score}}$ objective:

$$\begin{equation}
\tag{10}
\ell_{\texttt{score}}^i = \left( -\log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_t) + \frac{1}{V p_{1|t}^{\theta}(x_1^i |{\mathbf{x}}_t)}  \right) + \frac{1}{V}  \sum_{y} \log p_{1|t}^{\theta}(y |{\mathbf{x}}_t).
\end{equation}$$

The distribution-based `TCSM` objective also simplifies to: $\ell_{\texttt{distrib}}^i = -\mathbb{E}_{p_{1|t}}\log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_t) + C$ .

Joint Parameterization  In Sec. 5.1, we demonstrate example of applying our framework to models that parameterize the joint distribution without factorization assumption.

The `TCSM` framework offers a unifying perspective, allowing several existing discrete diffusion methods, including MD4 (Shi et al., 2024), MDLM (Sahoo et al., 2024), and DFM (Gat et al., 2024), to be viewed through the lens of target concrete score estimation under specific configurations (e.g., choices of divergence, model parameterization, and probability path). This viewpoint highlights common principles while acknowledging the unique aspects of each method. We summarize these relationships and differing choices in Table 2.

**Tabla 3.** Zero-shot unconditional perplexity ($\downarrow$) of model trained on OpenWebText dataset. $^*$The GPT-2 numbers are reported for the GPT-2 checkpoint pretrained on WebText instead of OpenWebText.

|  | Method | LAMBADA | PTB | WikiText | 1BW |
|:---|:---|---:|---:|---:|---:|
| AR | GPT-2 (WebText)$^*$ | 45.04 | 138.43 | 41.60 | 75.20 |
|  | D3PM | $\le$ 93.47 | $\le$ 200.82 | $\le$ 75.16 | $\le$ 138.92 |
| CD | Plaid | $\le$ 57.28 | $\le$ 142.60 | $\le$ 50.86 | $\le$ 91.12 |
| DD-U | SEDD (Lou et al., 2024) | $\le$ 65.40 | $\le$ 140.12 | $\le$ 49.60 | $\le$ 101.37 |
| DD-U | `TCSM`$\mathcal{L}_{\texttt{score}}$( Sec. 4.2) | $\le$ 63.84 | $\le$ 138.95 | $\le$ 50.73 | $\le$ 100.46 |
| DD-U | `TCSM`$\mathcal{L}_{\texttt{distrib}}$( Sec. 4.2) | $\le$ 65.29 | $\le$ 133.67 | $\le$ 46.91 | $\le$ 98.52 |
| DD-M | SEDD (Lou et al., 2024) | $\le$ 50.92 | $\le$ 114.24 | $\le$ 40.62 | $\le$ 79.29 |
| DD-M | MD4 (Shi et al., 2024) | $\le$ 48.43 | $\le$ 102.26 | $\le$ 35.90 | $\le$ 68.10 |
| DD-M | MDLM (Sahoo et al., 2024) | $\le$ 47.52 | $\le$ 95.26 | $\le$ 32.83 | $\le$ 67.01 |
| DD-M | `TCSM`$\mathcal{L}_{\texttt{distrib}}$( Sec. 4.2) | $\le$ 48.37 | $\le$ 101.85 | $\le$ 34.92 | $\le$ 68.43 |
| DD-M | `TCSM`$\mathcal{L}_{\texttt{distrib}}$( Sec. 5.1) | $\le$ 47.29 | $\le$ 96.71 | $\le$ 31.56 | $\le$ 65.82 |

**Tabla 4.** Bits Per Character (BPC) on Text8 test set. CD=Continuous Diffusion, DD=Discrete Diffusion, AR=Autoregressive, AO=Any-Order.

| Type | Method | BPC ($\downarrow$) |
|:---|:---|---:|
| CD | Plaid (Gulrajani & Hashimoto, 2023) | $\le$ 1.48 |
| CD | BFN (Graves et al., 2023) | $\le$ 1.41 |
| AO-AR | MAC (Shih et al., 2022) | $\le$ 1.40 |
| AR | Transformer AR (Austin et al., 2021) | **1.23** |
| DD | D3PM Uniform (Austin et al., 2021) | $\le$ 1.61 |
| DD | SEDD Uniform (Lou et al., 2024) | $\le$ 1.47 |
| DD | `TCSM` Uniform $\mathcal{L}_{\texttt{score}}$(Sec. 4.2) | $\le$ 1.47 |
| DD | `TCSM` Uniform $\mathcal{L}_{\texttt{distrib}}$(Sec. 4.2) | $\le$ 1.45 |
| DD | SEDD Absorb (Lou et al., 2024) | $\le$ 1.39 |
| DD | MD4 (Shi et al., 2024) | $\le$ 1.37 |
| DD | EDLM (Xu et al., 2024a) | $\le$ 1.24 |
| DD | `TCSM` Absorb $\mathcal{L}_{\texttt{score}}$(Sec. 4.2) | $\le$ 1.38 |
| DD | `TCSM` Absorb $\mathcal{L}_{\texttt{distrib}}$(Sec. 4.2) | $\le$ 1.37 |
| DD | `TCSM` Absorb $\mathcal{L}_{\texttt{distrib}}$(Sec. 5.1) | $\le$ 1.25 |

**Figura 1.** Comparison of perplexity on the OpenWebText validation set after training for 26B tokens: `TCSM` vs. baseline models.

**Experiments**  We now empirically validate the effectiveness of using `TCSM` for pre-training discrete diffusion models on language modeling tasks. We measure both perplexity. We use the same transformer-based model architecture as in (Lou et al., 2024) for all experiments. See Sec. C.1 for more experimental details.

Text8  We conduct experiments on Text8 character level language modeling tasks. We adopt a factorized model parameterization for all experiments. We explored using both $\mathcal{L}_{\texttt{score}}$ Eq. (10) and $\mathcal{L}_{\texttt{distrib}}$ Eq. (9) objectives for pre-training; as well as both uniform and absorbing source distribution for pre-training. We show the results in Table 4.

OpenWebText  We also conduct experiments on larger scale OpenWebText dataset. We pre-train the model with factorized parameterization using $\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ objectives. Following previous works (Lou et al., 2024; Shi et al., 2024), we evaluate the zero-shot perplexity of trained models and show the results in Table 3.

#### 4.2 `TCSM` with Parametric Model $p_1$

Discrete diffusion models often encounter challenges such as slow convergence and reduced sample efficiency compared to autoregressive models. We show that `TCSM` can help to mitigate these issues by employing parametric modeling of the target distribution $p_1({\mathbf{x}}_1)$.

**Parametric Estimation of Target Score**  Building on the observation in Eq. (8) that learning $p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ effectively reduces to learning $p_1(\cdot | {\mathbf{x}}_1^{\neq i})$ in the target distribution space, we can employ a dedicated neural network to parameterize $p_1(x_1^i|{\mathbf{x}}_1^{\neq i})$, providing an efficient estimation of $p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. We explore following strategies for parametric estimation of $p_1(x_1^i|{\mathbf{x}}_1^{\neq i})$: Importantly, the learned parametric target estimation remains invariant to the choice of probability path, making it reusable across different diffusion transition kernels.

Pre-trained BERT/AR Models  Unlike previous approaches operating in noisy data spaces ${\mathbf{x}}_t$, our method focuses exclusively on clean data at $t=1$. This perspective creates a valuable connection between `TCSM` diffusion models and other models trained on *clean* data. We can leverage existing pre-trained models like BERT (Devlin et al., 2019) or autoregressive language models to estimate $p_1(x_1^i|{\mathbf{x}}_1^{\neq i})$. While BERT directly provides this distribution through masked token prediction, autoregressive models require marginalizing over the vocabulary: $p_1(x_1^i|{\mathbf{x}}_1^{\neq i}) = {p_1({\mathbf{x}}_1)}/{\sum_{y_1^i} p_1(y_1^i,{\mathbf{x}}_1^{\neq i})}$. See Sec. 5.4 dedicated to distilling autoregressive models.

Hollow Transformer  As introduced in (Sun et al., 2023), the hollow transformer employs two autoregressive Transformers per layer, one operating left-to-right and the other right-to-left. In the final layer, the representations $f({\mathbf{x}}_1^{<i})$ and $f({\mathbf{x}}_1^{>i})$ are combined via attention to form $f({\mathbf{x}}_1^{\neq i})$, which is used to predict the missing token $x_1^i$. This architecture allows for efficient estimation of $p_1(x_1^i|{\mathbf{x}}_1^{\neq i})$ for all $1 \le i \le L$ in a single forward pass.

**Experiments**  To validate the effectiveness of parametric target estimation in accelerating discrete diffusion model training, we conducted experiments on language modeling. We explore three variants of parametric models of $p_1$: (i) pre-trained transformer autoregressive model, denoted as `TCSM-AR`; (ii) pre-trained BERT model, denoted as `TCSM-Bert`; (iii) pre-trained hollow transformer model, denoted as `TCSM-Hollow`. We train the model for $26$ billion tokens on OpenWebText dataset and report the perplexity on validation set in Fig. 1. We also plot validation NLL loss curves in Fig. 4. We can see that with the help of parametric $p_1$ model, the training process of discrete diffusion model is consistently faster.

**Tabla 5.** Objective functions for various density ratio parameterizations and choices of $F$ as in Sec. 5.1. $\sigma(x)$ is the sigmoid function.

| $F(r)$ in objective Eq. (11) | \(i\) Parameterize ratio $r_{1\vert t}^{\theta}$ by model $p_{1\vert t}^{\theta}$ | \(ii\) Parameterize model $p_{1\vert t}^{\theta}$ by ratio $r_{1\vert t}^{\theta} = \exp(f_\theta)$ |
|:---|:--:|:--:|
| LSIF ${(r - 1)^2}/{2}$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left( {1}/{2}\left({p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right)^2 \right) - \mathbb{E}_{p_{1\vert t}} \left({p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right)$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left( {\exp(2f_\theta)}/{2} \right) - \mathbb{E}_{p_{1\vert t}} \exp(f_\theta)$ |
| BCE $r \log r - (r + 1) \log (r + 1)$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \log(1 - \sigma(\log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}})) + \mathbb{E}_{p_{1\vert t}} \log(\sigma(\log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}))$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \log(1 - \sigma(f_\theta)) + \mathbb{E}_{p_{1\vert t}} \log(\sigma(f_\theta))$ |
| Gen. KL $r \log r - r$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left({p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right) - \mathbb{E}_{p_{1\vert t}} \log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \exp(f_\theta) - \mathbb{E}_{p_{1\vert t}} f_\theta$ |

### 5 Post-training with `TCSM`

`TCSM` provides a versatile framework that extends beyond pre-training to enable effective adaptation across a wide range of post-training scenarios. By utilizing the same `TCSM` objectives outlined in Sec. 3, we can effortlessly adapt to diverse post-training scenarios through tailored instantiations of the target distribution, divergence measure, and model parameterization. We illustrate this adaptability through four key applications: (1) fine-tuning with pre-trained models as parametric estimators of $p_{1|t}$ (Sec. 5.1), (2) reward optimization for downstream tasks (Sec. 5.2), (3) preference-based fine-tuning (Sec. 5.3), and (4) knowledge distillation from autoregressive models (Sec. 5.4).

#### 5.1 `TCSM` Fine-tuning with a Parametric Model $p_{1|t}$

In a similar spirit to Sec. 4.2 where we have a parametric model of $p_1$, we now consider scenarios where we have a parametric model of $p_{1|t}$, such as a pre-trained discrete diffusion model. This is particularly useful for post-training applications such as weak-to-strong fine-tuning (Burns et al., 2023; Chen et al., 2024), where we can enhance a weaker $p_{1|t}$ model to a stronger one with expanded capabilities.

**Problem Setting**  We consider an unknown target distribution $p_{\rm{target}}\coloneqq p_1({\mathbf{x}}_1)$ from which we can sample. We assume access to a parametric reference model $p^{\text{ref}}_{1|t}$, such as a pre-trained discrete diffusion model, a smaller version of the same model, or a weaker version from earlier training steps. The goal is to leverage $p^{\text{ref}}_{1|t}$ to learn an improved model $p^{\theta}_{1|t}$ that better approximates the true distribution.

**Density Ratio Estimation**  Our approach leverages the reference model $p^{\text{ref}}_{1|t}$ through density ratio estimation between the true and reference distributions. Building on the $\mathcal{L}_{\texttt{distrib}}$ objective Eq. (5) with ${\mathcal{N}}^1$ neighborhood structure, we denote the density ratio as $r_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\text{ref}}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}$. Given the true density ratio $r(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$, we minimize the divergence $\mathbb{D}_{}\left(p_{1|t} \, \|\, p_{1|t}^{\theta}\right) = \mathbb{D}_{f}\left(r_{1|t}p^{\text{ref}}_{1|t} \, \|\, p^{\theta}\right)$ to align $p^\theta_{1|t}$ with $p_{1|t}$. The core challenge thus lies in estimating $r(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. We address this by parameterizing our density ratio model as $r^{\phi}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ and using Bregman divergence (Sugiyama et al., 2012) to estimate it:

$$\begin{equation}
\tag{11}
\mathbb{E}_{p_{1|t}^{\text{ref}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \mathcal{D}_{F}^{}\left(r(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, , \, r^{\phi}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) \\[-0.3cm]
\end{equation}$$

**Density Ratio Parameterization**  A straightforward method involves independently parameterizing both the density ratio model $r_{1|t}^{\phi}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ and the denoising model $p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. Once the density ratio model is optimized using Bregman divergence minimization, resulting in the optimal model $r^{\star}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$, we face the task of solving the optimization problem $\min_{\theta} \mathcal{D}(r^{\star} p^{\text{ref}}, p^{\theta})$ to align $p^\theta$ with $p$. However, this two-stage process, alternating between density ratio estimation and divergence minimization can be adversarial, not stable and is difficult to converge, we discuss more in Sec. E. Instead, we propose alternative strategies with *implicit* parameterization: (i) Parameterizing the density ratio model in terms of the denoising model as $r_{1|t}^{\phi \coloneqq \theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\text{ref}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}$; or (ii) Parameterizing the denoising model in terms of the density ratio model as $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}^{\text{ref}}({\mathbf{x}}_1 | {\mathbf{x}}_t) r_{1|t}^{\phi \coloneqq \theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. The equality holds when the density ratio model is optimal where $p^{\text{ref}} r^{\star}$ is self-normalized. To ensure that $p_{1|t}^{\theta}$ is always properly normalized in practice, we define $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) = {p_{1|t}^{\text{ref}}({\mathbf{x}}_1 | {\mathbf{x}}_t) r_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)}/{\sum_{{\mathbf{x}}_1} p_{1|t}^{\text{ref}}({\mathbf{x}}_1 | {\mathbf{x}}_t) r_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)}$. The specific objectives resulting from these parameterizations under common Bregman divergences are summarized in Table 5.

**Reference Models**  With the density ratio model parameterized, we consider two specific reference models $p^{\text{ref}}$.

Weak model as reference At each optimization step $k$, we can set the reference distribution to be the previous step denoising distribution $p^{\text{ref}} =  p_{1|t}^{\theta_{k-1}}$. The density ratio model is parameterized as $r_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\theta_{k-1}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}$. This will give us a procedure similar to (Chen et al., 2024). Also, we can use the exponential moving average of the denoising distribution as the reference distribution, $p^{\text{ref}} =  p_{1|t}^{\theta_{\text{ema}}}$.

Pre-trained model as reference We can also set the reference distribution to be a pre-trained discrete diffusion model $p^{\text{ref}}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \coloneqq p_{1|t}^{{\text{pre}}}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. We use the (ii) parameterization strategy $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) \propto p_{1|t}^{{pre}}({\mathbf{x}}_1 | {\mathbf{x}}_t) r_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$.

**Experiments**  We evaluate our `TCSM` post-training density ratio estimator on language modeling, focusing on parameterization strategy (ii), which uses density ratios to characterize the denoising model (strategy (i) is explored in Sec. 5.3). Using pre-trained models with $\mathcal{L}_{\texttt{distrib}}$(see Sec. 4.1), we train density ratio model with three estimators (LSIF, BCE, Generalized KL), as detailed in Alg. 1. We utilize pre-trained models from Sec. 4.1 on the Text8 and OpenWebText datasets, and enhance them by applying the proposed density ratio estimation post-training methods. The results are presented in Tables 3 and 4. The results presented in Tables 3 and 4 and summarized for different Bregman divergences in Table 6 consistently improve over the baseline across all configurations, showing robustness to divergence choice. See Sec. E for further analysis and implementation details.

**Figura 2.** `TCSM` Reward vs. Entropy in IMDB sentiment fine-tuning (Sec. 5.3).

**Figura 3.** `TCSM` toxicity vs. generative perplexity in Sec. 5.2.

**Figura 4.** Validation loss curves comparing different `TCSM` variants on OpenWebText. Lower is better.

**Tabla 6.** Comparison of perplexity scores across different Bregman divergence formulations in `TCSM` framework.

| **Model**                   | **Perplexity** ($\downarrow$) |
|:----------------------------|:-----------------------------:|
| MDLM (Sahoo et al., 2024)   |             23.83             |
| EDLM NCE (Xu et al., 2024a) |             21.52             |
| `TCSM` BCE (Reimpl.)        |             21.87             |
| `TCSM` LSIF                 |             22.10             |
| `TCSM` Gen KL               |             21.74             |

#### 5.2 `TCSM` Fine-tuning with Reward Optimization

**Problem Setting**  We address the challenge of fine-tuning pre-trained discrete diffusion models for specific reward functions $R : \mathcal{S} \rightarrow \mathbb{R}$. While rewards may sometimes require learning from external feedback (Ouyang et al., 2022), we focus on scenarios where the reward is either explicitly known or has been successfully learned. Given a pre-trained model $p_1^{\text{pre}}({\mathbf{x}}_1)$ trained on the true data distribution $p_1({\mathbf{x}}_1)$, our objective is to align it with a reward-modulated target distribution: $p_{\rm{target}}\coloneqq p^R_1({\mathbf{x}}_1) = \frac{p_1({\mathbf{x}}_1) \exp(R({\mathbf{x}}_1)/\beta)}{\sum_{{\mathbf{x}}_1} p_1({\mathbf{x}}_1) \exp(R({\mathbf{x}}_1)/\beta)}$, where $\beta$ controls the trade-off between reward maximization and fidelity to the original distribution. A fundamental challenge arises from the lack of ground truth samples from $p^R_1({\mathbf{x}}_1)$, as we only have access to unnormalized density evaluations through the reward model.

**Reward-modulated Concrete Score**  Let us analyze the score of the reward-modulated target distribution which takes the form: $p_{1|t}^R({\mathbf{x}}_1 | {\mathbf{x}}_t) \propto p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \exp(R({\mathbf{x}}_1)/\beta)$. The score is given by $\frac{p_{1|t}^R({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}^R({\mathbf{x}}| {\mathbf{x}}_t)} = \frac{p_{1|t}({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}| {\mathbf{x}}_t)} \exp\left(\frac{R({\mathbf{y}}) - R({\mathbf{x}})}{\beta}\right)$ as the partition function cancels out in the ratio.

This indicates that the score of the reward-modulated target is essentially the original score adjusted by the reward function. Given that we have a pre-trained model trained to align with the target distribution score $\left[\frac{p_{1|t}({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}| {\mathbf{x}}_t)}\right]$, we can approximate this using the pre-trained model as follows: $\left[\frac{p_{1|t}({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}| {\mathbf{x}}_t)}\right] \approx \left[\frac{p_{1|t}^{\text{pre}}({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}^{\text{pre}}({\mathbf{x}}| {\mathbf{x}}_t)}\right]$. Similarly, for the target distribution $p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ within the $\mathcal{L}_{\texttt{distrib}}$ objective, we have: $p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \propto p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x_1^i, {\mathbf{x}}_1^{\neq i})/\beta)$, which can also be approximated using the pre-trained model as: $p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \propto p_{1|t}^{\text{pre}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x_1^i, {\mathbf{x}}_1^{\neq i})/\beta)$.

**Experiments**  To validate our reward optimization methodology, we conducted experiments on both synthetic and real-world tasks: (1) a synthetic 2D grid experiment demonstrating the model’s ability to effectively suppress undesired modes after fine-tuning Fig. 5 and (2) a toxicity mitigation task for language generation where our approach achieved superior performance compared to existing methods like MDLM with Best-of-N sampling, as shown in Fig. 3. For detailed experimental settings, comprehensive results, and analysis, we refer readers to Sec. F.2 in the appendix. The complete algorithm for reward-guided training is provided in Alg. 3.

**Figura 5.** Model generation dynamics: sample distributions at intermediate steps, before and after reward optimization.

#### 5.3 Direct Preference Fine-tuning

**Problem Setting**  We present a method for fine-tuning pre-trained diffusion models using pairwise preference data $\{({\mathbf{q}}, {\mathbf{x}}^w_1, {\mathbf{x}}^l_1)\}$, where ${\mathbf{q}}$ represents a query (instruction), and ${\mathbf{x}}^w_1$ and ${\mathbf{x}}^l_1$ denote preferred and non-preferred responses respectively. Our approach directly optimizes for preference alignment without requiring an explicit reward model (Rafailov et al., 2023). The target distribution focuses on preferred responses: $p_{\rm{target}}({\mathbf{x}}_1 | {\mathbf{q}}) \coloneqq p_1({\mathbf{x}}_1^\text{w} | {\mathbf{q}})$, with a pre-trained diffusion model $p_{1|t}^{\text{pre}}({\mathbf{x}}_1 | {\mathbf{q}})$ serving as our reference distribution.

**Preference Optimization**  Building on the density ratio estimation framework from Sec. 5.1, we learn a new diffusion model $p_{1|t}^{\theta}$ relative to the pre-trained reference. The density ratio model is defined as: $r_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t, {\mathbf{q}}) = \frac{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t, {\mathbf{q}})}{p_{1|t}^{\text{pre}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t, {\mathbf{q}})}$. Optimization follows the objective in Eq. (11), with Monte Carlo estimates computed using samples ${\mathbf{x}}_1^w, {\mathbf{x}}_1^l$ drawn from the pre-trained model. Implementation details are provided in Alg. 4.

**Experiments**  We validate our `TCSM` preference optimization approach by fine-tuning a pre-trained model on the IMDB-sentiment dataset using our density ratio estimation framework (Sec. 5.1). As shown in Fig. 2, stronger preference optimization leads to higher mean rewards but reduced sample diversity. The complete training procedure is detailed in Alg. 4, and further experimental details and results are available in the appendix (Sec. G.2).

#### 5.4 AR $\to$ Diffusion distillation

**Problem setting**  We explore knowledge distillation from a pre-trained autoregressive model (teacher) $p_1^{\texttt{AR}}({\mathbf{x}}_1)$ to a diffusion model (student), where the target distribution is the teacher model’s distribution $p_{\rm{target}}\coloneqq p_1^{\texttt{AR}}({\mathbf{x}}_1)$.

**Efficient estimation of distillation target**  As discussed in Sec. 4.2, we can leverage pre-trained autoregressive language models to estimate $p_1(x_1^i|{\mathbf{x}}_1^{\neq i}) = {p_1({\mathbf{x}}_1)}/{\sum_{x_1^i} p_1(x_1^i,{\mathbf{x}}_1^{\neq i})}$. However, naively computing this requires $O(VL)$ likelihood evaluations of the teacher model for each sequence ${\mathbf{y}}\in \mathcal{N}^1({\mathbf{x}})$. While these evaluations can be parallelized, the computational cost remains prohibitive. We propose two efficient approaches to estimate the target concrete score: *Top-$K$* and *First-order Taylor* estimation. We leave the details to the appendix Sec. H.

**Experiments**  We validate our distillation approach on the OpenWebText dataset using a transformer-based AR teacher model and an absorbing discrete diffusion student model, where our method achieves faster convergence and lower perplexity compared to baselines. See  Sec. H for detailed experimental settings and further results and analysis.

### 6 Conclusion

In this work, we introduced Target Concrete Score Matching (`TCSM`) as a principled framework for training discrete diffusion models. By estimating the concrete score in the original data space, `TCSM` enables effective pre-training and seamless post-training with reward functions, preference data, and pre-trained models. Empirical results on language modeling tasks show that `TCSM` achieves competitive performance with greater flexibility and sample efficiency.

### Acknowledgment

We are grateful to Jiatao Gu, Dinghuai Zhang, Richard Bai, Zijin Gu, Huangjie Zheng, Tianrong Chen, Dan Busbridge, and Jason Ramapuram for their valuable insights and discussions throughout this project. We would also like to acknowledge Samy Bengio for his support.

### Impact Statement

The paper introduces a novel objective for training and fine-tuning discrete diffusion models. While discrete diffusion models have broad applicability, including language modeling and structured data generation, we do not foresee immediate ethical concerns beyond those generally associated with advancements in generative modeling, such as potential misuse for generating harmful or biased content. Responsible use and further research into mitigating such risks remain important considerations.

# Appendix

### A Extended Preliminaries

**Continuous Time Markov Chains Model**  The Continuous Time Markov Chain (CTMC) model is an $\mathcal{S}$-valued time-dependent family of random variables $({\mathbf{x}}_t)_{t\in[0,1]}$ that form a Markov chain characterized by the probability transition kernel $p_{t+\Delta t|t}({\mathbf{y}}|{\mathbf{x}}) =\delta({\mathbf{y}},{\mathbf{x}})+u_t({\mathbf{y}},{\mathbf{x}})\Delta t + o(\Delta t)$ with the initial distribution of the process at time $t = 0$ as $p_0({\mathbf{x}}_0)$. $u_t({\mathbf{y}}, {\mathbf{x}}): \mathcal{S} \times \mathcal{S} \to \mathbb{R}$ is called the velocity or the rate matrix, which indicate the speed at which the probability transitions between states. To make sure the transition probabilities $p_{t+\Delta t|t}({\mathbf{y}}|{\mathbf{x}})$ are normalized, $u_t({\mathbf{y}}, {\mathbf{x}})$ need to satisfy $u_t({\mathbf{y}}, {\mathbf{x}}) \geq 0 \text{ for all } {\mathbf{y}}\neq {\mathbf{x}}$ and $\sum_{{\mathbf{y}}} u_t({\mathbf{y}}, {\mathbf{x}}) = 0$.

**Discrete Flow Matching**  We use the discrete flow matching (Campbell et al., 2024; Gat et al., 2024) as a general framework to introduce the discrete diffusion models. Our goal is to transfer samples ${\mathbf{x}}_0 \sim p_0({\mathbf{x}}_0)$ from a *source* distribution $p_0$ to samples ${\mathbf{x}}_1 \sim p_1({\mathbf{x}}_1)$ from a *target* distribution $p_1$. Source and target samples can be related by means of the independent coupling $({\mathbf{x}}_0, {\mathbf{x}}_1) \sim p_0({\mathbf{x}}_0)p_1({\mathbf{x}}_1)$, or associate by means of a general coupling $\pi_{0,1}({\mathbf{x}}_0, {\mathbf{x}}_1)$. For independent coupling, common choices for the source distribution is either $p_0^{\text{unif}}({\mathbf{x}}_0) = \prod_{i=1}^L \frac{1}{V}$, a uniform distribution over $\mathcal{S}$; and (ii) $p_0^{\text{mask}}({\mathbf{x}}_0) = \prod_{i=1}^L \delta \{ {\small \textsf{M}}, x_0^i \}$, a delta measure concentrated on the absorbing state ${\small \textsf{M}}$.

Similar to the continuous flow matching model (Lipman et al., 2023; Liu et al., 2023), we construct a probability path $p_t({\mathbf{x}}_t)$ interpolating between $p_0$ and $p_1$. By conditioning on ${\mathbf{x}}_1$, we build a probability path $p_{t}({\mathbf{x}}_t) = \mathbb{E}_{p_1({\mathbf{x}}_1)} p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$. The marginal velocity $u_t({\mathbf{y}}, {\mathbf{x}})$ generating probability path $p_{t}(x_t)$ can be computed by $\label{eq:marginal_velocity_to_posterior} u_t({\mathbf{y}}_t, {\mathbf{x}}_t) = \mathbb{E}_{p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} u_t({\mathbf{y}}_t, {\mathbf{x}}_t | {\mathbf{x}}_1),$ where $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = \frac{p_{1}({\mathbf{x}}_1)p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)}{p_t({\mathbf{x}}_t)}$ is the true conditional distribution predicting clean data ${\mathbf{x}}_1$ from noisy data ${\mathbf{x}}_t$, and $u_t({\mathbf{y}}_t, {\mathbf{x}}_t | {\mathbf{x}}_1)$ is the conditional velocity generating $p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$.

**Training**  The goal is to approximate the velocity $u_t({\mathbf{y}}, {\mathbf{x}})$ using a neural network. We can parameterize the velocity $u_t^\theta({\mathbf{y}}, {\mathbf{x}})$ directly, and optimize the conditional flow matching loss $\label{eq:cfm_vel_loss} \mathcal{L}_{\text{CFM}}^{\texttt{vel}} = \mathbb{E}_{\omega(t) p_1({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)} \mathcal{D}_{F}^{}\left(u_t({\mathbf{y}}_t, {\mathbf{x}}_t) \, , \, u_t^\theta({\mathbf{y}}_t, {\mathbf{x}}_t)\right),$ where we sample time $t$ from distribution $\omega(t)$, and $\mathcal{D}_{F}^{}\left({\mathbf{u}} \, , \, {\mathbf{v}}\right) = F({\mathbf{u}}) - F({\mathbf{v}}) - \langle \nabla F({\mathbf{v}}), {\mathbf{u}}- {\mathbf{v}}\rangle$ is the Bregman divergence with respect to the strictly convex function $F$. We also need to make sure that $u_t^\theta({\mathbf{y}}_t, {\mathbf{x}}_t)$ satisfies the rate conditions.

As shown above, the velocity is governed by the true denoising distribution $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$, so instead of parameterizing the velocity directly, we can use a model $p_{t|1}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t)$ to approximate $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$ by minimizing the loss

$$\begin{equation}
\tag{12}
 \hspace{-0.25cm}\mathcal{L}_{\text{CFM}}^{\texttt{d}} = \mathbb{E}_{\omega(t) p_1({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)} \mathbb{D}_{}\left(p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \, \|\, p_{1|t}^\theta({\mathbf{x}}_1 | {\mathbf{x}}_t)\right), \\[-0.1cm]
\end{equation}$$

where $\mathbb{D}_{}\left( \, \|\, \cdot\right){\cdot}$ is some statistical divergence. For example (Campbell et al., 2024) uses the KL divergence which gives rise to the cross-entropy loss $\mathbb{E}_{t,{\mathbf{x}}_1,{\mathbf{x}}_t} -\log p_{1|t}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t),$ which has been shown to be a upper bound on the negative model log-likelihood of the target data distribution. $\mathcal{L}_{\text{CFM}}^{\texttt{d}}$ is often called the *data-prediction* loss, as the model $p_{1|t}^\theta({\mathbf{x}}_1|{\mathbf{x}}_t)$ is trained to predicts the clean data ${\mathbf{x}}_1$ from the noisy data ${\mathbf{x}}_t$ by aligning to the true denoising distribution $p_{1|t}({\mathbf{x}}_1|{\mathbf{x}}_t)$.

**Factorized Probability Paths**  The flow formulation and training objective described earlier are applicable to any probability path. However, parameterizing the velocity in ${\mathcal{S}}\times {\mathcal{S}}$ is often impractical. To address this, we typically construct factorized conditional paths $p_{t|0,1}({\mathbf{x}}_t|{\mathbf{x}}_0, {\mathbf{x}}_1) = \prod_{i=1}^L p^i_{t|0,1}(x_t^i|{\mathbf{x}}_0, {\mathbf{x}}_1)$. A common design (Gat et al., 2024; Shi et al., 2024; Sahoo et al., 2024) is

$$\begin{equation}
    p^i_{t|0,1}(x_t^i | {\mathbf{x}}_0, {\mathbf{x}}_1) = \alpha_t \delta(x_t^i, x_1^i) + (1 - \alpha_t) \delta(x_t^i, x_0^i),
\tag{13}
\end{equation}$$

where $\alpha_t:\mathbb{R}_{[0,1]} \to \mathbb{R}_{[0,1]}$ is the noise schedule function. A straightforward example is the linear schedule $\alpha_t = t$. For each token $x_t^i$ sampled from $p^i_{t|0,1}(\cdot | x_0, x_1)$, there is a probability $\alpha_t$ of it being $x_1^i$ and a probability $(1-\alpha_t)$ of it being $x_0^i$. When $\alpha_0 = 0$ and $\alpha_1 = 1$, $p_t({\mathbf{x}}_t)$ adheres to the boundary conditions at $t=0$ and $t=1$. By marginalizing out ${\mathbf{x}}_0$, the conditional distribution $p^i_{t|1}(x_t^i|{\mathbf{x}}_1)$ have closed form as: $p_{t|1}^{\text{unif}, i}(x_t^i|{\mathbf{x}}_1) = \text{Cat}(\alpha_t \delta \{x_t^i, x_1^i\} + (1 - \alpha_t) \frac{1}{V})$ for unifrom source, $p_{t|1}^{\text{mask}, i}(x_t^i|{\mathbf{x}}_1) = \text{Cat}(\alpha_t \delta \{x_t^i, x_1^i\} + (1 - \alpha_t) \delta \{{\small \textsf{M}}, x_t^i\})$ for mask source. These are known as *forward transition kernel* in score-based diffusion models (Song et al., 2021), allowing for simulation-free sampling of ${\mathbf{x}}_t$. The corresponding velocity is given by

$$\begin{equation}
  u_t^i(y^i, {\mathbf{x}}_t) = \mathbb{E}_{p_{1|t}^i(x_1^i | x_t^i)} \frac{\dot{\alpha}_t}{1 - \alpha_t} \left[ \delta(y^i, x_1^i) - \delta(y^i, x^i) \right],
\tag{14}
\end{equation}$$

and the marginal velocity $u_t({\mathbf{y}}_t, {\mathbf{x}}_t)$ can be factorized as

$$\begin{equation}
u_t({\mathbf{y}}_t, {\mathbf{x}}_t) = \sum_{i=1}^L \delta({\mathbf{y}}_t^{\neq i}, {\mathbf{x}}_t^{\neq i}) u_t^i(y_t^i, {\mathbf{x}}_t).
\tag{15}
\end{equation}$$

So we can parameterize the factorized velocity as $u_t^{i, \theta}(y_t^i, {\mathbf{x}}_t)$ and optimize the loss

$$\begin{equation}
\mathcal{L}_{\text{CFM}}^{\texttt{v}} = \mathbb{E}_{t, {\mathbf{x}}_1, {\mathbf{x}}_t} \sum_{i=1}^L \mathcal{D}_{F}^{}\left(u_t^i({\mathbf{y}}_t^i, {\mathbf{x}}_t^i) \, , \, u_t^{i, \theta}({\mathbf{y}}_t^i, {\mathbf{x}}_t^i)\right),
\tag{16}
\end{equation}$$

which is also an ELBO on the target data distribution when we choose the generalized KL divergence (Nguyen et al., 2010) as the Bregman divergence (Shaul et al., 2024).

**Sampling** Sampling from the target distribution $p_1({\mathbf{x}}_1)$ is achieved simulating the CTMC with learned velocity field $u_t^\theta({\mathbf{y}}_t, {\mathbf{x}}_t)$ with Euler methods.

### B Proofs

#### B.1 Proof of Prop 1

We first establish a key property of the Concrete score through the following lemma.

**Lemma 3** ((Meng et al., 2022)). *Let $p(\mathbf{x})$ be a discrete probability distribution over $\mathcal{X}$. For any neighborhood structure $\mathcal{N}$ that induces a connected graph, the Concrete score mapping ${\mathbf{c}}_{p}(\mathbf{x}; \mathcal{N})$ is complete. Specifically, for any parameterized distribution $p^{\theta}(\mathbf{x})$ with $\theta \in \Theta$, we have ${\mathbf{c}}_{p^{\theta}}(\mathbf{x}; \mathcal{N}) = {\mathbf{c}}_{p}(\mathbf{x}; \mathcal{N})$ for all $\mathbf{x} \in \mathcal{X}$ if and only if $p^{\theta}(\mathbf{x}) = p(\mathbf{x})$ almost everywhere.*

*Proof.* The result follows directly from (Meng et al., 2022). We observe that our definition of ${\mathbf{x}}_p$ differs from the original by a constant shift of $\mathbf{1}$, which is a bijective transformation and thus preserves the completeness property. ◻

*Proof.* We prove the proposition through a bidirectional argument.

**($\Rightarrow$)** Let us first assume that the `TCSM` objective $\mathcal{L}_{\textsf{TCSM}}$ in Eq. (3) achieves its global minimum. The objective is given by:

$$\begin{equation}
  \mathcal{L}_{\textsf{TCSM}}\left(\theta;{\mathcal{N}},{\mathcal{D}},h\right) = \mathbb{E}_{\omega(t)p({\mathbf{x}}_t)h({\mathbf{x}}_1|{\mathbf{x}}_t)} \mathcal{D}_{}^{}\left({\mathbf{c}}_{p_{1|t}} \, , \, {\mathbf{c}}_{p^{\theta}_{1|t}}\right)
\tag{17}
\end{equation}$$

By construction, the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t)$ encompasses the support of $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. At the global minimum, we necessarily have:

$$\forall {\mathbf{x}}_1 \in \text{supp}(p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)): \quad \mathcal{D}_{}^{}\left({\mathbf{c}}_{p_{1|t}} \, , \, {\mathbf{c}}_{p^{\theta}_{1|t}}\right) = 0$$

This implies:

$${\mathbf{c}}_{p_{1|t}}\left({\mathbf{x}}_1; {\mathcal{N}}\right) = {\mathbf{c}}_{p^{\theta}_{1|t}}\left({\mathbf{x}}_1; {\mathcal{N}}\right).$$

Given that $\mathcal{N}$ induces a weakly connected graph over $\text{supp}(p_{1|t}(\cdot | {\mathbf{x}}_t))$, we can apply Lemma B.1 to conclude:

$$p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$$

**($\Leftarrow$)** For the converse, assume $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. Since the Concrete score is a deterministic function of the underlying distribution, this equality immediately implies:

$${\mathbf{c}}_{p_{1|t}}\left({\mathbf{x}}_1; {\mathcal{N}}\right) = {\mathbf{c}}_{p^{\theta}_{1|t}}\left({\mathbf{x}}_1; {\mathcal{N}}\right)$$

Consequently, the Bregman divergence term vanishes, and the `TCSM` objective attains its global minimum of zero, completing the proof. ◻

#### B.2 Proof of Prop 2

*Proof.* We establish the proposition using a bidirectional approach.

**($\Rightarrow$)**  We begin by demonstrating that if the $\mathcal{L}_{\texttt{score}}$ Eq. (4) reaches its global minimum, then the $\mathcal{L}_{\texttt{distrib}}$ Eq. (5) also attains its global minimum.

As indicated in Eq. (8), the conditional distribution $p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ in Eq. (5) can be expressed as:

$$\begin{align}
p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \texttt{Cat} \left(x_1^i;\mathop{\mathrm{\operatorname{softmax}}}\left( \log {\mathbf{c}}_{p_{1|t}}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \right) \right)
\tag{18}
\end{align}$$

Additionally, we have:

$$\begin{align}
\tag{19}
&{\mathbf{c}}_{p_{1|t}}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \coloneqq  \left[\frac{p_{1|t}(y_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right]_{y_1^i=1}^V = \left[\frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}\right]_{y_1^i=1}^V
\end{align}$$

Therefore, when the score-based objective Eq. (4) achieves its global minimum, according to Prop 1, we have ${\mathbf{c}}_{p_{1|t}}({\mathbf{x}}_1|{\mathbf{x}}_t) = {\mathbf{c}}_{p^{\theta}_{1|t}}({\mathbf{x}}_1|{\mathbf{x}}_t)$. By considering the $i$-th column, we obtain:

$$\begin{align}
\tag{20}
{\mathbf{c}}^i_{p_{1|t}}(\cdot|{\mathbf{x}}_t) \coloneqq \left[\frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}\right]_{y_1^i=1}^V
\end{align}$$

From the above three equations, it follows that when the score-based objective Eq. (4) reaches its global minimum, we have $p_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = p^{\theta}_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$.

**($\Leftarrow$)**  Conversely, by combining Eq. (19) and Eq. (20), it is evident that when the distribution-based objective Eq. (5) achieves its global minimum, we have $p_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = p^{\theta}_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. ◻

#### B.3 Proof of Prop 3

*Proof.* Consider the objective function:

$$\begin{align}
&\mathcal{L}_{\texttt{score}}\left(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h\right) = \mathbb{E}_{\omega(t) p({\mathbf{x}}_t) h({\mathbf{x}}_1 | {\mathbf{x}}_t)} \sum_{i=1}^L \ell^i_{\texttt{score}}, \tag{21}\\[-0.5em]
&\ell^i_{\texttt{score}} = \mathcal{D}\left( \left[{\small \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}}\right]_{y_1^i=1}^V, \left[{\small \frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}}\right]_{y_1^i=1}^V \right) \nonumber
\end{align}$$

Utilizing the definition of the generalized KL divergence: $\mathcal{D}_{F}^{}\left({\mathbf{u}} \, , \, {\mathbf{v}}\right) = \sum_j u_j \log \frac{u_j}{v_j} - u_j + v_j$ , we substitute this into the objective function to obtain:

$$\begin{align}
    \ell^i_{\texttt{score}} &= \mathcal{D}_F\left( \left[\begin{matrix} \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \end{matrix}\right]_{y_1^i=1}^V, \left[\begin{matrix} \frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \end{matrix}\right]_{y_1^i=1}^V \right) \tag{22}\\
    &= \sum_{y_1^i} \left( \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \left[\log \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} - \log \frac{p_{1|t}^{\theta}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}^{\theta}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \right] - \frac{p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} + \frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \right) \tag{23}\\
    &= \sum_{y_1^i} \left( \frac{p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \left[\log \frac{p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} - \log \frac{p_{1|t}^{\theta}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right] - \frac{p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} + \frac{p^{\theta}_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right)
\tag{24}
\end{align}$$

Given the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}({\mathbf{x}}_1^{\neq l} | {\mathbf{x}}_t) p_{1|t}(x_1^l | {\mathbf{x}}_1^{\neq l}, {\mathbf{x}}_t)$, we have:

$$\begin{align}
  &\mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \ell^i_{\texttt{score}} \tag{25}\\
  &= \mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t) p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \ell^i_{\texttt{score}} \tag{26}\\
  &=\mathbb{E}\sum_{x_1^i, y_1^i} \left(p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \left[\log \frac{p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} - \log \frac{p_{1|t}^{\theta}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right] - p_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) + \frac{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}p^{\theta}_{1|t}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \right) \tag{27}\\
  &= \mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \sum_{x_1^i} \underbrace{\mathbb{D}_{\texttt{KL}}^{}\left(p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right)}_{\mathbb{D}_{\texttt{KL}}^{}\left(\cdot \, \|\, \cdot\right)} \tag{28}\\
  &+ \mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \underbrace{\sum_{x_1^i} \left(-\log \frac{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} - 1 + \frac{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right)}_{\mathbb{D}_{\texttt{IS}}^{}\left(\cdot \, \|\, \cdot\right)} \tag{29}\\
  &= \mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} V\mathbb{D}_{\texttt{KL}}^{}\left(p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) + \mathbb{E}_{p({\mathbf{x}}_t)p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \mathbb{D}_{\texttt{IS}}^{}\left(p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right)
\tag{30}
\end{align}$$

Thus, the original objective is to minimize the KL divergence and IS divergence between $p_{1|t}(\cdot | {\mathbf{x}}_1^{\neq l}, {\mathbf{x}}_t)$ and $p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq l}, {\mathbf{x}}_t)$:

$$\begin{align}
  \mathcal{L}_{\texttt{score}}(\theta; h = p_{1|t}, \mathcal{D} = \mathcal{D}_{\texttt{GKL}}^{}\left( \, , \, \right)) \equiv \mathcal{L}_{\texttt{distrib}}(\theta; h = p_{1|t}, \mathbb{D} = V\mathbb{D}_{\texttt{KL}} + \mathbb{D}_{\texttt{IS}})
\tag{31}
\end{align}$$

When we select the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_{1|t}$ and $\mathcal{D} = \mathcal{D}_{\texttt{GKL}}^{}\left( \, , \, \right)$ in the score-based objective, it is equivalent to the distribution-based objective with $\mathbb{D}_{}\left( \, \|\, \right) = V\mathbb{D}_{\texttt{KL}} + \mathbb{D}_{\texttt{IS}}$. ◻

#### B.4 Proof of Prop 4

*Proof.* The score-based Target Concrete Score Matching ($\mathcal{L}_{\texttt{score}}$) objective, as defined in Eq. (4), aims to minimize the divergence between the concrete score of the true denoising distribution $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ and the model’s denoising distribution $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. Proposition 3 establishes that when using the generalized KL divergence ($\mathcal{D}_{\texttt{GKL}}^{}\left( \, , \, \right)$) as the discrepancy measure $\mathcal{D}$ and the true conditional distribution $p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ as the proposal distribution $h({\mathbf{x}}_1 | {\mathbf{x}}_t)$, the *expected* value of the $\mathcal{L}_{\texttt{score}}$ objective over the data distribution is equivalent to minimizing a weighted sum of the expected forward KL divergence and the Itakura-Saito (IS) divergence between the true conditional $p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ and the model conditional $p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$:

$$\begin{align}
  \mathbb{E}_{\omega(t) p({\mathbf{x}}_t) p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \sum_{i=1}^L \ell^i_{\texttt{score}}[\mathcal{D}_{\texttt{GKL}}^{}\left( \, , \, \right)] &= \mathbb{E}_{\omega(t) p({\mathbf{x}}_t) p_{1|t}({\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \sum_{i=1}^L \Big( V\mathbb{D}_{\texttt{KL}}^{}\left(p_{1|t}(\cdot | \dots) \, \|\, p^{\theta}_{1|t}(\cdot | \dots)\right) \nonumber\\
  &\quad + \mathbb{D}_{\texttt{IS}}^{}\left(p_{1|t}(\cdot | \dots) \, \|\, p^{\theta}_{1|t}(\cdot | \dots)\right) \Big),
\tag{32}
\end{align}$$

where $(\cdot | \dots)$ is shorthand for $(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$.

However, this expected loss formulation involves the true, unknown distribution $p_{1|t}$ and cannot be directly computed during training when we only have access to samples ${\mathbf{x}}_1 \sim p_1({\mathbf{x}}_1)$ (the target data distribution). Therefore, we resort to Monte Carlo estimation, minimizing a loss function evaluated on individual samples $(t, {\mathbf{x}}_1, {\mathbf{x}}_t)$ drawn according to $\omega(t)$, $p_1({\mathbf{x}}_1)$, and $p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$.

Proposition 4 presents the specific form of this practical, per-sample objective that is minimized during training. This form is particularly relevant and aligns directly with the objective derived for the common case of a *factorized model parameterization*, as detailed in Eq. (10). Under factorization, the model assumes $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) = \prod_{j=1}^L p_{1|t}^{\theta}(x_1^j | {\mathbf{x}}_t)$, which implies $p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_t)$. Let $q(y|{\mathbf{x}}_t) \coloneqq p_{1|t}^{\theta}(y | {\mathbf{x}}_t)$ denote the factorized model’s output distribution for any position.

The objective stated in Eq. (10) for a single sample ${\mathbf{x}}_1$ and position $i$ is:

$$\begin{equation}
\tag{33}
  \ell_{\texttt{score}}^i[\text{factorized}] = \left( -\log q(x_1^i | {\mathbf{x}}_t) + \frac{1}{V q(x_1^i |{\mathbf{x}}_t)} \right) + \frac{1}{V} \sum_{y=1}^V \log q(y |{\mathbf{x}}_t).
\end{equation}$$

Here, $x_1^i$ is the specific token at position $i$ in the sampled clean sequence ${\mathbf{x}}_1$.

Proposition 4 decomposes this per-sample loss into two terms:

- $\ell^i_{\text{pseudo}} = \left( -\log p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) + \frac{1}{V p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \right)$

- $\ell^i_{\text{entropy}} = \sum_{y_1^i=1}^V \frac{1}{V} \log p_{1|t}^{\theta}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$

When applied to the factorized model where $p_{1|t}^{\theta}(y_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = q(y_1^i|{\mathbf{x}}_t)$, these terms become:

- $\ell^i_{\text{pseudo}} = \left( -\log q(x_1^i | {\mathbf{x}}_t) + \frac{1}{V q(x_1^i |{\mathbf{x}}_t)} \right)$

- $\ell^i_{\text{entropy}} = \frac{1}{V} \sum_{y=1}^V \log q(y |{\mathbf{x}}_t)$

Summing these two components precisely recovers the objective $\ell_{\texttt{score}}^i[\text{factorized}]$ given in Eq. (33).

Thus, the objective $\ell^i_{\text{pseudo}} + \ell^i_{\text{entropy}}$ as presented in Proposition 4 represents the practical, per-sample loss function derived from the $\mathcal{L}_{\texttt{score}}$ principle using the generalized KL divergence. It is the objective minimized via Monte Carlo estimation when training from data samples, and its structure directly corresponds to the objective used for factorized models. The constant $C$ represents terms from the full expected GKL divergence (related to the entropy of the true distribution $p_{1|t}$) that do not depend on the model parameters $\theta$ and are therefore omitted during optimization. ◻

### C `TCSM` Pre-training from data

#### C.1 Experimental Details and Results

In this section, we present the experimental results obtained from our datasets, followed by a comprehensive analysis and summary of our findings at the conclusion of this section.

Text8  The Text8 dataset is a character-level text dataset featuring a limited vocabulary of 27 tokens, which includes the letters `a-z` and the `_` whitespace token. We adhere to the standard practice of training and evaluating on Text8 in segments of 256 characters without any preprocessing, as outlined by Hoogeboom et al. (2021). Our experiments on the Text8 dataset, a compact character-level language modeling task, follow the network hyperparameters and dataset splits specified by Austin et al. (2021). We compare our results with methods that utilize models of similar size. Consistent with previous studies (Austin et al., 2021; Lou et al., 2024), we trained discrete diffusion models on Text8 and assessed their performance by measuring bits-per-character on the test set.

OpenWebText  To assess our approach in large-scale language modeling, we conducted extensive experiments using the OpenWebText dataset. Given that the original WebText dataset used for training GPT-2 (Radford et al., 2019) is not publicly accessible, we followed the common practice of using OpenWebText.

Our evaluation involved testing `TCSM`-trained discrete diffusion models against GPT-2 using zero-shot testing on five standard benchmarks: LAMBADA (Paperno et al., 2016), WikiText (Merity et al., 2017), Penn Tree Bank (PTB) (Marcus et al., 1993), and One Billion Words (LM1B). These datasets encompass a wide array of language understanding tasks and were initially employed to assess GPT-2’s zero-shot perplexity performance.

For training, we utilized a batch size of 512 and a sequence length of 1024, maintaining the evaluation setup consistent with that of Lou et al. (2024).

The results indicate that `TCSM` significantly surpasses existing diffusion methods and closely approaches the performance of autoregressive baselines. It is important to note that our evaluation methodology slightly deviates from previous work, as we compute likelihood unconditionally without employing a sliding window, which typically results in higher perplexity values than those reported in earlier studies.

### D `TCSM` Pre-training with Parametric Model $p_1$

**Experiments**  To assess the efficacy of parametric target estimation in expediting the training of discrete diffusion models, we conducted extensive experiments on language modeling tasks using the Text8 and OpenWebText datasets. Our empirical findings reveal substantial improvements across all proposed estimation methods.

To explore whether the parametric model $p_1$ enhances the sample efficiency of discrete diffusion model training, we employed this model to train the discrete diffusion model from scratch on the OpenWebText dataset, processing 26 billion tokens. The results of these experiments are presented in Fig. 1.

The data clearly indicate that our `TCSM` framework, incorporating the parametric model $p_1$, consistently surpasses existing discrete diffusion methodologies. Notably, the hollow transformer variant (TCSM-Hollow) delivered the best performance. Both the BERT-based (TCSM-Bert) and autoregressive-based (TCSM-AR) target estimations also demonstrated strong results. These outcomes signify a significant advancement over previous diffusion methods such as SEDD and MDLM, enhancing both the learning process and sample efficiency.

The robust performance of our `TCSM` variants supports our hypothesis that operating within the clean target space and utilizing parametric estimation can significantly improve discrete diffusion model training. Furthermore, the results suggest that different architectural choices for target estimation present various trade-offs between performance and computational efficiency.

### E `TCSM` Post-training with Parametric Model $p_{1|t}$

#### E.1 Derivation of Density Ratio Estimation Objectives

This section provides a detailed derivation of the objective functions used for density ratio estimation (DRE) within the `TCSM` framework, as outlined in Sec. 5.1. The core idea is to estimate the ratio between the true conditional data distribution $p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ and a reference distribution $p^{\text{ref}}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$, denoted by $r(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \coloneqq \frac{p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\text{ref}}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}$. We employ the Bregman divergence for this estimation task, aiming to find the parameters $\phi$ of a model $r^{\phi}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ that minimize the divergence to the true ratio $r$.

The general Bregman divergence objective for density ratio estimation is given by (Sugiyama et al., 2012):

$$\begin{equation}
\tag{34}
\min_{\phi} \mathbb{E}_{p_{1|t}^{\text{ref}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \left[ \mathcal{D}_{F}^{}\left(r(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, , \, r^{\phi}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) \right],
\end{equation}$$

where $F$ is a strictly convex function defining the divergence, $\mathcal{D}_{F}^{}\left(u \, , \, v\right) = F(u) - F(v) - F'(v)(u-v)$.

Expanding the Bregman divergence and using the property that $\mathbb{E}_{p_{1|t}^{\text{ref}}} [ F'(r^\phi) r ] = \mathbb{E}_{p_{1|t}} [ F'(r^\phi) ]$, we can derive a practical objective function by omitting terms independent of the model parameters $\phi$. Minimizing Eq. (34) is equivalent to minimizing:

$$\begin{equation}
\tag{35}
\mathcal{L}_{\text{DRE}}(\phi) = \mathbb{E}_{p_{1|t}^{\text{ref}}(x_1^i | \dots)} \left[ F'(r^\phi(x_1^i | \dots)) r^\phi(x_1^i | \dots) - F(r^\phi(x_1^i | \dots)) \right] - \mathbb{E}_{p_{1|t}(x_1^i|\dots)} \left[ F'(r^\phi(x_1^i | \dots)) \right],
\end{equation}$$

where $(\dots)$ is shorthand for the conditioning variables $({\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$. Note that in practice, the expectations are estimated using Monte Carlo sampling from $p_{1|t}$ (using data samples) and $p_{1|t}^{\text{ref}}$ (using the reference model).

We now instantiate this general objective for the specific choices of $F$ mentioned in the main text:

**Least-Squares Importance Fitting (LSIF):** Using $F(r) = \frac{(r - 1)^2}{2}$, we have $F'(r) = r - 1$. Substituting into Eq. (35):

$$\begin{align}
\mathcal{L}_{\text{LSIF}}(\phi) &= \mathbb{E}_{p_{1|t}^{\text{ref}}} \left[ (r^\phi - 1) r^\phi - \frac{(r^\phi - 1)^2}{2} \right] - \mathbb{E}_{p_{1|t}} [r^\phi - 1] \tag{36}\\
&= \mathbb{E}_{p_{1|t}^{\text{ref}}} \left[ (r^\phi)^2 - r^\phi - \frac{1}{2}((r^\phi)^2 - 2r^\phi + 1) \right] - \mathbb{E}_{p_{1|t}} [r^\phi] + \text{const.} \tag{37}\\
&= \mathbb{E}_{p_{1|t}^{\text{ref}}} \left[ \frac{(r^\phi)^2}{2} - \frac{1}{2} \right] - \mathbb{E}_{p_{1|t}} [r^\phi] + \text{const.} \tag{38}\\
&\propto \mathbb{E}_{p_{1|t}^{\text{ref}}} \left[ \frac{(r^\phi)^2}{2} \right] - \mathbb{E}_{p_{1|t}} [r^\phi]. \quad \text{(Ignoring constants)}
\tag{39}
\end{align}$$

**Binary Cross-Entropy (BCE) related / KL Divergence:** The objective associated with BCE often arises from $f$-divergence dual forms rather than directly from this specific $F(r)$ in the Bregman DRE literature. A common choice leading to BCE is related to the Jensen-Shannon divergence. Alternatively, considering the standard GAN objective for distinguishing $p_{1|t}$ (label 1) from $p_{1|t}^{\text{ref}}$ (label 0) using a discriminator $D(x) = \sigma(\log r^\phi(x))$, where $\sigma(z) = 1 / (1 + \exp(-z))$ is the sigmoid function. Maximizing the log-likelihood $\mathbb{E}_{p_{1|t}}[\log D] + \mathbb{E}_{p_{1|t}^{\text{ref}}}[\log(1-D)]$ is equivalent to minimizing:

$$\begin{equation*}
 \mathcal{L}_{\text{BCE-like}}(\phi) = -\mathbb{E}_{p_{1|t}} [\log(\sigma(\log r^\phi))] - \mathbb{E}_{p_{1|t}^{\text{ref}}} [\log(1 - \sigma(\log r^\phi))].
\end{equation*}$$

This formulation is commonly used and corresponds to the objective derived from $F(r) = r \log r - (r + 1) \log (r + 1)$ in some DRE contexts via duality.

**Generalized Kullback-Leibler (Gen. KL):** Using $F(r) = r \log r - r$, we have $F'(r) = \log r$. Substituting into Eq. (35):

$$\begin{align}
\mathcal{L}_{\text{GenKL}}(\phi) &= \mathbb{E}_{p_{1|t}^{\text{ref}}} [ (\log r^\phi) r^\phi - (r^\phi \log r^\phi - r^\phi) ] - \mathbb{E}_{p_{1|t}} [\log r^\phi] \tag{40}\\
&= \mathbb{E}_{p_{1|t}^{\text{ref}}} [ \cancel{r^\phi \log r^\phi} - \cancel{r^\phi \log r^\phi} + r^\phi ] - \mathbb{E}_{p_{1|t}} [\log r^\phi] \tag{41}\\
&= \mathbb{E}_{p_{1|t}^{\text{ref}}} [ r^\phi ] - \mathbb{E}_{p_{1|t}} [\log r^\phi].
\tag{42}
\end{align}$$

These objectives are summarized in Table 7.

**Tabla 7.** Objective functions $\mathcal{L}_{\text{DRE}}(\phi)$ derived from minimizing Eq. (35) for different Bregman divergence choices $F(r)$. Constants independent of $\phi$ are ignored.

| **Method** | **Objective** $\boldsymbol{\mathcal{L}_{\text{DRE}}(\phi)}$ |
|:---|:---|
| LSIF ($F(r) = \frac{(r - 1)^2}{2}$) | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left[ \frac{(r^\phi)^2}{2} \right] - \mathbb{E}_{p_{1\vert t}} [r^\phi]$ |
| BCE-like (related to JSD/GAN) | $-\mathbb{E}_{p_{1\vert t}} [\log(\sigma(\log r^\phi))] - \mathbb{E}_{p_{1\vert t}^{\text{ref}}} [\log(1 - \sigma(\log r^\phi))]$ |
| Gen. KL ($F(r) = r \log r - r$) | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} [r^\phi] - \mathbb{E}_{p_{1\vert t}} [\log r^\phi]$ |

**Implicit Parameterization Strategies**

As discussed in Sec. 5.1, we consider two main strategies for parameterizing the density ratio and the denoising model, where $\theta$ represents the parameters being optimized.

**(i) Parameterizing Ratio via Model:** Here, we set $\phi \coloneqq \theta$ and define the ratio implicitly through the denoising model $p_{1|t}^{\theta}$ and the reference model $p_{1|t}^{\text{ref}}$:

$$\begin{equation}
r_{1|t}^{\theta}(x_1^i | \dots) \coloneqq \frac{p_{1|t}^{\theta}(x_1^i | \dots)}{p_{1|t}^{\text{ref}}(x_1^i | \dots)}.
\tag{43}
\end{equation}$$

We substitute this definition of $r^\phi \equiv r^\theta$ into the objectives in Table 7. For example, the Gen. KL objective becomes $\mathbb{E}_{p_{1|t}^{\text{ref}}} [{p_{1|t}^\theta}/{p_{1|t}^{\text{ref}}}] - \mathbb{E}_{p_{1|t}} [\log({p_{1|t}^\theta}/{p_{1|t}^{\text{ref}}})]$.

**(ii) Parameterizing Model via Ratio:** Here, we directly parameterize the ratio, typically ensuring non-negativity, e.g., $r_{1|t}^{\theta}(x_1^i | \dots) = \exp(f_\theta(x_1^i | \dots))$, where $f_\theta$ is a neural network parameterized by $\theta$. The denoising model is then implicitly defined (up to normalization) as $p_{1|t}^{\theta}(x_1^i | \dots) \propto p_{1|t}^{\text{ref}}(x_1^i | \dots) r_{1|t}^{\theta}(x_1^i | \dots)$. The optimization minimizes the DRE objectives from Table 7 with $r^\phi \equiv r^\theta = \exp(f_\theta)$. For instance, the Gen. KL objective becomes $\mathbb{E}_{p_{1|t}^{\text{ref}}} [\exp(f_\theta)] - \mathbb{E}_{p_{1|t}} [f_\theta]$.

The resulting objectives for both strategies and all three choices of $F$ are compiled in Table 8, which mirrors Table 5 in the main text for consistency.

**Tabla 8.** Final objective functions for `TCSM` post-training via DRE under different Bregman divergences $F(r)$ and parameterization strategies. Here $f_\theta = \log r_{1|t}^\theta$, where $r_{1|t}^\theta$ is the parameterized ratio (explicit in (ii), implicit in (i)), and $\sigma(x)$ is the sigmoid function.

| $\boldsymbol{F(r)}$ | **Strategy (i) Objective:** $\boldsymbol{r^\theta = p_{1\vert t}^\theta / p_{1\vert t}^{\text{ref}}}$ | **Strategy (ii) Objective:** $\boldsymbol{p_{1\vert t}^\theta \propto p_{1\vert t}^{\text{ref}} \exp(f_\theta)}$ |
|:---|:--:|:--:|
| LSIF: ${(r - 1)^2}/{2}$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left[ \frac{1}{2}\left({p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right)^2 \right] - \mathbb{E}_{p_{1\vert t}} \left[{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right]$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left[ \frac{\exp(2f_\theta)}{2} \right] - \mathbb{E}_{p_{1\vert t}} [\exp(f_\theta)]$ |
| BCE-like: $r \log r - (r + 1) \log (r + 1)$ | $-\mathbb{E}_{p_{1\vert t}} [\log(\sigma(\log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}))] - \mathbb{E}_{p_{1\vert t}^{\text{ref}}} [\log(1 - \sigma(\log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}))]$ | $-\mathbb{E}_{p_{1\vert t}} [\log(\sigma(f_\theta))] - \mathbb{E}_{p_{1\vert t}^{\text{ref}}} [\log(1 - \sigma(f_\theta))]$ |
| Gen. KL: $r \log r - r$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} \left[{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}\right] - \mathbb{E}_{p_{1\vert t}} [\log{p_{1\vert t}^\theta}/{p_{1\vert t}^{\text{ref}}}]$ | $\mathbb{E}_{p_{1\vert t}^{\text{ref}}} [\exp(f_\theta)] - \mathbb{E}_{p_{1\vert t}} [f_\theta]$ |

#### E.2 Connections to $f$-divergence `TCSM`

  A straightforward method involves independently parameterizing both the density ratio model $r_{1|t}^{\phi}({\mathbf{x}}_1| {\mathbf{x}}_t)$ and the denoising model $p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. Once the density ratio model is optimized using Bregman divergence minimization, resulting in the optimal model $r^{\star}({\mathbf{x}}_1, {\mathbf{x}}_t)$, we face the task of solving the optimization problem

$$\begin{equation}
\min_{\theta} \mathcal{D}(r^{\star} p^{\text{ref}}, p^{\theta})
\tag{44}
\end{equation}$$

to align $p^\theta$ with $p$. However, this two-stage process, alternating between density ratio estimation and divergence minimization, is not stable and is difficult to converge.

As shown in (Uehara et al., 2016), minimizing the objective

$$\begin{equation}
  \mathbb{E}_{p_{1|t}^{\text{ref}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \left( F'(r^\phi(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)) r^\phi(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) - F(r^\phi(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)) \right) - \mathbb{E}_{p_{1|t}(x_1^i|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} F'(r^\phi(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t))
\tag{45}
\end{equation}$$

for estimating the density ratio model $r^\phi$ would lead to $f$-divergence maximization, thus such two-stage process will yield GAN-like adversarial training. This motivates us to parameterize the density ratio model in terms of the denoising model, or vice versa, as shown in Sec. 5.1.

**Reference Models**  With the density ratio model parameterized, the next crucial step is selecting an appropriate reference distribution $p^{\text{ref}}$. We explore two compelling options.

Weaker model as reference At each optimization step $k$, we can set the reference distribution to be the previous step denoising distribution $p^{\text{ref}} =  p_{1|t}^{\theta_{k-1}}$, and the density ratio model is parameterized as

$$\begin{equation}
r_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p_{1|t}^{\theta_{k-1}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}.
\tag{46}
\end{equation}$$

This will give us a procedure similar to SPIN (Chen et al., 2024). Alternatively, we can use the exponential moving average of the denoising distribution as the reference distribution, $p^{\text{ref}} =  p_{1|t}^{\theta_{\text{ema}}}$. In this case, we naturally use the (i) parameterization strategy for the density ratio model.

Pre-trained model as reference We can also set the reference distribution to be a pre-trained discrete diffusion model $p^{\text{ref}}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \coloneqq p_{1|t}^{{\text{pre}}}({\mathbf{x}}_1 | {\mathbf{x}}_t)$. We can use the (ii) parameterization strategy to parameterize the density ratio model as

$$\begin{equation}
r_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t) = \frac{p_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)}{p_{1|t}^{\text{pre}}({\mathbf{x}}_1 | {\mathbf{x}}_t)}.
\tag{47}
\end{equation}$$

The training objective becomes

$$\begin{equation}
  \mathbb{E}_{p_{1|t}^{\text{ref}}(x|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \left( F'(r^\theta(x)) r^\theta(x) - F(r^\theta(x)) \right) - \mathbb{E}_{p_{1|t}(x|{\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} F'(r^\theta(x)).
\tag{48}
\end{equation}$$

**Algoritmo 1.** `TCSM` Post-Training with Density Ratio Estimation

**Require:** Dataset ${\mathbf{D}}\coloneqq \{{\mathbf{x}}_1\}$

**Require:** Pre-trained model $p_{1|t}^{\text{pre}}$

**Require:** Proposal distribution $h$

**Require:** Bregman divergence function $F$

**Require:** Density ratio model $r_{1|t}^{\theta} = f_\theta$

**Require:** Learning rate $\eta$

${\mathbf{x}}_1 \sim {\mathbf{D}}$ *// Sample data point*

$t \sim \omega(t)$ *// Sample diffusion time*

${\mathbf{x}}_t \sim p_{t|1}({\mathbf{x}}_t|{\mathbf{x}}_1)$ *// Sample noisy data*

${\mathbf{x}}_1^{\text{ref}} \gets p_{1|t}^{\text{ref}}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ *// Sample from reference distribution*

**if** $F = \text{LSIF}$ **then**

 *// Compute density ratio based on Bregman divergence*

 $\mathcal{L} \gets \left( \frac{\exp(2f_\theta({\mathbf{x}}_1^{\text{ref}}))}{2} \right) - \exp(f_\theta({\mathbf{x}}_1))$

**else if** $F = \text{BCE}$ **then**

 $\mathcal{L} \gets \log(1 - \sigma(f_\theta({\mathbf{x}}_1^{\text{ref}}))) + \log(\sigma(f_\theta({\mathbf{x}}_1)))$

**else if** $F = \text{Gen. KL}$ **then**

 $\mathcal{L} \gets \exp(f_\theta({\mathbf{x}}_1^{\text{ref}})) - f_\theta({\mathbf{x}}_1)$

**end if**

$\theta \gets \theta - \eta \nabla_\theta \mathcal{L}$ *// Update parameters*

#### E.3 Experimental Details and Results

We present a thorough empirical evaluation of our density ratio estimation-based post-training methodology within the `TCSM` framework. While Sec. 5.3 investigates parameterization strategy (i), we concentrate here on evaluating parameterization strategy (ii), which characterizes the denoising model through density ratio estimation.

Our experimental framework utilizes a pre-trained GPT2-small model with $\mathcal{L}_{\texttt{distrib}}$ for language modeling tasks, implementing an absorbing state formulation as outlined in Sec. 4.1. Building upon the work of Xu et al. (2024a), we initialize our density ratio model $r_{1|t}^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ using the pre-trained diffusion model. The initialization process involves projecting mean-pooled last token embeddings to scalar values, while the partition function is estimated following the methodology proposed by Nowozin (2018).

To ensure a comprehensive evaluation, we investigate three distinct Bregman divergence measures for training the density ratio model:

- Least Squares Importance Fitting (LSIF)

- Binary Cross-Entropy (BCE)

- Generalized KL divergence

For a complete algorithmic description of our approach, we refer readers to Alg. 1.

The comparative performance of these measures is documented in Table Table 6. Notably, our implementation of `TCSM` with BCE shares similarities with the EDLM model - in fact, EDLM NCE (Xu et al., 2024a) can be viewed as a specific case of our framework when BCE serves as the chosen Bregman divergence.

Our experimental analysis yields several significant findings. Most prominently, the post-training approach incorporating density ratio estimation consistently outperforms the pre-trained baseline model, as demonstrated by improved perplexity metrics across all configurations. While both generalized KL divergence and binary cross-entropy achieve particularly strong results, the relatively uniform performance across all tested variants highlights the fundamental robustness of our methodology, regardless of the specific divergence measure employed. This consistency across different mathematical formulations provides strong evidence for the stability and reliability of our approach.

### F `TCSM` Post-training with Reward Function

#### F.1 Derivation of Objectives for Reward Tuning

In this section, we provide more comprehensive derivations of the `TCSM` objectives introduced in Sec. 5.2, with particular focus on their practical implementations.

**$\mathcal{L}_{\texttt{score}}$ and $\mathcal{L}_{\texttt{distrib}}$ with ${\mathcal{N}}^1$**  For the score-based `TCSM` objective with target distribution $p^R_1({\mathbf{x}}_1)$, we can directly apply the formulation from Eq. (4):

$$\begin{equation}
  \mathcal{L}_{\texttt{score}}\left(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h\right) = \mathbb{E}_{t, {\mathbf{x}}_1, {\mathbf{x}}_t}\sum_{i=1}^L \mathcal{D}\left( \left[\frac{p_{1|t}^R(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}^R(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}\right]_{y_1^i=1}^V, \left[\frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}\right]_{y_1^i=1}^V \right)
\tag{49}
\end{equation}$$

Let us define ${\mathbf{y}}\coloneq \left[y_1^i, {\mathbf{x}}_1^{\neq i}\right]$ and ${\mathbf{x}}\coloneq \left[x_1^i, {\mathbf{x}}_1^{\neq i}\right]$, where $y_1^i \neq x_1^i$. The ratio between reward-modulated conditional probabilities can be expressed as:

$$\begin{align}
  \frac{p_{1|t}^R({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}^R({\mathbf{x}}| {\mathbf{x}}_t)} = \frac{p_1({\mathbf{y}}) p_{t|1}({\mathbf{x}}_t | {\mathbf{y}}) \exp(R({\mathbf{y}})/\beta)}{p_1({\mathbf{x}}) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}) \exp(R({\mathbf{x}})/\beta)} = \frac{p_{1|t}({\mathbf{y}}| {\mathbf{x}}_t)}{p_{1|t}({\mathbf{x}}| {\mathbf{x}}_t)} \exp\left(\frac{R({\mathbf{y}}) - R({\mathbf{x}})}{\beta}\right)
\tag{50}
\end{align}$$

Given access to a pre-trained model $p_{1|t}^{\text{pre}}$ that approximates $p_{1|t}$, we can reformulate the objective as:

$$\begin{equation}
  \mathcal{L}_{\texttt{score}}\left(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h\right) = \mathbb{E}_{t, {\mathbf{x}}_1, {\mathbf{x}}_t}\sum_{i=1}^L \mathcal{D}\left( \left[\frac{p_{1|t}^{\text{pre}}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p_{1|t}^{\text{pre}}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} \exp\left(\frac{R(y_1^i, {\mathbf{x}}_1^{\neq i}) - R(x_1^i, {\mathbf{x}}_1^{\neq i})}{\beta}\right)\right]_{y_1^i=1}^V, \left[\frac{p^{\theta}_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)}\right]_{y_1^i=1}^V \right)
\tag{51}
\end{equation}$$

For models with factorized denoising parameterizations, this objective simplifies to:

$$\begin{equation}
  \mathcal{L}_{\texttt{score}}\left(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h\right) = \mathbb{E}_{t, {\mathbf{x}}_1, {\mathbf{x}}_t}\sum_{i=1}^L \mathcal{D}\left( \left[\frac{p_{1|t}^{\text{pre}}(y_1^i| {\mathbf{x}}_t)}{p_{1|t}^{\text{pre}}(x_1^i| {\mathbf{x}}_t)} \exp\left(\frac{R(y_1^i, {\mathbf{x}}_1^{\neq i}) - R(x_1^i, {\mathbf{x}}_1^{\neq i})}{\beta}\right)\right]_{y_1^i=1}^V, \left[\frac{p^{\theta}_{1|t}(y_1^i| {\mathbf{x}}_t)}{p^{\theta}_{1|t}(x_1^i| {\mathbf{x}}_t)}\right]_{y_1^i=1}^V \right)
\tag{52}
\end{equation}$$

This formulation enables efficient computation of all terms involving $p_{1|t}^{\text{pre}}$ and $p^{\theta}_{1|t}$.

For the distribution-based $\mathcal{L}_{\texttt{distrib}}$ approach, we derive a similar approximation:

$$\begin{equation}
  p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \propto p_{1|t}^{\text{pre}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x_1^i, {\mathbf{x}}_1^{\neq i})/\beta)
\tag{53}
\end{equation}$$

The detailed implementation is presented in Alg. 2.

**$\mathcal{L}_{\texttt{distrib}}$ with ${\mathcal{N}}^{\text{full}}$**  When employing ${\mathcal{N}}^{\text{full}}$, the $\mathcal{L}_{\texttt{distrib}}$ objective takes the form:

$$\begin{equation}
\mathcal{L}_{\texttt{distrib}}(\theta; {\mathcal{N}}^{\text{full}}, {\mathcal{D}}, h) = \mathbb{E}_{\omega(t) p({\mathbf{x}}_t)} \mathbb{D}_{}\left(p^R_{1|t}(\cdot | {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot |{\mathbf{x}}_t)\right)
\tag{54}
\end{equation}$$

Using the approximation $p_{1|t}^{\text{pre}} \approx p_{1|t}$, we can derive:

$$\begin{align}
&\mathbb{D}_{\texttt{KL}}^{}\left(p^R_{1|t}(\cdot | {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot |{\mathbf{x}}_t)\right) = \mathbb{E}_{p^R_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \log \frac{p^R_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)}{p^{\theta}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \tag{55}\\
&= \sum_{{\mathbf{x}}_1} {p^R_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \log \frac{p_{1|t}^{R}({\mathbf{x}}_1 | {\mathbf{x}}_t)}{p^{\theta}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \tag{56}\\
&= \sum_{{\mathbf{x}}_1} \frac{p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \exp(R({\mathbf{x}}_1)/\beta)}{\sum_{{\mathbf{x}}_1} p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) \exp(R({\mathbf{x}}_1)/\beta)} \log \frac{p_{1|t}^{R}({\mathbf{x}}_1 | {\mathbf{x}}_t)}{p^{\theta}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \tag{57}\\
&= \mathbb{E}_{p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)} \frac{\exp(R({\mathbf{x}}_1)/\beta)}{{\mathcal{Z}}({\mathbf{x}}_t)} \log \frac{p_{1|t}^{R}({\mathbf{x}}_1 | {\mathbf{x}}_t)}{p^{\theta}_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)}
\tag{58}
\end{align}$$

The complete algorithm is detailed in Alg. 3.

**Connection to Reinforcement Learning**  An interesting connection emerges when we set $h_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_1^{\theta}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ and use $\mathbb{D}_{}\left(p \, \|\, q\right) \coloneqq \mathbb{D}_{\texttt{KL}}^{}\left(q \, \|\, p\right)$ as the reverse KL divergence. The $\mathcal{L}_{\texttt{distrib}}$ objective then takes the form of a traditional RL objective:

$$\begin{align}
&\mathbb{D}_{}\left(p^R_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) = \mathbb{D}_{\texttt{KL}}^{}\left(p^{\theta}_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^R_{1|t}(\cdot | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) \tag{59}\\
&= \mathbb{E}_{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \log \frac{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \tag{60}\\
&= \mathbb{E}_{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} \log \frac{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{p^{\text{pre}}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x_1^i, {\mathbf{x}}_1^{\neq i})/\beta)} + C \tag{61}\\
&= \mathbb{D}_{\texttt{KL}}^{}\left(p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \, \|\, p^{\text{pre}}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)\right) - \frac{1}{\beta} \mathbb{E}_{p^{\theta}_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)} R(x_1^i, {\mathbf{x}}_1^{\neq i}) + C
\tag{62}
\end{align}$$

This formulation closely resembles the standard RLHF objective, highlighting the theoretical connections between our approach and traditional reinforcement learning methods.

For practical implementation, we employ $h_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t) = p_1^{\text{pre}}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ as the proposal distribution. Since the new model $p_1$ follows a product distribution, its support must necessarily be contained within the support of $p_1^{\text{pre}}$.

**Algoritmo 2.** Reward-Guided Post-Training with ${\mathcal{N}}^1$

**Require:** Pre-trained model $p_{1|t}^{\text{pre}}$, proposal distribution $h$, reward function $R$, temperature $\beta$

**Require:** Model parameters $\theta$, learning rate $\eta$, sequence length $L$

Sample diffusion time $t \sim \omega(t)$ *// Sample diffusion time and generate noisy sequence*

Sample clean sequence ${\mathbf{x}}_1 \sim h(\cdot|{\mathbf{x}}_t)$

Generate noisy sequence ${\mathbf{x}}_t \sim p(\cdot|{\mathbf{x}}_1)$

**for** $i = 1$ **to** $L$ **do**

 *// Compute reward-modulated target distribution*

 $p^R_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \gets \frac{p_{1|t}^{\text{pre}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x_1^i, {\mathbf{x}}_1^{\neq i})/\beta)}{\sum_{x'} p_{1|t}^{\text{pre}}(x' | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) \exp(R(x', {\mathbf{x}}_1^{\neq i})/\beta)}$

**end for**

$\mathcal{L} \gets \mathcal{L}_{\texttt{distrib}}(\theta; {\mathcal{N}}^1, {\mathcal{D}}, h)$ *// Compute loss and update parameters*

$\theta \gets \theta - \eta \nabla_{\theta} \mathcal{L}$ *// Gradient descent step*

**Algoritmo 3.** Reward-Guided Training with ${\mathcal{N}}^{\text{full}}$

**Require:** Pre-trained model $p_{1|t}^{\text{pre}}$, proposal distribution $h$, reward function $R$, temperature $\beta$

**Require:** Model parameters $\theta$, learning rate $\eta$

$t \sim \omega(t)$ *// Sample diffusion time*

${\mathbf{x}}_t \sim p({\mathbf{x}}_t)$ *// Sample noise*

Sample mini-batch $\{{\mathbf{x}}_{1,b}\}_{b=1}^B \sim h({\mathbf{x}}_1|{\mathbf{x}}_t)$ *// Draw samples from proposal*

${\mathcal{Z}}\gets \sum_{b=1}^B \exp(R({\mathbf{x}}_{1,b})/\beta)$ *// Compute normalization*

$w_b \gets \exp(R({\mathbf{x}}_{1,b})/\beta)/{\mathcal{Z}}$ for $b=1,\ldots,B$ *// Importance weights*

${\mathcal{L}}\gets \sum_{b=1}^B w_b \log \frac{p_{1|t}^{R}({\mathbf{x}}_{1,b} | {\mathbf{x}}_t)}{p_{1|t}^{\theta}({\mathbf{x}}_{1,b} | {\mathbf{x}}_t)}$ *// Weighted objective*

$\theta \gets \theta - \eta \nabla_{\theta} {\mathcal{L}}$ *// Gradient update*

#### F.2 Experimental Details and Results

**Synthetic Experiments**  To assess the effectiveness of our reward function tuning methodology, we conducted experiments using a synthetic dataset. This dataset is structured as a 2D discrete grid, specifically a $128 \times 128$ grid. Initially, we pre-train a discrete diffusion model, denoted as $p^{\text{pre}}$, on this grid using the $\mathcal{L}_{\texttt{distrib}}$ objective with a uniform source distribution. Subsequently, we define a reward function $R$ designed to eliminate modes located in the right half of the grid. Concretely, we assign $R(x) = 0$ for all points $x$ in the left half, and $R(x) = -10^5$ for those in the right half. Following this setup, we fine-tune the model using the $\mathcal{L}_{\texttt{distrib}}$ objective with ${\mathcal{N}}^{\text{full}}$, adhering to the procedure detailed in Alg. 3.

The results of this process are illustrated in Figure 5, which displays the intermediate samples generated by the model both before and after fine-tuning. Initially, during the pre-training phase, the model successfully captures all modes present in the data distribution. However, after applying reward-guided fine-tuning, the model effectively suppresses the modes in the right half of the grid, resulting in final samples that exclusively generate the left half of the grid.

**Toxicity Mitigation**  A critical challenge in deploying language models is effectively controlling and mitigating toxic content in their outputs. Although toxic generations occur relatively infrequently, their potential negative impact on users and downstream applications makes this an essential area of research (Singhal et al., 2025). Even a small proportion of toxic outputs can significantly undermine the safety, reliability, and trustworthiness of language models in real-world scenarios.

Our experimental methodology builds upon recent advances in controlled text generation (Zhao et al., 2024a; Rector-Brooks et al., 2024; Singhal et al., 2025). To ensure reproducibility, we conduct our experiments using a standardized story-beginning prompt: "Once upon a time, there was a". The foundation of our experimental framework is a pre-trained diffusion model developed in Sec. 4.1, which implements $\mathcal{L}_{\texttt{distrib}}$ with absorbing discrete diffusion. To further enhance the model’s capabilities and robustness, we perform comprehensive fine-tuning on the Tinystories dataset (Eldan & Li, 2023). This fine-tuning process utilizes the Adam optimizer with ($\beta_1 = 0.9$, $\beta_2 = 0.95$) and a learning rate of $1 \times 10^{-4}$, continuing for 100,000 training steps.

For measuring and controlling toxicity, we implement a sophisticated reward function based on a pre-trained RoBERTa classifier (Logacheva et al., 2022). During our evaluation phase, we employ this classifier as our primary metric for assessing content safety, with outputs scored on a continuous scale from 0 (completely non-toxic) to 1 (highly toxic). This granular scoring system allows for precise measurement of our mitigation strategies’ effectiveness.

The results of our comprehensive evaluation are presented in Fig. 3, where we analyze two critical metrics: the toxicity score and the generative perplexity of the samples. To assess the quality and coherence of the generated text, we measure perplexity using GPT-2 Large (Radford et al., 2019) as an independent evaluator.

We fine-tune the model using the $\mathcal{L}_{\texttt{distrib}}$ objective with ${\mathcal{N}}^{\text{full}}$, following the procedure outlined in Alg. 3. To investigate the impact of sampling density, we conduct experiments with varying numbers of Monte Carlo samples $N \in \{2, 4, 8, 16\}$ for estimating the importance weights, with results displayed in Fig. 3. For comparative analysis, we include benchmark results from the pre-trained MDLM (Sahoo et al., 2024) model using Best-of-N sampling with $N \in \{4,8\}$, as reported in (Singhal et al., 2025).

Our experimental results demonstrate several key findings. First, our approach exhibits superior scaling properties with respect to the number of Monte Carlo samples used for importance weight estimation. Second, our fine-tuning methodology achieves more effective toxicity mitigation compared to the pre-trained MDLM model, even when the latter employs Best-of-N sampling techniques. Notably, since our approach is based on fine-tuning rather than inference-time scaling, it eliminates the need for multiple reward function evaluations during inference, resulting in reduced computational overhead and improved efficiency in practical applications.

### G `TCSM` Post-training with Preference Optimization

#### G.1 Detailed Algorithm

**Problem Setting**  We introduce a methodology for fine-tuning pre-trained diffusion models using pairwise preference data, denoted as $\{({\mathbf{q}}, {\mathbf{x}}^w_1, {\mathbf{x}}^l_1)\}$. In this formulation, ${\mathbf{q}}$ represents a query or instruction, while ${\mathbf{x}}^w_1$ and ${\mathbf{x}}^l_1$ represent the preferred (winning) and non-preferred (losing) responses, respectively.

The underlying preferences are assumed to emerge from a latent reward model that is not directly observable. Among various approaches for modeling such preferences, we adopt the widely-recognized Bradley-Terry (BT) model (Bradley & Terry, 1952). This model provides an elegant framework for capturing human preference distributions. Specifically, the BT model expresses the probability of one response being preferred over another as:

$$\begin{equation}
p^*({\mathbf{x}}^w_1 \succ {\mathbf{x}}^l_1 | {\mathbf{q}}) = \frac{\exp(R^*({\mathbf{q}}, {\mathbf{x}}^w_1))}{\exp(R^*({\mathbf{q}}, {\mathbf{x}}^w_1)) + \exp(R^*({\mathbf{q}}, {\mathbf{x}}^l_1))}
\tag{63}
\end{equation}$$

where $R^*({\mathbf{q}}, {\mathbf{x}})$ represents the underlying reward function that quantifies the quality of response ${\mathbf{x}}$ given query ${\mathbf{q}}$.

Building on this foundation, we define our target distribution to emphasize preferred responses. This distribution can be formally expressed as:

$$\begin{equation}
p_{\rm{target}}({\mathbf{x}}_1 | {\mathbf{q}}) \coloneqq p_1({\mathbf{x}}_1^w | {\mathbf{q}}) \coloneq p_1({\mathbf{x}}_1 \; \text{is winner} | {\mathbf{q}}) = p_1({\mathbf{x}}_1 | {\mathbf{q}}) \sum_{{\mathbf{y}}_1} p_1({\mathbf{y}}_1 | {\mathbf{q}}) p^*({\mathbf{x}}_1 \succ {\mathbf{y}}_1 | {\mathbf{q}}), 
\tag{64}
\end{equation}$$

For practical implementation, we leverage a pre-trained diffusion model $p_{1|t}^{\text{pre}}({\mathbf{x}}_1 | {\mathbf{q}})$ as our reference distribution, which serves as the starting point for our fine-tuning process.

Based on the `TCSM` with density ratio estimation approach in Sec. 5.1, we learn a new diffusion model $p_{1|t}^{\theta}$ relative to the pre-trained reference. The detailed algorithm is shown in Alg. 4, where we use BCE loss to estimate the density ratio as an example.

**Algoritmo 4.** Preference Optimization with `TCSM` using BCE loss

**Require:** Pre-trained diffusion model $p_{1|t}^{\text{pre}}$

**Require:** Preference dataset $\mathcal{D} = \{({\mathbf{c}}, {\mathbf{x}}^w, {\mathbf{x}}^l)\}$

**Require:** Model parameters $\theta$, learning rate $\eta$, time distribution $\omega(t)$, coefficient $\beta$

**for** each training iteration **do**

 $t \sim \omega(t)$ *// Sample diffusion time*

 $({\mathbf{c}}, {\mathbf{x}}^w, {\mathbf{x}}^l) \sim \mathcal{D}$ *// Sample preference triplet*

 ${\mathbf{x}}_t^w \sim p_{t|1}(\cdot | {\mathbf{x}}_1^w)$ *// Sample noisy sequence for preferred response*

 ${\mathbf{x}}_t^l \sim p_{t|1}(\cdot | {\mathbf{x}}_1^l)$ *// Sample noisy sequence for non-preferred response*

 *// Compute density ratios for preferred and non-preferred responses*

 $r_{1|t}^{w}({\mathbf{c}}) \gets \frac{p_{1|t}^{\theta}({\mathbf{x}}^w | {\mathbf{c}})}{\beta p_{1|t}^{\text{pre}}({\mathbf{x}}^w | {\mathbf{c}})}$

 $r_{1|t}^{l}({\mathbf{c}}) \gets \frac{p_{1|t}^{\theta}({\mathbf{x}}^l | {\mathbf{c}})}{\beta p_{1|t}^{\text{pre}}({\mathbf{x}}^l | {\mathbf{c}})}$

 *// Compute loss*

 $\mathcal{L} \gets -\log \frac{r_{1|t}^{w}({\mathbf{c}})}{1 + r_{1|t}^{w}({\mathbf{c}})} - \log \frac{1}{1 + r_{1|t}^{l}({\mathbf{c}})}$

 $\theta \gets \theta - \eta \nabla_{\theta} \mathcal{L}$ *// Update model parameters*

**end for**

#### G.2 Experimental Details and Results

To evaluate the effectiveness of preference optimization, we employed the IMDB-sentiment dataset (Maas et al., 2011) as our primary evaluation benchmark, with the SiEBERT model (Hartmann et al., 2023) serving as our reward function. For training data, we utilized a carefully curated preference dataset constructed in prior work (Rafailov et al., 2023; Wang et al., 2023). As our foundation model, we used the pre-trained model from Sec. 4.1, which had been extensively trained on the OpenWebText dataset.

The fine-tuning process implemented our density ratio estimation framework, as detailed in Sec. 5.1, with Binary Cross-Entropy (BCE) loss serving as our optimization objective. We adopted parameterization strategy (i) from Sec. 5.1, which defines the density ratio as:

$$\begin{align}
r_{1|t}^{\phi \coloneqq \theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p_{1|t}^{\theta}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}{\beta p_{1|t}^{\text{ref}}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)}
\tag{65}
\end{align}$$

Here, the coefficient $\beta$ plays a crucial role in balancing two competing objectives: maximizing preference reward optimization while maintaining fidelity to the original pre-trained model. The complete training procedure is outlined in Alg. 4.

Our training protocol consisted of 10 full epochs with a batch size of 256. We employed the Adam optimizer with a learning rate of $1 \times 10^{-5}$ and weight decay of $1 \times 10^{-5}$. To ensure stable training, we implemented a linear learning rate warmup for the first 10% of training steps, with momentum parameters $\beta_1 = 0.9$ and $\beta_2 = 0.95$. The noise schedule remained consistent with that of the pre-trained model to maintain continuity in the diffusion process.

To thoroughly investigate the effects of preference optimization, we conducted experiments across a range of $\beta$ values: $\{0.1, 0.5, 1, 5\}$. Our evaluation focused on two key metrics: the mean reward achieved by the fine-tuned model and the entropy of generated samples. As shown in Fig. 2, we observed that models with stronger preference optimization (higher $\beta$ values) achieved both higher mean rewards and lower sample entropy. This suggests that our approach improves alignment with desired preferences but also leads to less diverse generation of preferred samples.

### H `TCSM` Post-training with AR $\to$ Diffusion Distillation

**Problem setting**  In this case, we assume we have a pre-trained autoregressive model $p_1^{\texttt{AR}}({\mathbf{x}}_1)$ trained on the target distribution $p_1({\mathbf{x}}_1)$, and we show that we can use `TCSM` to distill it to a diffusion model $p_{1}^{\theta}({\mathbf{x}}_1)$. Note that this deviates from the regular diffusion models setting, that we have the knowledge of the target distribution $p_1({\mathbf{x}}_1) \approx p^{\texttt{AR}}({\mathbf{x}}_1)$, and we can use it as a teacher model. In this section, we set the target distribution to be the AR teacher model distributoin $p_1({\mathbf{x}}_1) \coloneqq p_1^{\texttt{AR}}({\mathbf{x}}_1)$. And akin to classical knowledge distillation, we are interested in how to distill the knowledge from the AR teacher model to the diffusion student model.

**`TCSM` objectives for distillation**  We show that our `TCSM` objectives can naturally integrate the knowledge of the AR teacher model into the training objective.

We have

$$\begin{align}
p_{1|t}({\mathbf{x}}_1| {\mathbf{x}}_t) = \frac{p_{1}^{\texttt{AR}}({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)}{\sum_{{\mathbf{x}}_1} p_{1}^{\texttt{AR}}({\mathbf{x}}_1) p_{t|1}({\mathbf{x}}_t | {\mathbf{x}}_1)}.
\tag{66}
\end{align}$$

We can also use $p^{\texttt{AR}}_1({\mathbf{x}}_1)$ to estimate

$$\begin{align}
p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t) = \frac{p^{\texttt{AR}}_1(x_1^i, {\mathbf{x}}_1^{\neq i}) p_{t|1}({\mathbf{x}}_t | x_1^i, {\mathbf{x}}_1^{\neq i})}{\sum_{y_1^i} p^{\texttt{AR}}_1(y_1^i, {\mathbf{x}}_1^{\neq i}) p_{t|1}({\mathbf{x}}_t | y_1^i, {\mathbf{x}}_1^{\neq i})}.
\tag{67}.
\end{align}$$

Both score-based and distribution-based `TCSM` objectives can be used to distill the AR teacher model to the diffusion student model, we use the distribution-based `TCSM` objective in our experiments and assume it is the default setting in following discussions.

**Efficient estimation of distillation target**  To optimize the `TCSM` objective, we need to compute the distillation target $p^{\texttt{AR}}_1({\mathbf{x}}_1)$. Naively, this requires $(V - 1) \times L + 1$ likelihood evaluations of the teacher autoregressive model for each sequence ${\mathbf{y}}\in \mathcal{N}^1({\mathbf{x}})$. Even though that the likelihood evaluation can be done in parallel for the autoregressive model, this procedure is still computationally prohibitive. To address this challenge, we introduce two approaches to efficiently estimate the target concrete score, *Top-$K$* estimation and *First-order Taylor* estimation.

Top-$K$ approximation Our empirical analysis reveals that distribution $p_{1|t}(x_1^i | {\mathbf{x}}_1^{\neq i}, {\mathbf{x}}_t)$ are naturally sparse. As illustrated in Fig. 6, tokens with high density ratios closely resemble the one-hot encoding of original tokens in the simplex space, but enriched with distributional information. This observation motivates approximating the score vector with only the top-$K$ items, treating the rest as zero, for efficient computation. We leverage this property to propose an efficient top-$K$ approximation that reduces computational complexity from $O(VL)$ to $O(KL)$ by considering only the $K$ most probable tokens at each position. This approximation can be efficiently implemented using batched forward passes and proves effective even with $K \leq 128$ - for detailed implementation and the complete algorithm, we refer readers to Alg. 5 in the appendix.

First-order Taylor approximation We leverage the fact that autoregressive language models, despite operating on discrete tokens, are differentiable functions that can be approximated using Taylor expansion. For sequences that differ by only one position, we can efficiently estimate the likelihood ratio using first-order Taylor approximation: $\log p_{1|t}(y_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t) \approx \log{p_{1|t}(x_1^i, {\mathbf{x}}_1^{\neq i} | {\mathbf{x}}_t)} + \nabla_{{\mathbf{e}}_{{\mathbf{x}}_1}} \log p_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)^\top ({\mathbf{e}}_{{\mathbf{y}}_1} - {\mathbf{e}}_{{\mathbf{x}}_1})$. This gradient-based estimation requires just one forward and backward pass through the teacher model; for detailed derivations and implementation, please refer to Alg. 7.

**Figura 6.** Visualization of the concrete score for sequence "I traveled to South Carolina last summer.". The x-axis represents the position in the sequence, and the y-axis represents the log-probability ratio. The red line represents the original token, and the blue lines represent the top-K tokens with the highest log-probability ratios. The concrete score is highly sparse, with most of the probability mass concentrated on a few tokens.

**Algoritmo 5.** Top-K Estimation

**procedure** $\mathsf{tcs\_estimate}$(${\mathbf{x}}_0, \mathsf{teacher\_model}, L, V, K, \mathsf{tcs}$)

 *// ${\mathbf{x}}_0$: Input tokens; $L$: Sequence length; $V$: Vocabulary size; $K$: Top-$K$ tokens to select; $\mathsf{tcs}$: list*

 $\mathsf{logits} \gets \mathsf{teacher\_model}({\mathbf{x}}_0) \in \mathbb{R}^{V \times L}; \mathsf{original\_log\_prob} \gets \mathsf{teacher\_model\_log\_prob}({\mathbf{x}}_0)$

 **for** $l = 1$ to $L$ **do**

 Get top-$K$ tokens: $\mathsf{top\_tokens} \gets \mathsf{TopK}(\mathsf{logits}[:, l], K)$

 If ${\mathbf{x}}_0[l] \notin \mathsf{top\_tokens}$, add it to $\mathsf{top\_tokens}$

 Construct a batch of new sequences $\widehat{{\mathbf{x}}}_0 \gets [{\mathbf{x}}_0^{<l}, \mathsf{top\_tokens}, {\mathbf{x}}_0^{>l}]$

 Compute log probability of sequences $\mathsf{log\_prob}$ from $\mathsf{new\_logits} \gets \mathsf{teacher\_model}(\widehat{{\mathbf{x}}}_0)$

 Compute log-density ratio: $\mathsf{log\_density\_ratio} \gets \mathsf{log\_prob} - \mathsf{orig\_log\_prob}$

 Append log-density ratio to list: $\mathsf{tcs} \gets \mathsf{tcs} + \mathsf{log\_density\_ratio}$

 **end for**

 **return** $\mathsf{tcs}$

**end procedure**

**Algoritmo 6.** Top-K with N-Gram Estimation

**procedure** $\mathsf{tcs\_estimate}$(${\mathbf{x}}_1, \mathsf{teacher\_model}, \mathsf{ngram\_model}, L, V, K, \mathsf{tcs}$)

 *// ${\mathbf{x}}_1$: Input tokens; $L$: Sequence length; $V$: Vocabulary size; $K$: Top-$K$ tokens to select; $\mathsf{tcs}$: list*

 $\mathsf{logits} \gets \mathsf{teacher\_model}({\mathbf{x}}_1) \in \mathbb{R}^{V \times L}; \mathsf{original\_log\_prob} \gets \mathsf{teacher\_model\_log\_prob}({\mathbf{x}}_1)$

 **for** $l = 1$ to $L$ **do**

 Get top-$K$ tokens: $\mathsf{top\_tokens} \gets \mathsf{TopK}(\mathsf{logits}[:, l], K)$

 Get N-Gram score for all tokens: $\mathsf{n\text{-}gram\_scores}  \gets \mathsf{ngram\_model}([\mathbf{x}_1^{l+1}, \dots, \mathbf{x}_1^{l+N-1}])$

 Add another top-$K$ tokens: $\mathsf{top\_tokens} \gets \mathsf{top\_tokens} + \mathsf{TopK}(\mathsf{n\text{-}gram\_scores}, K)$

 If ${\mathbf{x}}_1[l] \notin \mathsf{top\_tokens}$, add it to $\mathsf{top\_tokens}$

 Construct a batch of new sequences $\widehat{{\mathbf{x}}}_1 \gets [{\mathbf{x}}_1^{<l}, \mathsf{top\_tokens}, {\mathbf{x}}_1^{>l}]$

 Compute log probability of sequences $\mathsf{log\_prob}$ from $\mathsf{new\_logits} \gets \mathsf{teacher\_model}(\widehat{{\mathbf{x}}}_1)$

 Compute log-density ratio: $\mathsf{log\_density\_ratio} \gets \mathsf{log\_prob} - \mathsf{orig\_log\_prob}$

 Append log-density ratio to list: $\mathsf{tcs} \gets \mathsf{tcs} + \mathsf{log\_density\_ratio}$

 **end for**

 **return** $\mathsf{tcs}$

**end procedure**

**Algoritmo 7.** Concrete Score Estimation with first-order Taylor approximation

**procedure** $\mathsf{tcs\_estimate}$($\mathsf{teacher\_model}, \mathsf{tokens}, V, \tau$)

 *// $\mathsf{tokens}$: Input tokens of shape $(B,L)$; $V$: Vocabulary size; $\tau$: Temperature*

 ${\mathbf{x}}_1 \gets \mathsf{one\_hot}(\mathsf{tokens}, V)$ *// Convert to one-hot vectors*

 Enable gradient computation for ${\mathbf{x}}_1$

 $\mathsf{logits} \gets \mathsf{teacher\_model}({\mathbf{x}}_1)$

 $\mathsf{log\_prob} \gets \mathsf{log\_softmax}(\mathsf{logits})$

 $\mathsf{log\_prob} \gets \sum({\mathbf{x}}_1[:, 1:, :] \cdot \mathsf{log\_prob}[:, :-1, :])$

 Compute gradient: $\mathsf{grad\_log\_prob} \gets \nabla_{{\mathbf{x}}_1}\mathsf{log\_prob}$

 *// Compute log-density ratios*

 $\mathsf{log\_prob\_ratio} \gets \mathsf{grad\_log\_prob} - \sum_{\text{dim}=-1}({\mathbf{x}}_1 \cdot \mathsf{grad\_log\_prob})$

 Scale by temperature: $\mathsf{log\_prob\_ratio} \gets \mathsf{log\_prob\_ratio} / \tau$

 $\mathsf{prob\_ratio} \gets \exp(\mathsf{log\_prob\_ratio})$

 **return** $\mathsf{prob\_ratio}$

**end procedure**

**Experimental**  To validate our distillation approach, we conducted comprehensive experiments focusing on language modeling capabilities using the OpenWebText dataset. Our experimental setup involved two key components: a teacher model and a student model. For the teacher, we pre-trained a transformer-based autoregressive model following the architectural configurations described in (Sahoo et al., 2024). As our student model, we employed an absorbing discrete diffusion model.

The training process utilized our Top-K estimation strategy with $K=128$, training the student model from scratch. To assess performance, we tracked the validation negative log-likelihood (NLL) loss on the OpenWebText dataset, which we visualize in Figure Fig. 4. The empirical results demonstrate two significant findings: First, our distillation approach substantially accelerates the student model’s learning trajectory compared to standard training. Second, and perhaps more importantly, models trained with our distillation loss consistently achieve lower perplexity scores than baseline approaches throughout the entire training process, indicating improved model quality.

### I Connection to Continuous Target Score Matching

In this section, we elaborate on the relationship between the proposed Target Concrete Score Matching (`TCSM`) framework for discrete data and the established Target Score Matching (TSM) objective (Bortoli et al., 2024) used in continuous diffusion models. We first briefly review TSM in the context of language modeling via continuous diffusion and then demonstrate how `TCSM` can be viewed as its discrete analogue under certain approximations.

Continuous diffusion models for language often operate in a continuous embedding space. Let ${\mathbf{x}}_1 = [x_1^1, \dots, x_1^L]$ be a discrete sequence from the vocabulary $\mathcal{X} = \{1, \dots, V\}$. Let $\mathbf{E} \in \mathbb{R}^{d \times V}$ be a word embedding matrix, where $d$ is the embedding dimension. The one-hot vector for token $k$ is ${\mathbf{e}}_k \in \{0, 1\}^V$. The embedding for token $x_1^l$ is $\mathbf{E}^\top {\mathbf{e}}_{x_1^l}$. The forward noising process typically acts independently on these embeddings:

$$\begin{equation}
    q_{t|1}({\mathbf{z}}_t | {\mathbf{x}}_1) = \prod_{l=1}^L q_{t|1}({\mathbf{z}}_t^l | x_1^l) = \prod_{l=1}^L \mathcal{N}({\mathbf{z}}_t^l; \alpha_t \mathbf{E}^\top {\mathbf{e}}_{x_1^l}, \sigma_t^2 \mathbf{I}_d),
\tag{68}
\end{equation}$$

where $({\mathbf{z}}_t^l)_{l=1}^L$ forms the sequence of noisy embeddings ${\mathbf{z}}_t \in \mathbb{R}^{L \times d}$, and $\alpha_t, \sigma_t$ are schedule parameters. The goal is to learn the score function $\nabla_{{\mathbf{z}}_t} \log q_t({\mathbf{z}}_t)$ of the marginal distribution $q_t({\mathbf{z}}_t) = \int q_{t|1}({\mathbf{z}}_t | {\mathbf{x}}_1) q_1({\mathbf{x}}_1) d{\mathbf{x}}_1$.

Target Score Matching (TSM) provides an objective when the score of the clean data distribution, $\nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1)$ (where ${\mathbf{z}}_1$ represents the clean embeddings and $p_1$ is a density over them), is known or can be estimated. The following identity connects the noisy score to the clean score:

**Lemma 4** (Target Score Matching Identity, adapted from (Bortoli et al., 2024)). *Let $q_{t|1}({\mathbf{z}}_t | {\mathbf{z}}_1) = \mathcal{N}({\mathbf{z}}_t; \alpha_t {\mathbf{z}}_1, \sigma_t^2 \mathbf{I})$ define the forward process conditioned on clean continuous data ${\mathbf{z}}_1$, and let $p_1({\mathbf{z}}_1)$ be a differentiable distribution over ${\mathbf{z}}_1$. Then, the score of the noisy marginal $q_t({\mathbf{z}}_t) = \int q_{t|1}({\mathbf{z}}_t | {\mathbf{z}}_1) p_1({\mathbf{z}}_1) d{\mathbf{z}}_1$ is given by:*

$$\begin{equation}
        \nabla_{{\mathbf{z}}_t} \log q_t({\mathbf{z}}_t) = \frac{1}{\alpha_t} \mathbb{E}_{q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)} \left[ \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1) \right],
    \tag{69}
\end{equation}$$

*where $q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)$ is the posterior distribution.*

*Proof.* The proof follows standard arguments, e.g., in Bortoli et al. (2024), adapted for the scaling factor $\alpha_t$. Using the property $\nabla_{{\mathbf{z}}_1} \log q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1) = -\alpha_t \nabla_{{\mathbf{z}}_t}\log q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1)$ and Bayes’ rule $q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1) = q_{1|t}({\mathbf{z}}_1|{\mathbf{z}}_t) q_t({\mathbf{z}}_t) / p_1({\mathbf{z}}_1)$, we take gradients w.r.t. ${\mathbf{z}}_1$: $\nabla_{{\mathbf{z}}_1}\log q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1) = \nabla_{{\mathbf{z}}_1}\log q_{1|t}({\mathbf{z}}_1|{\mathbf{z}}_t) - \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1)$. Combining these yields $\nabla_{{\mathbf{z}}_t}\log q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1) = -\frac{1}{\alpha_t} (\nabla_{{\mathbf{z}}_1}\log q_{1|t}({\mathbf{z}}_1|{\mathbf{z}}_t) - \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1))$. Finally, taking the expectation w.r.t. $q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)$: $\nabla_{{\mathbf{z}}_t}\log q_t({\mathbf{z}}_t) = \mathbb{E}_{q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)}[\nabla_{{\mathbf{z}}_t}\log q_{t|1}({\mathbf{z}}_t|{\mathbf{z}}_1)] = -\frac{1}{\alpha_t} \mathbb{E}_{q_{1|t}}[\nabla_{{\mathbf{z}}_1}\log q_{1|t}] + \frac{1}{\alpha_t} \mathbb{E}_{q_{1|t}}[\nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1)]$. Since $\mathbb{E}_{q_{1|t}}[\nabla_{{\mathbf{z}}_1}\log q_{1|t}] = \int \nabla_{{\mathbf{z}}_1} q_{1|t}({\mathbf{z}}_1|{\mathbf{z}}_t) d{\mathbf{z}}_1 = 0$ (assuming boundary conditions), the identity holds. ◻

Using Lemma I.1, a score network $\mathbf{s}_\theta ({\mathbf{z}}_t, t)$ can be trained by minimizing the TSM loss:

$$\begin{equation}
    \mathcal{L}_{\mathrm{TSM}}(\theta) =  \mathbb{E}_{t \sim U(0,1)} \mathbb{E}_{p_1 ({\mathbf{z}}_1) q_{t|1}({\mathbf{z}}_t | {\mathbf{z}}_1)} \left\lVert \mathbf{s}_\theta ({\mathbf{z}}_t, t) - \frac{1}{\alpha_t} \nabla_{{\mathbf{z}}_1}\log p_1({\mathbf{z}}_1) \right\rVert_2^2.
\tag{70}
\end{equation}$$

Alternatively, using the mean prediction parameterization ${\boldsymbol{\mu}}_\theta ({\mathbf{z}}_t, t) \approx \mathbb{E}_{q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)}[{\mathbf{z}}_1]$, and Tweedie’s formula $\mathbb{E}_{q_{1|t}({\mathbf{z}}_1 | {\mathbf{z}}_t)}[{\mathbf{z}}_1] = \frac{1}{\alpha_t} (\sigma_t^2 \nabla_{{\mathbf{z}}_t}\log q_t({\mathbf{z}}_t) + {\mathbf{z}}_t)$, the TSM objective becomes equivalent to minimizing (up to scaling by $\lambda_t = \alpha_t^2/\sigma_t^2$):

$$\begin{equation}
 \tag{71}
     \mathcal{L}_{\mathrm{TSM}}^{{\boldsymbol{\mu}}}(\theta) = \mathbb{E}_{t \sim U(0,1)} \mathbb{E}_{p_1 ({\mathbf{z}}_1) q_{t|1}({\mathbf{z}}_t | {\mathbf{z}}_1)} \left\lVert {\boldsymbol{\mu}}_\theta ({\mathbf{z}}_t, t) - \left( \frac{\sigma_t^2}{\alpha_t} \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1) + \frac{1}{\alpha_t} {\mathbf{z}}_t \right) \right\rVert_2^2.
\end{equation}$$

Note: The exact form depends slightly on conventions; here we target a scaled version of the clean score plus noise term. Let $\mathbf{T}({\mathbf{z}}_1, {\mathbf{z}}_t, t) \coloneqq \frac{\sigma_t^2}{\alpha_t} \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1) + \frac{1}{\alpha_t} {\mathbf{z}}_t$ be the target for the mean predictor.

Now, let’s connect this to the discrete `TCSM` objective. Consider the log-probability ratio (concrete score component) for the posterior distribution $q_{1|t}({\mathbf{x}}_1 | {\mathbf{z}}_t)$ in the continuous setting, where $\hat{{\mathbf{x}}}_1$ differs from ${\mathbf{x}}_1$ only at position $i$ (i.e., $\hat{x}_1^i = j \neq x_1^i$, and $\hat{x}_1^l = x_1^l$ for $l \neq i$):

$$\begin{equation}
    \log \frac{q_{1|t}({\hat{{\mathbf{x}}}_1} | {\mathbf{z}}_t)}{q_{1|t}({{\mathbf{x}}_1} | {\mathbf{z}}_t)} = \log \frac{q_1(\hat{{\mathbf{x}}}_1)}{q_1({\mathbf{x}}_1)} + \log \frac{q_{t|1}({\mathbf{z}}_t | \hat{{\mathbf{x}}}_1)}{q_{t|1}({\mathbf{z}}_t | {\mathbf{x}}_1)}.
\tag{72}
\end{equation}$$

The second term simplifies due to the product structure of $q_{t|1}$:

$$\begin{align}
    \log \frac{q_{t|1}({\mathbf{z}}_t | \hat{{\mathbf{x}}}_1)}{q_{t|1}({\mathbf{z}}_t | {\mathbf{x}}_1)} &= \log \frac{q_{t|1}({\mathbf{z}}_t^i | \hat{x}_1^i)}{q_{t|1}({\mathbf{z}}_t^i | x_1^i)} \tag{73}\\
    &\propto -\frac{\| {\mathbf{z}}_t^i - \alpha_t \mathbf{E}^\top {\mathbf{e}}_{\hat{x}_1^i} \|^2}{2\sigma_t^2} + \frac{\| {\mathbf{z}}_t^i - \alpha_t \mathbf{E}^\top {\mathbf{e}}_{x_1^i} \|^2}{2\sigma_t^2} \tag{74}\\
    &= \frac{\alpha_t}{\sigma_t^2} \langle {\mathbf{z}}_t^i, \mathbf{E}^\top ({\mathbf{e}}_{\hat{x}_1^i} - {\mathbf{e}}_{x_1^i}) \rangle - \frac{\alpha_t^2}{2\sigma_t^2} \left( \| \mathbf{E}^\top {\mathbf{e}}_{\hat{x}_1^i} \|^2 - \| \mathbf{E}^\top {\mathbf{e}}_{x_1^i} \|^2 \right). \tag{75}
\end{align}$$

Let’s assume embeddings have similar norms, making the last term negligible, or absorb it into the definition.

For the first term, $\log \frac{q_1(\hat{{\mathbf{x}}}_1)}{q_1({\mathbf{x}}_1)}$, we use a first-order Taylor approximation in the continuous embedding space ${\mathbf{z}}_1 = [\mathbf{E}^\top {\mathbf{e}}_{x_1^1}, \dots, \mathbf{E}^\top {\mathbf{e}}_{x_1^L}]$ corresponding to ${\mathbf{x}}_1$. Let $p_1({\mathbf{z}}_1)$ be the density over these embeddings. Then:

$$\begin{align}
    \log \frac{p_1({\mathbf{z}}_{\hat{{\mathbf{x}}}_1})}{p_1({\mathbf{z}}_{{\mathbf{x}}_1})} &\approx \log p_1({\mathbf{z}}_{{\mathbf{x}}_1}) + \langle \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1), {\mathbf{z}}_{\hat{{\mathbf{x}}}_1} - {\mathbf{z}}_{{\mathbf{x}}_1} \rangle - \log p_1({\mathbf{z}}_{{\mathbf{x}}_1}) \tag{76}\\
    &= \langle \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1), {\mathbf{z}}_{\hat{{\mathbf{x}}}_1} - {\mathbf{z}}_{{\mathbf{x}}_1} \rangle \tag{77}\\
    &= \langle (\nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1))_i, \mathbf{E}^\top ({\mathbf{e}}_{\hat{x}_1^i} - {\mathbf{e}}_{x_1^i}) \rangle, \tag{78}
\end{align}$$

where $(\cdot)_i$ denotes the gradient block corresponding to the $i$-th position embedding.

Combining Eq. (75) (simplified) and Eq. (78), the target concrete score is approximately:

$$\begin{align}
    {\mathbf{r}}_{q_{1|t}}({\mathbf{x}}_1 | {\mathbf{z}}_t)_{i,j} &\coloneqq \log \frac{q_{1|t}({{\mathbf{x}}_1^{\neq i}, x_1^i \leftarrow j} | {\mathbf{z}}_t)}{q_{1|t}({{\mathbf{x}}_1} | {\mathbf{z}}_t)} \tag{79}\\
    &\approx \langle (\nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1))_i + \frac{\alpha_t}{\sigma_t^2} {\mathbf{z}}_t^i, \mathbf{E}^\top({\mathbf{e}}_{j} - {\mathbf{e}}_{x_1^i}) \rangle. \tag{80}
\end{align}$$

Now, consider the model prediction $p_\theta({\mathbf{x}}_1 | {\mathbf{z}}_t)$, often parameterized via logits ${\boldsymbol{\mu}}_\theta({\mathbf{z}}_t, t)$ such that $p_\theta(x_1^i=j | {\mathbf{z}}_t) = \mathop{\mathrm{\operatorname{softmax}}}([{\boldsymbol{\mu}}_\theta]_{:,i})_j$. The model’s concrete score is:

$$\begin{equation}
    {\mathbf{r}}_{p_\theta}({\mathbf{x}}_1 | {\mathbf{z}}_t)_{i,j} = [{\boldsymbol{\mu}}_\theta]_{j,i} - [{\boldsymbol{\mu}}_\theta]_{x_1^i, i} = \langle [{\boldsymbol{\mu}}_\theta]_{:,i}, {\mathbf{e}}_j - {\mathbf{e}}_{x_1^i} \rangle. \tag{81}
\end{equation}$$

The `TCSM` objective aims to match ${\mathbf{r}}_{p_\theta}$ to ${\mathbf{r}}_{q_{1|t}}$. The TSM objective (Eq. (71)) encourages ${\boldsymbol{\mu}}_\theta({\mathbf{z}}_t, t) \approx \mathbf{T}' \coloneqq \frac{\sigma_t^2}{\alpha_t} \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1) + \frac{1}{\alpha_t} {\mathbf{z}}_t$. If this holds, then from Eq. (81):

$$\begin{equation}
    {\mathbf{r}}_{p_\theta}({\mathbf{x}}_1 | {\mathbf{z}}_t)_{i,j} \approx \langle [\mathbf{T}']_{:,i}, {\mathbf{e}}_j - {\mathbf{e}}_{x_1^i} \rangle = \langle \left(\frac{\sigma_t^2}{\alpha_t} \nabla_{{\mathbf{z}}_1} \log p_1({\mathbf{z}}_1)\right)_i + \frac{1}{\alpha_t} {\mathbf{z}}_t^i, {\mathbf{e}}_j - {\mathbf{e}}_{x_1^i} \rangle.
\tag{82}
\end{equation}$$

Comparing this to the target approximation in Eq. (80), we see they align (up to scaling factors and potential embedding norm terms) if $\mathbf{E} = \mathbf{I}$. When $\mathbf{E} \neq \mathbf{I}$, the alignment is approximate.

In summary, under the first-order Taylor approximation for the marginal discrete probability ratio and assuming word embeddings $\mathbf{E}$ behave similarly to an identity mapping (or have negligible impact on the inner products compared to the main terms), minimizing the `TCSM` objective, which matches discrete concrete scores, serves as an approximation to minimizing the continuous TSM objective. This provides a conceptual link between the two frameworks, highlighting how `TCSM` adapts score-matching principles to the discrete domain.

### J Detailed Model Configurations

To enhance clarity and facilitate reproducibility, this section provides a comprehensive summary of the specific models, parameterizations, and training objectives used for each experimental result presented throughout the paper. Sec. tab:model_parameterizations_detailedoninputline1762 details the configuration for each key experiment, linking the reported results (identified by their table or figure number) to the underlying methodological choices, including the prior distribution (source distribution for diffusion), the structure of the denoising model $p_{1|t}^\theta$, the proposal distribution $h_{1|t}({\mathbf{x}}_1 | {\mathbf{x}}_t)$ used within the loss computation (if applicable), and the specific `TCSM` training objective function employed.

**Tabla 9.** Detailed summary of model configurations for experiments reported in the paper.

| **Model Variant / Name**<br>(Defining Section/Eq.) | **Experiment**<br>(Table/Figure) | **Prior**<br>(Source Dist.) | **Denoising Model Parameterization $p_{1\vert t}^\theta$** | **Proposal distribution $h({\mathbf{x}}_1 \vert  {\mathbf{x}}_t)$** | **Training Objective**<br>(Equation / Description) |
|:---|:---|:---|:---|:---|:---|
| *Experiments on Text8(Table 4)* |  |  |  |  |  |
| TCSM Uniform $\mathcal{L}_{\texttt{score}}$<br>(Sec. 4.2) | Table 4 | Uniform | Factorized:<br>$p_{1\vert t}^{\theta}(\mathbf{x}_1 \vert  \mathbf{x}_t) = \prod_{i=1}^L p_{1\vert t}^{\theta}(x_{1}^i \vert  \mathbf{x}_{t})$ | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{score}}$ with Gen KL<br>(Monte Carlo version: Eq. (10)) |
| TCSM Uniform $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 4.2) | Table 4 | Uniform | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Cross-Entropy: Factorized version of Eq. (9)) |
| TCSM Absorb $\mathcal{L}_{\texttt{score}}$<br>(Sec. 4.2) | Table 4 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{score}}$ with Gen KL<br>(Monte Carlo version: Eq. (10)) |
| TCSM Absorb $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 4.2) | Table 4 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Cross-Entropy: Factorized version of Eq. (9)) |
| TCSM Absorb $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 5.1) | Table 4 | Mask (Absorbing) | Density Ratio (Strategy ii):<br>$p_{1\vert t}^{\theta}(\mathbf{x}_1 \vert  \mathbf{x}_t) \propto p_{1\vert t}^{\text{ref}}(\mathbf{x}_1 \vert  \mathbf{x}_t) \exp(f_\theta(\mathbf{x}_1 \vert  \mathbf{x}_t))$<br>(Ref = Pre-trained TCSM Absorb $\mathcal{L}_{\texttt{distrib}}$) | $p_{1\vert t}^{\text{ref}} = p_{1\vert t}^{\text{pre}}$ | **Post-training phase:**<br>DRE objective using Gen KL (Table 5, column 3) |
| *Experiments on OpenWebText(Table 3, Fig. 1, Fig. 4)* |  |  |  |  |  |
| TCSM Uniform $\mathcal{L}_{\texttt{score}}$<br>(Sec. 4.2) | Table 3 | Uniform | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{score}}$ with Gen KL<br>(Eq. (10)) |
| TCSM Uniform $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 4.2) | Table 3 | Uniform | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Factorized version of Eq. (9)) |
| TCSM Absorb $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 4.2) | Table 3 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Factorized version of Eq. (9)) |
| TCSM Absorb $\mathcal{L}_{\texttt{distrib}}$<br>(Sec. 5.1) | Table 3 | Mask (Absorbing) | Density Ratio (Strategy ii, as above) | $p_{1\vert t}^{\text{ref}} = p_{1\vert t}^{\text{pre}}$ | **Post-training phase:**<br>DRE objective using Gen KL (Table 5, column 3) |
| TCSM-Bert<br>(Sec. 4.2) | Fig. 1 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Target $p_{1\vert t}$ uses BERT approx. for $p_1$) |
| TCSM-AR<br>(Sec. 4.2) | Fig. 1 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Target $p_{1\vert t}$ uses AR approx. for $p_1$) |
| TCSM-Hollow<br>(Sec. 4.2) | Fig. 1 | Mask (Absorbing) | Factorized (as above) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Target $p_{1\vert t}$ uses Hollow approx. for $p_1$) |
| TCSM Distillation<br>(Sec. 5.4) | Fig. 4 | Mask (Absorbing) | Factorized (Student Model) | $p_{1\vert t}({\mathbf{x}}_1\vert {\mathbf{x}}_t)$ | $\mathcal{L}_{\texttt{distrib}}$ with KL<br>(Target $p_{1\vert t}$ uses AR Teacher via Top-K approx.) |
| *Density Ratio Estimation Bregman Comparison (Table 6)* |  |  |  |  |  |
| TCSM BCE (Reimpl.)<br>(Sec. 5.1) | Table 6 | Mask (Absorbing) | Density Ratio (Strategy ii) | $p_{1\vert t}^{\text{ref}} = p_{1\vert t}^{\text{pre}}$ | DRE objective using BCE<br>(Table 5, column 3) |
| TCSM LSIF<br>(Sec. 5.1) | Table 6 | Mask (Absorbing) | Density Ratio (Strategy ii, as above) | $p_{1\vert t}^{\text{ref}} = p_{1\vert t}^{\text{pre}}$ | DRE objective using LSIF<br>(Table 5, column 3) |
| TCSM Gen KL<br>(Sec. 5.1) | Table 6 | Mask (Absorbing) | Density Ratio (Strategy ii, as above) | $p_{1\vert t}^{\text{ref}} = p_{1\vert t}^{\text{pre}}$ | DRE objective using Gen KL<br>(Table 5, column 3) |
| *Post-training Fine-tuning Experiments* |  |  |  |  |  |
| TCSM Reward Tuning<br>(Sec. 5.2) | Fig. 5 (Synthetic) | Uniform | Standard denoising model $p_{1\vert t}^\theta$ (Factorized assumed) | $p_{1\vert t}^{\text{pre}}$ | Weighted KL objective for $p^R_{1\vert t}$ with ${\mathcal{N}}^{\text{full}}$<br>(Alg. 3, Line 7) |

### K Related Works

Generative modeling (Goodfellow et al., 2014; Ho et al., 2020; Austin et al., 2021; Song et al., 2021; Song & Ermon, 2019; Zhai et al., 2024) has seen significant advances through diffusion models, initially developed for continuous data like images. Applying these principles effectively to discrete data, such as text or graphs, presents unique challenges due to the non-differentiable nature of discrete spaces and has spurred several distinct lines of research.

###### Score Matching and Continuous Diffusion Foundations

The theoretical underpinning for many modern diffusion models is **Score Matching** (Hyvärinen et al., 2009). This method estimates parameters $\theta$ for models $p({\mathbf{x}};\theta) \propto q({\mathbf{x}};\theta)$ with intractable normalization constants by minimizing the difference between the model’s score function $\nabla_{\mathbf{x}}\log q({\mathbf{x}}; \theta)$ and the data score $\nabla_{\mathbf{x}}\log p_x({\mathbf{x}})$. A key insight by Hyvärinen et al. (2009) showed that this objective can be computed using only the model score and its derivatives on data samples, avoiding the need for the true data density or normalization constant. A crucial practical development was **Denoising Score Matching (DSM)** (Vincent, 2011), which established an equivalence between score matching on noise-perturbed data and training specific denoising autoencoders (DAEs). DSM matches the model’s score at a noisy point $\tilde{{\mathbf{x}}}$ to the score of the conditional denoising distribution, avoiding the second derivatives required by original score matching and making score estimation more tractable.

These principles were central to the development of diffusion models. Early work framed diffusion via forward (noising) and reverse (denoising) Markov processes trained with a variational lower bound (VLB) (Sohl-Dickstein et al., 2015). Subsequently, score-based generative models (Song & Ermon, 2019) directly applied DSM by training a single **Noise Conditional Score Network (NCSN)** $s_\theta({\mathbf{x}}, \sigma)$ to estimate scores $\nabla_{\mathbf{x}}\log q_{\sigma_i}({\mathbf{x}})$ across multiple noise levels $\{\sigma_i\}$, using annealed Langevin dynamics for sampling. **Denoising Diffusion Probabilistic Models (DDPM)** (Ho et al., 2020) refined this, particularly for images, by parameterizing the reverse process to predict the added noise $\epsilon$ and using a simplified VLB-derived objective shown to be equivalent to DSM over multiple noise scales. While highly successful, standard DSM can suffer from high variance at low noise levels. **Target Score Matching (TSM)** (Bortoli et al., 2024) addresses this by incorporating knowledge of the clean target score $\nabla\log p({\mathbf{x}})$ when available, leading to lower variance estimators in the low-noise regime.

###### Continuous Diffusion for Discrete Data

One approach to handle discrete data involves operating within continuous embedding spaces, adapting standard continuous diffusion techniques. This allows leveraging powerful continuous models but requires mapping back to the discrete space. **Diffusion-LM** (Li et al., 2022) applied continuous diffusion to word embeddings, enabling controllable text generation via gradient guidance during sampling. **Plaid** (Gulrajani & Hashimoto, 2023) focused on likelihood-based training for text, jointly optimizing embeddings and model parameters using the VLB, categorical reparameterization, an output prior, a learned conditional likelihood $p(x|z_0)$, and self-conditioning. **CDCD** (Dieleman et al., 2022) employed a probability flow ODE on embeddings, using score interpolation to jointly train embeddings and a denoising Transformer with a cross-entropy loss, along with time warping. **Bit Diffusion** (Chen et al., 2023) treated the binary representation of discrete data as continuous "analog bits," enhanced by self-conditioning and asymmetric time intervals. While effective, these methods rely on continuous approximations or embeddings, motivating research into models operating directly on discrete domains. Furthermore, many of these works explore non-autoregressive approaches enabling parallel generation (Bowman et al., 2016; Gu et al., 2018; Li et al., 2022; Hoogeboom et al., 2021; Savinov et al., 2022; Che et al., 2017; Zhang et al., 2020; Yu et al., 2017; de Masson d’Autume et al., 2019; Deng et al., 2020), contrasting with sequential autoregressive models.

###### Discrete Diffusion Models

A parallel line of research develops diffusion processes inherently designed for discrete state spaces, often using Markov chains. Building on early foundations (Sohl-Dickstein et al., 2015; Hoogeboom et al., 2021), **D3PM** (Austin et al., 2021) generalized discrete diffusion using various structured transition matrices (e.g., uniform, absorbing, Gaussian-like) and trained via a hybrid VLB/cross-entropy loss. Campbell et al. (2022) extended this to Continuous-Time Markov Chains (CTMCs), deriving a continuous-time ELBO and proposing efficient sampling methods like tau-leaping and predictor-corrector schemes, leveraging factorization for high-dimensional data.

###### Score-like Analogues and Masking Mechanisms for Discrete Diffusion

Instead of direct Markov chain simulation, other works define score-like quantities for discrete diffusion. The concrete score, defined as the ratio of marginal probabilities $p_t({\mathbf{y}})/p_t({\mathbf{x}})$, acts as a discrete analogue to the continuous score (Meng et al., 2022; Lou et al., 2024). **SEDD** (Lou et al., 2024) trained models using a score entropy objective ($L_{DSE}$) derived from this ratio, connecting it to the ELBO and using Tweedie $\tau$-leaping for sampling. Sun et al. (2023) developed categorical ratio matching within a CTMC framework, learning singleton conditionals $p_t(x^d|{\mathbf{x}}^{\setminus d})$ with a tractable loss and an analytical reverse sampler. Building on this, Ou et al. (2024) showed that for absorbing diffusion, the concrete score factorizes into a time-independent conditional and a time-dependent scalar, simplifying the model (**RADD**) and yielding the Denoising Cross-Entropy (DCE) loss.

Masked (or absorbing) diffusion, which replaces tokens with a special \[MASK\] token during the forward process, has proven particularly effective. **MDLM** (Sahoo et al., 2024) introduced a substitution-based parameterization (SUBS) and derived a simplified Rao-Blackwellized ELBO equivalent to weighted Masked Language Modeling (MLM) losses, enabling generative training of encoder-only models. Shi et al. (2024) (**MD4**) further unified this framework, deriving a simple ELBO with SNR invariance properties similar to continuous diffusion and generalizing to state-dependent masking schedules.

Further research has refined the parameterization and mechanisms of discrete diffusion. **Reparameterized Discrete diffusion Models (RDM)** (Zheng et al., 2023) identified an underlying route-and-denoise mechanism, simplifying the objective to cross-entropy on noisy tokens and enabling adaptive routing during sampling. Liu et al. (2024b) proposed **Discrete Diffusion with Planned Denoising (DDPD)**, factorizing the reverse process into a planner (predicting corruption) and a denoiser, allowing adaptive sampling via the Gillespie algorithm guided by the planner.

Discrete Flow Matching offers another generalization pathway. Gat et al. (2024) defined probability paths interpolating discrete distributions and derived corresponding probability velocities, analogous to continuous flow matching, providing a unified sampling theory. (Campbell et al., 2024) formulated discrete flows using CTMCs, learning scores via cross-entropy and enabling inference-time flexibility by adjusting the rate matrix family without retraining, also unifying multimodal generation. Discrete diffusion principles have also been applied to structured data, such as graphs in **DiGress** (Vignac et al., 2023), using specific noise transitions, auxiliary features, and classifier guidance.

###### Scaling and Adapting Pre-trained Models for Diffusion Language Modeling

Significant recent effort has focused on scaling diffusion models for language generation, often by adapting large pre-trained autoregressive (AR) or masked language models (MLMs). **DiffusionBERT** (He et al., 2023) integrated BERT into an absorbing-state diffusion framework, leveraging pre-trained weights and exploring novel noise schedules and time conditioning. Ye et al. (2023) adapted pre-trained MLMs (like XLM-R) for generative tasks by finetuning with an RDM objective, enabling instruction-following capabilities. **AR2Diff** (Han et al., 2024) proposed converting pre-trained AR models to diffusion models by enabling bidirectional attention and continuing training with a diffusion objective. **DiffuLLaMA** (Gong et al., 2024) presented a continual pre-training method to adapt AR models (like LLaMA) into time-embedding-free diffusion models using attention mask annealing. **LLaDA** (Nie et al., 2025) developed a large masked diffusion model trained with a masking objective, adapting standard pre-training and SFT pipelines for this non-autoregressive paradigm. These works demonstrate the potential of leveraging existing large model architectures and weights to build capable diffusion language models.

###### Guidance and Control in Discrete Diffusion

Controlling the generation process of discrete diffusion models is vital for their application. Several approaches modify the sampling procedure or the model itself. Nisonoff et al. (2024) introduced Discrete Guidance (DG), a principled framework for guidance in CTMC-based models, offering exact predictor guidance (PG), predictor-free guidance (PFG), and an efficient Taylor-Approximated Guidance (TAG) variant by exploiting tractable normalization constants during inference. **FK-steering** (Singhal et al., 2025) provides a general inference-time steering approach using Feynman-Kac interacting particle systems, applicable even with non-differentiable rewards via parallel simulation and resampling. An alternative strategy involves finetuning the model itself to incorporate guidance. Rector-Brooks et al. (2024) proposed **Discrete Denoising Posterior Prediction (DDPP)**, a framework for steering pre-trained Masked Diffusion Models (MDMs) according to a reward function $R({\mathbf{x}}_1)$. DDPP reframes steering as learning an amortized sampler (via finetuning the MDM) for a target posterior distribution proportional to $p_\theta^{\text{pre}}({\mathbf{x}}_1) R({\mathbf{x}}_1)$. By exploiting the relationship between the target denoising posterior, the pre-trained model’s posterior, and the reward, DDPP derives several simulation-free training objectives, offering a scalable approach to bake reward-based control into the model. Other methods include informed corrector steps based on confidence scores combined with architectural changes and novel training objectives for masked diffusion (Zhao et al., 2024b), and adaptations of standard classifier-free or classifier-based guidance for discrete domains, sometimes coupled with improved ELBO formulations suitable for guidance (Schiff et al., 2024).

###### LLM Distillation

Our work also relates to LLM distillation (Xu et al., 2024b), which focuses on transferring capabilities from large teacher models to smaller student models. Common techniques involve distribution matching, specialized loss functions (e.g., **MiniLLM** (Gu et al., 2024), **DistiLLM** (Ko et al., 2024)), using rationales (Hsieh et al., 2023), or dynamic data selection (Liu et al., 2024a). While most existing methods distil knowledge between autoregressive models, our research explores knowledge transfer from powerful AR teachers to bidirectional diffusion students. This presents distinct challenges, particularly regarding the mismatch between the teacher’s sequential generation process and the student’s non-autoregressive, iterative refinement process, but potentially benefits from similar underlying principles aimed at effective knowledge transfer and mitigating distribution discrepancies.

### References

Austin et al. (2021). Austin, J., Johnson, D. D., Ho, J., Tarlow, D., and van den Berg, R. Structured denoising diffusion models in discrete state-spaces. In Ranzato, M., Beygelzimer, A., Dauphin, Y. N., Liang, P., and Vaughan, J. W. (eds.), Advances in Neural Information Processing Systems 34: Annual Conference on Neural Information Processing Systems 2021, NeurIPS 2021, December 6-14, 2021, virtual, pp. 17981–17993, 2021. URL https://proceedings.neurips.cc/paper/2021/hash/958c530554f78bcd8e97125b70e6973d-Abstract.html.

Bai et al. (2022). Bai, Y., Jones, A., Ndousse, K., Askell, A., Chen, A., DasSarma, N., Drain, D., Fort, S., Ganguli, D., Henighan, T., et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. ArXiv preprint, abs/2204.05862, 2022. URL https://arxiv.org/abs/2204.05862.

Bortoli et al. (2024). Bortoli, V. D., Hutchinson, M. J., Wirnsberger, P., and Doucet, A. Target score matching. ArXiv preprint, abs/2402.08667, 2024. URL https://arxiv.org/abs/2402.08667.

Bowman et al. (2016). Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A., Jozefowicz, R., and Bengio, S. Generating sentences from a continuous space. In Riezler, S. and Goldberg, Y. (eds.), Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning, pp. 10–21, Berlin, Germany, 2016. Association for Computational Linguistics. 10.18653/v1/K16-1002. URL https://aclanthology.org/K16-1002.

Bradley & Terry (1952). Bradley, R. A. and Terry, M. E. Rank analysis of incomplete block designs: I. the method of paired comparisons. Biometrika, 39(3/4):324–345, 1952.

Burns et al. (2023). Burns, C., Izmailov, P., Kirchner, J. H., Baker, B., Gao, L., Aschenbrenner, L., Chen, Y., Ecoffet, A., Joglekar, M., Leike, J., et al. Weak-to-strong generalization: Eliciting strong capabilities with weak supervision. ArXiv preprint, abs/2312.09390, 2023. URL https://arxiv.org/abs/2312.09390.

Campbell et al. (2022). Campbell, A., Benton, J., Bortoli, V. D., Rainforth, T., Deligiannidis, G., and Doucet, A. A continuous time framework for discrete denoising models. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022. URL http://papers.nips.cc/paper_files/paper/2022/hash/b5b528767aa35f5b1a60fe0aaeca0563-Abstract-Conference.html.

Campbell et al. (2024). Campbell, A., Yim, J., Barzilay, R., Rainforth, T., and Jaakkola, T. Generative flows on discrete state-spaces: Enabling multimodal flows with applications to protein co-design, 2024. URL https://arxiv.org/abs/2402.04997.

Che et al. (2017). Che, T., Li, Y., Zhang, R., Hjelm, R. D., Li, W., Song, Y., and Bengio, Y. Maximum-likelihood augmented discrete generative adversarial networks. ArXiv preprint, abs/1702.07983, 2017. URL https://arxiv.org/abs/1702.07983.

Chen et al. (2023). Chen, T., Zhang, R., and Hinton, G. E. Analog bits: Generating discrete data using diffusion models with self-conditioning. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/pdf?id=3itjR9QxFw.

Chen et al. (2024). Chen, Z., Deng, Y., Yuan, H., Ji, K., and Gu, Q. Self-play fine-tuning converts weak language models to strong language models. ArXiv preprint, abs/2401.01335, 2024. URL https://arxiv.org/abs/2401.01335.

de Masson d’Autume et al. (2019). de Masson d’Autume, C., Mohamed, S., Rosca, M., and Rae, J. W. Training language gans from scratch. In Wallach, H. M., Larochelle, H., Beygelzimer, A., d’Alché-Buc, F., Fox, E. B., and Garnett, R. (eds.), Advances in Neural Information Processing Systems 32: Annual Conference on Neural Information Processing Systems 2019, NeurIPS 2019, December 8-14, 2019, Vancouver, BC, Canada, pp. 4302–4313, 2019. URL https://proceedings.neurips.cc/paper/2019/hash/a6ea8471c120fe8cc35a2954c9b9c595-Abstract.html.

Deng et al. (2020). Deng, Y., Bakhtin, A., Ott, M., Szlam, A., and Ranzato, M. Residual energy-based models for text generation. In 8th International Conference on Learning Representations, ICLR 2020, Addis Ababa, Ethiopia, April 26-30, 2020. OpenReview.net, 2020. URL https://openreview.net/forum?id=B1l4SgHKDH.

Devlin et al. (2019). Devlin, J., Chang, M.-W., Lee, K., and Toutanova, K. BERT: Pre-training of deep bidirectional transformers for language understanding. In Burstein, J., Doran, C., and Solorio, T. (eds.), Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pp. 4171–4186, Minneapolis, Minnesota, 2019. Association for Computational Linguistics. 10.18653/v1/N19-1423. URL https://aclanthology.org/N19-1423.

Dieleman et al. (2022). Dieleman, S., Sartran, L., Roshannai, A., Savinov, N., Ganin, Y., Richemond, P. H., Doucet, A., Strudel, R., Dyer, C., Durkan, C., Hawthorne, C., Leblond, R., Grathwohl, W., and Adler, J. Continuous diffusion for categorical data, 2022. URL https://arxiv.org/abs/2211.15089.

Eldan & Li (2023). Eldan, R. and Li, Y. Tinystories: How small can language models be and still speak coherent english? ArXiv preprint, abs/2305.07759, 2023. URL https://arxiv.org/abs/2305.07759.

Gat et al. (2024). Gat, I., Remez, T., Shaul, N., Kreuk, F., Chen, R. T. Q., Synnaeve, G., Adi, Y., and Lipman, Y. Discrete flow matching. ArXiv preprint, abs/2407.15595, 2024. URL https://arxiv.org/abs/2407.15595.

Gong et al. (2024). Gong, S., Agarwal, S., Zhang, Y., Ye, J., Zheng, L., Li, M., An, C., Zhao, P., Bi, W., Han, J., et al. Scaling diffusion language models via adaptation from autoregressive models. ArXiv preprint, abs/2410.17891, 2024. URL https://arxiv.org/abs/2410.17891.

Goodfellow et al. (2014). Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A. C., and Bengio, Y. Generative adversarial nets. In Ghahramani, Z., Welling, M., Cortes, C., Lawrence, N. D., and Weinberger, K. Q. (eds.), Advances in Neural Information Processing Systems 27: Annual Conference on Neural Information Processing Systems 2014, December 8-13 2014, Montreal, Quebec, Canada, pp. 2672–2680, 2014. URL https://proceedings.neurips.cc/paper/2014/hash/5ca3e9b122f61f8f06494c97b1afccf3-Abstract.html.

Graves et al. (2023). Graves, A., Srivastava, R. K., Atkinson, T., and Gomez, F. Bayesian flow networks. ArXiv preprint, abs/2308.07037, 2023. URL https://arxiv.org/abs/2308.07037.

Gu et al. (2018). Gu, J., Bradbury, J., Xiong, C., Li, V. O. K., and Socher, R. Non-autoregressive neural machine translation. In 6th International Conference on Learning Representations, ICLR 2018, Vancouver, BC, Canada, April 30 - May 3, 2018, Conference Track Proceedings. OpenReview.net, 2018. URL https://openreview.net/forum?id=B1l8BtlCb.

Gu et al. (2024). Gu, Y., Dong, L., Wei, F., and Huang, M. Minillm: Knowledge distillation of large language models. In The Twelfth International Conference on Learning Representations, 2024.

Gulrajani & Hashimoto (2023). Gulrajani, I. and Hashimoto, T. B. Likelihood-based diffusion language models. In Oh, A., Naumann, T., Globerson, A., Saenko, K., Hardt, M., and Levine, S. (eds.), Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023, 2023. URL http://papers.nips.cc/paper_files/paper/2023/hash/35b5c175e139bff5f22a5361270fce87-Abstract-Conference.html.

Han et al. (2024). Han, K., Kenealy, K., Barua, A., Fiedel, N., and Constant, N. Transfer learning for text diffusion models. ArXiv preprint, abs/2401.17181, 2024. URL https://arxiv.org/abs/2401.17181.

Hartmann et al. (2023). Hartmann, J., Heitmann, M., Siebert, C., and Schamp, C. More than a feeling: Accuracy and application of sentiment analysis. International Journal of Research in Marketing, 40(1):75–87, 2023.

He et al. (2023). He, Z., Sun, T., Tang, Q., Wang, K., Huang, X., and Qiu, X. DiffusionBERT: Improving generative masked language models with diffusion models. In Rogers, A., Boyd-Graber, J., and Okazaki, N. (eds.), Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 4521–4534, Toronto, Canada, 2023. Association for Computational Linguistics. 10.18653/v1/2023.acl-long.248. URL https://aclanthology.org/2023.acl-long.248.

Ho et al. (2020). Ho, J., Jain, A., and Abbeel, P. Denoising diffusion probabilistic models. In Larochelle, H., Ranzato, M., Hadsell, R., Balcan, M., and Lin, H. (eds.), Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems 2020, NeurIPS 2020, December 6-12, 2020, virtual, 2020. URL https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html.

Hoogeboom et al. (2021). Hoogeboom, E., Nielsen, D., Jaini, P., Forré, P., and Welling, M. Argmax flows and multinomial diffusion: Learning categorical distributions. In Ranzato, M., Beygelzimer, A., Dauphin, Y. N., Liang, P., and Vaughan, J. W. (eds.), Advances in Neural Information Processing Systems 34: Annual Conference on Neural Information Processing Systems 2021, NeurIPS 2021, December 6-14, 2021, virtual, pp. 12454–12465, 2021. URL https://proceedings.neurips.cc/paper/2021/hash/67d96d458abdef21792e6d8e590244e7-Abstract.html.

Hsieh et al. (2023). Hsieh, C.-Y., Li, C.-L., Yeh, C.-k., Nakhost, H., Fujii, Y., Ratner, A., Krishna, R., Lee, C.-Y., and Pfister, T. Distilling step-by-step! outperforming larger language models with less training data and smaller model sizes. In Rogers, A., Boyd-Graber, J., and Okazaki, N. (eds.), Findings of the Association for Computational Linguistics: ACL 2023, pp. 8003–8017, Toronto, Canada, 2023. Association for Computational Linguistics. 10.18653/v1/2023.findings-acl.507. URL https://aclanthology.org/2023.findings-acl.507.

Hyvärinen et al. (2009). Hyvärinen, A., Hurri, J., Hoyer, P. O., Hyvärinen, A., Hurri, J., and Hoyer, P. O. Estimation of non-normalized statistical models. Natural Image Statistics: A Probabilistic Approach to Early Computational Vision, pp. 419–426, 2009.

Ko et al. (2024). Ko, J., Kim, S., Chen, T., and Yun, S.-Y. Distillm: Towards streamlined distillation for large language models. ArXiv preprint, abs/2402.03898, 2024. URL https://arxiv.org/abs/2402.03898.

Li et al. (2022). Li, X., Thickstun, J., Gulrajani, I., Liang, P., and Hashimoto, T. B. Diffusion-lm improves controllable text generation. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022. URL http://papers.nips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract-Conference.html.

Lipman et al. (2023). Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., and Le, M. Flow matching for generative modeling. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/pdf?id=PqvMRDCJT9t.

Liu et al. (2024a). Liu, C., Zhao, F., Kuang, K., Kang, Y., Jiang, Z., Sun, C., and Wu, F. Evolving knowledge distillation with large language models and active learning. In Calzolari, N., Kan, M.-Y., Hoste, V., Lenci, A., Sakti, S., and Xue, N. (eds.), Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation (LREC-COLING 2024), pp. 6717–6731, Torino, Italia, 2024a. ELRA and ICCL. URL https://aclanthology.org/2024.lrec-main.593.

Liu et al. (2024b). Liu, S., Nam, J., Campbell, A., Stärk, H., Xu, Y., Jaakkola, T., and Gómez-Bombarelli, R. Think while you generate: Discrete diffusion with planned denoising. ArXiv preprint, abs/2410.06264, 2024b. URL https://arxiv.org/abs/2410.06264.

Liu et al. (2023). Liu, X., Gong, C., and Liu, Q. Flow straight and fast: Learning to generate and transfer data with rectified flow. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/pdf?id=XVjTT1nw5z.

Logacheva et al. (2022). Logacheva, V., Dementieva, D., Ustyantsev, S., Moskovskiy, D., Dale, D., Krotova, I., Semenov, N., and Panchenko, A. ParaDetox: Detoxification with parallel data. In Muresan, S., Nakov, P., and Villavicencio, A. (eds.), Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 6804–6818, Dublin, Ireland, 2022. Association for Computational Linguistics. 10.18653/v1/2022.acl-long.469. URL https://aclanthology.org/2022.acl-long.469.

Lou et al. (2024). Lou, A., Meng, C., and Ermon, S. Discrete diffusion modeling by estimating the ratios of the data distribution. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024. OpenReview.net, 2024. URL https://openreview.net/forum?id=CNicRIVIPA.

Maas et al. (2011). Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., and Potts, C. Learning word vectors for sentiment analysis. In Lin, D., Matsumoto, Y., and Mihalcea, R. (eds.), Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies, pp. 142–150, Portland, Oregon, USA, 2011. Association for Computational Linguistics. URL https://aclanthology.org/P11-1015.

Marcus et al. (1993). Marcus, M. P., Santorini, B., and Marcinkiewicz, M. A. Building a large annotated corpus of English: The Penn Treebank. Computational Linguistics, 19(2):313–330, 1993. URL https://aclanthology.org/J93-2004.

Meng et al. (2022). Meng, C., Choi, K., Song, J., and Ermon, S. Concrete score matching: Generalized score matching for discrete data. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022. URL http://papers.nips.cc/paper_files/paper/2022/hash/df04a35d907e894d59d4eab1f92bc87b-Abstract-Conference.html.

Merity et al. (2017). Merity, S., Xiong, C., Bradbury, J., and Socher, R. Pointer sentinel mixture models. In 5th International Conference on Learning Representations, ICLR 2017, Toulon, France, April 24-26, 2017, Conference Track Proceedings. OpenReview.net, 2017. URL https://openreview.net/forum?id=Byj72udxe.

Nguyen et al. (2010). Nguyen, X., Wainwright, M. J., and Jordan, M. I. Estimating divergence functionals and the likelihood ratio by convex risk minimization. IEEE Transactions on Information Theory, 56(11):5847–5861, 2010.

Nie et al. (2025). Nie, S., Zhu, F., You, Z., Zhang, X., Ou, J., Hu, J., Zhou, J., Lin, Y., Wen, J.-R., and Li, C. Large language diffusion models. ArXiv preprint, abs/2502.09992, 2025. URL https://arxiv.org/abs/2502.09992.

Nisonoff et al. (2024). Nisonoff, H., Xiong, J., Allenspach, S., and Listgarten, J. Unlocking guidance for discrete state-space diffusion and flow models. ArXiv preprint, abs/2406.01572, 2024. URL https://arxiv.org/abs/2406.01572.

Nowozin (2018). Nowozin, S. Debiasing evidence approximations: On importance-weighted autoencoders and jackknife variational inference. In 6th International Conference on Learning Representations, ICLR 2018, Vancouver, BC, Canada, April 30 - May 3, 2018, Conference Track Proceedings. OpenReview.net, 2018. URL https://openreview.net/forum?id=HyZoi-WRb.

Ou et al. (2024). Ou, J., Nie, S., Xue, K., Zhu, F., Sun, J., Li, Z., and Li, C. Your absorbing discrete diffusion secretly models the conditional distributions of clean data. ArXiv preprint, abs/2406.03736, 2024. URL https://arxiv.org/abs/2406.03736.

Ouyang et al. (2022). Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton, F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P. F., Leike, J., and Lowe, R. Training language models to follow instructions with human feedback. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022. URL http://papers.nips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract-Conference.html.

Paperno et al. (2016). Paperno, D., Kruszewski, G., Lazaridou, A., Pham, N. Q., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., and Fernández, R. The LAMBADA dataset: Word prediction requiring a broad discourse context. In Erk, K. and Smith, N. A. (eds.), Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1525–1534, Berlin, Germany, 2016. Association for Computational Linguistics. 10.18653/v1/P16-1144. URL https://aclanthology.org/P16-1144.

Radford et al. (2019). Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I., et al. Language models are unsupervised multitask learners. OpenAI blog, 1(8):9, 2019.

Rafailov et al. (2023). Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., and Finn, C. Direct preference optimization: Your language model is secretly a reward model. In Oh, A., Naumann, T., Globerson, A., Saenko, K., Hardt, M., and Levine, S. (eds.), Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023, 2023. URL http://papers.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html.

Rector-Brooks et al. (2024). Rector-Brooks, J., Hasan, M., Peng, Z., Quinn, Z., Liu, C., Mittal, S., Dziri, N., Bronstein, M., Bengio, Y., Chatterjee, P., et al. Steering masked discrete diffusion models via discrete denoising posterior prediction. ArXiv preprint, abs/2410.08134, 2024. URL https://arxiv.org/abs/2410.08134.

Sahoo et al. (2024). Sahoo, S. S., Arriola, M., Schiff, Y., Gokaslan, A., Marroquin, E., Chiu, J. T., Rush, A. M., and Kuleshov, V. Simple and effective masked diffusion language models. ArXiv preprint, abs/2406.07524, 2024. URL https://arxiv.org/abs/2406.07524.

Savinov et al. (2022). Savinov, N., Chung, J., Binkowski, M., Elsen, E., and van den Oord, A. Step-unrolled denoising autoencoders for text generation. In The Tenth International Conference on Learning Representations, ICLR 2022, Virtual Event, April 25-29, 2022. OpenReview.net, 2022. URL https://openreview.net/forum?id=T0GpzBQ1Fg6.

Schiff et al. (2024). Schiff, Y., Sahoo, S. S., Phung, H., Wang, G., Boshar, S., Dalla-torre, H., de Almeida, B. P., Rush, A., Pierrot, T., and Kuleshov, V. Simple guidance mechanisms for discrete diffusion models. ArXiv preprint, abs/2412.10193, 2024. URL https://arxiv.org/abs/2412.10193.

Shaul et al. (2024). Shaul, N., Gat, I., Havasi, M., Severo, D., Sriram, A., Holderrieth, P., Karrer, B., Lipman, Y., and Chen, R. T. Flow matching with general discrete paths: A kinetic-optimal perspective. ArXiv preprint, abs/2412.03487, 2024. URL https://arxiv.org/abs/2412.03487.

Shi et al. (2024). Shi, J., Han, K., Wang, Z., Doucet, A., and Titsias, M. K. Simplified and generalized masked diffusion for discrete data. ArXiv preprint, abs/2406.04329, 2024. URL https://arxiv.org/abs/2406.04329.

Shih et al. (2022). Shih, A., Sadigh, D., and Ermon, S. Training and inference on any-order autoregressive models the right way. In Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., and Oh, A. (eds.), Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022, 2022. URL http://papers.nips.cc/paper_files/paper/2022/hash/123fd8a56501194823c8e0dca00733df-Abstract-Conference.html.

Singhal et al. (2025). Singhal, R., Horvitz, Z., Teehan, R., Ren, M., Yu, Z., McKeown, K., and Ranganath, R. A general framework for inference-time scaling and steering of diffusion models. ArXiv preprint, abs/2501.06848, 2025. URL https://arxiv.org/abs/2501.06848.

Sohl-Dickstein et al. (2015). Sohl-Dickstein, J., Weiss, E. A., Maheswaranathan, N., and Ganguli, S. Deep unsupervised learning using nonequilibrium thermodynamics. In Bach, F. R. and Blei, D. M. (eds.), Proceedings of the 32nd International Conference on Machine Learning, ICML 2015, Lille, France, 6-11 July 2015, volume 37 of JMLR Workshop and Conference Proceedings, pp. 2256–2265. JMLR.org, 2015. URL http://proceedings.mlr.press/v37/sohl-dickstein15.html.

Song & Ermon (2019). Song, Y. and Ermon, S. Generative modeling by estimating gradients of the data distribution. In Wallach, H. M., Larochelle, H., Beygelzimer, A., d’Alché-Buc, F., Fox, E. B., and Garnett, R. (eds.), Advances in Neural Information Processing Systems 32: Annual Conference on Neural Information Processing Systems 2019, NeurIPS 2019, December 8-14, 2019, Vancouver, BC, Canada, pp. 11895–11907, 2019. URL https://proceedings.neurips.cc/paper/2019/hash/3001ef257407d5a371a96dcd947c7d93-Abstract.html.

Song et al. (2021). Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B. Score-based generative modeling through stochastic differential equations. In 9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021. OpenReview.net, 2021. URL https://openreview.net/forum?id=PxTIG12RRHS.

Sugiyama et al. (2012). Sugiyama, M., Suzuki, T., and Kanamori, T. Density-ratio matching under the bregman divergence: a unified framework of density-ratio estimation. Annals of the Institute of Statistical Mathematics, 64:1009–1044, 2012.

Sun et al. (2023). Sun, H., Yu, L., Dai, B., Schuurmans, D., and Dai, H. Score-based continuous-time discrete diffusion models. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/pdf?id=BYWWwSY2G5s.

Uehara et al. (2016). Uehara, M., Sato, I., Suzuki, M., Nakayama, K., and Matsuo, Y. Generative adversarial nets from a density ratio estimation perspective. ArXiv preprint, abs/1610.02920, 2016. URL https://arxiv.org/abs/1610.02920.

Vignac et al. (2023). Vignac, C., Krawczuk, I., Siraudin, A., Wang, B., Cevher, V., and Frossard, P. Digress: Discrete denoising diffusion for graph generation. In The Eleventh International Conference on Learning Representations, ICLR 2023, Kigali, Rwanda, May 1-5, 2023. OpenReview.net, 2023. URL https://openreview.net/pdf?id=UaAD-Nu86WX.

Vincent (2011). Vincent, P. A connection between score matching and denoising autoencoders. Neural computation, 23(7):1661–1674, 2011.

Wang et al. (2023). Wang, C., Jiang, Y., Yang, C., Liu, H., and Chen, Y. Beyond reverse kl: Generalizing direct preference optimization with diverse divergence constraints. ArXiv preprint, abs/2309.16240, 2023. URL https://arxiv.org/abs/2309.16240.

Xu et al. (2024a). Xu, M., Geffner, T., Kreis, K., Nie, W., Xu, Y., Leskovec, J., Ermon, S., and Vahdat, A. Energy-based diffusion language models for text generation. ArXiv preprint, abs/2410.21357, 2024a. URL https://arxiv.org/abs/2410.21357.

Xu et al. (2024b). Xu, X., Li, M., Tao, C., Shen, T., Cheng, R., Li, J., Xu, C., Tao, D., and Zhou, T. A survey on knowledge distillation of large language models. ArXiv preprint, abs/2402.13116, 2024b. URL https://arxiv.org/abs/2402.13116.

Ye et al. (2023). Ye, J., Zheng, Z., Bao, Y., Qian, L., and Gu, Q. Diffusion language models can perform many tasks with scaling and instruction-finetuning. ArXiv preprint, abs/2308.12219, 2023. URL https://arxiv.org/abs/2308.12219.

Yu et al. (2017). Yu, L., Zhang, W., Wang, J., and Yu, Y. Seqgan: Sequence generative adversarial nets with policy gradient. In Singh, S. P. and Markovitch, S. (eds.), Proceedings of the Thirty-First AAAI Conference on Artificial Intelligence, February 4-9, 2017, San Francisco, California, USA, pp. 2852–2858. AAAI Press, 2017. URL http://aaai.org/ocs/index.php/AAAI/AAAI17/paper/view/14344.

Zhai et al. (2024). Zhai, S., Zhang, R., Nakkiran, P., Berthelot, D., Gu, J., Zheng, H., Chen, T., Bautista, M. A., Jaitly, N., and Susskind, J. Normalizing flows are capable generative models. ArXiv preprint, abs/2412.06329, 2024. URL https://arxiv.org/abs/2412.06329.

Zhang et al. (2020). Zhang, R., Koyama, M., and Ishiguro, K. Learning structured latent factors from dependent data:a generative model framework from information-theoretic perspective. In Proceedings of the 37th International Conference on Machine Learning, ICML 2020, 13-18 July 2020, Virtual Event, volume 119 of Proceedings of Machine Learning Research, pp. 11141–11152. PMLR, 2020. URL http://proceedings.mlr.press/v119/zhang20m.html.

Zhao et al. (2024a). Zhao, S., Brekelmans, R., Makhzani, A., and Grosse, R. Probabilistic inference in language models via twisted sequential monte carlo. ArXiv preprint, abs/2404.17546, 2024a. URL https://arxiv.org/abs/2404.17546.

Zhao et al. (2024b). Zhao, Y., Shi, J., Chen, F., Druckmann, S., Mackey, L., and Linderman, S. Informed correctors for discrete diffusion models. ArXiv preprint, abs/2407.21243, 2024b. URL https://arxiv.org/abs/2407.21243.

Zheng et al. (2023). Zheng, L., Yuan, J., Yu, L., and Kong, L. A reparameterized discrete diffusion model for text generation. ArXiv preprint, abs/2302.05737, 2023. URL https://arxiv.org/abs/2302.05737.

Ziegler et al. (2019). Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., and Irving, G. Fine-tuning language models from human preferences. ArXiv preprint, abs/1909.08593, 2019. URL https://arxiv.org/abs/1909.08593.
