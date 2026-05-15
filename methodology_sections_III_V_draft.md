# Methodology Draft: Sections III-V

## System Overview
We propose a real-time, intention-preserving local obstacle avoidance framework that integrates demonstration-driven motion priors with adaptive local replanning and smooth trajectory modulation. The full pipeline consists of four stages. First, an offline **TA-HDI-FMP** model is trained from a single demonstration to capture the operator’s nominal motion intent in both spatial and phase domains. Second, during online execution, the system evaluates collision risk along the nominal trajectory and extracts only those temporal indices that enter obstacle-inflated regions, yielding compact local replanning windows instead of global replanning. Third, for each local window, an **Intent-Biased Informed RRT\*** planner generates feasible avoidance paths using a probabilistic sampling policy centered around the demonstrated intent, followed by a lightweight post-first-solution refine stage with latency-aware budget control. Fourth, the resulting via-points are injected into the FMP model through algebraic cluster modulation, and a soft boundary blending mechanism gradually attenuates newly introduced avoidance clusters near transition boundaries. This design empirically reduces boundary derivative discontinuity while preserving the global style of the original demonstration.  
A system architecture block diagram is placed at this point to summarize module interactions and data flow.

## III. Preliminary: Intent Modeling via TA-HDI-FMP

Let a single demonstration trajectory be denoted by
\[
\boldsymbol{\tau}_d = \{ \mathbf{x}(t)\}_{t=0}^{T}, \quad \mathbf{x}(t)\in\mathbb{R}^{d},
\]
where \(d\) is the task-space dimension. Our objective is to learn a compact movement primitive that preserves the demonstrated operational style while remaining modulated by local constraints at runtime.

### A. Fuzzy Local Modeling with GK/FCM Structure
We represent the demonstration through a set of fuzzy local models. Following a GK/FCM-type fuzzy partition strategy, the data are divided into \(L_r\) local clusters for each output channel \(r\). Each cluster encodes local anisotropic geometry through a covariance-related metric and supports a local regression model \(\xi_r^l(\kappa)\). The final output is aggregated by normalized membership functions:
\[
\xi_{r}(\kappa)=\sum_{l=1}^{L_{r}} \mu_{C_{r}^{l}}(s(\kappa)) \cdot \xi_{r}^{l}(\kappa),
\]
where \(\mu_{C_r^l}(\cdot)\) is the membership of cluster \(C_r^l\), and \(s(\kappa)\) is the phase descriptor at sample index \(\kappa\).

### B. Exponential Phase Feature for Temporal Robustness
A core modification in our implementation is the use of an exponential phase feature rather than linear time. Instead of relying only on \(t\), we define phase as
\[
s(t)=\exp(\alpha \,\hat t), \quad \hat t=\frac{t}{T},
\]
with \(\alpha>0\) controlling temporal emphasis. This representation increases sensitivity in selected phase regions and improves alignment of spatial intent under varying execution speeds. Intuitively, linear phase may over-smooth intent transitions when local dynamics are uneven; the exponential feature provides a tunable nonlinearity that better preserves shape cues from the demonstration in the later modulation stage.

### C. Intent Prior for Online Modulation
The learned TA-HDI-FMP model serves as a nominal generator, producing \(\boldsymbol{\tau}_{\text{nom}}\) in obstacle-free conditions. During online operation, local replanning does not replace this nominal representation globally; instead, it provides sparse local constraints (via-points) that are fused into the fuzzy model. This separation is central to our design: the demonstration remains the global prior, while local feasibility is injected only where needed.

## IV. Intent-Biased Hybrid Local Replanning

### A. Danger Zone Extraction
Given \(\boldsymbol{\tau}_{\text{nom}}\), the system evaluates collision risk against mixed obstacle primitives (circles and oriented bounding boxes). Let \(\mathcal{O}\) be the obstacle set and \(\mathcal{I}_d\) be the danger index set:
\[
\mathcal{I}_d=\{\kappa \mid \mathbf{x}_{\text{nom}}(\kappa)\in \text{Inflated}(\mathcal{O}; m_s)\},
\]
where \(m_s\) is a safety margin. Inflated geometry prevents near-boundary instability and yields conservative trigger conditions.

Danger indices are grouped into contiguous segments, then expanded by a local temporal/spatial margin to form replanning windows:
\[
\mathcal{W}_j=[\kappa_{j,\text{start}}-\Delta,\;\kappa_{j,\text{end}}+\Delta].
\]
Only \(\mathcal{W}_j\) windows are replanned; non-danger regions remain untouched. This locality is key to real-time performance and intention preservation, since the majority of the trajectory is inherited from \(\boldsymbol{\tau}_{\text{nom}}\).

### B. Intent-Biased Gaussian Sampling in Informed RRT\*
Standard RRT\* with global uniform sampling is inefficient for local correction because it explores many irrelevant states and can distort operator style. We therefore use a mixture sampling policy with intent bias:
\[
p(\mathbf{z}) =
P_{\text{intent}}\,p_{\mathcal{N}}(\mathbf{z}\mid \mathbf{z}_{\text{intent}},\sigma^2\mathbf{I})
+P_{\text{goal}}\,\delta(\mathbf{z}-\mathbf{z}_g)
+P_{\text{uniform}}\,p_U(\mathbf{z}),
\]
\[
P_{\text{intent}}+P_{\text{goal}}+P_{\text{uniform}}=1.
\]
Here, \(\mathbf{z}_{\text{intent}}\) is sampled from the local nominal segment, and Gaussian perturbation \(\mathcal{N}(0,\sigma^2\mathbf{I})\) preserves intent shape while enabling obstacle bypass. The goal term accelerates connectivity; the uniform term maintains exploration completeness in constrained regions.

After the first feasible path is found, the planner transitions to an informed regime in which samples are constrained by a cost-bounded prolate region (Informed RRT\* principle), while maintaining intent-related sampling probability. This staged policy reduces wasted exploration before first feasibility and improves quality-time tradeoff afterward.

### C. Pareto-Optimal Refine Budget
Using only the first feasible path is fast but may be suboptimal in smoothness and path quality. Conversely, unrestricted post-solution optimization increases latency. We model this tradeoff using a refine budget \(B\), interpreted as additional successful expansion opportunities after first solution discovery.

For each candidate \(B_i\), we evaluate:
- **Latency increment** \(\Delta t(B_i)\),
- **Quality gain** \(g(B_i)\), derived from a path objective combining length and turning penalty.

The objective can be expressed as
\[
J(\pi)=L(\pi)+\lambda_k \sum_{q} |\Delta \theta_q|,
\]
and gain is measured relative to first solution cost. Candidate budgets produce points \((\Delta t, g)\); Pareto non-dominated points are retained, and a knee-point criterion is used to select \(B^\star\). In controlled experiments, this mechanism can be fixed to a constant budget for reproducibility; however, the planner supports automatic Pareto selection when adaptive operation is desired.

## V. Adaptive Soft Boundary Trajectory Modulation

### A. Algebraic Via-Point Insertion into FMP
Let \(\{(t_i,\mathbf{v}_i)\}_{i=1}^{N_v}\) be via-points generated from local replanning windows. Instead of retraining the full model, we inject these constraints algebraically into the fuzzy model as switched or added clusters:
1. If a via-point aligns with an existing cluster context, the corresponding cluster center/regression bias is switched to satisfy the constraint.
2. If reuse is insufficient, a new avoidance cluster is appended, with covariance and local regression parameters initialized from weighted neighboring clusters.

This preserves computational efficiency and keeps online modulation lightweight. The resulting model includes original intent clusters (\(1,\dots,N_C\)) and newly introduced avoidance clusters (\(N_C+1,\dots,N_C'\)).

### B. Soft Boundary Blending with Cosine Decay Mask
A direct hard switch between original and new clusters can produce abrupt membership transfer near the boundaries of the avoidance interval, often visible as cornering artifacts and elevated jerk. We therefore apply a soft temporal mask only to **new** avoidance-cluster memberships before normalization.

Let \([t_s,t_e]\) be the via-core interval and \(\Delta_t\) be transition length. We define a normalized boundary coordinate \(s\in[0,1]\) and use:
\[
\text{Blend}(s)=\left(0.5\pm 0.5\cos(\pi s)\right)^\gamma,\quad s\in[0,1],\;\gamma\ge1.
\]
The sign is chosen for rising/falling boundary sides. This produces a smooth attenuation profile. A full mask \(m(t)\) is then constructed:
\[
m(t)=
\begin{cases}
1, & t\in[t_s,t_e],\\
\epsilon + (1-\epsilon)\,\text{Blend}(s(t)), & t\in \text{transition zones},\\
\epsilon, & \text{otherwise},
\end{cases}
\]
with \(\epsilon\ll1\) for numerical stability.

For each new cluster \(j\in\{N_C+1,\dots,N_C'\}\), the pre-normalized membership proxy \(\tilde w_j(t)\) is modulated by
\[
\tilde w_j(t)\leftarrow \tilde w_j(t)\,m(t),
\]
while original clusters are unscaled. Final normalized memberships are computed as
\[
\mu_j(t)=\frac{\tilde w_j(t)}{\sum_{k=1}^{N_C'} \tilde w_k(t)}.
\]
Because normalization is global, attenuation of new-cluster mass near boundaries automatically re-elevates original intent-cluster influence. Empirically, this reduces boundary derivative discontinuity and improves smoothness near transition regions without suppressing obstacle-avoidance behavior in the core interval.

The exponent \(\gamma\) controls intent preference at boundaries: larger \(\gamma\) delays new-cluster dominance in transition zones, thereby biasing the trajectory more strongly toward the demonstrated style outside the core avoidance region.

### C. Local Gaussian Filleting as Optional Safety-Net
Even after soft blending, sharp local heading changes may remain in highly constrained scenes. We include an optional geometric post-processing step:

1. Compute heading sequence \(\theta(\kappa)=\operatorname{atan2}(\dot y(\kappa),\dot x(\kappa))\).
2. Evaluate local heading variation \(\Delta\theta(\kappa)=|\theta(\kappa)-\theta(\kappa-1)|\) with angle-wrap correction.
3. Detect sharp points where \(\Delta\theta(\kappa)>\theta_{\text{thr}}\).
4. Apply Gaussian smoothing only in a small neighborhood of detected indices:
\[
\mathbf{x}_{\text{mod}}(\kappa)\leftarrow \mathcal{G}_{\sigma_g}\big(\mathbf{x}_{\text{mod}}(\kappa)\big),\quad
\kappa\in\mathcal{N}_{\text{local}}.
\]

This module is intentionally local and optional: it does not alter global path structure, and it acts as a deployment safety-net to suppress high-frequency corner artifacts. In our implementation, this step is applied only to flagged windows, preserving the nominal-plus-modulated global trajectory shape while improving local kinematic smoothness.

### Transition to Experimental Section
The above methodology yields a unified framework in which global style is preserved by the learned intent prior, local safety is enforced by intention-biased replanning, and boundary smoothness is improved by soft membership blending with optional localized filleting. In the next section, we evaluate latency decomposition, smoothness metrics (including jerk), and intent consistency against a no-intent-bias Informed RRT\* baseline under identical obstacle settings.
