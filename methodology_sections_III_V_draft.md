# Methodology

## System Overview
We propose a real-time, intention-preserving local obstacle avoidance framework that integrates demonstration-driven motion priors with adaptive local replanning and smooth trajectory modulation. The proposed pipeline comprises four main stages. First, an offline **TA-HDI-FMP** model is trained from a single demonstration to capture the operator’s nominal motion intent in both spatial and phase domains. Second, during online execution, the system evaluates collision risks along the nominal trajectory. Instead of invoking global replanning, it extracts only the temporal indices that intersect with obstacle-inflated regions to form compact local replanning windows. Third, for each local window, an **Intent-Biased Informed RRT\*** planner generates feasible avoidance paths using a probabilistic sampling policy biased towards the demonstrated intent, followed by a lightweight refinement stage governed by a latency-aware budget control. Finally, the resulting via-points are algebraically injected into the FMP model. A soft boundary blending mechanism is applied to gradually attenuate newly introduced avoidance clusters near transition boundaries. This design empirically mitigates boundary derivative discontinuity while strictly preserving the global topological style of the original demonstration.

*(Note to authors: Insert System Architecture Block Diagram here)*

## III. Preliminary: Intent Modeling via TA-HDI-FMP

Let a single demonstration trajectory consisting of $K$ data points be defined as
\[
\boldsymbol{\tau}_d = \{ \mathbf{x}(\kappa)\}_{\kappa=1}^{K}, \quad \mathbf{x}(\kappa)\in\mathbb{R}^{d},
\]
where $d$ is the task-space dimension. Our objective is to learn a compact movement primitive that preserves the demonstrated operational style while remaining dynamically modulable by local constraints at runtime.

### A. Fuzzy Local Modeling with GK/FCM Structure
We represent the demonstration through a set of Type-1 fuzzy logic models. For each output channel $r \in \{1, \dots, d\}$, the data is modeled using $L_r$ "IF-THEN" fuzzy rules. Let $s(\kappa)$ denote the phase descriptor at sample index $\kappa$. The $l$-th fuzzy rule is expressed as:
\[
\text{Rule } l: \text{IF } s(\kappa) \text{ is } C_r^l \text{ THEN } \xi_r^l(\kappa) = a_{r0}^l + a_{r1}^l s(\kappa),
\]
where $C_r^l$ is the $l$-th fuzzy cluster, and $a_r^l = [a_{r0}^l, a_{r1}^l]^T$ are the coefficients of the local linear regression model. The overall output of the fuzzy model is aggregated via normalized membership functions:
\[
\xi_{r}(\kappa)=\sum_{l=1}^{L_{r}} \mu_{C_{r}^{l}}(s(\kappa)) \cdot \xi_{r}^{l}(\kappa),
\]
where $\mu_{C_r^l}(s(\kappa))$ denotes the fuzzy membership of $s(\kappa)$ in cluster $C_r^l$, satisfying $\sum_{l=1}^{L_r} \mu_{C_r^l}(s(\kappa)) = 1$.

The identification of this fuzzy model involves two phases: antecedent and consequent identification. First, to identify the antecedents, we augment the data into $\mathbb{D}_r = \{d_r(\kappa) = [s(\kappa), \xi_r(\kappa)]^T\}_{\kappa=1}^K$ and apply the Gustafson-Kessel (GK) fuzzy clustering algorithm. This minimizes the following objective function:
\[
\min_{\mathbb{C}_r} J(\mathbb{D}_r, \mathbb{C}_r) = \sum_{\kappa=1}^{K} \sum_{l=1}^{L_r} \left( \mu_{C_r^l}(d_r(\kappa)) \right)^2 \left\| d_r(\kappa) - c_r^l \right\|_{A_r^l}^2,
\]
where $c_r^l$ is the center of cluster $C_r^l$, and $A_r^l$ is the norm-inducing matrix characterizing the local anisotropic covariance of the cluster.

Subsequently, to identify the consequents, the coefficients $a_r^l$ of the local linear models are obtained by applying the Weighted Least Squares (WLS) method to the dataset $\mathbb{D}_r$, where the weight of each datum $d_r(\kappa)$ is given by its fuzzy membership $\mu_{C_r^l}(d_r(\kappa))$.

### B. Exponential Phase Feature for Temporal Robustness
A core modification in our implementation is the substitution of linear time with an exponential phase feature. Instead of relying strictly on time $t$, we define the phase descriptor as
\[
s(t)=\exp(\alpha \,\hat t), \quad \hat t=\frac{t}{T},
\]
where $\alpha>0$ controls the temporal emphasis. This representation inherently increases the system's sensitivity in later phase regions, thereby improving the alignment of spatial intents under varying execution velocities. Intuitively, a strictly linear phase may over-smooth intent transitions when local dynamics are heterogeneous; the exponential feature provides a tunable nonlinearity that better preserves geometric cues from the demonstration during the subsequent modulation stage.

### C. Intent Prior for Online Modulation
The learned TA-HDI-FMP model functions as a nominal generator, producing $\boldsymbol{\tau}_{\text{nom}}$ in obstacle-free conditions. During online operation, local replanning does not globally overwrite this nominal representation; instead, it provides sparse local constraints (via-points) that are fused algebraically into the fuzzy model. This decoupling is central to our framework: the demonstration serves as the persistent global prior, while local feasibility is injected exclusively where necessary.

## IV. Intent-Biased Hybrid Local Replanning

### A. Danger Zone Extraction
Given the nominal trajectory $\boldsymbol{\tau}_{\text{nom}}$, the system proactively evaluates collision risks against environmental obstacles $\mathcal{O}$ (modeled via mixed geometric primitives). Let $\mathcal{I}_d$ be the danger index set defined by:
\[
\mathcal{I}_d=\{\kappa \mid \mathbf{x}_{\text{nom}}(\kappa)\in \text{Inflated}(\mathcal{O}; m_s)\},
\]
where $m_s$ denotes a predefined safety margin. Inflating the obstacle geometry prevents near-boundary instability and yields conservative trigger conditions. Contiguous indices within $\mathcal{I}_d$ are grouped into segments and subsequently expanded by a local temporal/spatial margin to form independent replanning windows:
\[
\mathcal{W}_j=[\kappa_{j,\text{start}}-\Delta,\;\kappa_{j,\text{end}}+\Delta].
\]
Only the regions enveloped by $\mathcal{W}_j$ are subject to replanning, leaving the non-danger regions unmodified. This spatial locality is vital for maintaining real-time performance and intention preservation.

### B. Intent-Biased Gaussian Sampling in Informed RRT\*
Standard RRT\* algorithms utilizing global uniform sampling are computationally inefficient for local corrections, as they explore numerous irrelevant states and risk distorting the operator's operational style. To address this, we propose a mixture sampling policy featuring an intent bias:
\[
p(\mathbf{z}) =
P_{\text{intent}}\,p_{\mathcal{N}}(\mathbf{z}\mid \mathbf{z}_{\text{intent}},\sigma^2\mathbf{I})
+P_{\text{goal}}\,\delta(\mathbf{z}-\mathbf{z}_g)
+P_{\text{uniform}}\,p_U(\mathbf{z}),
\]
subject to $P_{\text{intent}}+P_{\text{goal}}+P_{\text{uniform}}=1$. Here, $\mathbf{z}_{\text{intent}}$ is randomly sampled from the local nominal segment, and the Gaussian perturbation $\mathcal{N}(\mathbf{0},\sigma^2\mathbf{I})$ restricts the search space near the intent, thus preserving its shape while enabling obstacle bypass. 

Upon discovering the initial feasible path, the planner transitions into an informed regime where samples are bounded by a prolate hyperspheroid (the Informed RRT\* principle) while retaining the intent-biased probability. This staged policy significantly curtails wasteful exploration prior to achieving initial feasibility and enhances the quality-time tradeoff thereafter.

### C. Pareto-Optimal Refine Budget
Relying solely on the first feasible path guarantees swiftness but often yields suboptimal smoothness. Conversely, unconstrained post-solution refinement introduces unacceptable latencies. We formalize this tradeoff through a refine budget $B$, defined as the number of permissible successful tree expansions post-first-solution.

For a set of candidate budgets $\{B_i\}$, we evaluate the latency increment $\Delta t(B_i)$ and the quality gain $g(B_i)$. The path objective function is formulated as:
\[
J(\pi)=L(\pi)+\lambda_k \sum_{q} |\Delta \theta_q|,
\]
where $L(\pi)$ is the path length and the second term penalizes sharp turning angles. To select the optimal budget autonomously, we avoid arbitrary thresholding by identifying the "knee point" of the Pareto front. Let the set of Pareto-optimal budget configurations be projected into a normalized 2D objective space:
\[
\mathbf{p}_i = \left[ \frac{\Delta t(B_i) - \Delta t_{\min}}{\Delta t_{\max} - \Delta t_{\min}}, \; \frac{g(B_i) - g_{\min}}{g_{\max} - g_{\min}} \right]^T,
\]
forming a discrete set of points $\mathcal{P}_{pareto}$. We define a theoretical baseline chord connecting the two extreme points of this front: $\mathbf{v}_{chord} = \mathbf{p}_{\text{last}} - \mathbf{p}_{\text{first}}$. 

The optimal knee point is defined as the configuration that maximizes the orthogonal distance to this chord, representing the maximum marginal quality gain per unit of latency increment. The distance $D_i$ for each point is computed via the cross-product magnitude in 2D space:
\[
D_i = \frac{\left| \det \left[ \mathbf{v}_{chord}, \; \mathbf{p}_i - \mathbf{p}_{\text{first}} \right] \right|}{\| \mathbf{v}_{chord} \|_2}.
\]
The optimal budget is therefore uniquely selected as $B^\star = \arg\max_{B_i} D_i$. This geometric formulation ensures that the system dynamically halts optimization exactly when the diminishing returns of trajectory smoothing no longer justify the additional computational delay. The budget can also be fixed to a constant value to ensure strict real-time deterministic performance during deployment.

\begin{algorithm}
\caption{Intent-Biased Informed RRT* with Pareto Budget}
\label{alg:rrt}
\begin{algorithmic}[1]
\REQUIRE Nominal Intent $\boldsymbol{\tau}_{\text{nom}}$, Danger Window $\mathcal{W}_j$, Obstacles $\mathcal{O}$, Budgets $\{B_i\}$
\ENSURE Feasible local path $\pi^\star$
\STATE $\mathcal{T} \leftarrow \text{InitTree}(\mathbf{x}_{\text{start}})$
\STATE $c_{\text{best}} \leftarrow \infty$, $\pi_{\text{first}} \leftarrow \emptyset$
\WHILE{Stop condition not met}
    \IF{$\pi_{\text{first}} == \emptyset$}
        \STATE $\mathbf{z}_{\text{rand}} \leftarrow \text{SampleIntentBiased}(\boldsymbol{\tau}_{\text{nom}}, P_{\text{intent}}, P_{\text{goal}}, P_{\text{uniform}})$
    \ELSE
        \STATE $\mathbf{z}_{\text{rand}} \leftarrow \text{SampleInformed}(\mathbf{x}_{\text{start}}, \mathbf{x}_{\text{goal}}, c_{\text{best}}, P_{\text{informed}})$
    \ENDIF
    \STATE $\mathbf{z}_{\text{new}} \leftarrow \text{Steer}(\text{Nearest}(\mathcal{T}, \mathbf{z}_{\text{rand}}), \mathbf{z}_{\text{rand}})$
    \IF{$\text{CollisionFree}(\mathbf{z}_{\text{new}}, \mathcal{O})$}
        \STATE $\mathcal{T} \leftarrow \text{Rewire}(\mathcal{T}, \mathbf{z}_{\text{new}})$
        \IF{$\text{Reached}(\mathbf{z}_{\text{new}}, \mathbf{x}_{\text{goal}})$}
            \STATE Update $c_{\text{best}}$, extract path $\pi_{\text{curr}}$
            \IF{$\pi_{\text{first}} == \emptyset$}
                \STATE $\pi_{\text{first}} \leftarrow \pi_{\text{curr}}$
                \STATE Trigger Pareto budget evaluation across $\{B_i\}$
                \STATE $B^\star \leftarrow \text{SelectKneePoint}(\{\Delta t(B_i), g(B_i)\})$
            \ENDIF
        \ENDIF
    \ENDIF
    \STATE Check convergence tracking or $B^\star$ exhaustion
\ENDWHILE
\RETURN $\pi^\star \leftarrow \pi_{\text{curr}}$
\end{algorithmic}
\end{algorithm}

## V. Adaptive Soft Boundary Trajectory Modulation

### A. Algebraic Via-Point Insertion into FMP
Let $\{(t_i,\mathbf{v}_i)\}_{i=1}^{N_v}$ denote the discrete via-points generated from the local replanning windows. Rather than retraining the entire regression model, these constraints are algebraically injected into the fuzzy model as either switched or added clusters. If context reuse is insufficient, a new avoidance cluster is appended, initializing its covariance and regression parameters via weighted aggregations of neighboring clusters. This algebraic operation secures computational efficiency. The modulated model incorporates the original intent clusters ($1,\dots,N_C$) alongside the newly appended avoidance clusters ($N_C+1,\dots,N_C'$).

### B. Soft Boundary Blending with Cosine Decay Mask
Executing a hard switch between original and new clusters induces abrupt membership transfers near the boundaries of the avoidance interval, frequently manifesting as cornering artifacts and elevated jerk. To seamlessly fuse the trajectories, we introduce a soft temporal mask applied exclusively to the **new** avoidance clusters prior to normalization.

Let $[t_s,t_e]$ represent the core avoidance interval and $\Delta_t$ the transition length. We map the time into a normalized boundary coordinate $s\in[0,1]$ and formulate a smooth blending profile:
\[
\text{Blend}(s)=\left(0.5\pm 0.5\cos(\pi s)\right)^\gamma,\quad s\in[0,1],\;\gamma\ge1,
\]
where the sign ($+$ or $-$) is selected depending on whether the transition corresponds to a fade-in (rising) or fade-out (falling) boundary. A holistic decay mask $m(t)$ is subsequently constructed:
\[
m(t)=
\begin{cases}
1, & t\in[t_s,t_e],\\
\epsilon + (1-\epsilon)\,\text{Blend}(s(t)), & t\in \text{transition zones},\\
\epsilon, & \text{otherwise},
\end{cases}
\]
where $\epsilon \ll 1$ guarantees numerical stability. For each newly added cluster $j\in\{N_C+1,\dots,N_C'\}$, the pre-normalized membership proxy $\tilde w_j(t)$ is attenuated by the mask $\tilde w_j(t)\leftarrow \tilde w_j(t)\,m(t)$.

The final normalized memberships are computed globally. Because the normalization is global, the suppression of new-cluster mass near boundaries automatically re-elevates the influence of the original intent clusters. Empirically, this mechanism drastically diminishes derivative discontinuity at the connections, approaching $C^1$ smoothness without compromising the obstacle-avoidance behavior.

**Remark 1: Mathematical Guarantee of Boundary Continuity** The introduction of the Cosine Decay Mask specifically targets the derivative discontinuity typically associated with hard switching in mixture models. We formally demonstrate that our mask mathematically mitigates velocity jumps at the transition boundaries. Let $t_b$ be the exact temporal boundary separating the non-avoidance zone and the transition zone (i.e., where $s(t_b) = 0$ or $1$). For a newly added avoidance cluster $j$, its modulated membership weight before global normalization is given by $\tilde{w}_j(t) = w_j(t) \cdot m(t)$. At the boundary $t_b$, the masking function evaluates to $m(t_b) = \epsilon$. The time derivative of the modulated weight is:
\[
\frac{d}{dt} \tilde{w}_j(t) = \frac{d w_j(t)}{dt} m(t) + w_j(t) \frac{d m(t)}{dt}.
\]
Applying the chain rule to our mask definition $m(t) = \epsilon + (1-\epsilon) \text{Blend}(s(t))$, the derivative of the blend function with respect to $t$ yields:
\[
\frac{d m}{dt} \propto \frac{d}{ds}\left(0.5 \pm 0.5 \cos(\pi s)\right)^\gamma \cdot \frac{ds}{dt}.
\]
Evaluating this derivative at the boundary where $s \in \{0, 1\}$, the inner derivative $-\frac{\pi}{2} \sin(\pi s)$ strictly evaluates to $0$. Since $\gamma \ge 1$, the exponentiation further flattens the gradient. Therefore, $\left. \frac{d m(t)}{dt} \right|_{t=t_b} = 0$. Consequently, the velocity profile (first derivative) of the generated trajectory transitions seamlessly without instantaneous velocity jumps. This mathematically ensures that the FMP modulation remains at least $C^1$ continuous across all localized replanning boundaries.

### C. Local Gaussian Filleting as Optional Safety-Net
To provide a stringent kinematic guarantee for hardware deployment, we introduce an optional geometric post-processing module:
1. Compute the heading sequence $\theta(\kappa)=\operatorname{atan2}(\dot y(\kappa),\dot x(\kappa))$.
2. Evaluate local heading variation $\Delta\theta(\kappa)=|\theta(\kappa)-\theta(\kappa-1)|$.
3. Detect discrete sharp points where $\Delta\theta(\kappa)>\theta_{\text{thr}}$.
4. Apply Gaussian smoothing strictly to a localized neighborhood surrounding the flagged indices: $\mathbf{x}_{\text{mod}}(\kappa)\leftarrow \mathcal{G}_{\sigma_g}\big(\mathbf{x}_{\text{mod}}(\kappa)\big)$.

This module exerts zero interference on the nominal smooth intents and preserves the global shape of the modulated trajectory, intervening solely to suppress high-frequency corner artifacts that could trigger joint velocity limits on physical manipulators.

### D. Computational Complexity Analysis
To validate the real-time suitability of the proposed framework, we analyze the time complexity of the online replanning and modulation phases.

1. **Intent-Biased RRT\* Replanning:** For a local danger window encompassing $N_{local}$ obstacle geometries, the cost of extracting the danger zone is $\mathcal{O}(K \cdot |\mathcal{O}|)$, where $K$ is the trajectory length. The Intent-Biased sampling restricts the search space volume, reducing the expected number of nodes $N_{tree}$ needed to find a first solution. The complexity of nearest-neighbor search and collision checking is bounded by $\mathcal{O}(N_{tree} \log N_{tree})$.
2. **Algebraic FMP Modulation:** Traditional fuzzy clustering (e.g., FCM/GK) requires $\mathcal{O}(I_{iter} \cdot K \cdot C_{total}^2)$ operations, which is prohibitive for online updates. Our framework circumvents this by utilizing *algebraic insertion*. Modifying the pre-trained FMP model with $N_v$ new via-points requires only localized matrix weighting and membership normalization. The complexity collapses to $\mathcal{O}(K \cdot N_{new})$, where $N_{new}$ is the small number of appended clusters ($N_{new} \ll C_{total}$).

This decoupling of heuristic search (restricted spatially) and trajectory smoothing (restricted algebraically) restricts the upper-bound latency to the millisecond regime, fully supporting real-time reactive coordination at typical industrial manipulator control frequencies.

\begin{algorithm}
\caption{Adaptive Soft-Boundary FMP Modulation}
\label{alg:fmp}
\begin{algorithmic}[1]
\REQUIRE Base FMP model ($\mathbf{C}, \boldsymbol{pInvCov}, \boldsymbol{p}_{1\_u}$), Via-points $\mathbf{V}$, Transition length $\Delta_t$, exponent $\gamma$
\ENSURE Modulated smooth trajectory $\boldsymbol{\tau}_{\text{mod}}$
\STATE Classify $\mathbf{V}$ into \textit{Switch} set $\mathbf{V}_{sw}$ and \textit{Add} set $\mathbf{V}_{add}$
\FOR{$\mathbf{v}_i \in \mathbf{V}_{sw}$}
    \STATE Switch local center and regression bias to satisfy $\mathbf{v}_i$
\ENDFOR
\FOR{$\mathbf{v}_j \in \mathbf{V}_{add}$}
    \STATE Append new cluster $N_C + j$
    \STATE Initialize covariance and bias via localized weighted aggregation
\ENDFOR
\STATE Compute raw memberships $\tilde{\mathbf{W}} \in \mathbb{R}^{(N_C + |\mathbf{V}_{add}|) \times K}$
\FOR{each time step $t$}
    \STATE Compute normalized boundary coordinate $s(t)$ based on $\Delta_t$
    \STATE $m(t) \leftarrow \epsilon + (1-\epsilon) (0.5 \pm 0.5\cos(\pi s(t)))^\gamma$
    \FOR{each new cluster $c_{new} \in \mathbf{V}_{add}$}
        \STATE $\tilde{\mathbf{W}}(c_{new}, t) \leftarrow \tilde{\mathbf{W}}(c_{new}, t) \cdot m(t)$
    \ENDFOR
\ENDFOR
\STATE $\boldsymbol{\mu}(t) \leftarrow \text{Normalize}(\tilde{\mathbf{W}}(t))$
\STATE Generate $\boldsymbol{\tau}_{\text{mod}}$ using $\boldsymbol{\mu}(t)$ and updated local regression parameters.
\IF{Local filleting is enabled}
    \STATE Apply $\mathcal{G}_{\sigma_g}(\cdot)$ around vertices where $\Delta \theta > \theta_{\text{thr}}$
\ENDIF
\RETURN $\boldsymbol{\tau}_{\text{mod}}$
\end{algorithmic}
\end{algorithm}

### Transition to Experimental Section
The proposed methodology establishes a unified framework wherein the global topological style is safeguarded by the learned intent prior, local safety is enforced via intention-biased heuristic replanning, and kinematic smoothness is ensured by soft membership blending with optional localized filleting. In the subsequent section, we evaluate latency decomposition, trajectory smoothness metrics (e.g., jerk), and intent consistency against a no-intent-bias Informed RRT\* baseline under identical environmental configurations.