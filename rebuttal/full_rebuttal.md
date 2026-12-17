# Author Rebuttal — Submission 2658: *On Echo Chamber Cores and Their Detection*

**Venue:** ACM Web Conference 2027 (Anonymous Author Response)

> **Navigation**
> - [Global Response to Area Chair and All Reviewers](#global-response-to-area-chair-and-all-reviewers)
> - [Response to Reviewer dhA9](#response-to-reviewer-dha9)
> - [Response to Reviewer 4qbh](#response-to-reviewer-4qbh)
> - [Response to Reviewer eXTn](#response-to-reviewer-extn)
> - [Response to Reviewer CPAV](#response-to-reviewer-cpav)
> - [Summary of Planned Manuscript Revisions](#summary-of-planned-manuscript-revisions)

---

## Global Response to Area Chair and All Reviewers

Thank you to the Area Chair and all four reviewers for the careful feedback. We appreciate the positive remarks on our PADS formulation (CPAV, 4qbh, dhA9), our hardness and scalability analysis (CPAV, 4qbh, eXTn), and the bottom-up echo-chamber expansion idea (4qbh).

To address every point raised, we ran new experiments across all seven datasets, clarified our bibliographic entries, tightened our theoretical proofs and pseudocode, and cleaned up manuscript formatting:

1. **Non-Circularity Defense & Three Independent Validations (dhA9 W2; 4qbh W5, Q4)**:
   - **Held-out 30% unseen cascade generalization** (*Brexit* and *Referendum*, 5 seeds), evaluating **both ECC and EC detectors** (`PADS-H` and `PADS-LP` vs. `METIS`, `Louvain`, `Eva`) strictly on unseen test cascades.
   - **Stance-free temporal predictive validation** (*VoterFraud2020*, 55 days, 1.67M nodes, 11M edges): early cores at post-election Days 14 and 21 strongly predict strictly future interactions, new-user recruitment, future internal cohesion, and Day-55 persistence.
   - **Independent downstream polarization mitigation** across all six datasets under global Friedkin–Johnsen (`FJP`, `FJC`) and Random Walk Controversy (`RWC`) metrics.
2. **Stance Noise & Misclassification Robustness (CPAV W1, Q; 4qbh W5, Q4)**: Additive Gaussian noise ($\sigma \in [0.05, 0.30]$), random sign flips ($p \in [5, 20]$%), and discretization denoising ($|\mathcal{X}| \in \lbrace 5, 10, 15\rbrace$) across all 6 datasets $\times$ 5 seeds (averaged consistently across both ECC-P and ECC-N).
3. **Complete Uniform Benchmarks, Consistency/Overlap Audits & Ablations (eXTn W1–W2, Q; 4qbh W1–W7, Q1–Q4; CPAV S3)**: Uniform tables spanning **all 6 datasets**, **both ECC-P and ECC-N**, **all 8 ECC methods**, **all 5 EC methods** (including empirically timed `Eva`), inter-ECC segregation, edge-label consistency (including raw post-level polarities), **0.00% ECC-P/ECC-N overlap across all 36 dataset–$\theta$ settings**, 10-run runtime breakdowns & peak memory (with exact per-baseline speedup ranges), and full component/parameter ablations.
4. **Bibliographic, Theoretical & Editorial Clarifications/Fixes (dhA9 W1, W3; 4qbh W3–W4, W8)**: Clarified and corrected the copied BibTeX metadata placeholders in `[27]`, `[31]`, and `[32]` (all classic works from 1960–1997); tightened Eq. (8)–(9), Proposition 1, Theorem 4.2, and Algorithms 2 and 4; clarified PDF text-extraction artifacts cited in W4/Fig. 6; and fixed genuine formatting/typos.

Below are our complete point-by-point responses to each reviewer. In all method-comparison tables below, **bold** strictly indicates the best (non-degenerate) value per column/metric (while in parameter-sensitivity and runtime tables, **bold** highlights our default setting or the 1.67M-node scalability row).

---

## Response to Reviewer dhA9

Thank you for your careful review and helpful feedback. Below we clarify our citations, defend our evaluation with three independent validations, and tighten our theoretical bounds and proofs. We hope these updates address your concerns and would be grateful if you could reconsider your assessment after reviewing our responses to W1–W3 below.

### W1: Bibliographic Verifiability (References `[27]`, `[31]`, `[32]`)

We did not use any AI tools for citations or BibTeX; all BibTeX entries were manually copied. All three flagged citations are real classic works from 1960–1997 without a journal venue: two technical reports (`[27]` and `[31]`, including METIS) and a book (`[32]`). The copied BibTeX entries carried `"Unknown Journal"` placeholders for `[27]` and `[31]` and truncated `"The Free Press"` in `[32]`, which we regret missing before submission:

- **`[27]`**: Andrew V. Goldberg. 1984. *Finding a Maximum Density Subgraph*. **Technical Report UCB/CSD-84-171**, Computer Science Division, University of California, Berkeley, 1984.
- **`[31]`**: George Karypis and Vipin Kumar. 1997. *METIS: A Software Package for Partitioning Unstructured Graphs, Partitioning Meshes, and Computing Fill-Reducing Orderings of Sparse Matrices*. **Technical Report**, Department of Computer Science, University of Minnesota, 1997 (companion journal article: *SIAM Journal on Scientific Computing*, 20(1):359–392, 1998, DOI: `10.1137/S1064827595287997`).
- **`[32]`**: Joseph T. Klapper. 1960. *The Effects of Mass Communication*. **The Free Press**, Glencoe, IL, 1960.

We have removed `"Unknown Journal"` and other misleading fields, corrected all three entries to their complete bibliographic metadata, and audited the full reference list. Thank you for pointing this out.

### W2: Non-Circularity Defense & Three Independent Validations

Our evaluation extends well beyond the PADS objective. While Tables 2–3 benchmark how effectively each method recovers dense, like-minded cores on the input graph, Fig. 3 evaluates six inter-core segregation metrics (E-I Index, shortest-path distance, Opinion Gap, Boundary Ratios, and RWC) that PADS never directly optimizes—because ECC-P and ECC-N are solved independently without any cross-core term. We will qualify causal wording ("drive and sustain"), and to directly verify core impact completely outside the PADS objective, we conducted **three independent external validations**:

#### (A) Held-Out 30% Unseen Cascade Generalization — Both ECC and EC (*Brexit* 19,963 cascades; *Referendum* 41,001 cascades; 5 seeds)

We randomly split cascades 70% train / 30% strictly held-out test. Graphs and user stances are constructed **exclusively** from the 70% training cascades; all ECC and EC detectors run on training data only and are evaluated strictly on the **unseen 30% test cascades** via test stance variance, test same-side stance accuracy, unseen cascades per user, unseen cascade reach per user, and held-out internal weighted density.

*Table A1: ECC Held-Out Generalization on Unseen 30% Cascades (5-seed mean).*

| Dataset (Side) | Method | Nodes | Test Var. $\downarrow$ | Test Acc. $\uparrow$ | Cascades/User $\uparrow$ | Reach/User $\uparrow$ | Test Density $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **Brexit (Pos)** | **PADS-H** | 212.6 | **0.0527** | **98.40%** | 26.49 | **302.8** | **9.16** |
| | High-Degree | 212.6 | 0.0715 | 96.62% | **26.72** | 281.5 | 8.50 |
| | EC $\setminus$ ECC | 2,699.6 | 0.3669 | 80.13% | 2.71 | 45.5 | 0.39 |
| | Random | 212.6 | 0.4289 | 75.60% | 3.64 | 51.4 | 0.12 |
| **Brexit (Neg)** | **PADS-H** | 88.6 | **0.0359** | **100.0%** | **31.90** | **202.2** | **5.84** |
| | High-Degree | 88.6 | 0.1149 | 91.44% | 30.89 | 171.3 | 4.03 |
| | EC $\setminus$ ECC | 1,916.0 | 0.4430 | 75.10% | 1.84 | 13.1 | 0.20 |
| | Random | 88.6 | 0.5326 | 71.42% | 2.66 | 18.1 | 0.03 |
| **Referendum (Pos)** | **PADS-H** | 119.6 | **0.0539** | **98.51%** | **55.20** | 651.7 | 15.65 |
| | High-Degree | 119.6 | 0.0620 | 97.85% | **55.20** | **654.4** | **15.74** |
| | EC $\setminus$ ECC | 433.4 | 0.2739 | 83.29% | 5.55 | 110.4 | 0.37 |
| | Random | 119.6 | 0.2373 | 84.91% | 14.44 | 207.1 | 1.22 |
| **Referendum (Neg)** | **PADS-H** | 363.4 | **0.0011** | **100.0%** | 95.52 | **2,239.2** | **48.11** |
| | High-Degree | 363.4 | 0.0028 | 99.94% | **95.98** | 2,177.2 | 46.65 |
| | EC $\setminus$ ECC | 1,743.4 | 0.0151 | 99.52% | 13.14 | 305.6 | 2.00 |
| | Random | 363.4 | 0.0473 | 98.37% | 28.31 | 650.9 | 3.29 |

On strictly unseen cascades, PADS-H cores are **5.1×–13.7× purer** than non-core EC users (`EC \ ECC`), participate in **7.3×–17.4× more unseen cascades per user** with **98.4%–100%** unseen accuracy, exhibit **23.5×–42.3× higher held-out internal density**, and stay consistently purer than size-matched High-Degree hubs. Notably, just 2.8% of Brexit users (PADS-H Pos) touch **59.0%** of all top-10% viral unseen cascades, and 12.6% of Referendum users (PADS-H Neg) touch **86.6%**.

*Table A2: EC Held-Out Generalization on Unseen 30% Cascades (directly evaluating Table 4 out-of-sample; 5-seed mean; Aligned Leaning equals `+A.L.` for EC-P and `-A.L.` for EC-N, so negative values denote wrong-side assignment).*

| Dataset (Side) | Method | Nodes | Test Var. $\downarrow$ | Aligned Leaning $\uparrow$ | Test Acc. $\uparrow$ | Test Density $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|
| **Brexit (EC-P)** | METIS | 3,794.6 | 0.4547 | 0.492 | 76.58% | 1.85 |
| | Louvain / Eva | 1,733.8 / 1,676.0 | 0.3131 / **0.3092** | 0.555 / 0.561 | 82.74% / **82.87%** | **2.37** / 2.29 |
| | **PADS-LP (Alg. 4)** | 2,927.6 | 0.3356 | **0.571** | 81.89% | 2.25 |
| **Brexit (EC-N)** | METIS | 3,794.4 | 0.6931 | 0.287 | 62.70% | 0.60 |
| | Louvain / Eva | 2,495.2 / 2,618.0 | 0.4830 / 0.4895 | 0.472 / 0.464 | 73.04% / 72.36% | 0.79 / 0.76 |
| | **PADS-LP (Alg. 4)** | 2,004.6 | **0.4145** | **0.534** | **77.08%** | **0.93** |
| **Referendum (EC-P)** | METIS | 1,446.0 | 0.7219 | -0.261 | 38.69% | 2.45 |
| | Louvain / Eva | 650.2 / 640.0 | 0.3163 / 0.3003 | 0.518 / 0.530 | 81.60% / 82.33% | 5.80 / 5.89 |
| | **PADS-LP (Alg. 4)** | 553.8 | **0.2211** | **0.596** | **87.04%** | **6.57** |
| **Referendum (EC-N)** | METIS | 1,448.0 | **0.0054** | **0.986** | **99.81%** | **24.71** |
| | Louvain / Eva | 853.2 / 822.8 | 0.0085 / 0.0093 | 0.985 / 0.983 | 99.78% / 99.67% | 10.85 / 14.88 |
| | **PADS-LP (Alg. 4)** | 2,107.4 | 0.0134 | 0.979 | 99.59% | 18.57 |

On strictly unseen cascades, PADS-LP achieves the lowest test variance and highest alignment, accuracy, and density on both *Brexit EC-N* and minority *Referendum EC-P*, while covering 1.7×–2.6× more users than fragmented Louvain/Eva on *Brexit EC-P* and *Referendum EC-N* with strong out-of-sample alignment.

#### (B) Stance-Free Temporal Predictive Validation (*VoterFraud2020*, 55 Days, 1.67M Nodes, 11M Edges)

To test whether early cores predict future activity without using stance metrics in evaluation, we take early cumulative retweet snapshots $E(t_1)$—post-election Day 14 (Nov 5; 550k users) and Day 21 (Nov 12; 1.06M users)—detect cores strictly from edges observed up to Day $t_1$, and evaluate those early user sets exclusively on **newly formed future edges** $E(\text{Day 55}) \setminus E(t_1)$ arriving through Day 55 (ignoring all edges already present at Day $t_1$):

*Table B: Stance-Free Future Structural Dynamics on VoterFraud2020 (Day 14 & Day 21 to Day 55).*

| Split ($t_1$) | Side | Core Nodes | Future Edges/User (PADS-H vs. Non-Core) $\uparrow$ | New Recruits/User (PADS-H vs. Non-Core) $\uparrow$ | Future Internal Density (PADS-H vs. High-Deg / Non-Core) $\uparrow$ | Day-55 Persistence (PADS-H vs. Neg-DSD) $\uparrow$ |
|---|---|---:|---:|---:|---:|---:|
| **Day 14** | Pos | 685 | **1,092.9** vs. 9.7 (112×) | **318.2** vs. 1.7 (188×) | **18.47** vs. 2.68 / 2.73 (6.9×) | **70.8%** vs. 67.6% |
| **Day 14** | Neg | 1,232 | **2,938.1** vs. 19.7 (149×) | **296.3** vs. 0.9 (322×) | **47.78** vs. 27.12 / 6.34 (1.8×) | **73.8%** vs. 72.9% |
| **Day 21** | Pos | 2,015 | **1,783.3** vs. 8.8 (203×) | **116.6** vs. 0.3 (441×) | **51.25** vs. 26.41 / 2.33 (1.9×) | **77.7%** vs. 77.6% |
| **Day 21** | Neg | 1,451 | **658.9** vs. 2.9 (226×) | **107.9** vs. 0.3 (397×) | **25.46** vs. 6.67 / 0.96 (3.8×) | **77.9%** vs. 77.3% |

Each early PADS-H core contains only 0.12%–0.22% of users at split $t_1$, yet its users participate in **112×–226× more future edges per user** and connect to **188×–441× more newly arriving users per user** who join after Day $t_1$ than same-side non-core users. Counting only future edges formed *between* two users inside the same early set, PADS-H cores sustain **1.8×–6.9× higher future internal density** than size-matched High-Degree hubs (distinguishing cohesive interacting cores from isolated broadcast accounts). Finally, re-running detection on the full Day-55 graph shows **70.8%–77.9%** of early PADS-H core users persist in the final core, leading Neg-DSD (67.6%–77.6%) across all four date-side pairs.

#### (C) Independent Downstream Polarization Mitigation

We evaluate whether intervening on detected cores reduces three independent global polarization metrics—Friedkin–Johnsen polarization (`FJP`), controversy (`FJC`), and Random Walk Controversy (`RWC`) (all outside PADS's objective). For each pair of opposing target sets (PADS-H, Neg-DSD, MaxFlow-W, High-Degree, and Non-PADS), we add cross-group bridge edges by sampling endpoints with probability proportional to $\deg(v)/(|v.s|+0.01)$ (favoring central, more moderate users; 200 added edges, 5 seeds per dataset), comparing against uniform Random bridging and dedicated mitigation baselines (`MHT`, `ROV`, `RePBubLik+`):

*Table C: Mean Relative Polarization Reduction (%) Averaged Across All 6 Datasets.*

| Intervention Target / Method | `FJP` Red. % $\uparrow$ | `FJC` Red. % $\uparrow$ | `RWC` Red. % $\uparrow$ | Total Time (s) $\downarrow$ |
|---|---:|---:|---:|---:|
| **PADS-H Core** | **13.79** | **9.93** | **6.30** | 0.017 (0.005 ECC) |
| Neg-DSD Core | 13.44 | 9.64 | 6.10 | 0.028 (0.016 ECC) |
| MaxFlow-W Core | 13.33 | 9.53 | 6.06 | 0.322 (0.309 ECC) |
| High-Degree | 12.49 | 8.74 | 5.66 | 0.012 |
| Random (All) / Non-PADS Users | 12.26 / 8.88 | 8.55 / 5.70 | 4.86 / 3.70 | 0.068 / 0.089 |
| MHT / ROV / RePBubLik+ | 12.53 / 11.41 / 4.16 | 8.81 / 7.97 / 2.60 | 5.01 / 5.38 / 2.39 | 8.9 / 7,672 / 42,050 |

Bridging PADS-H cores cuts global polarization substantially more than Non-PADS users (**+55% FJP / +74% FJC / +70% RWC**) and Random, and outperforms Neg-DSD, MaxFlow-W, High-Degree, MHT, ROV, and RePBubLik+ across all three external metrics in just 0.017 s.

### W3: Theoretical Precision (Eq. (8)–(9) and Theorem 4.2)

Both mathematical critiques are right, and we will revise Sections 4.1 and 4.4 precisely:

1. **Nonnegative upper bound and unconditional iteration bound in Eq. (8)–(9)**:
   - Replace $W_{\max} = \max_{e\in E} W(e)$ with $W_{\max}^+ := \max\bigl(\lbrace 0\rbrace \cup \lbrace W(e) : e \in E\rbrace\bigr) \ge 0$ (well-defined even when $E=\emptyset$ or all $W(e) \le 0$).
   - Change `<` to **`<=`** in Algorithm 2 line 15 (`if f(S) + mg <= f_max then count <- count + 1`), ensuring `count` resets **only on a strict improvement** $f_\theta(S') \gt f_{\max}$ (eliminating zero-gain plateau loops); update line 19 to `if f(S) = f_max and (mg <= 0 or v_next = None) then B <- S` so the lazy snapshot never drops a peak when $mg = 0$; and guard deletion in line 13 with $|S| \gt 1$ so $S \neq \emptyset$ always holds (for $n=1$, return $V$ trivially).
   - For any simple undirected graph (no self-loops, so $\Delta \le n - 1$) with $|\mathcal{X}| \ge 2$ and $\theta \ge 0$, iteration 1 inserts $v_0$ to form $S_1 = \lbrace v_0\rbrace$ and sets $f_{\max} = f_\theta(S_1) = 0$ (so $f_{\max} \ge 0$ thereafter and $\mathrm{OPT} \ge 0$). Because $\theta \ge 0$ and $\bar{H}_S \ge 0$, every nonempty $S \subseteq V$ satisfies

     $$f_\theta(S) \le D(S) \le \frac{\Delta}{2} W_{\max}^+$$

     (tightening the paper's $(n-1)W_{\max}/2$ bound).
   - **Case 1 ($\mathrm{OPT} = 0$, which includes $W_{\max}^+ = 0$, i.e., $E=\emptyset$ or all $W(e) \le 0$)**: Every nonempty $S$ satisfies $f_\theta(S) \le 0 = f_\theta(S_1)$, so no strict improvement above $f_{\max}$ exists, `count` never resets, and Algorithm 2 terminates in **$I \le M + 1$** iterations (avoiding division by $\delta_{\min}$).
   - **Case 2 ($\mathrm{OPT} \gt 0$, hence $W_{\max}^+ \gt 0$)**: Along any chain of single-vertex additions from a single-node set ($\lbrace v\rbrace$, with $f_\theta = 0$) to an optimal set $S^*$ (score $\mathrm{OPT} \gt 0$), at least one single-vertex step strictly increases $f_\theta$, so the tightened symmetric-difference set (replacing $\bigl||S'|-|S|\bigr| \le M+1$ in Eq. (8)) is guaranteed nonempty:

     $$\delta_{\min} := \min\bigl\lbrace f_\theta(S') - f_\theta(S) : \emptyset \neq S, S' \subseteq V, |S \triangle S'| \le M+1, f_\theta(S') \gt f_\theta(S)\bigr\rbrace \gt 0.$$

     Starting from iteration 1 ($f_{\max}=0$), each strict improvement raises $f_{\max}$ by at least $\delta_{\min}$ within at most $M+1$ single-vertex moves, followed by at most $M$ trailing non-improving steps after the final improvement, giving the unconditionally valid bound (also fixing Eq. (9)'s leading $M$ to $M+1$):

     $$I \le (M + 1)\left(1 + \left\lfloor \frac{\Delta W_{\max}^+}{2\delta_{\min}} \right\rfloor\right).$$

2. **Signed-WDS assumptions and $\mathrm{OPT}=0$ qualification in Theorem 4.2**:
   - **Cited assumptions [50]**: Reference `[50]` (**Theorem 1 & Corollary 1**) proves via reduction from Maximum Clique that unless $\mathrm{P}=\mathrm{NP}$, the Density Contrast Subgraph problem $\mathrm{DCS_{AD}}$—equivalently signed-WDS maximizing $g(S) = \frac{\sum_{e\in E_S} w(e)}{|S|}$ with arbitrary signed weights $w(e) \in \mathbb{R}$ ($+1$ on edges and $-(|E|+1)$ on non-edges in the reduction)—admits no polynomial-time $O(n^{1-\varepsilon})$-approximation on instances with $\mathrm{OPT_{WDS}} \gt 0$.
   - **Normalization to $[-1, 1]$**: Given any signed-WDS instance with $\mathrm{OPT_{WDS}} \gt 0$, setting $M_w := \max_{e\in E} |w(e)| \gt 0$, $W(e) := w(e)/M_w \in [-1, 1]$, uniform stance $L(v) = s_0$ (with $|\mathcal{X}| \ge 2$), and any $\theta \ge 0$ yields $f_\theta(S) = g(S)/M_w$ for all nonempty $S$, preserving exact optima and multiplicative ratios with $\mathrm{OPT_{PADS}} = \mathrm{OPT_{WDS}}/M_w \gt 0$.
   - **$\mathrm{OPT}=0$ qualification**: Because every single-node set achieves $f_\theta(\lbrace v\rbrace) = 0$, $\mathrm{OPT_{PADS}} \ge 0$ always, and whenever $\mathrm{OPT_{PADS}} = 0$ any single-node set is trivially exact. We will explicitly qualify **Theorem 4.2** to **instances with $\mathrm{OPT_{PADS}} \gt 0$** (and $|\mathcal{X}| \ge 2$).

Please let us know if any remaining point would benefit from further clarification.

---

## Response to Reviewer 4qbh

Thank you for your thorough review and thoughtful questions. Below we add edge-consistency and overlap audits, full complexity proofs, ablations, three independent validations, and calibrated 10-run benchmarks across all seven datasets. We hope these additions address your concerns and would be grateful if you could reconsider your assessment.

### Q1 / W1: Objective–Edge-Label Consistency

You rightly observe that while $f_\theta(S) = D(S) - \theta \bar{H}_S$ directly penalizes negative edge weights in ECC-P, it does not *formally* forbid a label-pure subgraph whose node labels disagree with positive edge signs when edge weights and node stances come from independent classifiers.

1. **Empirical prevalence across all 6 datasets**: On **5/6 datasets** (*Abortion, Election, Gun, Partisanship, Referendum*), PADS-H ($\theta=1$) has **0.00%** wrong-side nodes, **0.00%** cross-stance edges, and **0.00%** sign-inconsistent edges in both ECC-P and ECC-N. On *Brexit*, ECC-N has **0.00%** inconsistency and ECC-P has only **0.75%** (3/398) wrong-side nodes, **1.72%** cross-stance edges, and **0.039%** (7/17,810) sign-inconsistent edges—compared to 14.2%–17.2% wrong-side nodes and 5.5%–9.4% cross-stance edges for KM-config, and 4.1% wrong-side nodes / 6.7% cross-stance edges for GIN.
2. **Independent raw post-level edges & explicit consistency filter**: When edge signs are computed directly from raw post-level cascade polarities in *Brexit* and *Referendum* (independent of user-mean stances), graph-wide edge-vs-endpoint mismatch is **22.67%** (*Brexit*) and **1.67%** (*Referendum*), dropping to **9.91% / 7.73%** (*Brexit* ECC-P/N) and **1.21% / 0.06%** (*Referendum* ECC-P/N) inside PADS-H cores. Applying an explicit consistency filter $W_{\text{aligned}}(u,v) = W(u,v)\cdot\mathbb{I}[\operatorname{sign}(s_u)=\operatorname{sign}(s_v)=\operatorname{sign}(W(u,v))]$ on raw post-level weights recovers closely matching cores (**Jaccard = 0.880 / 0.877** on *Brexit*; **0.859 / 0.993** on *Referendum*). We will add this optional filter and empirical prevalence analysis to Sections 3 and 6.

### Q2 / W2: Independence of ECC-P & ECC-N and Node Overlap Rate

Measuring raw, un-postprocessed overlap $|S_\theta^+ \cap S_\theta^-|$ across **all 6 datasets $\times$ 6 $\theta$ values** ($\lbrace 0, 0.2, 0.5, 1, 2, 5\rbrace$, 36 settings total):

- **PADS-H exhibits 0 overlapping nodes (0.00% overlap) in all 36/36 settings**, as well as 0.00% overlap on 1.67M-node *VoterFraud2020*. By contrast, DITH suffers **88.0%** overlap (346 nodes) on *Brexit* and **98.5%** (390 nodes) on *Referendum*.
- **Why & formal safeguard**: Because $D_{-W}(S) = -D_W(S)$, any dense positive core ($D_W \gt 0$) yields strictly negative density ($f_\theta \lt 0$) under $-W$ and is strictly worse than any single-node set ($f_\theta(\lbrace v\rbrace) = 0$) in the opposing run; seeding from opposing label sets $\mathcal{L}^+,\mathcal{L}^-$ separates search trajectories further. Moreover, Appendix B.1 already explicitly excludes any overlapping nodes from belonging to a single core, and on pathological mixed-sign graphs strict mutual exclusion can also be enforced trivially by masking $S_\theta^+$ when solving $S_\theta^-$ without requiring expensive joint combinatorial optimization.

### Q3 / W3: Complexity, Convergence, Memory & Parameter Sensitivity of PADS-H

1. **Priority-key updates, exact worst-case complexity, convergence, memory & approximability**:
   - **Time & heap updates**: Each vertex transfer $v_t$ performs 1 pop ($O(\log n)$ amortized in Fibonacci heaps, or worst-case in binary heaps/balanced BSTs), 1 push ($O(1)$ amortized / $O(\log n)$ worst-case), and updates the keys of $\deg(v_t)$ neighbors ($O(\deg(v_t)\log n)$ since signed edges can either increase or decrease priority keys). Scanning the top elements across the $2|\mathcal{X}|$ heaps with incremental entropy tracking takes $O(|\mathcal{X}|)$ (constant for fixed $|\mathcal{X}|=5$). Total time is therefore

     $$O\left(m + \sum_{t=1}^{I}\bigl(\deg(v_t)\log n + |\mathcal{X}|\bigr)\right) = O\bigl(m + I(\Delta\log n + |\mathcal{X}|)\bigr),$$

     which also corrects the misplaced parentheses in Proposition 1's proof ($O((m+I\Delta)\log n) \to O(m + I(\Delta\log n + |\mathcal{X}|))$).
   - **Convergence, memory & approximability**: With `<=` in Algorithm 2 line 15, `mg <= 0 or v_next = None` in line 19, and $W_{\max}^+ := \max(\lbrace 0\rbrace \cup \lbrace W(e) : e\in E\rbrace)$, finite termination is unconditionally guaranteed in $I \le (M+1)\bigl(1 + \lfloor\frac{\Delta W_{\max}^+}{2\delta_{\min}}\rfloor\bigr)$ steps ($I \le M+1$ whenever $\mathrm{OPT}=0$, including $W_{\max}^+=0$; see dhA9 W3). Note that Proposition 1 already proves $O(n + m)$ memory (for adjacency lists, $2|\mathcal{X}|$ heaps with each vertex in at most one heap, handles, and best snapshot $B$), Proposition 2 already proves a tight $\Theta(1/n)$ worst-case ratio (consistent with Theorem 4.2's $n^{1-\varepsilon}$ inapproximability), and Table 6 already tests $|\mathcal{X}|$ sensitivity.
2. **Sensitivity across all 6 datasets** *(note: multi-dataset $\theta$-influence curves and iteration-by-iteration $f(S)$ local-optima escape curves across all 6 datasets were already conducted in our full-length version and anonymous GitHub repository—omitted from the 12-page submission for space—showing that larger $\theta$ smoothly trades density for purity and consecutive non-improving steps bypass local optima; below we report complete 6-dataset tabular sweeps)*:

*Exploration limit $M$ (mean across all 6 datasets):*

| $M$ | ECC-P Objective | Mean Iters (P) | ECC-N Objective | Mean Iters (N) | Mean Runtime (ms) |
|---:|---:|---:|---:|---:|---:|
| 0 | 9.883 | 212.2 | 12.922 | 160.8 | 3.0 |
| 10 | 10.027 | 267.5 | 13.058 | 176.8 | 4.8 |
| 25 | 10.027 | 285.0 | 13.106 | 219.7 | 5.7 |
| 50 | 10.040 | 335.2 | 13.657 | 278.0 | 5.6 |
| **100** | **10.077** | 403.8 | **14.345** | 389.3 | 5.3 |
| 200 | **10.077** | 503.8 | **14.345** | 489.3 | 5.6 |
| 500 | **10.077** | 803.8 | **14.345** | 789.3 | 10.5 |

Increasing $M$ up to 100 lets *Election* ECC-N escape a 5-node local optimum (objective rises from 1.317 to 5.445, size from 5 to 165) and *Gun* ECC-N escape at $M = 50$ (1.715 to 5.019). For $M = 100, 200, 500$, outputs are **100% identical across all 6 datasets on both ECC-P and ECC-N**, validating our default $M = 100$.

*Purity weight $\theta$ (mean across all 6 datasets):*

| $\theta$ | ECC-P $\bar{H}_S$ | ECC-P Var. ($\times 10^{-2}$) | ECC-P W.D. | ECC-N $\bar{H}_S$ | ECC-N Var. ($\times 10^{-2}$) | ECC-N W.D. |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.354 | 1.96 | 10.35 | 0.288 | 1.61 | 14.62 |
| 0.2 | 0.329 | 1.89 | 10.34 | 0.286 | 1.59 | 14.62 |
| 0.5 | 0.269 | 1.67 | 10.33 | 0.217 | 1.33 | 14.57 |
| **1.0** | 0.213 | 1.58 | 10.29 | 0.200 | 1.25 | 14.54 |
| 2.0 | 0.182 | 1.52 | 10.25 | 0.113 | 1.12 | 13.85 |
| 5.0 | 0.182 | 1.39 | 9.83 | 0.055 | 0.92 | 13.62 |

At $\theta = 1$, mean entropy and variance drop sharply while retaining **99.4%** (ECC-P) and **99.5%** (ECC-N) of mean weighted density; at $\theta \ge 2$, larger purity penalties trade density for tighter, even purer subsets (e.g., *Election* ECC-N tightens from 165 to 62 nodes), confirming $\theta \in [0.5, 1]$ as the practical knee.

- **Initialization**: On the four denser networks (*Brexit, Election, Partisanship, Referendum*), top-1/2/3/5/10 promising seeds and highest-degree seeding all converge to the **exact same core (Jaccard = 1.000)**. Random same-side seeding reduces mean objective $f$ by **10.8%** overall (**11.2%** ECC-P, **10.5%** ECC-N) and by **17.4%–38.6%** on sparser graphs (*Abortion*, *Gun* ECC-P, *Election*). Top-5 multi-start improves mean $f$ by only **+0.57%** (ECC-P) and **+1.25%** (ECC-N).
- **Label mapping**: Uniform 5-bin discretization outperforms coarse 2- and 3-bin settings (mean variance drops from 1.94 and 1.83 down to 1.58 on ECC-P, and from 1.61 and 1.40 down to 1.25 on ECC-N) while preserving dense cores on skewed stance distributions better than quantile or overly fine 10–15 bin settings (where mean ECC-N weighted density drops from 14.54 to 13.81), empirically supporting uniform 5-bin discretization.

### Q4 / W5: Independent Validations, Component Ablations & Noise Robustness

1. **Three independent, non-circular validations**: Core-based downstream polarization mitigation (FJP, FJC, RWC, GED; comparable polarization reduction in under 0.1 s vs. thousands of seconds for global optimizers) was already included in our full-length version and anonymous GitHub repository. We now extend it across all 6 datasets alongside two further independent validations detailed in our response to Reviewer dhA9 (W2): (A) 70% train / 30% unseen test cascade generalization for both ECC and EC, (B) stance-free temporal prediction on 1.67M-node *VoterFraud2020*, and (C) downstream global `FJP`/`FJC`/`RWC` polarization mitigation across all 6 datasets.
2. **Component ablations (all 6 datasets)**:
   - **Removing the purity term ($\theta = 0$ vs. $\theta = 1$)**: Mean $\bar{H}_S$ drops from 0.354 to 0.213 (ECC-P) and from 0.288 to 0.200 (ECC-N), reducing leaning variance by **19.2%** (from 1.96 to 1.58 $\times 10^{-2}$) and **22.5%** (from 1.61 to 1.25 $\times 10^{-2}$) while retaining **99.4% and 99.5%** of mean weighted density (10.35 vs. 10.29; 14.62 vs. 14.54).
   - **Disabling lazy updates**: Produces **100% identical outputs** across all 6 datasets (ECC-P & ECC-N), while lazy updates eliminate **14.2×–133.3×** peak-set snapshot copies (e.g., *Brexit*: 534 down to 7 copies; *Partisanship*: 1,007 down to 12; *Referendum*: 533 down to 4).
   - **Stance-classifier noise robustness** (6 datasets $\times$ 5 seeds, averaged over positive and negative sides; full table in CPAV response): Under Gaussian noise $\sigma = 0.05, 0.10, 0.20$, PADS-LP maintains **F1 = 0.986, 0.975, 0.949**; PADS-H maintains **F1 = 0.902–0.985** on dense *Brexit* and *Referendum* (0.853, 0.797, 0.718 overall) and under 5%–20% sign flips actively prunes misclassified nodes, keeping true-stance variance nearly flat (1.42 to 1.53 at 20% flips vs. Neg-DSD's 1.81 to 2.66).

### W6: Runtime Fairness, Breakdown & Memory Usage

As noted in Appendix B.1 and Section 6.2 (Fig. 5), our submission already converted `Neg-DSD` to optimized C++ `-O3` for language fairness and evaluated $\theta = 0$ on *VoterFraud2020* for objective fairness. Below we report a controlled 10-run untuned benchmark on identical hardware (AMD Ryzen R7 7735H, 32 GB RAM) with all fast ECC baselines compiled in C++ `-O3` (`PADS-H`, `Neg-DSD`, `MaxFlow-W`, `DITH`, `EIGENSIGN`, `KM-config`; `GIN` is PyTorch, `Surprise` is Python), logging phase breakdowns (Promising-value / ECC-P / ECC-N), same-objective ($\theta=0$) comparisons across all 7 graphs, and Peak RSS:

*Table R1: 10-Run Runtime Breakdown, Same-Objective ($\theta=0$) Comparison vs. Fastest Baseline (`Neg-DSD`), and Peak RSS Across All 7 Datasets.*

| Dataset | `PADS-H` ($\theta=1$) Total (Prom / P / N) | `PADS-H` ($\theta=0$) | `Neg-DSD` (C++) | Speedup ($\theta=1$ / $\theta=0$) | `PADS-H` Peak RSS$^\ast$ |
|---|---:|---:|---:|---:|---:|
| Abortion | 1.73 ms (0.00 / 1.53 / 0.20) | 1.92 ms | 2.79 ms | 1.61× / 1.45× | 11.1 MB |
| Brexit | 7.49 ms (2.13 / 4.58 / 0.78) | 9.61 ms | 17.49 ms | 2.33× / 1.82× | 45.7 MB |
| Election | 2.80 ms (0.10 / 1.50 / 1.20) | 9.57 ms | 22.55 ms | 8.06× / 2.36× | 30.6 MB |
| Gun | 0.40 ms (0.00 / 0.20 / 0.20) | 0.82 ms | 5.76 ms | 14.37× / 7.07× | 13.0 MB |
| Partisanship | 14.09 ms (3.89 / 5.35 / 4.85) | 14.88 ms | 31.38 ms | 2.23× / 2.11× | 51.5 MB |
| Referendum | 5.84 ms (1.84 / 0.63 / 3.37) | 9.14 ms | 13.93 ms | 2.39× / 1.52× | 32.7 MB |
| **VoterFraud (1.67M)** | **1.70 s** (0.30 / 0.96 / 0.43) | **1.66 s** | **10.47 s** | **6.16× / 6.32×** | 4.70 GB$^\ast$ |

*Table R2: 10-Run Runtimes of Slower ECC Baselines on the 6 Benchmark Datasets.*

| Dataset | `MaxFlow-W` | `DITH` | `EIGENSIGN` | `KM-config` | `GIN` (PyTorch) | `Surprise` (Python) |
|---|---:|---:|---:|---:|---:|---:|
| Abortion | 41.0 ms | 51.0 ms | 19.3 ms | 47.0 ms | 63.5 s | 227.4 s |
| Brexit | 426.0 ms | 181.9 ms | 54.0 ms | 166.7 ms | 469.3 s | 3,535.3 s |
| Election | 199.2 ms | 839.4 ms | 170.5 ms | 1,693.0 ms | 155.8 s | 10,120.8 s |
| Gun | 49.8 ms | 80.2 ms | 34.7 ms | 225.7 ms | 59.0 s | 472.0 s |
| Partisanship | 684.8 ms | 455.1 ms | 148.5 ms | 634.3 ms | 367.3 s | 11,659.3 s |
| Referendum | 453.4 ms | 64.2 ms | 12.5 ms | 62.7 ms | 223.8 s | 1,005.9 s |

**Speedup calibration & memory**: Against the fastest baseline (optimized C++ `Neg-DSD`), PADS-H averages **5.3× faster** across all 7 datasets (**5.2×** on the 6 benchmarks; **1.6×–14.4×** range; **6.2×** on 1.67M-node *VoterFraud2020*) at $\theta=1$, and **3.2× faster** (**2.7×** on the 6 benchmarks; **1.5×–7.1×**; **6.3×** on *VoterFraud2020*) under the **identical signed-WDS objective ($\theta=0$)**—widening its speedup at scale because PADS-H grows locally from the core rather than peeling the entire graph—while outperforming C++ `MaxFlow-W` (24×–124×), `DITH` (11×–300×), `KM-config` (11×–605×), and `EIGENSIGN` (2.1×–87×). We will update the Abstract and Section 6.2 to report these exact per-baseline ranges and clarify objective differences. ($^\ast$*Memory note*: to average repeated runs without reloading from disk, our timing harness kept 4 copies of the Boost graph in RAM; using in-place sign negation lowers PADS-H peak RSS to ~1.2 GB on 1.67M nodes, matching `O(n + m)` `Neg-DSD`'s 1.21 GB.)

### W7: PADS-LP Formal Specification, Convergence, Seed Sensitivity & Failure Cases

We will expand Section 5 with the complete formal specification (unifying the `>` vs. `>=` text discrepancy via an explicit majority threshold $\tau \in [0.5, 1)$, default $\tau=0.5$, and guarding $|N(v) \cap (\text{EC-P}\cup\text{EC-N})| \gt 0$):

- **Exact complexity, convergence & order stability**: We will tighten Section 5's loose $O(n^2)$ statement to exact $O(R \cdot m)$ for naive round scanning and **$O(n + m)$** via a frontier queue (each newly assigned node activates its incident edges at most once). Monotone Algorithm 4 (`U <- U \ {v}`) converges unconditionally in **4–26 synchronous rounds** and **3.5–13.6 asynchronous rounds** across all 6 datasets, with synchronous vs. 10-random-order asynchronous **Jaccard = 0.968–1.000** ($\ge 0.964$ on *Brexit*, $\ge 0.988$ on the other 5 graphs).
- **Threshold & initial-core sensitivity (Monotone Algorithm 4, default asynchronous sweep)**: Sweeping $\tau \in \lbrace 0.5, 0.6, 0.7, 0.8\rbrace$ smoothly trades coverage (e.g., *Brexit*: **75.3% to 68.4%**) for monotonically lower variance (EC-P: 0.0722 down to 0.0716; EC-N: 0.0754 down to 0.0626). PADS-LP is also stable to minor perturbations of the initial core: replacing PADS-H seeds with Neg-DSD or MaxFlow-W cores yields nearly identical ECs (**Jaccard = 0.992–1.000** across all 6 graphs; exact 1.000 self-consistency for PADS-H), while PADS-H core seeds consistently outperform random same-side seeds in EC density and purity (e.g., *Brexit* EC-P W.D. 10.24 vs. 9.62, Var 0.0722 vs. 0.0750; *Election* EC-P Var 0.0370 vs. 0.0385, W.D. 1.50 vs. 1.46; *Referendum* EC-N Var 0.0040 vs. 0.0055, W.D. 28.24 vs. 28.03).
- **Failure-case breakdown (Monotone Algorithm 4, $\tau=0.5$, default asynchronous sweep)**: Overall coverage ranges from **75.3%** (*Brexit*) to **95.5%** (*Gun*). Nodes left outside both ECs decompose cleanly into three categories: (i) **neutral users ($v.s=0$)** (611 on *Brexit*, 36 on *Referendum*, excluded by design), (ii) **cross-cutting boundary users** (70–2,253 nodes across the 6 graphs) whose neighbors predominantly belong to the opposing camp (excluded by design to preserve EC purity), and (iii) **disconnected components containing no seed** (928 / 6.3% on *Partisanship*, 41 / 1.4% on *Referendum*, remediable via per-component seeding).

### W4 & W8: Clarifying Pseudocode, Equations & Formatting

We respectfully clarify that the errors cited in **W4** (as well as Figure 6 in **W8**) appear to arise from PDF text-extraction artifacts rather than errors in our submitted PDF:
- **Algorithm 2 (p. 4)**:
  - **Line 20 (l. 442)** is written using standard ternary syntax (`return f(B) > f(S) ? B : S;`), not `!= B; S;`.
  - **Line 3 (l. 422)** is written cleanly as $v_{\text{next}} = \arg\max_{v \in V, v.s \in \mathcal{L}} v.\mathit{pv}$ (matching Algorithm 1 line 1), not $\arg\max_{v\in V\setminus S}\mathcal{L}\cdot \mathit{pv}$.
  - **Line 4 (l. 423)** pushes $(0, v_{\text{next}}.\mathit{pv}, v_{\text{next}})$ into $T_{v_{\text{next}}.s}$, which matches the tuple format $(v.\mathit{pk}, v.\mathit{pv}, v)$ defined directly above Algorithm 2 (p. 4, l. 407) and explained below it (l. 444).
  - **Lines 12–13 (ll. 432–433)** use standard set-builder notation $\lbrace T_x.\mathrm{top}() \mid x \in \mathcal{X}\rbrace$ and $\lbrace S_x.\mathrm{top}() \mid x \in \mathcal{X}\rbrace$.
- **Equation (4) (p. 3, l. 257)** renders clean minus signs ($f_\theta(S) = D(S) - \theta \bar{H}_S$) with no comma.
- **Figure 6 (p. 7)** visually renders clean $\theta$ and $|D(S)|$ labels in the submitted PDF (automated PDF text extractors map matplotlib's embedded Computer Modern glyphs to `µ` and `jD(S)j`).
- **Figure 2 (p. 2) & ACM placeholders (W8)**: Figure 2 consistently refers to `(top)` and `(bottom)` in both caption and text (never missing `(a)/(b)` sublabels), and `Woodstock, NY` / `2018` / `XXXXXXX` are default `acmart` double-blind review template placeholders.

For maximum clarity and portability, in the revision we will still rewrite Algorithm 2 line 20 as explicit `if–then–else`, add explicit $|S| \gt 1$ and `<=` guards in lines 13/15 (and `mg <= 0 or v_next = None` in line 19), fix minor notation slips (`S_x` $\to$ `S` on p. 4 l. 404; align $\mathrm{Sim}(u,v)=1-|u.s-v.s|/2$ on p. 3), re-export Figure 6 with standard Unicode font embedding, replace default `acmart` placeholders with ACM Web 2027 metadata, optionally add `(a)/(b)` labels to Figure 2, and fix Table 5's genuine `"Average Learning"` $\to$ `"Average Leaning"` typo.

Please let us know if we can clarify any remaining detail.

---

## Response to Reviewer eXTn

Thank you for your time and constructive feedback on our paper. Below we clarify our baseline selection (covering the newest methods adaptable to PADS) and provide results across all datasets and methods. We hope these results address your concerns and would be grateful if you could reconsider your assessment.

### W1 & Q: Clarifying "PADS Solutions in Previous Works" & Most Recent Adaptable Baselines

We apologize if our wording suggested that prior works solved PADS. **PADS (Purity-Aware Densest Subgraph) is a new problem formulated for the first time in this paper**, so no existing algorithm directly optimizes the PADS objective. To provide an up-to-date comparison, we selected **recent and standard methods adaptable to PADS** across four related families:
1. *Densest subgraph methods*: weighted/unweighted **MaxFlow** `[27, 9]` and signed densest subgraph **Neg-DSD** `[46]`;
2. *Polarized dense subgraph methods*: **DITH** `[24]` and **EIGENSIGN** `[8]`;
3. *Core-periphery methods* following **Salloum et al.** `[45]`: **Surprise** `[40]` and **KM-config** `[33]`;
4. *Neural baseline*: **GIN** `[48]` trained directly on our PADS objective $f_\theta(S)$.

For EC detection, we likewise selected the most recent adaptable baselines: **Louvain** `[7]`, **METIS** `[31]`, **Eva** `[16]`, and **Cascade** `[41]`. Our Related Work also covers recent 2023–2024 studies on dense subgraphs (`[29, 49, 53]`) and echo chambers (`[3, 4, 21, 30, 39, 52]`). In the revision, we will make this baseline-selection framing explicit in Sections 2 and 6.

### W2 & Q: Complete, Uniform Evaluations Across ALL Datasets and ALL Methods

Due to page limits, the submitted manuscript presented representative subsets in the main tables (e.g., ECC-P in Tables 2–3 and *Brexit* in Table 4), while **complete data and results across all datasets and baselines—including additional experiments not detailed in the paper (such as full ECC-N metrics, opinion-dynamics/diffusion analyses, and per-dataset breakdowns)—are available in our anonymous GitHub repository (linked in Section 6)**, and the conclusions remain consistent across all datasets.

To make verification direct here, below we report the **complete, uniform results across all 6 datasets** (plus 1.67M-node *VoterFraud2020* for scalability and temporal prediction) and **all methods**, freshly executed under one unified pipeline (normalized $\theta=1.0$ throughout and uniform self-loop accounting; all main-paper tables will be updated to this unified pipeline).

#### (a) Complete ECC-P & ECC-N Results Across All 6 Datasets & All 8 ECC Methods (`Var.` $\times 10^{-2}\downarrow$ / `W.D.` $\uparrow$; **bold** marks lowest variance among valid dense cores)

| Dataset (Side) | MaxFlow-W | Neg-DSD | DITH | EIGENSIGN | Surprise | KM-config | GIN | **PADS-H ($\theta=1$)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Abortion (P)** | 1.88 / 2.06 | 1.61 / 2.02 | 1.85 / 1.14 | 4.01 / 1.33 | 6.36 / 0.17 | 4.18 / 0.00 | 1.95 / 1.99 | **1.05** / 1.90 |
| **Abortion (N)** | 1.87 / 1.34 | 1.97 / 1.31 | 1.66 / 0.87 | 8.64 $^\dagger$ / 0.00 | 5.08 / 0.07 | 4.05 / 0.00 | 2.01 / 1.26 | **0.35** / 0.91 |
| **Brexit (P)** | **3.29** / 27.85 | 3.58 / 27.93 | 2.85 $^\ast$ / 0.51 | 3.45 / 27.05 | 4.42 / 25.39 | 18.92 / 8.78 | 5.71 / 26.90 | 3.56 / 27.93 |
| **Brexit (N)** | 2.96 / 13.44 | 2.85 / 13.44 | 6.07 $^\ast$ / 1.21 | 1.86 $^\dagger$ / 0.24 | 8.28 / 9.93 | 31.03 / 4.17 | 3.89 / 13.19 | **2.43** / 13.42 |
| **Election (P)** | 0.81 / 7.17 | 0.81 / 7.17 | 53.43 / 0.06 | 1.04 / 6.95 | 1.44 / 5.85 | 5.66 / 1.19 | 1.12 / 6.99 | **0.75** / 7.17 |
| **Election (N)** | 2.65 / 5.86 | 2.65 / 5.86 | 0.00 $^\ast$ / 1.14 | 0.00 $^\dagger$ / 0.00 | 4.42 / 4.12 | 7.25 / 1.71 | 3.39 / 5.56 | **2.44** / 5.84 |
| **Gun (P)** | 1.57 / 2.45 | 1.63 / 2.45 | 1.91 / 1.49 | 0.00 $^\dagger$ / 0.00 | 3.72 / 0.21 | 1.14 / 0.00 | 2.01 / 1.95 | **0.87** / 1.91 |
| **Gun (N)** | 0.73 / 5.02 | 0.70 / 5.02 | 0.75 / 1.64 | 1.59 / 2.74 | 5.28 / 0.45 | **0.15** / 2.90 | 0.73 / 4.95 | 0.70 / 5.02 |
| **Partisanship (P)** | 1.63 / 5.13 | 1.63 / 5.13 | 1.41 / 4.57 | **0.85** / 4.50 | 2.69 / 1.29 | 1.22 / 0.35 | 1.15 / 4.90 | 1.14 / 5.07 |
| **Partisanship (N)** | 1.71 / 3.57 | 1.83 / 3.57 | 1.69 / 2.81 | 0.00 $^\dagger$ / 0.00 | 2.88 / 0.66 | 0.90 / 0.28 | **1.29** / 3.32 | 1.52 / 3.56 |
| **Referendum (P)** | 2.67 / 17.67 | 2.46 / 17.78 | 0.27 $^\ast$ / 0.91 | 0.00 $^\dagger$ / 0.00 | 3.45 / 17.04 | 16.91 / 10.14 | 6.44 / 17.00 | **2.12** / 17.76 |
| **Referendum (N)** | **0.05** / 58.51 | **0.05** / 58.51 | 0.03 $^\ast$ / 0.98 | 0.09 / 54.85 | 0.11 / 57.28 | 0.37 / 9.00 | **0.05** / 58.46 | **0.05** / 58.51 |

*Notes*: $^\dagger$**EIGENSIGN** produces a degenerate opposing side (1–16 stray nodes, `0.00–0.24` W.D.) on all 6 datasets. $^\ast$**DITH** produces 88.0%–98.5% overlap or 6-node degeneracy on *Brexit*, *Election*, and *Referendum* (on *Brexit*, removing 346 overlapping nodes leaves two positive-leaning fragments). On *Partisanship*, **KM-config** outputs broad sparse clusters (4,878–4,997 nodes, `0.28–0.35` W.D.) rather than compact cores. Pure-density baselines (`MaxFlow-W`, `Neg-DSD`) optimize density alone without a purity term. Across all 12 dataset–sides, **PADS-H wins/ties variance on 8/12 sides and attains the highest (or tied-highest) PADS objective $f_1(S)$ on 10/12** (beating/tying Neg-DSD on **11/12**), retains **94.9%** of Neg-DSD's density on average (**98.8%–100%** on the 4 denser networks), and executes in **0.4–14.1 ms** (vs. Surprise 227–11,659 s, GIN 59–469 s; full per-dataset runtimes are reported in Tables R1–R2 above).

#### (a2) Complete Average Leaning and Core Sizes (Including Unweighted MaxFlow)

*(Format: `Average Leaning (Core Size)`; bold marks largest non-degenerate magnitude.)*

| Dataset (Side) | MaxFlow-W | MaxFlow-U | Neg-DSD | DITH | EIGENSIGN | Surprise | KM-config | GIN | **PADS-H ($\theta=1$)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Abortion (P)** | +0.707 (234) | +0.449 (77) | +0.722 (306) | +0.693 (77) | +0.490 (43) | +0.589 (350) | +0.568 (12) | +0.697 (349) | **+0.773** (143) |
| **Abortion (N)** | -0.601 (277) | -0.499 (178) | **-0.602** (260) | -0.591 (24) | -0.388 $^\dagger$ (2) | -0.488 (291) | -0.297 (8) | -0.584 (499) | -0.500 (56) |
| **Brexit (P)** | +0.645 (389) | +0.592 (403) | +0.645 (388) | +0.675 $^\ast$ (47) | +0.603 (366) | +0.594 (513) | +0.525 (639) | +0.575 (386) | **+0.647** (398) |
| **Brexit (N)** | -0.708 (153) | -0.526 (323) | -0.711 (151) | +0.615 $^\ast$ (62) | -0.157 $^\dagger$ (16) | -0.513 (415) | -0.564 (1,023) | -0.667 (156) | **-0.728** (140) |
| **Election (P)** | +0.464 (227) | +0.443 (261) | **+0.465** (222) | +0.104 (33) | +0.439 (287) | +0.424 (742) | +0.385 (1,513) | +0.444 (219) | +0.462 (241) |
| **Election (N)** | **-0.472** (166) | -0.420 (180) | -0.471 (163) | -0.982 $^\ast$ (6) | -0.001 $^\dagger$ (1) | -0.469 (586) | -0.411 (1,087) | -0.424 (164) | -0.465 (165) |
| **Gun (P)** | +0.706 (20) | +0.703 (19) | +0.703 (19) | +0.577 (22) | +0.082 $^\dagger$ (1) | +0.688 (283) | +0.563 (9) | +0.648 (440) | **+0.742** (80) |
| **Gun (N)** | -0.851 (62) | -0.847 (65) | -0.850 (67) | -0.857 (54) | -0.756 (326) | -0.731 (479) | **-0.918** (37) | -0.854 (61) | -0.850 (67) |
| **Partisanship (P)** | +0.291 (590) | +0.251 (642) | +0.294 (536) | +0.276 (658) | +0.239 (794) | **+0.311** (166) | +0.237 (4,997) | +0.250 (650) | +0.291 (502) |
| **Partisanship (N)** | -0.244 (482) | -0.198 (607) | **-0.250** (424) | -0.241 (414) | -0.063 $^\dagger$ (1) | -0.240 (187) | -0.174 (4,878) | -0.204 (554) | -0.246 (409) |
| **Referendum (P)** | +0.677 (155) | +0.634 (144) | +0.672 (136) | -0.965 $^\ast$ (13) | +1.000 $^\dagger$ (1) | +0.638 (115) | +0.513 (370) | +0.603 (148) | **+0.687** (129) |
| **Referendum (N)** | **-0.986** (400) | -0.985 (402) | **-0.986** (401) | -0.986 $^\ast$ (6) | -0.985 (643) | -0.984 (439) | -0.983 (749) | **-0.986** (389) | **-0.986** (401) |

*Unweighted MaxFlow (`MaxFlow-U`) Variance ($\times 10^{-2}$) / Weighted Density / Runtime*: Abortion `3.82 / 1.49` (P), `2.25 / 1.27` (N), 35.4 ms; Brexit `4.08 / 27.12` (P), `7.48 / 11.30` (N), 350.2 ms; Election `1.09 / 7.08` (P), `2.69 / 5.61` (N), 158.6 ms; Gun `1.63 / 2.45` (P), `0.76 / 5.01` (N), 41.0 ms; Partisanship `1.23 / 4.93` (P), `1.15 / 3.34` (N), 673.0 ms; Referendum `3.39 / 17.49` (P), `0.05 / 58.51` (N), 385.6 ms. Across all 12 dataset–sides, `MaxFlow-U` never improves over the better of `MaxFlow-W` and `PADS-H` in the PADS objective $f_1(S)$ or average leaning magnitude.

#### (b) Complete Inter-ECC Segregation Across All 6 Datasets (`E-I` $\downarrow$ / `RWC` $\uparrow$)

| Dataset | MaxFlow-W | Neg-DSD | GIN | **PADS-H ($\theta=1$)** |
|---|---:|---:|---:|---:|
| Abortion | -0.994 / 0.944 | -0.994 / 0.949 | -0.993 / 0.932 | **-1.000 / 1.000** |
| Brexit | -0.982 / 0.803 | -0.982 / 0.798 | -0.981 / 0.790 | **-0.985 / 0.817** |
| Election | **-0.989** / 0.892 | -0.988 / 0.891 | **-0.989 / 0.895** | **-0.989 / 0.895** |
| Gun | **-1.000 / 1.000** | **-1.000 / 1.000** | **-1.000 / 1.000** | **-1.000 / 1.000** |
| Partisanship | -0.997 / 0.967 | -0.997 / 0.969 | -0.995 / 0.958 | **-0.998 / 0.979** |
| Referendum | -0.995 / 0.926 | -0.995 / 0.930 | -0.995 / 0.925 | **-0.996 / 0.932** |

PADS-H achieves the best (or tied-best) E-I Index and RWC on **all 6/6 datasets**.

#### (c) Complete EC Detection Across All 6 Datasets & All 5 EC Methods (Variance $\downarrow$ / Aligned Leaning $\uparrow$ / Weighted Density $\uparrow$, where Aligned Leaning equals `+A.L.` for EC-P and `-A.L.` for EC-N)

| Dataset (Side) | Cascade$^\ddagger$ | METIS | Louvain | Eva$^{\text{§}}$ | **PADS-LP (Alg. 4)** |
|---|---:|---:|---:|---:|---:|
| **Abortion (P)** | N/A | 0.078 / 0.419 / 1.18 | 0.092 / 0.282 / 0.74 | 0.091 / 0.324 / 0.76 | **0.048 / 0.442 / 1.19** |
| **Abortion (N)** | N/A | 0.108 / 0.282 / 0.58 | 0.041 / 0.477 / 1.03 | 0.037 / **0.487 / 1.04** | **0.033** / 0.460 / 0.92 |
| **Brexit (P)** | 0.408 / 0.480 / 7.86 | 0.335 / 0.545 / 8.89 | 0.304 / 0.567 / 9.47 | 0.295 / 0.565 / 9.71 | **0.072 / 0.773 / 10.24** |
| **Brexit (N)** | 0.481 / 0.439 / 3.49 | 0.550 / 0.353 / 3.01 | 0.471 / 0.494 / 3.27 | 0.460 / 0.498 / 3.45 | **0.075 / 0.810 / 4.89** |
| **Election (P)** | N/A | 0.163 / 0.235 / 1.07 | 0.057 / 0.401 / **1.78** | TO (>15m) | **0.037 / 0.420** / 1.50 |
| **Election (N)** | N/A | 0.132 / 0.564 / 1.05 | 0.106 / 0.444 / **1.23** | TO (>15m) | **0.081 / 0.630** / 1.11 |
| **Gun (P)** | N/A | 0.192 / 0.326 / 0.93 | 0.045 / 0.530 / 1.12 | 0.042 / 0.530 / 1.08 | **0.033 / 0.533 / 1.31** |
| **Gun (N)** | N/A | 0.051 / 0.616 / 1.67 | 0.083 / 0.541 / 0.96 | **0.037 / 0.684 / 1.83** | 0.039 / 0.616 / 1.62 |
| **Partisanship (P)** | N/A | 0.032 / 0.206 / 2.05 | **0.018 / 0.251 / 2.54** | TO (>15m) | **0.018** / 0.245 / 2.41 |
| **Partisanship (N)** | N/A | 0.015 / 0.167 / 1.42 | 0.013 / **0.185 / 1.67** | TO (>15m) | **0.012** / 0.173 / 1.45 |
| **Referendum (P)** | 0.536 / 0.232 / 5.93 | 0.664 / -0.253 $^{\sharp}$ / 3.03 | 0.263 / 0.480 / 7.43 | 0.196 / 0.531 / 8.13 | **0.067 / 0.665 / 8.85** |
| **Referendum (N)** | 0.077 / 0.932 / 25.48 | 0.009 / 0.981 / **36.91** | **0.003 / 0.984** / 25.70 | 0.004 / 0.983 / 25.73 | 0.004 / 0.980 / 28.24 |

*Notes*: $^\ddagger$Cascade `[41]` requires raw temporal propagation cascades, which exist only in *Brexit* and *Referendum* (the other 4 benchmarks do not include raw cascades); we will state this explicitly. $^{\text{§}}$Eva takes 33–167 s on the 4 smaller graphs and times out ($\gt 900$ s) on *Election* and *Partisanship*, whereas PADS-LP (Monotone Algorithm 4, $\tau=0.5$, matching Table A2 and our response to 4qbh W7; Paper Table 4's original non-monotone *Brexit* run gave virtually identical `0.072/0.774/10.34` and `0.075/0.811/4.88`) finishes in 0.01–0.07 s across all 6 graphs (over 30× faster than Louvain, whose slightly higher density on *Election*/*Partisanship* stems from fragmenting into smaller sub-communities covering 49%–67% of PADS-LP's users on *Election* and 78%–92% on *Partisanship* with higher variance). $^{\sharp}$On imbalanced *Referendum* ($v_+/v_-=0.27$), balanced METIS fails on minority EC-P (Aligned Leaning `-0.253`), whereas PADS-LP cleanly isolates it (`+0.665`, Variance `0.067`). Overall, PADS-LP achieves the **lowest (or tied-lowest) variance on 10/12 dataset–sides**. On 1.67M-node *VoterFraud2020*, we also report complete PADS-H ($\theta=1, 0$) vs. Neg-DSD runtime, memory, and temporal predictive benchmarks (matching Fig. 5; other ECC baselines do not scale to 1.67M nodes or degenerate on smaller graphs).

We will include all complete tables in the revised paper and appendix, and are happy to clarify any remaining details.

---

## Response to Reviewer CPAV

Thank you for your encouraging review and thoughtful suggestions! We appreciate your positive feedback on our problem formulation, theoretical analysis, and experiments. Below we answer your question on stance-inference noise sensitivity and address W1–W3 and S3.

### W1 & Q: Sensitivity of ECC/EC Boundaries to Stance Prediction Noise

To quantify membership-boundary sensitivity directly, we evaluated **PADS-H** (ECC), **PADS-LP** (EC), and **Neg-DSD** across **all 6 datasets $\times$ 5 seeds** under two stance-error models: (i) **additive Gaussian noise** $s'_v = \operatorname{clip}(s_v + \mathcal{N}(0,\sigma^2), -1, 1)$ for $\sigma \in \lbrace 0.05, 0.10, 0.15, 0.20, 0.30\rbrace$ (recomputing edge weights and discrete labels), and (ii) **random sign flips** ($p \in \lbrace 5, 10, 15, 20\rbrace$%, simulating stance-classifier misclassification).

*Table N1: Membership Stability (F1 Against Original Unperturbed ECC/EC Sets) and True-Stance Quality Under Noise (mean across positive and negative sides, all 6 datasets $\times$ 5 seeds; True Var ($\times 10^{-2}$) and True W.D. evaluate noisy-run cores on the original unperturbed stances; under sign flips, lower PADS-H F1 reflects desirable pruning of flipped nodes).*

| Perturbation | PADS-H F1 $\uparrow$ | PADS-LP F1 $\uparrow$ | PADS-H True Var $\downarrow$ | Neg-DSD True Var $\downarrow$ | PADS-H True W.D. $\uparrow$ |
|---|---:|---:|---:|---:|---:|
| Clean ($\sigma=0$) | 1.000 | 1.000 | **1.42** | 1.81 | 12.42 |
| Gaussian ($\sigma=0.05$) | 0.853 | **0.986** | **1.46** | 1.80 | 12.39 |
| Gaussian ($\sigma=0.10$) | 0.797 | **0.975** | **1.52** | 1.78 | 12.30 |
| Gaussian ($\sigma=0.20$) | 0.718 | **0.949** | **1.65** | 1.80 | 12.03 |
| Sign-Flip ($p=5$%) | 0.885 | **0.962** | **1.45** | 1.89 | 11.70 |
| Sign-Flip ($p=10$%) | 0.781 | **0.892** | **1.57** | 1.93 | 10.65 |
| Sign-Flip ($p=20$%) | 0.582 | **0.777** | **1.53** | 2.66 | 9.38 |

*Table N2: Per-Dataset Stance-Noise Stability and True-Stance Purity (5-seed mean across positive and negative sides; True Var. $\times 10^{-2}$).*

| Dataset | PADS-LP F1 ($\sigma=0.10$) | PADS-LP F1 ($\sigma=0.20$) | PADS-H F1 ($\sigma=0.05$) | PADS-H F1 ($\sigma=0.10$) | PADS-H F1 (Flip 5%) | True Var. at $\sigma=0.10$: **PADS-H** vs. Neg-DSD $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| **Referendum** | **0.992** | **0.987** | 0.985 | 0.970 | 0.967 | **1.08** vs. 1.12 |
| **Brexit** | **0.968** | **0.958** | 0.970 | 0.945 | 0.945 | **3.01** vs. 3.24 |
| **Election** | **0.975** | **0.948** | 0.956 | 0.924 | 0.748 | **1.63** vs. 1.73 |
| **Partisanship** | **0.952** | **0.884** | 0.858 | 0.766 | 0.920 | **1.37** vs. 1.70 |
| **Gun** | **0.994** | **0.983** | 0.803 | 0.703 | 0.855 | **0.94** vs. 1.06 |
| **Abortion** | **0.970** | **0.935** | 0.545 | 0.476 | 0.875 | **1.11** vs. 1.81 |

Looking closer at the per-dataset results explains how each component behaves:
1. **EC boundaries (`PADS-LP`) stay very steady under noise**: Even at $\sigma=0.20$ (10% of the full $[-1,1]$ range), PADS-LP retains **F1 = 0.949** (Jaccard 0.905), and **F1 = 0.962** under 5% sign flips, because neighborhood majority aggregation buffers individual stance errors.
2. **Dense stability, universal purity advantage, and active pruning of misclassified nodes**: On dense networks, PADS-H boundaries barely shift (*Referendum*: **F1 = 0.985, 0.970, and 0.949** at $\sigma=0.05, 0.10, 0.20$; *Brexit*: **F1 = 0.970, 0.945, and 0.902**; *Election*: **F1 = 0.956 and 0.924** at $\sigma=0.05$ and $0.10$). Across **all 6/6 datasets** at $\sigma \le 0.10$, PADS-H maintains strictly lower true-stance variance than Neg-DSD (on sparser graphs such as *Abortion* and *Gun*, where fixed $\theta=1$ is comparable to weighted density, Gaussian jitter across discrete bin edges increases boundary turnover while keeping true-stance variance well below Neg-DSD's). Under sign-flip errors, a purity-aware detector *should* eject nodes whose observed stances flip to the opposing side: PADS-H's lower membership F1 at $p=20$% reflects **active pruning of misclassified users**, keeping true-stance variance nearly flat (**1.42 to 1.53**, +8%) while structure-only Neg-DSD retains corrupted users and degrades by **+47%** (**1.81 to 2.66**).
3. **Discretization denoising**: Averaged across all 6 datasets at $\sigma=0.15$ and $0.20$, coarser $|\mathcal{X}|=5$ yields higher Jaccard stability (**0.659 and 0.614**) than finer $|\mathcal{X}|=10$ (0.644 and 0.601) or $|\mathcal{X}|=15$ (0.634 and 0.584), supporting Appendix A.2(3). On noisy sparse graphs, scaling $\theta$ proportionally to graph density while keeping $|\mathcal{X}|=5$ maximizes boundary stability. We will add this sensitivity analysis to Section 6.

### W2: Static vs. Dynamic Interactions

We agree. While static retweet graphs capture cumulative structural alignment tractably, echo chambers evolve through radicalization, member turnover, and bursty cascades. In the revision, we will add a **Limitations & Dynamics** subsection discussing: (i) why static aggregation cannot separate transient mobilization from persistent cores, (ii) our new **55-day *VoterFraud2020* temporal predictive study** showing that early Day 14/21 cores persist at **70.8%–77.9%** to Day 55 and generate **112×–226×** more future edges/user than non-core users, and (iii) extending PADS-H's incremental heap maintenance to sliding-window dynamic graphs.

### W3 & S3: Baseline Framing & Dedicated Ablation Study

- **Earlier baseline framing (`W3`)**: We will move the concise explanation of why structure-only and signed-community baselines optimize different structural objectives (currently Appendix B.4.3) into **Section 2 and the start of Section 6**.
- **Dedicated ablation study (`S3`)**: We completed full component ablations across all 6 datasets (with full $M$ and $\theta$ sweeps tabulated in our response to Reviewer 4qbh, Q3) and will add them to Section 6. Below is the per-dataset breakdown of lazy-update snapshot savings and random-seeding sensitivity:

| Dataset | Lazy Updates: Eager $\to$ Lazy Copies (Reduction) | Random Seeding Objective Ratio (ECC-P / ECC-N) | Top-1 to Top-10 & Max-Deg Match |
|---|---:|---:|---|
| **Abortion** | 283 $\to$ 20 (14.2×) | 0.720 / 0.614 | Max-Deg exact (1.000) |
| **Brexit** | 534 $\to$ 7 (76.3×) | 1.000 / 1.000 | Exact Jaccard 1.000 |
| **Election** | 527 $\to$ 11 (47.9×) | 0.805 / 0.826 | Exact Jaccard 1.000 |
| **Gun** | 187 $\to$ 10 (18.7×) | 0.802 / 1.000 | Max-Deg exact (1.000) |
| **Partisanship** | 1,007 $\to$ 12 (83.9×) | 1.000 / 0.931 | Exact Jaccard 1.000 |
| **Referendum** | 533 $\to$ 4 (133.3×) | 1.000 / 1.000 | Exact Jaccard 1.000 |

Every lazy-update run outputs **100% identical cores** to eager copying; turning on the purity term ($\theta = 0 \to 1$) reduces leaning variance by 19.2% (ECC-P) and 22.5% (ECC-N) while retaining 99.4% and 99.5% of mean weighted density; exploration budget $M$ stabilizes identically for all $M \ge 100$; and promising-value seeding prevents the 10.8% mean objective drop (17%–39% on sparse graphs) seen under random same-side seeding.

Thank you again for the helpful suggestions and support!

---

## Summary of Planned Manuscript Revisions

1. **Introduction & Section 3**: Qualify causal wording carefully while reinforcing our ECC framing with three independent validations; add optional edge-label consistency filter and mutual-exclusion safeguard; add a **Limitations & Dynamics** subsection (Sections 6–7).
2. **Section 2 & References**: Fix `[27]`, `[31]`, and `[32]` by removing `"Unknown Journal"` placeholders and restoring complete bibliographic metadata; clarify that PADS is newly formulated and that we selected the most recent adaptable baselines across four families; move baseline-objective framing from Appendix B.4.3 into Sections 2 and 6.
3. **Sections 4–5**: Tighten Equations (8)–(9) with $\Delta W_{\max}^+$, symmetric-difference $\delta_{\min}$, Case 1/2 bounds, and Algorithm 2 fixes (`<=` on line 15, `mg <= 0 or v_next = None` on line 19, $|S|\gt 1$ guard on line 13, and `if–then–else` on line 20 for clarity); add `[50]` (Theorem 1 and Corollary 1) assumptions, $[-1,1]$ rescaling, and $\mathrm{OPT_{PADS}}\gt 0$ qualification to Theorem 4.2; fix Proposition 1's proof complexity to $O(m + I(\Delta\log n + |\mathcal{X}|))$; expand Section 5 with formal Algorithm 4 ($\tau$, $O(n+m)$ frontier queue, convergence, seed robustness, and failure cases).
4. **Section 6 & Appendix**: Unify Tables 2–4 across all 6 datasets and all methods (including ECC-N, inter-ECC, Surprise/KM-config, and Eva); calibrate the Abstract and Section 6.2 speedup claim with 10-run breakdowns and Peak RSS; add the 3 independent non-circular validations, stance-noise robustness, and full component ablations.
5. **Formatting & Proofreading**: Replace default `acmart` review placeholders with ACM Web 2027 metadata; optionally add `(a)/(b)` labels to Figure 2 (which currently uses `(top)`/`(bottom)`); re-export Figure 6 with standard Unicode font embedding; and fix Table 5's `"Average Learning"` typo.
