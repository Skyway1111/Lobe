# Random papers, ranked for Learn2Fly

Reviewed 2026-09-30 and 2026-10-01 against [project goals](CLAUDE.md), [open work](to-do.md), source code, and recorded results.

Ranks restart within each domain. They weigh current relevance, plausible benefit, implementation and compute cost, evidence, and the value of a decisive test. **Now** means direct next-test value, **Next** a strong follow-on, **Bet** a speculative research allocation, **Later** a missing prerequisite, and **Park** little present value. Upside is conditional on success: **T** could change the learning approach, **H** substantially extend capability, **M** improve a component, and **L** offers limited project benefit. Upside is not success probability.

P-numbers preserve submitted line identities, P01 to P63 from the first list and P64 to P79 from the second. All 79 links remain. HySparse2 and DepthBench each appear twice and share one row, for 77 rows. SmolDataEnvs data and implementation remain separate. Paper reading reached full-text methods and results, selected ablations, and limitations. Resource reviews used substantive primary documentation and available implementation evidence. This is not independent replication or an audit of every proof.

## Program search, reusable libraries, and verification

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P36 [Learning to Discover Interesting Mathematics](https://arxiv.org/abs/2609.28603) | Formal discovery and library utility | Now | T | Downstream proof savings suggest how to reward shared computations that local circuit scores undervalue. |
| 2 | P26 [Interference Search](https://www.badtheorylabs.com/papers/interference-search/paper.pdf) | Executable frontier search | Now | H | Incremental exact merging could extend composition depth beyond the completed-function deduplication already in `calls.space`. |
| 3 | P48 [s1: Simple test-time scaling](https://arxiv.org/abs/2501.19393) | Curated reasoning and budget forcing | Next | M | Difficulty and diversity selection provide a useful demonstration-selection control, while extra thinking cannot resolve observationally identical programs. |
| 4 | P13 [Two-Fidelity Best-Action Identification for Stochastic Minimax Tree](https://arxiv.org/pdf/2606.01708) | Search allocation theory | Later | H | Cheap screening then certification could scale joint search, but its calibrated-oracle and minimax assumptions do not automatically hold here. |
| 5 | P35 [Formalizing Mathematics at Scale](https://arxiv.org/abs/2605.29955) | Autoformalization pipeline | Later | H | Dependency provenance and semantic checks transfer well, while frontier-agent formalization exceeds the tiny-learner budget. |
| 6 | P12 [Recursive Multi-Agent Systems](https://arxiv.org/abs/2604.25917) | Frozen neural module composition | Bet | T | Learned links could compose neural skills without rewriting them, although exact scalar calls already provide a cheaper reliable interface. |
| 7 | P67 [Thinking Before Thinking: Scaling Agentic Inference Through Meta-Reasoning](https://arxiv.org/abs/2609.38147) | Budgeted control over reusable work | Later | M | Budgeted control over reusable work resembles staged search, but frontier-model workers and nominal call budgets do not transfer to millisecond exact binding. |

## Latent computation, recurrence, and usable depth

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P46 [MUX: Continuous Reasoning via Multiplexed Tokens](https://misakitaro0414.github.io/mux/static/mux_paper.pdf) | Local span and search-frontier supervision | Now | T | Its width-32 search results provide a direct tiny-model precedent for verified intermediate supervision, without establishing exact learned execution. |
| 2 | P09 [Reasoning with Latent Tokens in Diffusion Language Models](https://arxiv.org/abs/2602.03769) | Joint prediction of unresolved states | Now | T | Jointly supervised predictions suggest crediting hidden intermediates through several outputs before greedy growth rejects them. |
| 3 | P63 [Training Large Language Models to Reason in a Continuous Latent Space, Coconut](https://arxiv.org/abs/2412.06769) | Continuous intermediate reasoning | Next | H | Coconut supplies a clear continuous-state control for the proposed hard ten-symbol neural bottleneck. |
| 4 | P54 [How Model Growth, Recursion, and Boundary Operators Influence Scaling Exponents](https://arxiv.org/abs/2609.19107) | Depth, input reinjection, and growth | Next | H | Boundary normalization and recurrence offer concrete small-model ablations, especially under repeated low-data training. |
| 5 | P71 [Transformers Stop Thinking Too Early, and a Tiny LoRA Fixes It](https://arxivb.org/abs/2609.36585), [canonical source](https://arxiv.org/abs/2609.36585) | Pointer-chain reach and layer re-entry | Next | H | Chain reach gives a cheap usable-depth measure for carries and grows with loops, though the fix adapts frozen pretrained models rather than training from scratch. |
| 6 | P61 [Generative Recursive Reasoning](https://arxiv.org/abs/2605.19376) | Stochastic latent trajectories | Bet | T | Learned trajectory diversity could propose distinct programs, with exact execution separating useful exploration from plausible wrong answers. |
| 7 | P01 [NCP-ArchPreview](https://huggingface.co/papers/2609.10715) | Next-concept prediction with codebooks | Bet | T | A learned alphabet could extend beyond decimal digits, but soft codebook expectations must become reliable discrete interfaces for exact reuse. |
| 8 | P24 [Sparse Layers are Critical to Scaling Looped Language Models](https://arxiv.org/abs/2605.09165) | Looped mixture of experts | Next | H | Pass-dependent routing resembles composing reusable skills, although tiny-scale efficiency remains untested. |
| 9 | P07/P76 [DepthBench](https://arxiv.org/abs/2609.32534) | Residual architecture benchmark | Next | M | Controlled depth and width comparisons can strengthen neural rivals if equal parameters do not conceal extra wall time. |
| 10 | P77 [RoPE is Dead, Long Live RoPE: Towards Scalable Data-aware Positional Encodings](https://arxiv.org/abs/2609.34556) | Content-derived slow rotary coordinates | Later | M | Content-derived coordinates could help neural rivals locate operand positions, but its gains concern long-context retrieval, not exact algorithmic extrapolation. |
| 11 | P43 [xHC: Expanded Hyper-Connections](https://arxiv.org/pdf/2607.14530) | Expanded residual communication | Later | M | Sparse writes across residual streams may preserve distinct intermediates after simpler depth controls earn their cost. |
| 12 | P53 [Computational depth is all you need](https://qlabs.sh/depth) | Research position essay | Later | M | The essay clarifies usable depth but overlaps P54 and supplies no independent evidence for Learn2Fly. |
| 13 | P33 [Flash-dLLM](https://github.com/VILA-Lab/Flash-dLLM/blob/main/docs/Flash_dLLM.pdf) | Diffusion caching and parallel decoding | Later | M | Faster diffusion matters only if a diffusion proposer first beats simpler search at matched accuracy and cost. |
| 14 | P22 [FuseReg](https://arxiv.org/abs/2609.31620) | Representation-autoencoder regularization | Park | M | Random layer-subset fusion could regularize equivalent neural interfaces, but image-generation evidence is remote from exact composition. |
| 15 | P79 [Training-Induced Escape from Token Clustering in a Mean-Field Formulation of Transformers](https://arxiv.org/abs/2605.07772) | Mean-field theory of trained token dynamics | Park | L | A two-dimensional particle model with fixed symmetric attention explains late-layer escape qualitatively, without a mechanism a tiny exact learner could test. |

## Memory, retention, and communication

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P49 [Gated DeltaNet-2](https://arxiv.org/abs/2605.22791) | Independent erase and write gates | Next | H | Separating erasure from writing tests selective memory updates against the delta rule that previously beat the recipe. |
| 2 | P78 [The Atlas Neuron](https://www.arthsingh.com/blog/atlas-neuron) | Forked nonparametric memory without task labels | Next | H | Familiarity-triggered forking is a concrete allocation arm without task labels for retention, though no ablation separates forking from the extra memory it stores. |
| 3 | P30 [Memory Attention](https://www.alphaxiv.org/abs/2609.28399) | Token-indexed neural value memory | Next | M | An equal-byte lookup-memory rival can distinguish stored associations from reusable computation. |
| 4 | P47 [Incremental Memory Activation, Proteus](https://rezabyt.github.io/threads/proteus_thread.html) | Partitioned recurrent memory | Later | H | Selective capacity activation is a testable allocation hypothesis, although current exact stores already grow on demand. |
| 5 | P40 [ISDFT](https://arxiv.org/pdf/2609.24646) | Continual-learning self-distillation | Later | M | Local teacher influence plus a fixed retention anchor is a useful neural control, while symbolic calls already retain exactly. |
| 6 | P57 [Cache-to-Cache](https://arxiv.org/abs/2510.03215) | Learned KV-cache fusion | Bet | H | Cache fusion suggests injecting verified circuit information into a neural learner, with both source computation and adapter costs counted. |
| 7 | P28 [Dual-Cache Latent Space Communication](https://arxiv.org/abs/2608.20617) | Receiver-conditioned frozen-model adapters | Bet | H | XKV could connect differently encoded neural specialists, but explicit symbolic interfaces remain the necessary cheaper control. |
| 8 | P51 [Differential Transformer](https://arxiv.org/pdf/2410.05258) | Attention noise cancellation | Later | M | Differential attention may improve binding under distractors, but attention noise and destructive memory writes are different problems. |
| 9 | P08 [On-Policy Attention Linearization](https://arxivb.org/abs/2609.31947), [canonical source](https://arxiv.org/abs/2609.31947) | Recurrent conversion and distillation | Later | M | Student-state supervision could reduce executor drift once a neural executor and valid off-manifold recovery targets exist. |
| 10 | P68 [Late Attention Layers Alone Can Copy Entity Tokens, but Not Without Attending to Their Context](https://arxiv.org/abs/2609.35663) | Causal analysis of in-context copying | Park | L | Attention-edge ablations could diagnose a transformer binding rival, but one 8B model's copying layers predict nothing about tiny rivals. |
| 11 | P72 [KV-streams for Efficient Compaction in Agentic Reinforcement Learning](https://arxiv.org/pdf/2609.35750) | Cache-preserving context compaction | Park | L | Carrying a compacted cache forward speeds long agent rollouts, a long-context cost that short arithmetic inputs do not have. |
| 12 | P27/P45 [HySparse2](https://arxivb.org/abs/2609.26368), [second original link](https://www.alphaxiv.org/abs/2609.26368), [canonical source](https://arxiv.org/abs/2609.26368) | Sparse attention and KV sharing | Park | L | Million-token cache reductions do not target the current short-input arithmetic workload. |

## Curricula, evaluation, and small-model references

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P31 [Self-Play Pretraining with Zero Data](https://arxiv.org/abs/2609.30063) | Executable-program adaptive curriculum | Next | T | Learning-progress rewards could drive discovery beyond six operations when combined with verified reusable components. |
| 2 | P34 [Strong Model Collapse](https://arxiv.org/abs/2410.04840) | Synthetic-teacher mismatch analysis | Now | H | Its error-floor analysis motivates filtering uncertain teachers while leaving verified synthetic arithmetic fully viable. |
| 3 | P14 [The Red Queen Gödel Machine](https://arxiv.org/abs/2606.26294) | Co-evolving search and evaluation | Bet | T | Descendant productivity could retain initially weak primitives, but the exact arithmetic evaluator should remain fixed. |
| 4 | P64 [Synthetic Pre-pretraining Survives Scale, but Not as a Grammatical Prior](https://arxiv.org/abs/2609.39827) | Synthetic warm-up before pretraining | Next | M | Warm-up gains track retrieval rather than grammar, suggesting a cheap chain-following warm-up for neural rivals, though most runs are single-seed at 500M parameters or more. |
| 5 | P23 [tiny-classifiers](https://github.com/MaximeRivest/tiny-classifiers) | Small pretrained classification recipes | Later | M | A small classifier could rank proposals once enumeration becomes costly, with pretraining and teacher labels charged explicitly. |
| 6 | P55 [Limite 1B Violetto](https://github.com/paradigma-inc/limite-violetto) | Specialized math model and serving code | Later | M | It is an external capability reference, but its pretraining prevents a matched one-hour from-scratch comparison. |
| 7 | P38 [SmolDataEnvs dataset](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs) | Verifiable data-analysis tasks | Later | H | Real tabular tasks could test transfer after a restricted executable table language is established. |
| 8 | P60 [SmolDataEnvs implementation](https://github.com/adithya-s-k/FineEnvs/tree/main/04-smoldataenvs) | Rollouts, graders, and training examples | Later | M | Its grading pipeline is more reusable than its cloud RL stack for an eventual data-analysis extension. |
| 9 | P73 [TabFM-Auto: Self-Evolving Pipelines for Tabular Foundation Models](https://arxiv.org/abs/2609.37989) | Agent-built pipelines around a frozen tabular model | Park | L | Its pipelines spend billions of prompt tokens around a pretrained model, and anonymized tables, the closest analog to hidden symbols, gain least. |
| 10 | P75 [Training Witnesses: Trusting the Training without Trusting the Trainer](https://arxiv.org/abs/2609.33915) | Certified training records | Park | L | Sampled replay resembles the existing rebuild scripts, while cryptographic attestation guards against an adversarial trainer this project does not face. |

## Retrieval, routing, and typed decisions

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P52 [Contrastive Language Models](https://github.com/Contrastive-LM/CLM) | Contrastive state-action ranking | Later | H | Ranking cached executable candidates fits a learned proposer better than unrestricted program text. |
| 2 | P02 [When Does Dense Retrieval Need Asymmetric Geometry?](https://arxiv.org/abs/2609.32488) | Retrieval bias-variance theory | Later | M | Shared-versus-dual projections offer a principled small-data routing ablation once a retriever is needed. |
| 3 | P04 [Effective Dense Retrieval using Only In-Context Examples](https://arxiv.org/abs/2609.38099) | Prompt-conditioned retrieval | Later | M | Example-conditioned routing needs shuffled-label controls because the paper's gains can reflect domain priming. |
| 4 | P69 [Residual Trajectory Distillation for Generative Retrieval, ResTD](https://arxiv.org/abs/2609.39319) | Distilled residual-quantization preferences | Later | M | Soft multilevel code targets could train a proposer that emits hierarchical skill IDs, once a learned proposer repays its training cost. |
| 5 | P37 [GLiNER 2.5 Decide](https://fastino.ai/blog/gliner-2-5-decide-open-weight-decision-model) | Typed decision model | Later | M | Constrained outputs suggest useful operation-selection heads, although the pretrained model is excessive for six exact skills. |
| 6 | P41 [bev-decision](https://huggingface.co/datasets/avbiswas/bev-decision) | Mixed-source typed-decision dataset | Later | M | Numeric and counterfactual subsets could test a symbolic interface, but missing row provenance weakens novel-task evaluation. |
| 7 | P56 [laya-mlx](https://github.com/mizorewww/laya-mlx) | Apple MLX typed-decision runtime | Park | L | The decision-head contract transfers conceptually, while its platform and model scale do not match this project. |

## Learning rules, optimization, and search objectives

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P16 [Training NanoGPT in 39.9 Seconds](https://hyperstition.cc/training-nanogpt-in-39-9-seconds) | Training systems and optimizer ablations | Now | M | Its averaging ablation motivates the outstanding Polyak control, unlike its eight-H100 vocabulary and table optimizations. |
| 2 | P44 [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | MoE systems and multi-token training | Next | H | Auxiliary multi-token prediction is a strong simple control for latent supervision without adopting the distributed MoE stack. |
| 3 | P58 [Augmented Lagrangian Predictive Coding](https://pub.sakana.ai/pc-alm/) | Local primal-dual credit assignment | Bet | T | Local constraint messages might repair shared latent tables jointly, but settling could cost more than existing global revision. |
| 4 | P20 [Evolution Strategies at the Hyperscale](https://arxiv.org/pdf/2511.16652) | EGGROLL population optimization | Bet | T | Matched-time reasoning fine-tuning supports a small integer-controller bet, although its strongest from-scratch result carries a large compute premium. |
| 5 | P74 [Scaling Zero-Order Pretraining through Model Sharding, SOMA](https://arxiv.org/pdf/2609.37899) | Sharded derivative-free training | Bet | H | Independent per-shard losses cut zero-order variance toward 1/N, which fits per-skill controllers, but no backprop baseline prices its 150 GPU-hour result. |
| 6 | P18 [Functional Gradient Descent with Adaptive Representations](https://arxiv.org/abs/2606.16926) | Error-controlled representation refinement | Bet | H | Error-triggered growth suggests adaptive table partitions, although smooth convergence guarantees do not transfer to discrete search. |
| 7 | P19 [Fine-Tuning Language Models with Just Forward Passes](https://arxiv.org/abs/2305.17333) | MeZO derivative-free adaptation | Later | M | MeZO is a low-memory control for hard-bottleneck neural learning, not evidence of efficient arithmetic learning from scratch. |
| 8 | P70 [PivotOPD: Learning to Recover from Pivotal Mistakes in Multi-Turn Agents](https://arxiv.org/abs/2609.40285) | First-mistake and recovery distillation | Later | M | Exact templates could name a neural executor's first wrong carry and its correct continuation, but only once such an executor exists. |
| 9 | P06 [Composable Decoding on the Probability Simplex](https://arxiv.org/pdf/2609.34992) | Diversity-aware sampling objectives | Later | M | Diverse proposal sampling could help incomplete search if diversity measures executable behavior rather than token variety. |
| 10 | P21 [Spectral Deflation for Matrix Filtering in Muon and SDP](https://arxiv.org/pdf/2609.21102) | Optimizer spectrum conditioning | Later | M | Deflation needs evidence that Muon and a problematic momentum spectrum justify its overhead in the tiny rival. |
| 11 | P59 [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) | Sampler-mismatch drift correction | Later | M | Score centering matters only if future policy learning uses stale or numerically different rollouts. |
| 12 | P65 [The Teacher Is a Direction, Not a Destination: Extrapolating RL-Induced Representation Residuals in On-Policy Distillation](https://arxiv.org/abs/2609.36484) | Representation-space teacher extrapolation | Park | L | Extrapolating an RL residual needs a pre-RL checkpoint and shared representations, which tiny from-scratch rivals with exact rewards lack. |
| 13 | P10 [EasyPPO: Stabilizing the Critic Is Key](https://arxiv.org/pdf/2609.36802) | Critic training stabilization | Park | L | Critic fixes do not justify PPO where exact execution already supplies the relevant signal. |
| 14 | P15 [Diffusion Reward Models](https://arxiv.org/pdf/2609.33803) | Distributional preference estimation | Park | L | Sampled preference uncertainty is a weak replacement for execution and version-space disagreement in arithmetic. |

## Model shape, compression, and runtime systems

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P29 [Language Model Shape](https://alexzhang13.github.io/blog/2026/shape/) | Task-specific model-interface essay | Next | H | Skill IDs, arguments, and uncertainty match the actual computation more directly than a general text interface. |
| 2 | P25 [FlashLoop](https://arxiv.org/pdf/2609.29812v1) | Lazy recurrent inference updates | Later | M | Lazy updates merit testing after recurrence works, with carry-chain checks because reported aggregate accuracy can decline. |
| 3 | P62 [CombinatorialBPE](https://github.com/SwayStar123/CombinatorialBPE) | Factored token vocabulary | Later | M | Factorization could reduce a future math-text vocabulary, but digit tokens already avoid most lexical redundancy. |
| 4 | P42 [FullLLM](https://github.com/schinger/FullLLM) | Educational full-stack LLM implementation | Park | L | Its small-model code is readable, but existing transformer rivals already cover the relevant role without a new training stack. |
| 5 | P17 [Disaggregated Quantization](https://arxiv.org/abs/2609.26333) | Separate prefill and decode precision | Park | L | Extra phase-specific weights benefit large-model inference rather than low-data gate discovery. |
| 6 | P50 [Runtime Dynamic Compression of Mixture of Experts](https://timdettmers.com/papers/runtime-dynamic-compression.pdf) | Joint quantization and expert residency | Park | M | Contextual sensitivity is an allocation analogy, but giant-MoE residency is unnecessary for a library measured in hundreds of bytes. |
| 7 | P66 [ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control](https://arxiv.org/abs/2609.39137) | Integral-derivative expert load control | Park | L | Feedback load control matters only after a routed tiny rival shows expert collapse, and no current rival routes. |

## Other domains and possible future inputs

| Rank | Resource | What it is | Priority | Upside | Ranking justification |
|---:|---|---|---|:---:|---|
| 1 | P11 [Deep kernel hedging](https://arxiv.org/abs/2609.34474) | Learned features and kernel readouts | Next | M | A learned-feature plus simple-readout rival tests whether the advantage requires discrete reusable computation. |
| 2 | P05 [Building Social World Models with Large Language Models](https://arxiv.org/abs/2606.11482) | Latent event attribution | Later | M | Hindsight attribution suggests training-only circuit proposal supervision, but market assumptions and causal interpretations do not transfer. |
| 3 | P39 [pmndrs/math](https://github.com/pmndrs/math) | TypeScript geometry and graphics utilities | Later | M | Executable geometry tasks could broaden evaluation, although this is neither a learning method nor a ready benchmark. |
| 4 | P32 [SigLIP 2](https://arxiv.org/abs/2502.14786) | Vision-language encoders | Park | M | A visual front end could support visual arithmetic later, with perception errors separated from reasoning errors. |
| 5 | P03 [Holography for integrable field theories](https://arxiv.org/abs/2609.34909) | Mathematical physics | Park | L | Its geometric reformulation supplies no concrete tested mechanism for learning compact finite-domain programs. |

## 10/28 New
https://www.benjamin-bai.com/projects/nanodreamer
https://arxiv.org/abs/2610.31818 / https://github.com/Ma-Lab-Berkeley/Nestor
https://divagr.com/blog/qwenputer
https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/
https://github.com/astroautomata/PySR
https://arxiv.org/abs/2608.29530
https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1
https://www.cartesia.ai/blog/from-tokens-to-bytes-part-2

## UNSORTED / UNORGANIZED
https://blog.google/innovation-and-ai/technology/developers-tools/embeddinggemma-2/?utm_source=x&utm_medium=social&utm_campaign=&utm_content=
https://github.com/rekursiv-ai/trackinizer
https://actual.inc/company/blog/introducing-toks
https://github.com/earakely-scale/agentenv-wc3-plugin
https://paradigma.inc/research/limite-1b-violetto/
https://qlabs.sh/research/dust
https://github.com/professorpalmer/bonsai-ada-surgery
https://arxiv.org/abs/2609.36529
https://www.alphaxiv.org/abs/2610.06833
https://github.com/strands-labs/strands-decider
https://arxiv.org/abs/2610.02185
https://arxiv.org/abs/2609.39827
https://paperswithcode.co/paper/2609.36484
https://arxiv.org/abs/2609.39137
https://arxiv.org/abs/2609.39319
https://typesafe.ai/blog/introducing-system-one-models-and-jev (Classifier models in general)
https://arxivb.org/abs/2609.36585