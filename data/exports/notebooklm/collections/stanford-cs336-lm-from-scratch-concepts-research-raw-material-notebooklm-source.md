# stanford-cs336-lm-from-scratch-concepts-research — Collection: raw-material

> Auto-compiled by Signal-Desk Backfill Engine (`2026-12-07`) | Files: 7

## Source: `raw-material/auto-ingested/https-huggingface-co-spaces-huggingfacetb-smol-training-playbook.txt`

SOURCE_URL: https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook

The Smol Training Playbook - a Hugging Face Space by HuggingFaceTB HuggingFaceTB / smol-training-playbook Like 3.42k Fetching metadata from the HF Docker repository... Refreshing

## Source: `raw-material/sources/lecture_03.txt`

--- Slide 1 ---
Lecture 3
CS336
Tatsu H
E V E R Y T H I N G  Y O U D I D N ’ T  W A N T  TO K N O W  A B O U T
L M  A R C H I T E C T U R E  A N D  H Y P E R PA R A M E T E R S

--- Slide 2 ---
Outline and goals
❖ Quick recap of a modern transformer (what you implement)
❖ What do most of the large LMs have in common?
❖ What are common variations to the architecture / training process?
Today’s theme: the best way to learn is hands-on experience
the second best way is to try to learn from others’ experience

--- Slide 3 ---
Starting point: the ‘original’ transformer
Review: choices in the standard transformer
Position embedding: sines and cosines
FFN: ReLU
Norm type: post-norm, LayerNorm

--- Slide 4 ---
What you implemented – simple, modern variant
Differences:
•  LayerNorm is in front of the block
• Rotary position embeddings (RoPE)
• FF layers use SwiGLU, not ReLU
•  Linear layers (and layernorm) have no 
bias (constant) terms
Why did we pick these?
What should you pick?

--- Slide 5 ---
How should we think about architectures?
Lots of architecture. Just in 2024-2025..
Over 19 new dense model releases, many of them with minor architecture tweaks..

--- Slide 6 ---
How should we think about architectures?
There can’t be that many LLMs released this year right?

--- Slide 7 ---
Let’s look at the data (on dense architectures)
Learn from the many other models (and papers) out there
We will talk through many major 
architecture and hyperparameter variants. 
• What do all these models have in common? 
• What parts vary? 
• What can we learn from this?

--- Slide 8 ---
What are we going to cover?
Common architecture variations
• Activations, FFN
• Attention variants
• Position embeddings
Hyperparameters that (do or don’t) matter
• What is ff_dim? Do multi_head dims always sum to model_dim? 
• How many vocab elements? 
Stability tricks

--- Slide 9 ---
Architecture variations..
Let’s think about the core architecture piece
High level view:
• Dominance of ‘LLaMA-
like’ architectures
• Trends over the years 
(QK-norm, Hybrid 
attention)

--- Slide 10 ---
Pre-vs-post norm
The one thing everyone agrees on (in 2024)
Figure from Xiong 2020
Set up LayerNorm so that it doesn’t affect the 
main residual signal path (on the left)
Almost all modern LMs use pre-norm (but BERT was post-norm) 
(One somewhat funny exception – OPT350M. I don’t know why this is post-norm)

--- Slide 11 ---
Pre-vs-post-norm, the data
Figure from Xiong 2020
Salazar and Ngyuen 2019

--- Slide 12 ---
Pre-vs-post norm, explanations?
Gradient attenuation [Xiong 2020]
 Gradient spikes [Salazar and Ngyuen] 
Original stated advantage– removing warmup. 
Today – stability and larger LRs for large networks

--- Slide 13 ---
New things – ‘double’ norm or non-residual postnorm
If putting LayerNorms in residual streams is bad.. Why not post-norm outside the stream?
Recent models: Grok, Gemma 2. Olmo 2 only does non-residual post norm

--- Slide 14 ---
LayerNorm vs RMSNorm
Original transformer: LayerNorm – normalizes 
the mean and variance across 𝑑𝑚𝑜𝑑𝑒𝑙
Many modern LMs: RMSNorm – does not 
subtract mean or add a bias term
𝑦 = 𝑥
𝑥 2
2
+ 𝜀
∗ 𝛾
Notable models:
GPT3/2/1, OPT, GPT-J, BLOOM 
Notable models:
LLaMA-family, PaLM, Chinchilla, T5

--- Slide 15 ---
Why RMSNorm?
Modern explanation – it’s faster (and just as good).
• Fewer operations (no mean calculation)
• Fewer parameters (no bias term to store)
Does this explanation make sense?
Matrix multiplies are the vast majority of FLOPs (and memory)
[Ivanov et al 2023]

--- Slide 16 ---
Why RMSNorm (2)
Important lesson: FLOPS are not runtime! (we will discuss this in far more detail later)
[Ivanov et al 2023]
Left top (”43G”) is FLOPS
Right top (“153”) is the FLOP-to-memory ratio
RMSNorm can still matter due to 
the importance of data movement

--- Slide 17 ---
RMSNorm - validation
RMSNorm runtime (and surprisingly, perf) gains have been seen in papers
Narang et al 2020

--- Slide 18 ---
More generally: dropping bias terms
Most modern transformers don’t have bias terms.
Original Transformer: 
Most implementations (if they’re not gated):
𝐹𝐹𝑁 𝑥 = 𝜎 𝑥𝑊1 𝑊2
Reasons: memory (similar to RMSnorm) and optimization stability

--- Slide 19 ---
LayerNorm: recap
• Basically everyone does non-residual norm (often prenorm)
• Intuition – keep the good parts of residual connections
• Observations – nicer gradient propagation, fewer spike
• Some people add a second norm outside the residual stream
• Most people do RMSnorm
• In practice, works a

## Source: `raw-material/sources/lecture_04.txt`

--- Slide 1 ---
Lecture 4
CS336
Tatsu H
AT T E N T I O N  A LT E R N AT I V E S  A N D  M I X T U R E S  OF E X P E R T S

--- Slide 2 ---
Attention alternatives
Cost of attention rises with large context sizes… how do we control those costs?
https://www.meibel.ai/post/understanding-the-impact-of-increasing-llm-context-windows

--- Slide 3 ---
The ‘basic’ toolkit
Combine local + global attention
 Systems engineering
But what if we want more radical and potentially large gains?

--- Slide 4 ---
Linear attention
Consider the usual attention operation.. 𝑄 ∈ 𝑅𝑛×𝑑𝑘, 𝐾 ∈ 𝑅𝑛×𝑑𝑘, 𝑉 ∈ 𝑅𝑛×𝑑𝑣
𝐴𝑡𝑡𝑛 𝑄, 𝐾, 𝑉 = 𝜌 𝑄𝐾⊤ 𝑉
This is quadratic due to 𝑄𝐾⊤ (𝑛2𝑑𝑘). Can we do better (when 𝜌 is the identity)?
𝑄𝐾⊤ 𝑉 = 𝑄(𝐾⊤𝑉)
This is very silly, but surprisingly important.. We get from 𝑛2𝑑𝑘 + 𝑛2𝑑𝑣 to 2𝑛𝑑𝑣𝑑𝑘
[Shen et al 2018, Katharopoulos 2020 for kernel version. Also connections to things like fast weight programmers]

--- Slide 5 ---
Recurrent form of linear attention
Recall that in purely linear attention, we consider the reordering
𝑄𝐾⊤ 𝑉 = 𝑄(𝐾⊤𝑉)
This is linear time (great) but the even nicer thing is that this looks like a RNN.
𝑆𝑡 = 𝑆𝑡−1 + 𝑘𝑡𝑣𝑡 ⊤   and   𝑦𝑡 = 𝑞𝑡 ⊤𝑆𝑡
This ‘duality’ allows us to train efficiently (using the parallel, quadratic form) and 
inference efficiently (using the serial, linear form)
(Note: if one weights 𝑆𝑡−1 by 𝛾, you get a RetNet)

--- Slide 6 ---
Minimax M1
Minimax M1 (and minimax-text-01) use a 7-to-1 hybrid (7 linear, 1 full) linear attention.
Performance (generally) seems strong, and they show linear scaling in context length

--- Slide 7 ---
From linear attention to Mamba-2
Let’s generalize linear attention a little bit and add per-position weights..
𝑆𝑡 = 𝑆𝑡−1 + 𝑘𝑡𝑣𝑡 ⊤   and   𝑦𝑡 = 𝑞𝑡 ⊤𝑆𝑡 (Linear attention)
𝑆𝑡 = 𝛾𝑡𝑆𝑡−1 + 𝑘𝑡𝑣𝑡 ⊤   and   𝑦𝑡 = 𝑞𝑡 ⊤𝑆𝑡 + 𝑣𝑡 ⊤𝐷  with 𝛾𝑡 = 𝑓(𝑥𝑡)(Mamba-2)
There is a lot more words to justify this (go read the mamba 2 paper) but the mechanics 
is that we can make linear attention more expressive via gating (gating is good!)
This continues to have duality properties (compute 𝛾 in parallel, apply duality)

--- Slide 8 ---
Nemotron 3
Mamba attention hybrid (3-1 ish) – comparable (or better) pref to other similar models

--- Slide 9 ---
Gated delta net (and friends)
Let’s generalize things further – gate the input and selectively erase the state.
𝑆𝑡 = 𝛾𝑡𝑆𝑡−1 + 𝑘𝑡𝑣𝑡 ⊤   and   𝑦𝑡 = 𝑞𝑡 ⊤𝑆𝑡 + 𝑣𝑡 ⊤𝐷  with 𝛾𝑡 = 𝑓(𝑥𝑡)(Mamba-2)
𝑆𝑡 = 𝛾𝑡(𝐼 − 𝛽𝑡𝑘𝑡𝑘𝑡 ⊤)𝑆𝑡−1 + 𝛽𝑡𝑘𝑡𝑣𝑡 ⊤   and  
 𝑦𝑡 = 𝑞𝑡 ⊤𝑆𝑡 with 𝛾𝑡 = 𝑓 𝑥𝑡 , 𝛽𝑡 = 𝑓 𝑥𝑡  (Gated Delta Net)
The gated delta net adds a ‘no input operation’ gate (𝛽 = 0) 
And erases anything in the direction of the current key (𝐼 − 𝛽𝑡𝑘𝑡𝑘𝑡 ⊤)
Close relationships to various fast weight programming / test time training ideas.

--- Slide 10 ---
Qwen 3.5 / Qwen Next
The newest qwen are 3-1 GDN / Attention hybrids. 
Once again, pretty reasonable performance with good inference characteristics

--- Slide 11 ---
Hybrid performance 
Not many controlled ablations, but some evidence of low losses at small hybrid ratios

--- Slide 12 ---
Alternative to hybrids: sparse adaptation
Instead of attending to every token, do sparse attention (DSA)
The indexer can be very lightweight, giving significant gains 
Can be ‘post hoc’ adapted after dense short context pretraining

--- Slide 13 ---
DSA – Deepseek Sparse Attention (v3.2, GLM5)

--- Slide 14 ---
Mixture of experts
GPT4 (?)

--- Slide 15 ---
What’s a MoE?
Replace big feedforward with (many) big feedforward networks and a selector layer
You can increase the # experts without affecting FLOPs
[Fedus et al 2022]

--- Slide 16 ---
Why are MoEs getting popular?
Same FLOP, more param does better
[Fedus et al 2022]

--- Slide 17 ---
Why are MoEs getting popular?
Faster to train MoEs
[OlMoE]

--- Slide 18 ---
Why are MoEs getting popular?
Highly competitive vs dense equivalents

--- Slide 19 ---
Why are MoEs getting popular?
Parallelizable to many devices

--- Slide 20 ---
Some MoE results – from the west
MoEs are most of the highest-performance open models, and are quite quick

--- Slide 21 ---
Earlier MoE results from Chinese groups – Qwen 
Chinese LLM companies are also doing quite a bit of MoE work on the smaller end

--- Slide 22 ---
Earlier MoE results from Chinese groups - DeepSeek
There’s also some good recent ablation work on MoEs showing they’re generally good

--- Slide 23 ---
Recent MoE results – DeepSeek v3

--- Slide 24 ---
Why haven’t MoEs been more popular?
Infrastructure is complex / advantages on multi node
Training objectives are som

## Source: `raw-material/sources/lecture_05.txt`

--- Slide 1 ---
Lecture 5
CS336
Tatsu H
G P U S

--- Slide 2 ---
Outline and goals
❖ Make CUDA and GPUs less magic
https://www.thonking.ai/p/what-shapes-do-matrix-multiplications
 Dao et al, Flash Attention
Understand when GPUs get slow Understand how to make fast algorithms

--- Slide 3 ---
Before we start..
Substantial credit goes to a few sources that I’d like to highlight..
Horace He’s blog
 CUDA Mode group
And other sources including https://nichijou.co/, https://jonathan-hui.medium.com/
TPU (and now GPU) book (!!)

--- Slide 4 ---
Organization today:
❖ Part 1: GPUs in depth – how they work and important parts
❖ Part 2: Understanding GPU performance
❖ Part 3: Putting it together – unpacking FlashAttention

--- Slide 5 ---
Setting the stage: compute leads to predictable perf
Often times, compute leads to predictable performance gains  for language models
Faster hardware, better utilization, improved parallelization alone can drive progress (for now..)
Kaplan et al, Neural Scaling Laws

--- Slide 6 ---
How do we get compute scaling? Early on – Dennard scaing
But the traditional form of scaling (Dennard scaling) from 1980-2000s has tapped out.
.. How do we feed LLMs’ insatiable appetite for compute?

--- Slide 7 ---
Parallel scaling continues
Parallel scaling with GPUs has scaled > 1000x in 10 years. 
There is no LLM scaling without GPU scaling
Bill dally, HotChips keynote

--- Slide 8 ---
How is a GPU different from a CPU?
CPUs optimize for a few, fast threads while GPUs optimize for many many threads
Many tiny compute units (ALUs). 
Much less support for branching (control, cache)
CPUs optimize for latency (each thread finishes quickly)
GPUs optimize for throughput (total processed data)
https://developer.nvidia.com/blog/cuda-refresher-reviewing-the-origins-of-gpu-computing/

--- Slide 9 ---
Anatomy of a GPU (execution units)
Each SM further contains many SPs 
(streaming processor) that can 
execute ‘threads’ in parallel
GPUs have many SM (streaming 
multiprocessors) that independently 
execute ‘blocks’ (jobs).

--- Slide 10 ---
Anatomy of a GPU (memory)
The closer the memory to the SM, the faster it is – L1 and shared memory is inside 
the SM. L2 cache is on die, and global memory are the memory chips next to the GPU
SRAM (shared/cache memory) is much more expensive (100x) but ~ 8x faster than DRAM (Global memory)

--- Slide 11 ---
Execution model of a GPU
There are 3 important players in the execution model
Threads: Threads ‘do the work’ in parallel – all threads execute the same instructions but with 
different inputs (SIMT). 
Blocks: Blocks are groups of threads. Each block runs on a SM w/ its own shared memory.
Warp: Threads always execute in a ‘warp’ of 32 consecutively numbered threads each.

--- Slide 12 ---
Memory model of a GPU
Each thread can access its own register, and shared memory within the block.
Information that goes across blocks need to be read/written to global memory (slow)

--- Slide 13 ---
Side thread – What about TPUs?
GPUs, TPUs, and many other accelerators are at a high level, similar
Core structure – lightweight control, fast (big) matmul unit, fast memory. 
Differences -  how the accelerators are networked (in the parallelism lecture)
      -   no warps (just blocks – tradeoffs in matmul vs non-matmul)
A GPU has more SMs
TPUs has fewer TCs
(but similar matmul perf)

--- Slide 14 ---
Side thread – What about TPUs?
Core structure – lightweight control, fast (big) matmul unit, fast memory. 
https://jax-ml.github.io/scaling-book/gpus/

--- Slide 15 ---
Strengths of the GPU model
❖ Easily scales up hard workloads (by adding more SMs)
❖ Easy (?) to program due to the SIMT model
❖ Threads are ‘lightweight’ and can be stopped and started

--- Slide 16 ---
GPUs as fast matrix multipliers
Early days of NVIDIA GPUs – programmable shaders. Researchers hacked this to do matmuls

--- Slide 17 ---
New matmul hardware means matmuls are fast and special
Tensor cores (introduced in V, T series) are specialized matrix multiplication circuits.
Matmuls are >10x faster than other floating point ops!

--- Slide 18 ---
Compute scaling is faster than memory scaling
FLOPs scale faster than memory – it’s hard to keep our compute units fed with data!
https://medium.com/riselab/ai-and-memory-wall-2cb4265cb0b8

--- Slide 19 ---
Recap: GPUs – what are they and how do they work
❖ GPUs are massively parallel – same instructions 
applied across many workers
❖ Compute (and esp matmuls) have scaled faster 
than memory
❖

## Source: `raw-material/sources/lecture_09.txt`

--- Slide 1 ---
Lecture 9
CS336
S C A L I N G  L A W S  -  B A S I C S

--- Slide 2 ---
Taking scaling seriously
Imagine the following scenario..
Your friend has given you ten thousand B200s for a month, 
and asked you to build a good open source LM. 
What do you do?
• Put together your infra team and distributed training framework (A2)
• Put together a great pretraining dataset (A4)
• Run a big model (but which one??) <- we are here.

--- Slide 3 ---
Scaling isn’t easy
Wide or deep? How many heads? Which nonlinearity? 
We could cargo cult things from existing LMs… but how do these get optimized in the first place?

--- Slide 4 ---
Today: simple, predictive ‘laws’ for behaviors of LMs
The approach -
  scaling laws which are simple, predictive rules for model performance
Old and unpleasant: tune hyperparameters on big models
New (over?) optimism: tune on small models, extrapolate to large ones

--- Slide 5 ---
Part 1. Scaling laws, history and background.
❖ Data scaling as empirical sample complexities
❖ Initial forays into understanding neural scaling with data

--- Slide 6 ---
Sample complexity and rates
Theorists have thought about ‘scaling’ for a long time..
But these are upper bounds, not actual, realized loss values.
https://www.cs.cmu.edu/~epxing/Class/10701/slides/lecture16-VC.pdf
Hall, 1989
(learning in a finite set of k hypotheses)
(generative modeling for smooth densities)

--- Slide 7 ---
Earliest (data) scaling law paper – 1993

--- Slide 8 ---
Early history of scaling laws – data scaling
Log-linear scaling with data [Banko and Brill ‘01]

--- Slide 9 ---
Early history of scaling laws – data scaling
Early tests of functional forms
Kolachina et al 2012 – power law relation between data and downstream performance

--- Slide 10 ---
Hestness et al 2017
Earliest ‘large scale neural’ scaling work: Hestness 2017
Predictable scaling on many tasks (MT, LM, Speech) and hypothesized scaling shape.

--- Slide 11 ---
Hestness II
Very ahead of its time..
“Emergence”
Scaling by compute
Speed = accuracy

--- Slide 12 ---
Part 2. Neural (LLM) scaling behaviors
1.Data vs performance 
“Are there simple rules that determine how data affects 
performance?”
2. Data vs model size 
Do we train on more data or bigger models?
3. Hyper-parameters vs performance
“How should we set hyperparameters on the big model??”

--- Slide 13 ---
Scaling laws – power law relationships for many factors
These scaling laws hold on many different kind of phenomena!
They even hold in non-
standard settings 
[Kaplan+ 2020]

--- Slide 14 ---
Data vs performance 
What’s a data scaling law?
Data scaling laws : simple formula that maps dataset size (n) to error
What do we expect out of scaling laws?
Monotonic, logistic-
like curves
[Hestness+ 2017]

--- Slide 15 ---
Data scaling laws for language models
First, an empirical observation
Test Loss
Loss and dataset size is linear on a log-log plot
“Scale-free” or
“Power law”
(For language modeling, from Kaplan+ 2020)

--- Slide 16 ---
Conceptual foundations of data scaling laws.
Q: Why do scaling laws show up?
 We know error should be monotone
But why is it a power law / linear in log-log?
A (?): Estimation error naturally decays polynomially.
But this answer may take a moment to understand. Let’s work through an example.
Example: If our task is to estimate the mean of a dataset, what’s the scaling law?

--- Slide 17 ---
Toy example: mean estimation
Input: 𝑥1  … 𝑥𝑛 ∼ 𝑁(𝜇, 𝜎2)
Task: estimate the average as ො𝜇 =
σ𝑖 𝑥𝑖
𝑛
What’s the error? By standard arguments..
 E ො𝜇 − 𝜇 2 = 𝜎2
𝑛  
This is a ‘scaling law’
log(𝐸𝑟𝑟𝑜𝑟) = −log 𝑛 + 2 log 𝜎
 More generally, any polynomial rate 1/𝑛𝛼 is a scaling law

--- Slide 18 ---
Scaling law exponents: an intriguing mystery
Fact: Similar arguments show most ‘classical’ models (regression, etc) have 
1
𝑛 scaling
This means we should see y = −𝑥 + 𝐶
What do we find in neural scaling laws?
Machine translation
 Speech
 Language modeling
Very different from predictions.. Why might this be?

--- Slide 19 ---
Detour: scaling laws for (nonparametric) learning
Neural nets can approximate arbitrary functions. Lets turn that into an example.
Input: 𝑥1 … 𝑥𝑛 uniform in 2D unit box. 𝑦𝑖 = 𝑓 𝑥𝑖 + 𝑁(0,1)
Task: estimate f(x)
Approach: cut up the 2D space into boxes with length 𝑛−1 4
What’s our estimation error?
 Informally, we have 𝑛 boxes, each box gets 𝑛 samples.
𝐸𝑟𝑟𝑜𝑟 ≈ 1 𝑛 + 𝑜𝑡ℎ𝑒𝑟 𝑠𝑚𝑜𝑜𝑡ℎ𝑛𝑒𝑠𝑠 𝑡𝑒𝑟𝑚𝑠
In 𝑑-dimensions, this becomes 𝐸𝑟𝑟𝑜𝑟 = 𝑛−1/𝑑  - This means scaling is 𝒚 = − 𝟏 𝒅 𝒙 + 𝑪
Takeaway: flex

## Source: `raw-material/sources/lecture_15.txt`

--- Slide 1 ---
Lecture 15
CS336
“AF T E R P R E T R A I N I N G ”  ( M I D/ P O S T T R A I N I N G )

--- Slide 2 ---
The class thus far
We’ve now covered pre-training, which gets you to GPT3.. But how do we get to instructGPT?

--- Slide 3 ---
Instruction following is a remarkable form of control
Text example from [Bubeck et al 2023]

--- Slide 4 ---
Goal today: enable better, tighter controls over LM output
Pretraining data isn’t quite what we want (but it scales)..
Can we collect data of behaviors we do want and train the LM?
1. What does that data look like? 
2. How do we best make use of that data?
3. Do we need scale for this?

--- Slide 5 ---
Caveat: post-training information is pretty sparse!
Rich information from the pre-chatgpt competition
• Stiennon 2020 (RLHF paper) – contains annotation guidelines, etc
• Bai 2022 (Anthropic HH) – details on how to set up safety annotation, etc
Poor information in modern times..
• Open source: lots of distillation, not too public in open-source release notes
• Closed source: ‘secret sauce’ for data.

--- Slide 6 ---
Where today’s lecture fits in
Standard approach – imitation (SFT) followed by reinforcement (‘RL’ HF)
[Ouyang 2022]
Part 1: the ‘supervised finetuning’ part

--- Slide 7 ---
What are the ingredients in SFT?
The training data
The method

--- Slide 8 ---
Training data
We’ve already seen some of the major types of instruction data..
Let’s talk about two more details about instruction tuning datasets
1. What’s actually inside these datasets?
2. What matters in building ‘high performance’ instruction tuning data?

--- Slide 9 ---
Progression of SFT data (in the open world)
FLAN
 Self-instruct
 Alpaca
 ShareGPT/Vicuna
Open Assistant
 WizardLM
 Tulu3
 Nemotron
Tool use etc.

--- Slide 10 ---
FLAN – random examples
Stephanie - Can you finalize the attached and have it signed. I need to initial it, but it needs to be signed by 
Brad Richter. Thanks. Write a subject line for this email. Ronald Chisholm LOI
Ahold to Sell Spain Operations to Permira (AP) AP - The Dutch supermarket retailer Ahold, seeking to streamline 
global operations and reduce debt, said Sunday it will sell its holdings in Spain to Permira Funds for about 
#36;849 million. What is this text about? OPTIONS: - World - Sports - Business - Science/Tech
Business
Write highlights for this article: Sauntering down leafy avenues past typical Dutch step-gabled buildings, carpets of crocuses, the 
occasional cyclist whooshing quietly by and the sun bouncing off the canal, I can think of few more pleasant places to spend a spring 
weekend than The Hague. […]The most prized Dutch colony was apparently run from The Hague (aka 'the Widow of Indonesia'). For  
summer: the excellent Grapes & Olives and the Café de Bieb on Veenkade will have boats on a newly renovated bit of canal, with 
music and boat trips planned, including a tour at the Kompaan brewery (I can vouch for the product). My art gorging finishes at the 
Panorama, an extraordinary, 14 ft-high circular panorama of The Hague's seaside resort, Scheveningen, painted by Hendrik Mesdag. I 
take a 15-minute tram to the place itself and gorge on scallops and sole at Catch by Simonis on the harbour front. The Hague has 
netted a new fan. British Airways (0844 493 0787, www.ba.com) flies to Rotterdam Den Haag (half-hour taxi) from £100 return. For 
tours with Remco Dörr, email remco.dorr@hotmail.com. Double rooms at the Carlton Ambassador (00 31 70 363 0363, 
www.carlton.nl/ambassador) cost from £84, room only. More information on travel in The Netherlands at www.holland.com.
The least known of the Dutch 
cities, The Hague was a village 
until 1806. It owes its growth to 
Louis Bonaparte, Napoleon's 
brother, who ruled here. The 
city has a wealth of art, 
including Vermeer's 'Girl With A 
Pearl Earring'
Here is some data about a restaurant: name = Aromi, eatType = coffee shop, food = English, 
customer rating = 5 out of 5, area = city centre. Write a sentence that includes the following data 
about a restaurant
In the city centre there is a 
coffee shop with a 
customer rating of 5 out of 
5 called Aromi which serves 
English food.

--- Slide 11 ---
Alpaca – random examples
Give three tips for staying healthy.
1.Eat a balanced diet and make sure to include plenty of fruits and 
vegetables. 2. Exercise regularly to keep your body active and strong. 3. 
Get enough sleep and maintain a consistent sleep schedule.
What does “algorithm” mean?
An algorithm is a step-b

## Source: `raw-material/sources/lecture_16.txt`

--- Slide 1 ---
Lecture 16
CS336
P O S T- T R A I N I N G  2
R E I N F O R C E M E N T  L E A R N I N G  F R O M  V E R I F I A B L E  R E W A R D S

--- Slide 2 ---
The class thus far
Pre-training + RLHF gets you to ~ GPT3.5… Today we’ll get all the way to o1/r1

--- Slide 3 ---
The goal – expand the scope and power of RL
With RLHF: we can’t cleanly scale out due to overoptimization
Can we work in domains where RL excels? Where we optimize exactly what we want

--- Slide 4 ---
The lecture today
2. Case studies
1. Core algorithms..
PPO → GRPO GRPO variants
2. Phenomena
Long-COT
 SFT vs RL?

--- Slide 5 ---
Recap: PPO in theory
A brief (and high level) intro to the various ideas in PPO..
Attempt 1: Policy gradients (variances are too high)
∇𝜃𝐸𝑝𝜃 𝑅 𝑧 = 𝐸𝑝𝜃[R(z)∇𝜃log 𝑝𝜃 𝑧 ]
Attempt 2: TRPO (Linearize the problem around the current policy)
Attempt 3: PPO (Clip the ratios at some eps)

--- Slide 6 ---
PPO
Policy gradient method for optimizing rewards in actual RL tasks..
From the PPO announcement blog (2017) OpenAI Five (2019)

--- Slide 7 ---
PPO – at a conceptual level
The objective is basically all there is to it at a conceptual level
[From - https://spinningup.openai.com/en/latest/algorithms/ppo.html]

--- Slide 8 ---
You know you’re in for a bad time if there’s a blog post like this..
PPO in practice
We need to look at a live implementation when talking about PPO

--- Slide 9 ---
PPO – idealization (?) for language models
In the language model setting..
[From Zheng et al 2023]
Pretty similar to the RL formulation. Actions operate over tokens, big dense reward at the very end operating on full sequenc e

--- Slide 10 ---
PPO – let’s look at an implementation
Implementation – AlpacaFarm’s PPO
Used by several others to reasonable success

--- Slide 11 ---
PPO in practice 
PPO outer loop. Invoke an inner loop to optimize the loss over some rollouts.
https://github.com/tatsu-lab/alpaca_farm/blob/30717ddae735365de756ee2085191b491a71788d/src/alpaca_farm/rl/ppo_trainer.py

--- Slide 12 ---
PPO in practice – loss computation
AlpacaFarm code – loss computation. Pretty standard stuff.
Cliprange=0.2

--- Slide 13 ---
PPO in practice – rollouts.

--- Slide 14 ---
PPO in practice – reward shaping
High level – add per-token KL penalty, last-token full reward
In practice? Clip KL for sequences where new policy logp < reference logp
Helps with stability? If we blow up our model, this prevents kl from diverging

--- Slide 15 ---
PPO in practice – generalized advantage estimate
Instead of reward, we use advantages 
where
Funny detail – this is a bandit problem and gamma=lambda=1 works – this is the reward-to-go vs the value

--- Slide 16 ---
What do you expect to see in PPO?
Increasing overall rewards
 Incl. reward model Negative KL rewards
This is a bandit setting, you expect reasonable training curves

--- Slide 17 ---
Why do we need yet another RL algorithm..?
Why not PPO?
• In practice, complicated implementation 
• Value model (memory hungry, involves additional tuning for training)
Why not DPO?
•  Data not inherently pairwise (or in the form of Bradley-terry comparisons)
•  Offline (though could be made online by iterating)

--- Slide 18 ---
New kid on the block: GRPO
What’s GRPO?
• Start with PPO (many parts are similar)
• Remove the value function / advantage computation
• Calculate the advantage as “z-score within group”
(PPO for reference)
In the online case (rollout+immediate update), this is just policy gradient with group normalized rewards

--- Slide 19 ---
GRPO is very simple (thanks to lack of value function..)
You can (and people do) write tiny GRPO 
implementations
• Compute reward for each rollout
• Mean/Var normalization per group
• Compute KL term 
• Gradient updates on the loss
We can walk through this example from 
https://github.com/McGill-NLP/nano-aha-moment

--- Slide 20 ---
Advantage computation is also very simple..
Basically just the ‘vanilla’ GRPO setup. 
Main difference here is just the 1e-4 
stability factor in the std calculation

--- Slide 21 ---
How well does it work?
GRPO from the original paper
Outperforms RFT (reinforcing correct answers), 
with some gains from process supervision
We will get back to this later..

--- Slide 22 ---
Thinking carefully about the GRPO objective..
The key difference in GRPO vs PPO: the advantage 
Is this good? A minor RL detour..
Sutton and Barto
Baselining: We can 
subtract any state-
dependent term from our 
rewards

--- Slide 23 ---
GRPO doesn’t use a “valid” baselin
