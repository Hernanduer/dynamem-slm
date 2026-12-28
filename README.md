# dynamem-slm

**A 30M-active looped-thinking language model with online fast-weight memory, loadable knowledge overlays, and an external vocabulary — built from scratch in PyTorch and 16 custom Triton kernels.**

Instead of scaling quadratic attention windows and packing world knowledge into billions of static parameters, `dynamem-slm` separates **compute**, **working memory**, **world knowledge**, and **vocabulary** into four coupled mechanisms:

1. **Adaptive Looped Thinking (`1–100` latent passes + `<think>` CoT):** A 3-block weight-tied MoE core runs variable depth per token, equipped with internal thought slots, prompt-span pointers, a 16-lane cross-pass scratchpad (`xHC`), and a learned halt gate.
2. **Online Fast-Weight Memory (`dM` + `LexEntOverlay` + `RetroBind`):** Attention is strictly bounded to a 2-chunk sliding window (`2,048` tokens). Older context — verified out to **32,768 tokens** — is folded online via sparse delta-rule weight updates into a fixed-size per-conversation overlay matrix `dM`.
3. **Loadable Memory Sets (`<load>`):** External facts do not live in base weights. A text sheet is compiled offline into a 4-bit sparse weight overlay (`32–128 KB`). At inference, the model autonomously emits `<load>name<end>` to algebraically add fact sheets, unseen OOV dictionaries, or live Wikipedia articles straight onto its live fast-weight matrix (`dM ← (1 − γ) dM + S`).
4. **External Split Vocabulary (`vocab.pt` + `SpellEncoder`):** `24,576` Unigram pieces sit outside the base weights (`vocab_in` + `vocab`), pairing a `320d` learned semantic idea with a deterministic `64d` `blake2b` spelling-hash tag and a 4-slot positional character encoder (`128d`), trained with in-batch swap decoys so unseen words can be injected without retraining base weights.

---

## At a Glance

All numbers below come from a single-GPU scratch run (`E336`, `48k` steps × `65,536` tok/step = **3.15B tokens**, SWA over the final 4k steps) on the canonical [`configs/train.json`](configs/train.json) + [`configs/train_ctx32k.json`](configs/train_ctx32k.json) architecture:

| Capability | Result | Reference / Ablation |
| --- | --- | --- |
| **Model footprint** | **`30.2M` active / `58.6M` base** | `83.7M` incl. external `24,576`-piece untied vocab (`vocab.pt`) |
| **32k recall (2k attention window)** | **`92.5%`** at `32,768` tok (`93.8%` 5-family avg) | `10.0%` with overlay OFF (**`+82.5 pts`**); `192.5×` write-gate selectivity |
| **Looped thinking (causal ablation)** | **`98.2%`** logic (`97.9%` held) | `46.6%` when forced to 1 loop (**`+51.6 pts`**) |
| **Closed-loop `<think>` reasoning** | **`55.2%`** 6-bench AVG (`StepGame 66.9%`, `Boxes 87.3%`) | `36.0%` with `<think>` masked (**`+19.1 pts`**; `StepGame +51.9`) |
| **Autonomous `<load>` memory sets** | **`100.0%`** 100-fact KV · **`97.4%`** zero-hint OOV dict | `0.0%` overlay OFF; **`98.3%`** Wiki trigger · **`0.0%`** bogus loads |
| **Single-GPU speed (Blackwell)** | **`117k–138k tok/s`** train · **`73.3k tok/s`** decode | `39.2 GB` train peak VRAM · `1.75 ms/step` at `B=128` (`21.8 GB`) |

---

## Architecture

### 1. End-to-End Model & Fast-Weight Memory Flow

```mermaid
flowchart TB
    IN["Input Tokens (Bytes + 16 Protocol + 24,576 Unigram)"]

    subgraph EMB["External Split Vocabulary (vocab.pt + SpellEncoder)"]
        VI["vocab_in (320d learned idea + 64d blake2b spelling tag)"]
        SP["4-Slot Positional SpellEncoder (128d char features)"]
        INP["Input Projection -> d=384"]
        VI --> INP
        SP --> INP
    end

    IN --> VI
    IN --> SP

    subgraph PRE["Prelude (3 Blocks, d=384, 8Q/4KV@128 GQA, BlockAttnRes)"]
        P0["pre[0]: Canon-A Conv + Dense ReLU^2 MLP (1536)"]
        P12["pre[1..2]: Canon-A Conv + Sparse MoE (768 shared + top-2 of 8x768)"]
        P0 --> P12
    end

    INP --> P0

    subgraph MEM["Online Fast-Weight Memory (Writes Fixed at Pass 0 -> Parallel Training)"]
        DM["Overlay dM (16,384 sparse top-32 keys x dv=256, Gated Delta-Rule + 2-Chunk RetroBind)"]
        LEX["LexEntOverlay (8,192 signed-CountSketch x dv=256, Strict OOW-Lag + Causal IDF)"]
        SETS["4-bit Loadable Memory Sets (32-128 KB via load tool -> dM = 0.92*dM + S)"]
        SETS --> DM
    end

    P12 -->|"write plan (pass-0 fixed)"| DM
    P12 -->|"lexical entity fold"| LEX

    subgraph LOOP["Adaptive Looped Core (3 Weight-Tied MoE Blocks, 1..8 Base / 100 Cap Passes)"]
        LC["Per-Token Loop: Memory Read + 3x MoE Block + 16-Lane xHC + Loopback + StepGate"]
        HG["Halt Gate + Thought Slots (2 tok) + Prompt-Span Pointer"]
        LC --> HG
        HG -->|"continue (pass r+1)"| LC
    end

    P12 --> LC
    DM -->|"2-head read (mem_gate on r>=1)"| LC
    LEX -->|"OOW lexical read"| LC

    subgraph CODA["Coda & Decoupled Output Head"]
        CD["Coda (3 MoE Blocks + BlockAttnRes over Each Token's Halted State)"]
        HD["Decoupled Head (d_out=768 SwiGLU + RMSNorm + Untied vocab + out_bias)"]
        CD --> HD
    end

    HG -->|"freeze halted state"| CD
    HD --> OUT["Next-Token Logits (Bytes + Protocol + 24,576 Unigram)"]
```

### 2. Inside One Adaptive Loop Pass

Every token whose next token is already given (user prompts, tool results: `fed_once`) runs pass 0 and freezes immediately. Active assistant tokens iterate through the 3-block looped core until their own halt gate triggers — or up to `cap = 100` deep single-token passes via `SLM.beyond`:

```mermaid
flowchart TB
    XIN["Token State x_r (d=384) + Prelude Anchor x_pre"]
    ANCH["Anchor Residual (x_r + a * x_pre) + Pass Embedding + SplitCondGates (r=64 pre-norm Q/K/V/MLP)"]
    FEED["Thought & Span Readback from Pass r-1 (2 Embedded Thought Tokens + Start/End/Mid/+/-1 Span States)"]
    MREAD["Memory Read (dM 2-Head Read + LexEnt Read; Gated by mem_gate on r>=1)"]

    XIN --> ANCH
    FEED --> ANCH
    MREAD --> ANCH

    subgraph BLK["3x Looped Transformer Block (Weight-Tied Core, Optional R=2/3 Untied Regimes)"]
        N1["RMSNorm"]
        ATTN["8Q/4KV@128 GQA (QK-Norm, RoPE, 2-Chunk 2,048-tok Window, ResFormer v_res, Qwen Attn-Gate)"]
        N2["RMSNorm (Pre-Norm SplitCondGate MLP Delta)"]
        MOE["Sparse ReLU^2 MoE (768 Shared + Top-2 of 8x768 Routed, Mean-Centered Router)"]
        N1 --> ATTN --> N2 --> MOE
    end

    ANCH --> N1

    subgraph CTRL["Cross-Pass State & Exit Control"]
        XHC["16-Lane xHC Scratchpad (Top-6 Sparse Write, Dense Read)"]
        LB["Loopback (4-Head Delta-Decoupled Depth Attention)"]
        SG["StepGate (Low-Rank Update-Aware Gate on h and dx)"]
        HALT["Halt Gate (Reads x_r and Relative State Delta)"]
        XHC --> LB --> SG --> HALT
    end

    MOE --> XHC

    HALT -->|"p_halt >= thr: Freeze State"| FREEZE["Commit Frozen State -> Coda Blocks"]
    HALT -->|"p_halt < thr: Keep Thinking"| EMIT["Emit Thought (2 Slots) + Point Span (Start/End + Pos/Span/Visited Bias) -> Pass r+1"]
```

### 3. Three-Tier Memory Hierarchy & `<load>` Lifecycle

`dynamem-slm` never grows its KV cache past `2,048` tokens. Long-range context and external facts live in constant-size associative weight matrices:

```mermaid
flowchart LR
    subgraph T1["Tier 1: Exact Sliding KV Window"]
        KV["2 Chunks x 1,024 = 2,048 Tokens (O(1) KV Cache, doc_mask Isolation)"]
    end

    subgraph T2["Tier 2: Online Per-Conversation Fast Weights (Fixed Size at 32k+ Tokens)"]
        OV["Overlay dM (16,384 Top-32 Sparse Keys x dv=256): Gated Delta-Rule + 2-Chunk Causal RetroBind"]
        LX["LexEntOverlay (8,192 Signed-CountSketch x dv=256): Strict 0..c-2 OOW-Lag + Causal Write-IDF"]
    end

    subgraph T3["Tier 3: Offline 4-bit Loadable Memory Sets (load Protocol)"]
        DOC["Fact Sheet / OOV Dict / Live Wikipedia Section"]
        ING["Offline ingest() -> 4-bit Sparse Overlay (32-128 KB)"]
        LOAD["Model Emits load(name) -> Harness Folds dM = 0.92*dM + S"]
        DOC --> ING --> LOAD
    end

    T1 -->|"chunk fills -> delta-rule fold"| OV
    T1 -->|"2-chunk lag -> lexical fold"| LX
    LOAD -->|"algebraic weight addition"| OV
    OV --> ANS["Recall & Reasoning at 32k+ Context"]
    LX --> ANS
```

### 4. Systems & Custom Triton Kernel Stack

Dynamic per-token loop depth usually destroys GPU utilization. `dynamem-slm` keeps training at `117k–138k tok/s` and batched decode at `73.3k tok/s` through **16 custom Triton kernels**, bucketed CUDA-graph pools, and sparse compaction:

```mermaid
flowchart LR
    subgraph TRN["Training Fast-Paths (117k-138k tok/s @ 32k ctx, 39.2 GB Peak)"]
        TA["Sparse Loop Attention: thin_sdpa_kernel (HAS_DOC Packed Gather-Q) + rows_sdpa_kernel (Sparse KV Overlay)"]
        TC["CUDA Graphs: PreLoopBeyondCGPool + rows_tail_cg (Zero Cross-Regime Recompiles)"]
        TM["Compute & Memory: moe_kernel (Persistent Grouped GEMM) + kv_pack_kernel + topk/write/lex/block_ar/span/aim/head"]
        TO["Optimizer: muon_kernel (Batched Newton-Schulz / NorMuon on 67 Matrices)"]
        TA --> TC --> TM --> TO
    end

    subgraph INF["Inference Fast-Paths (73.3k tok/s DEC128, 1.75 ms/step, 21.8 GB)"]
        SK["step_kernel (Fused GQA/RoPE/KV-Write) + lex_kernel (Streaming CountSketch)"]
        DC["DecodeMixin: Pre-Allocated Regime Buffers + CUDA-Graph Token Step"]
        SK --> DC
    end
```

---

## Parameter Budget Breakdown

Exact subsystem parameter counts for the canonical [`configs/train.json`](configs/train.json) + [`configs/train_ctx32k.json`](configs/train_ctx32k.json) architecture (`d=384`, `8Q/4KV@128`, `n_pre=3`, `n_loop=3`, `coda=3`, MoE `768 shared + top-2 of 8×768 routed`):

| Subsystem | Base Params | Share | Notes |
| --- | ---: | ---: | --- |
| `pre.attn` (3 blocks) | `3,554,720` | `6.1%` | 8Q / 4KV @ 128, QK-Norm, RoPE, Qwen attn-gate, `v_res` |
| `pre.mlp` (3 blocks) | `11,802,624` | `20.2%` | `pre[0]` dense `1536`; `pre[1..2]` MoE `8×768@top2 + 768sh` |
| `loop.attn` (3 tied blocks) | `3,548,964` | `6.1%` | Weight-tied across passes `0..99` (optional `--loop-regimes R`) |
| `loop.mlp` (3 tied blocks) | `15,934,464` | `27.2%` | Per-pass re-routed MoE `8×768@top2 + 768sh` |
| `coda.attn` (3 blocks) | `3,550,104` | `6.1%` | Runs once over every token's halted state |
| `coda.mlp` (3 blocks) | `15,934,464` | `27.2%` | MoE `8×768@top2 + 768sh` + `BlockAttnRes` |
| `io.in` + `io.out` | `2,287,125` | `3.9%` | Word projections, `d_out=768` SwiGLU head, 4-slot `SpellEncoder`, bytes/proto |
| `mem` + `lex_ent` + `pointer` + `loop_ctrl` + `norms` | `1,941,613` | `3.3%` | Overlay `dM`, `RetroBind`, `LexEnt`, span pointer, `xHC`, `Loopback`, `SplitCondGates` |
| **Total Base Weights** | **`58,554,078`** | **`100.0%`** | **`30,242,526` active per token** (`2,304 / 6,912` active MoE width) |
| **External Vocabulary (`vocab.pt`, non-base)** | `25,190,400` | — | `24,576` Unigram pieces (`vocab_in` `7.86M` + `vocab` `17.33M`) |
| **Total Checkpoint Weights** | **`83,744,478`** | — | `55.81M` NorMuon 2D matrices + `27.94M` AdamW |

*Optional untied loop regimes (`--loop-regimes R`):* `R=2` unties attention, norms, and routers between pass 0 and passes `1+` (`+4.32M` base weights, 100% tied MoE experts); `R=3` unties passes `0`, `1`, and `2+` (`+8.64M`).

---

## Core Mechanisms

### 1. Adaptive Looped Thinking & Hybrid Reasoning
- **Latent computation (`1..8` base, up to `100` cap):** Each token passes through the 3-block prelude, then iterates through the 3-block looped core (`slm/model.py`). After every pass, a halt gate conditioned on the state and its relative update (`halt_delta`) decides whether to freeze the token or continue. Tokens that need deep chains (up to 100 passes) continue singly via `SLM.beyond` without stalling the rest of the sequence.
- **Internal scratchpad & prompt-span pointer:** A loop pass can emit up to 2 thought tokens (`slots`) and point at any span `[start, end]` in the 2-chunk window (`point=64`, augmented with log-linear relative-distance bias, monotonic span-length bias, and visited-span tie-breaking). The next pass reads back the embedded thought tokens plus the prelude states at `start`, `end`, span mean (`point_mid`), and `±1` boundary tokens (`point_ctx`).
- **Sparse depth efficiency (`fed_once` & U1-H):** Prompt and tool-result tokens run pass 0 only (`fed_once`). On open text, U1-H (`explore_mode=p2`) forces only the highest-uncertainty runner-up tokens plus a small random calibration slice into extra passes while training the halt gate with PonderNet cost (`ponder_calm=0.005`).
- **Hybrid explicit `<think>` + RLVR:** Hard multi-step problems can also emit explicit `<think>...</end>` scratchpads alongside latent looping. Both latent loop decisions ([`rlvr.py`](rlvr.py), [`slm/rlvr.py`](slm/rlvr.py)) and closed-loop `<think>` rollouts ([`rlvr_think.py`](rlvr_think.py), [`slm/rlvr_think.py`](slm/rlvr_think.py)) have verified Dr. GRPO post-training pipelines (`replay_logp == rollout_logp` tested to `<1e-8` in fp64).

### 2. Three-Tier Online Fast-Weight Memory
- **Parallelizable pass-0 writes:** A token's memory write key, value, and write gate are computed from its prelude state *before* it reads memory. That decoupling makes sequence-level parallel training exact while preserving bit-for-bit parity with token-by-token streaming inference (`tests/test_core.py`).
- **Sparse expanded delta-rule overlay (`Overlay`):** A fixed random expansion projects `dk=256` keys into `K=16,384` dimensions keeping only the top-32 active units, giving massive associative capacity with zero extra parameters. As each 1,024-token chunk closes, tokens fold into `dM ∈ R^{16384×256}` via a gated delta-rule step (storing the prediction error so newer facts overwrite stale ones). A 2-chunk causal `RetroBind` head binds values back to earlier entities across chunk boundaries, and two decoupled read heads query `dM` at every pass (gated by `mem_gate` on passes `r ≥ 1`).
- **Lexical entity overlay (`LexEntOverlay`):** A complementary `K=8,192`, `A=8` signed-CountSketch memory indexed directly by lexical token IDs with strict `0..c-2` out-of-window lag and causal write-IDF weighting, capturing rare proper nouns and exact identifiers even tens of thousands of tokens back.

### 3. Loadable Memory Sets & Native Tool Wire Format
Every protocol marker is a dedicated token (`256..271`) outside the byte range, so raw text never needs escaping and the model cannot spoof tool results:

```text
<user>PROMPT<asst> { <op>ARG[<sep>CONTENT]<end> <res|err>TEXT<end> }* [<think>...</end>] ANSWER<eot>
```

The 16 protocol tokens are `<pad>`, `<bos>`, `<user>`, `<asst>`, `<eot>`, `<read>`, `<write>`, `<append>`, `<ls>`, `<sep>`, `<end>`, `<res>`, `<err>`, `<load>`, `<cap>`, and `<think>`.

- **Offline `ingest` & 4-bit storage:** Running a blank model over a fact sheet with multi-sweep delta consolidation produces a sparse overlay stored at 4 bits per number (`32–128 KB` on disk).
- **Algebraic `<load>`:** When the model emits `<load>name<end>`, the harness folds the stored set directly into live memory (`dM ← (1 − 0.08) dM + S`). Because training draws from random libraries, the model learns the *retrieval procedure* — working on unseen fact sheets, zero-hint 2-letter OOV dictionaries (`<load>def_x_y<end>`), and live local Wikipedia articles ([`slm/wiki.py`](slm/wiki.py)) without retraining.

### 4. External Split Vocabulary & Swap Training
- **Exact UTF-8 round-trip:** `24,576` Unigram pieces sit on top of raw bytes (`0..255`), so code, numbers, punctuation, and arbitrary OOV strings round-trip losslessly.
- **Idea + hash tag + spelling:** Each word's `384d` vector concatenates a `320d` learned semantic idea with a deterministic `64d` unit-norm `blake2b` spelling tag (`hash_id`, never saved in checkpoints) plus folded features from a 4-slot positional `SpellEncoder` (`128d`, zero decode overhead).
- **Swap training (`slm/swap.py`):** Up to 64 words per batch temporarily stand in the table as fresh unseen words (inheriting a known idea with a freshly sampled unit tag while the original stays as a decoy), teaching the model to copy and manipulate newly injected words cleanly.

---

## Custom Triton Kernels & Performance Engineering

`slm/` includes **16 custom Triton kernel modules** designed specifically for sparse adaptive-depth transformers and online fast-weight memory:

| Group | Kernels (`slm/*_kernel.py`) | Purpose |
| --- | --- | --- |
| **Attention & Sparse Loops** | `thin_sdpa_kernel`, `rows_sdpa_kernel`, `kv_pack_kernel`, `step_kernel` | `doc_id`-aware packed gather-Q 2-chunk GQA (`HAS_DOC` with `-inf`-safe online softmax), sparse KV overlay SDPA for `beyond()`, fused QK-Norm/RoPE/`v_res` pack, fused decode step |
| **MoE & MLP** | `moe_kernel`, `mlp_kernel`, `block_ar_kernel` | Zero-sync persistent top-2 routed ReLU² MoE grouped GEMM, L2-tiled dense ReLU² MLP, single-pass register-resident `BlockAttnRes` |
| **Fast-Weight Memory** | `topk_kernel`, `write_kernel`, `lex_kernel` | Single-CTA 2-pass exact top-32 expansion, fused delta-rule `dM` write, streaming signed-CountSketch `LexEntOverlay` read |
| **Pointer, Head & Aux** | `aim_kernel`, `span_kernel`, `head_kernel`, `p2_kernel`, `spell_kernel` | Fused pointer scoring & span-mean readback, online tiled cross-entropy, 1-pass runner-up `p_(2)` uncertainty, atomic-free `SpellEncoder` CSR backward |
| **Optimizer** | `muon_kernel` | Batched Newton-Schulz / Polar Express & `NorMuon` orthogonalization across 67 hidden matrices |

Combined with `PreLoopBeyondCGPool` CUDA graphs and the `f39f7d5` speed fixes (zero cross-regime Dynamo recompiles, decode regime buffer pre-allocation, `R3` peak VRAM cut `44.2 → 38.0 GB`, `rows_tail_cg` on `STORY`, and `doc_id`-aware `thin_fed` lifting multi-pass `--doc-mask` stories by **`+53.5%`** from `71k → 109k tok/s`), canonical `R1` 32k training runs at **`117k–138k tok/s`** (`39.2 GB` peak) and `DEC128` batched decode hits **`73.3k tok/s`** (`1.75 ms/step`, `21.8 GB` VRAM) on a single Blackwell GPU.

---

## Empirical Results & Ablations (`E336` 48k SWA — 3.15B Tokens, 1 GPU)

### 1. 32k Out-of-Window Fast-Weight Memory (`2,048`-Token Attention Window)

Everything past `2,048` tokens is completely invisible to attention and can only be recalled from `dM` and `LexEntOverlay`:

| Distance | Overlay ON (Acc / gNLL) | Overlay OFF (Acc / gNLL) | Causal Memory Gain |
| --- | ---: | ---: | ---: |
| `2,048` tok (`n=16`, inside KV window) | `87.5%` / `0.656` | `87.5%` / `0.600` | `+0.0 pts` |
| `4,096` tok (`n=16`, `2×` window) | **`92.5%`** / `0.481` | `7.5%` / `4.137` | **`+85.0 pts`** (`-3.66` nats) |
| `32,768` tok (`n=16`, `16×` window) | **`92.5%`** / `0.487` | `10.0%` / `4.512` | **`+82.5 pts`** (`-4.03` nats) |

Across the full 5-family sweep (`n=32` each), recall stays flat from 4k to 32k (`4k: 91.9%`, `8k: 92.5%`, `16k: 96.2%`, **`32k: 93.8%`** — `kv_prose 100.0%`, `rules_fact 96.9%`, `passage_fact 93.8%`, `story_mc 90.6%`, `world_state 87.5%`), with a learned write-gate selectivity of **`192.5×`** on facts vs filler (`g_fact = 0.217` vs `g_fill = 0.001`).

### 2. Loadable Memory Sets (`<load>` Probes, Cleared Context)

| Benchmark | Overlay ON | Overlay OFF | Notes |
| --- | ---: | ---: | --- |
| **Dense KV fact sheets** (`25 / 50 / 100` facts) | **`100.0%`** exact (`0.00` nll) | `0.0%` (`13.52` nll) | `100.0%` unanswerable abstention |
| **Held-out byte-spelled OOV defs** (`12 × 16` words) | **`100.0%`** exact (`0.000` nll) | `0.0%` (`3.25` nll) | `100.0%` unanswerable abstention |
| **Zero-hint 2-letter OOV dict** (`<load>def_x_y<end>`) | **`97.4%`** exact (`99.7%` tok) | `0.0%` (`3.47` nll) | **`100.0%`** autonomous trigger, `100.0%` abstention |
| **Held-out Wikipedia sections** (closed-loop) | **`31.0%`** norm / **`40.0%`** F1 | `0.0%` / `2.6%` F1 | `100.0%` autonomous `<load>` |
| **Real-world Wikipedia `<load>` bench** (`58` Qs + `16` ctrl) | **`31.2%`** (`32.8%` overall) | `8.3%` (**`+22.9 pts`**) | `98.3%` trigger · `89.7%` slug hit · `9/10` retry · **`0.0%`** bogus loads (`93.8%` ctrl) |

### 3. Looped Thinking, Closed-Loop Reasoning & Language Modeling

| Category / Benchmark | Score | Ablation / Breakdown |
| --- | ---: | --- |
| **Algorithmic & Logic Chains** (`tf_chains`, held) | **`98.2%`** logic · **`99.3%`** tools · **`99.0%`** lookup | Logic: `46.6%` (1 loop) → **`98.2%`** (`97.9%` held); Lookup: `17.4%` no-overlay → **`99.0%`**; All: `61.4%` (1 loop) → **`90.7%`** (`90.1%` held) |
| **Closed-Loop `<think>` 6-Bench AVG** (`max_think=2048`) | **`55.2%`** lenient (`53.7%` strict) | **`36.0%`** when `<think>` masked (**`+19.1 pts`**) |
| ↳ `Boxes` (object state tracking) | **`87.3%`** | `52.0%` masked (`+35.3`) |
| ↳ `bAbI` (`qa6, 9, 10, 17, 18`) | **`76.8%`** | `73.5%` masked (`+3.3`) |
| ↳ `StepGame` (`k=1..10` spatial hops) | **`66.9%`** | `15.0%` masked (**`+51.9`**; `k1: 85%`, `k10: 58%`) |
| ↳ `ProofWriter` (CWA + OWA) | **`53.2%`** | `48.6%` masked (`+4.6`; CWA `60.0%`, OWA `46.3%`) |
| ↳ `MCTest` (reading comprehension) | **`30.6%`** | `19.4%` masked (`+11.2`) |
| ↳ `CLUTRR` (kinship composition) | **`16.1%`** | `7.8%` masked (`+8.3`) |
| **bAbI Open-Ended `qa1–5`** (`500` Qs) | **`66.6%`** | `qa1 94.0%`, `qa5 77.0%`, `qa4 71.0%`, `qa2 57.0%`, `qa3 34.0%` (`0` bogus loads) |
| **Fractions** (`160` held problems) | **`96.9%`** norm (`93.1%` strict) | `100%` on add/sub, frac↔dec, compare, mixed, word transfer |
| **v2 Closed-Loop Held Suite** (`all`) | **`95.3%`** | `igsm 97.6%`, `causal_graph 90.5%`, `clrs_algo 86.8%`, `pddl_plan 85.0%`, `logic_puzzle 83.3%` |
| **Open Chat Probe** (`21` turns) | **`95.2%`** (`20/21`) | `100%` identity, unspaced math, nested spatial, OOW chat recall, unknown honesty (`0` refusals, `0` bogus loads) |
| **Held-Out Language Modeling** | **`1.083 bpc`** (`valid-adult`) · **`0.584 bpc`** (`cranecode`) | `3.290` nats/tok adult prose · `1.198` nats/tok held code |

---

## Honest Limitations & Active Frontiers

At `30.2M` active parameters and `3.15B` training tokens, clear gaps remain:

- **Character-level spelling & string manipulation (`57.5%` avg):** Word-level Unigram tokens still struggle on `spell_out` (`20%`) and `reverse` (`20%`), though `join_letters` (`90%`) and `count_letter` (`80%`) are stronger. The 4-slot positional `SpellEncoder` is a recent addition still being iterated on.
- **Hard compositional & formal reasoning:** Multi-hop kinship (`CLUTRR 16.1%`) and first-order formal logic (`FOLIO v2`: `31.0%` closed-loop / `39.4%` MC) remain challenging at this scale and token budget.
- **Unstructured prose `<load>` compression:** Structured fact sheets and OOV dictionaries recall at `97–100%` from 4-bit overlays, whereas free-form Wikipedia sections (`31.0%` exact / `40.0%` F1) still lose detail under fast-weight compression.
- **Open-text adaptive multi-pass depth:** Encouraging genuinely useful multi-pass latent looping on free-form prose (via untied `--loop-regimes`, calibrated ponder costs, and outcome-level RLVR) is under active experimentation.

---

## Quickstart

### Setup

Requires Python `>= 3.10`, PyTorch `>= 2.4` (CUDA + Triton for GPU kernels), and `numpy`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy pytest
```

### Verify Parity & Tests

The test suite verifies exact `forward()` (parallel training) == `step()` (token-by-token cached inference) parity, overlay memory math, swap training, RLVR replay parity, and loop regimes:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= python -m pytest -q tests
```

### Train, Post-Train & Interact

```bash
# Inspect generated synthetic task conversations
python -m slm.tasks --n 2 --words slm/words.txt

# Train canonical 4k-context baseline (58.6M base / 30.2M active)
python train.py --config configs/train.json --out runs/exp1

# Train 32k long-context overlay (2,048-tok window + 16,384-key dM + 8,192-key LexEnt)
python train.py --config configs/train.json --config configs/train_ctx32k.json --out runs/exp32k

# Optional: outcome-level Dr. GRPO RLVR over closed-loop <think> rollouts or latent loops
python rlvr_think.py --help
python rlvr.py --help

# Evaluate, probe overlay capacity, inspect per-hop loop accuracy, or sample stories
python evaluate.py runs/exp1/model.pt
python probe.py runs/exp1/model.pt
python hops.py runs/exp1/model.pt
python tell.py runs/exp1/model.pt

# Interactive chat with sandboxed file tools, /ingest NAME FILE, /wiki-live on, /save, /load, /thr
python chat.py runs/exp1/model.pt --dir sandbox
```

---

## Repository Layout

| Path | Contents |
| --- | --- |
| [`configs/`](configs/) | Canonical configs: [`train.json`](configs/train.json) (4k baseline) and [`train_ctx32k.json`](configs/train_ctx32k.json) (32k overlay) |
| [`slm/`](slm/) | Core library: `model.py`, `layers.py`, `memory.py`, `lexicon.py`, `head.py`, `objectives.py`, `decode.py`, `beyond_cg.py`, `cache.py`, `swap.py`, `tok.py`, `harness.py`, `wiki.py`, `tasks.py`, `tasks_v2.py`, `stories.py`, `data.py`, `rlvr.py`, `rlvr_think.py`, and 16 `*_kernel.py` Triton modules |
| [`train.py`](train.py) | SFT training with WSD schedule, SWA, dynamic stream balancing (`--adapt-streams`), and NorMuon + AdamW |
| [`rlvr.py`](rlvr.py), [`rlvr_think.py`](rlvr_think.py) | Dr. GRPO RLVR over latent loop decisions and closed-loop `<think>` trajectories |
| [`evaluate.py`](evaluate.py), [`probe.py`](probe.py), [`hops.py`](hops.py), [`tell.py`](tell.py), [`chat.py`](chat.py) | Evaluation suites, memory capacity probes, hop-by-hop loop diagnostics, sampling, and interactive harness |
| [`tests/`](tests/) | Unit and parity test suites (`forward == step`, memory, swap, RLVR, loop regimes, speed fast-paths) |
| [`docs/PROJECT.md`](docs/PROJECT.md), [`docs/RESULTS.md`](docs/RESULTS.md) | Detailed architectural invariants and full chronological experiment log |
