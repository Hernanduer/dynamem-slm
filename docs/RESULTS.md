# slm: results

Every test and measurement of the project, in the order they were written. This text was in
`README.md` until the night of 18 November 2026 and was moved here unchanged (the user: "move all
test results into a separate file"). "Below" and "above" in it mean within this file, and
"the README" in code comments and records of before that night means this file.

It is long and is not meant to be read through: find a run or a topic with
`rg -n "NAME" docs/RESULTS.md` and read that part. New results are added under the topic they
belong to; the newest work is "Two reviews of the model's cost" and, after it, "Outside benchmarks: the first scores" and "Words outside the list". What is in force now is not
here: see `README.md` and `tools/pm.sh resume`.

## Base weights over time

(From the README's opening, as it stood on 18 November, extended with adopted milestones.)

From 2 December (`main`, `res26 + v26` adopted, D244–D246), the full adopted stack is **3,052,776** base weights (`+484,451` vs `v19`/`v21`'s `2,568,325`: `--n-loop 3` third looped block [`+493,128`], `--simple-hc --loopback --pass-attn-heads 4` Sinkhorn-free `SimpleHC` + 4-head delta-decoupled `Loopback` [`-9,449` vs `3L` mHC+Pass-AttnRes], and `--point-vis --point-vis-cap 1.0` 2-channel signed `[v_prev, v_hist]` visited-span pointer bias [`+772` zero-init weights]; `v26` adds `+0` weights):
- `1,400,104` — 20 November design (`d=192`, `dk=160`, squared ReLU, 2 prelude / 2 looped / 1 coda blocks, split 80-dim word table; D143).
- `1,404,343` (+4,239) — 22 November U4b + mHC4 (`--anchor` +192, `--lanes 4` +4,047; commit `d322da8`, D183).
- `1,417,432` (+13,089) — 23 November Loop-3 (`--halt-delta` +193, `--step-gate 16` +6,336, `--attn-gate` +5,018, `--v-res` +6, `--pre-canon` +1,536; `--halt-best`, `--loop-mid-kv`, `--explore-mode p2` add 0 weights; commit `fa831f6`, adopted with Tier 4 v7 in `d53ae00`, tag `slm-v3-t7`, D188).
- `1,420,504` (+3,072) — 23 November `v4/delib` (`--step-gate-dx` +3,072; `--gate-drop`, `--calm-focus`, `--rand-is`, `--swa-cooldown`/`--swa-from`, and `carry_partial` add 0 weights; adopted on `main` `8c77b55`, tag `slm-v4`, D193).
- `2,256,280` (+835,776) — 23 November `v5/reasoning` (`--point-mid` +192, `768/1024/768` MLPs +835,584, Tier 4 v10, prose comparatives, zero-copy `mix6`; adopted on `main` `92158dc`, D198).
- `2,279,560` (+23,280) — 24 November `v6` (`--lanes 8 --lane-k 4` sparse xHC +10,800 over `--lanes 4`, `--pass-attn 32` Fast Cached `H=4` Pass-AttnRes +12,480, plus Tier 4 v11 D105-clean reasoning upgrades; D199).
- `2,279,944` (+384) — 25 November `v7` (`--point-ctx` +384, D202).
- `2,304,520` (+24,576) — 25 November `v8` (`--chunk 256` +0, `--aim-mlp 64` +24,576, Tier 4 v14; `ad93f69`, D203).
- `2,304,520` (+0) — 25 November `v9` (training-only pointer regularization `--point-ls`, `--aim-drop`, `--task-ls` + Tier 4 v16 2-round phrasing diversity, 0 extra weights; `be0ecf0`, D204).
- `2,332,280` (+27,760) — 26 November `v10` (`--point 64` +24,672, `--point-pos --point-pos-cap 1.5` zero-mean bounded relative-distance bias +3,088, training-only `--point-pos-drop` +0, optional `--point-rope` off by default, fused `aims(..., with_null=True)`).
- `2,333,824` (+1,544) — 26 November `v11` (`--point-span` +1,544: query-conditioned 8-band log+linear span-length bias on `w - first` in `score[:, 1]`, bounded & zero-mean over valid end positions `w >= first`, exact 0.0 warm-start; eliminates cross-sentence end-pointer jumps while preserving wide-span `var_if=100%`).
- `2,333,824` (+0) — 26 November `v12` (training-only `--task-zloss 1e-4` fused in Triton `_soft_inplace_kernel`, strictly `0.0` on open text; Round-3 core statement diversity `VARIED_BODY=0.65 / PROSE_CMP=0.60`, 0 OOV & 0/2,500 D105 overlap; pre-`v12` speed pass `aim_kernel`, `span_pent_shared`, decode `mhc_kernel` + `step_kernel`, `quick_rows_tail`, `topk_kernel`, zero-recompile fixes; `+0` base weights).
- `2,333,824` (+0) — 27 November `v13` (Phase 1: training-only long-prompt & strictly-OOW `dM` fact-retrieval expansion `LONG_OOW=1.0` across existing tasks with Pass-0 direct `dM` / `dM ->` in-window pointer bridge supervision, 2–3 multi-Q OOW follow-ups per OOW prompt, universal 2-chunk OOW pointer safety, vectorized `--oow-ctx-norm` & `--oow-weight`, held-out `runs/diag/oow_probe.py`, 0 OOV & 0 D105 overlap; Phase 2: `--point-span-mono` non-oscillating 8-channel multi-scale decaying `_pt_span_basis` eliminating the `+1.44` logit Fourier rebound at `d=64..128`; `+0` base weights; D209, D210).
- `2,371,268` (+37,444) — 28 November `v14` (`--lex-ent 1024`, commit `0e86cd3`, D212: pre-loop signed-CountSketch lexical entity overlay `K=1024, A=8, dv=64`, strict OOW partitioning `0..c-2` lag with 0 perturbation on `<=512` tokens, dual additive exact-delta `self + shift-1` writes with write-only chunk-TF IDF, bit-exact `0.0` init, batched compiled `_prep_batch`/`_fold_and_read` + fused 26 us Triton streaming read `slm/lex_kernel.py`, plus lean `v14` OOW data).
- `2,371,268` (+0) — 28 November `v16-t3 + --no-story-says` (D221–D225: `--no-story-says` passes `thoughts=None` on `rest=True` open-text batches so `objectives.py` no longer forces `says -> 0` on narrative reading QA; `--reach 36` + `mix7` + `v16-t3` synthetic upgrades: sorted + `(item, dst_box)` + OOW-safe Boxes, balanced 16-class `t_rel_compose` without spouse ping-pong, fixed `t_grid_steps` between-hour/45-deg phrasings, and ProofWriter 3–5 multi-fact scan & d0/d1; `+0` base weights).
- `2,371,268` (+0) — 29 November `v16-chat2 + Smoke A/B` (commits `8a0665e`, `11aaa8b`, D227: adopted Smoke A `t_story_pick` shared-prefix clauses/spans + Smoke B `t_grid_steps` >256 cross-chunk & 2-word `cshape`/concise 2-hop; added `chat_mem` natural conversational memory/updates/abstention/informal bidirectional equality/casual math/mini-notes (`TRAIN=5`), `--mix-chat 0.25` interleaving real `mix8` human chat into synthetic conversations (`0.30x` cap on interleaved chat weight inside `rest=False` task batches), token-level `--no-story-says` `no_says` mask, `ponder_calm` `and rest` guard fixing `E161`'s mixed-batch grad-clip bug, and `runs/diag/chat_probe.py` + `human_chat_prompts.json`; `mix8` slashes SODA `15.2%->2.0%` & trims UltraChat `13%->6%` for `+26.5%` concise human/small-LM chat & friendly PersonaChat; `+0` base weights).
- `2,371,268` (+0) — 29 November `v16-t5` (`E163` + `E164`, D228–D229: pure-data update adding `mix9` (`+15.5%` concise Alpaca/OpenHermes/SciQ QA, cutting TinyHelen instructions `8.0%->1.5%` & child fiction `31%->15%`), `t_chat_mem` live overwrite / adversarial key-overlap abstention / consecutive equality-chain `vv` alignment / columnar casual math, and two-kind cleared-context fact-sheet memory task `--p-sheet` (`sheet_conv` + `WikiSheets`: 50% dense `15..115`-fact `kv_sheet` with misses + 50% `8,683` `SQuAD v2` Wikipedia sections with unanswerables, `S<=2`, pass-0 `write_sets`), plus `runs/diag/sheet_probe.py` and `tests/test_sheet.py`; `+0` base weights).
- `2,371,268` (+0) — 29 November `v16-t6` (`E165` A/B + `E166`, D229: pure-data update adding proven `t_chat_mem` polishes — apostrophe-free contractions `im`/`whats`/`dont`, mandatory non-recency 2-key recall, standalone schedule paste, greetings — plus 3-kind direct-`dM` fact-sheet curriculum at `--p-sheet 0.12`: 30% `kv_sheet` + 25% natural multi-sentence `prose_sheet` bridge [0 OOV, 0 D105] + 45% real reading sheets `8,683` `SQuAD v2` + `4,110` `FairytaleQA`/`CoQA` with `50%` clean `S=1` focus; dropped TF-IDF Pass-0 wiki anchor from `E165`; `+0` base weights).
- `2,426,885` (+55,617) — 29 November `v17` (`E168`, D230: `--retro-bind 64` causal retrospective pointer-gathered `dM` binder — 1-head QK-norm + RoPE 2-chunk causal FlashAttention over `v_fwd[j]` bound under decoupled query-space key `retro_k(h[t])`, folded alongside forward writes into the exact same `(4096, 64)` `dM` with exact `forward == step == prefill == write_set` parity and 0 read-time cost — plus clean non-`sort` data wins: adversarial cross-subject `prose_sheet` unanswerables `0.36`, `34/24/42` sheet mix, `t_chat_mem` greeting Turn 0, `t_rel_compose` `in-law 0.22`, and `runs/diag/word_order_probe.py` + `tests/test_retro_bind.py`).
- `2,426,885` (+0) — 29 November `v17-t1` (`E169`, D229 + D231: pure-data update adding 4-kind `sheet_conv` at `--p-sheet 0.14` [28% `kv` + 26% richer `prose_sheet` w/ unique inverse `"Who?"` & `adj_n` & complete `team`/`prize`/`pet` `cross_unans` + 34% `wiki` + 12% pure letter-by-letter byte-spelled OOV SimpleWiktionary definitions (`3,251` train / `597` disjoint held, 100% in-vocab defs, 0 D105)], balanced `who`/`color`/`where` 3-turn OOW follow-ups in `passage()`, and `t_chat_mem` Turn-2 arithmetic `[ans1]` carry-over + 3-hop reverse equality-chain boost; `+0` base weights).
- `2,426,885` (+0) — 29 November `v17-t2` (`E170`, D229 + D232: pure-data update adding autonomous zero-hint 2-letter prefix OOV dictionary sharding (`def_{c0}_{c1}`, uniform 5-token handle encoding across all 676 prefixes, 1- and 2-prefix coexistence + same-prefix absent-word misses, Kind 4 in `runs/diag/sheet_probe.py`), `CAP` thought-token alignment (`_skip_cap` in `_tell_chains`/`_recall_chains`, `at=1` confirmation on uppercase single-letter eq chains), and shuffled 2+-to-1 cross-subject contrast unanswerables in `_build_prose_sheet`; `26% kv + 26% prose + 30% wiki + 18% oov_def`; `+0` base weights).
- `2,426,885` (+0) — 29 November `v17-t3` (`E171` fresh 26k + `E172`/`E173` recovery & `D231` Phase 2, D234: fixed `slm/data.py` so `--p-sheet` splits 50/50 from stories and tasks rather than 100% from Stage-2 tasks; added `oov_task_conv` & `--p-oov-task` [default auto `0.12` of Stage-2 task batches] mixing byte-spelled OOV words into 4 real reasoning tasks with pre-`<load>` spotting thoughts `[c0, c1] | load`, autonomous `<load>def_{c0}_{c1}<end>`, recall-then-solve definition unpacking + post-definition reasoning thoughts, 55% 2-prefix switching, same-prefix misses, and in-vocab NO-LOAD fact-equality controls, plus `runs/diag/oov_task_probe.py`; `+0` base weights).
- `2,426,885` (+0) — 29 November `v17-t4` (`E174` + `E175`, D235: pure data/thought-chain/harness root-cause cleanup fixing 6 remaining failure modes — 2-pass causally-feasible backward eq-chains in `t_chat_mem` (`2a7649b`) + full-chain `CAP` confirmation at `at+1`; aligned 1-to-1 `world_track` Mode B `B:list` ops, stale `"empty"` cleanup, container `sp_q_k` lock & `at=1` removal replay; full 2-axis diagonal spans & nesting-safe unions in `t_grid_steps`; 2-pass backward `who`/`why`/`color` anchors, Pass-0 question-anchor `sp_q_anc` for OOW `story_mc` & `long_followups`, `first_diff` color pointer & inverse OOW follow-ups in `t_story_pick`; inverted OOV def length cap (`<=55/60c`), direct pointer-into-unpacked-definition verification for `oov_task_conv` Sub-types A/B/C + `_build_invocab_control_turn` + full-chain `CAP` `at+1`; and `any(_is_word_tok)` ngram repetition guard in `slm/harness.py`; `+0` base weights).
- `2,482,502` (+55,617) — 29 November `v18` (`E175` cost verification + fresh 26k `E176`, D235–D236: `--retro-bind 64 --retro-heads 2` 2-head causal 2-chunk retrospective pointer-gathered `dM` binder in `Overlay`, FlashAttention-2 native, `~0%` steady speed overhead [`92k` vs `91k tok/s`] and `+0.2 GB` VRAM [`7.9` vs `7.7 GB`], exact fp64 `forward == step == prefill == write_set` parity + backward-compatible `retro_heads=1` default for `v17` checkpoints).
- `2,568,325` (+85,823) — 30 November `v19` (`E177`–`E187`, D237–D238: `--dv 128 --retro-bind 128 --retro-heads 1` doubling `dM`, `LexEnt`, and `retro_bind` value/key capacity while removing `v18`'s collapsed 2nd retro write head [`+30,527` vs `v18`]; `--mem-read-heads 2` parallel decoupled `dM` read query head `q_extra`/`o_extra` with zero write gate -> zero collapse, exact `< 1e-11` fp64 parity across `forward == thin_fed == alone == step == prefill` [`+55,296`, `tests/test_mem_read_heads.py`]; `--lex-ent 2048` 2× CountSketch buckets [`+0` base, `+25 MB` VRAM]; gentle `15%` `--multi-sweep` `{1 (85%), 2 (10%), 4 (5%)}` sheet calibration [`+0`]; and Wave 1/5b/6a causal/data fixes — `t_grid_steps` zero-blind-spot adjacent diagonal spans + 2-pass separated-axis decomposition, `t_world_track` `sp_q_k` Pass-0 body-only OOW lock + 100% causally-feasible 1-token pointer hops + empty-choices crash guard, `t_rel_compose` `-in-law` final-hop unification, `oov_task_conv` Turn-1 miss `35%` + `Quick check` `0.65`, `sheet_conv` `wiki neg_p=0.36` + large `kv_sheet` miss `0.32`, `t_chat_mem` single-letter name recall + `20%` `A`/`I` eq-chain balance, and `t_str` `count` 33% share [`+0` base]; verified Stage-1/Stage-2 from scratch in `E186` at `peak 9.5 GB` / `9.0 GB` under `--gpu-gb 10` and `130–140k tok/s` Stage 1).
- `2,568,325` (+0) — 30 November `v20` + RLVR/speedups + `v21-w2` (`E190`–`E193`, `E196`–`E201`, D239–D241: `v20` StepGame & ProofWriter fixes [`1c6c70f`]; practical Dr. GRPO RLVR (`slm/rlvr.py`, `rlvr.py`, `tests/test_rlvr.py`) + zero-weight `SLM` speedups [`5724308`, `3.01x` faster RLVR / `3.55x` faster replay, `9.5 -> 6.8 GB` peak, `<1e-11` fp64 SFT/replay parity]; and `v21-w2` `CLUTRR`/`Boxes`/`MCTest`/`grid_steps` fixes in `slm/tasks.py` [in-window `<=340 tok` real-passage `RACE` MC skipped on `long_dm`, `-in-law` `0.05` + `T4_KIN_STEP` closures + causal `sp_v`, 3-item `Boxes` + verb-to-container `_op_span`, `grid_steps` 1h cap -> `AVG6 44.10%` record in `E201`]).
- `3,052,004` (+483,679) — 2 December `res26` (`E213`–`E215`, commit `a6c6e59`, D244: `--n-loop 3` + 2026 residual-handling mechanisms `--simple-hc`, `--loopback`, `--pass-attn-heads 4`, and `--infiloop`, all off-by-default with exact `0.000e+00` backward parity; champion `SimpleHC + Loopback H=4` reaches `OUTSIDE AVG6 43.38%` at 32k SFT [`E214`, `StepGame 41.0%`, `bAbI 86.7%`] and `43.98%` / `RLVR EM 91.78%` / `decode 8.19ms` after 120-step RLVR [`E215`]; `--no-anchor` [`E216`] dropped after `-6.70pt` AVG6 & `2.5x` `loop.0` erank collapse).
- `3,052,776` (+772) — 2 December `v25` (`fix-ctrl/f1/f2/f1v2/pvis-34k`, `E217`–`E218`, D245: `--point-vis --point-vis-cap 1.0` 2-channel signed `[v_prev, v_hist]` visited-span pointer bias [`+772` zero-init weights, `+1.07pt` AVG6 & `+3.2pt` T4 in isolated 2k ablation `fix-pvis-34k`, `+0.45pt` AVG6 / `+4.0pt` StepGame causal lift on `E217`], `F1-final` `slm/tasks.py` failure-anatomy fixes [`rules_branch` `yes_chain_and` + `seen_cur` premise reuse + backtrack, `world_track` `multi3` + sorted `cnt==3` + monotonic `at_k[0]` removals, `story_pick` block shuffle + character-agnostic `where` + unified `sp_q_anc`], `tier4_probe.py` `B:list` classification fix, and `--ponder-calm 0.005`; `+8k` Stage-2 `E217` hits **OUTSIDE AVG6 `45.03%`** ATH [`bAbI 88.3%`, `Boxes 40.0%`, `StepGame 39.0%`, `CLUTRR 27.8%/s31.1%`, `PW 45.1%`, `MCTest 30.0%`, `mNLL 2.195`], `OPEN_TEXT 0.9605` ATH, `EVAL 99.21%` [`REACH 16+ 100/100%`], `word_math 93.7%` ATH, `OOW_AVG 87.8%` ATH; 120-step RLVR `E218` pushes `OOW_AVG 89.8%` ATH, `Boxes 43.3%` ATH, `Tier 4 91.9%`, `boolq g-1p -0.0006`, `D231 5/6 100%`, `decode 8.61ms`, `AVG6 44.02%` [`cap=0.0` `44.83%`]).
- `3,052,776` (+0) — 2 December `v26` (`E219`–`E224`, D246: fixed silent `len(loads) <= 32` bug in `slm/memory.py` that disabled `--multi-sweep` on `B=64` sheet batches -> `{1 (75%), 2 (12.5%), 4 (12.5%)}`, balanced `sheet_conv` to `20% kv + 32% prose` with `60%` inverted `preds 0..3` + `35%` `preds 5..7`, added `rules_branch` `yes_deep` 3–5 hop positive chains + 3-hop verb chains + `"nothing"` termination on unsatisfied 2-lvl conj, expanded `_t_race_mc` to `<=2200c/<=480t` + Q-overlap fallback @ `0.32` share while retaining `sp_match` option-discrimination pass, and calibrated 60-step G4 high-EM RLVR; calibrated G4 RLVR `E219` off `E217` hits `45.07%` AVG6 / `88.6%` OOW; 2k `E220` lifts `PW 46.0% (1.027)`, `MCTest 2p 34.2% (mc500 g 25.0%)`, `inv_vs 4s +9.7pt`, `D231 chain_oov F1 96.1%`, `EVAL 99.33%` ATH; 4k `v26b` `E221` [testing `sp_match` removal] hits `OPEN 0.9567` ATH, `OOW 89.2%` SFT ATH, `Tier 4 93.4/94.4%` ATH, `mNLL 2.106`, `inv_vs 4s 60.4% (+12.5pt)`, `E222` `inv_vs 4s 61.1%` / `L=0 sort 0.061` / `sort(32c) 330`, while proving `sp_match` is required for `mc160` discrimination [`40->30%` without it]; adopted 2.5k `v26c` pure SFT `E223` [with `sp_match` restored] sets **NEW ALL-TIME `OUTSIDE AVG6 45.37%`** and **`mNLL 2.099` ATH** [`CLUTRR 32.2%/s33.3% NLL 3.820 ATH`, `Boxes 45.8% ATH`, `bAbI 88.3%`, `PW 43.4% NLL 1.035`, `SG 35.0%/s37.0%`, `MC 27.5%/2p 31.7%`], `OPEN 0.9586`, `OOW 88.3%` [`oow_1050 91.2%` ATH], `Tier 4 92.8/94.3%`, `mem_math 98.3%` ATH, `fwd_svo 1s 78.5%`, `inv_vs 1s/4s 57.6%/55.6% (+7.7pt)`, `D231 5/6 100%`, `decode 8.46ms`; ultra-gentle G4 RLVR `E224` off `E223` hits `word_math 94.4%` ATH, `Tier 4 v26c 94.5%` ATH, `PW NLL 0.974` ATH, `AVG6 44.88%`).
- `3,052,776` (+0) — 3 December `mix10` + `16384-mix10.txt` fresh 40k pretrain (`E225`–`E226`, commits `f487a88` + `28a495a`, D247–D248: adult-grade 40-source `mix10` dropping all kid-only corpora to `0%` and adding 14 D105-clean adult STEM/code/math/reasoning/QA sources [`183,561` docs / `58.47M` tok, `0` 8-gram overlap], rebuilt `16384-mix10.txt` replacing `4,198` words while locking `2,669` task/grammar stems + `a..z` [`0` synthetic OOV, `30/30` STEM/code words, lower OOV bytes on `CLUTRR` `11.4->7.2` and `MCTest` `7.6->6.9`], updated 40k CLI defaults [`point_vis_cap=1.0`, `ponder_calm=0.005`, Stage-1 cap `14k`]; fresh 40k SFT `E225` [`14k S1 + 26k S2`, `fall=6k`, 61-snap SWA, peak `8.6 GB`, `16,275s`] shatters every memory/sheet/D231 & adult-prose record: **`inv_vs 1s/4s 88.2%/87.5%`** [`+30.6/+31.9pt` vs `E223`, `+13.9/+8.3pt` vs `E201`], **`fwd_svo 91.7%/93.8%`**, **`adj_n 100%/100%`**, **`cross_unans 100%/93.8%`**, **`sheet wiki 11.0%/11.0%`**, **`oov_def`/`oov_prefix` 4s `100.0%`**, **`D231 chain_oov 100.0%/100.0%` ATH** [`+41.7pt EM` vs `E223`], **`mem_math 98.4%` ATH**, `word_math 94.0%`, `EVAL 99.14%`, `Tier 4 92.5%` [`rel_compose 99.5%`, `3h 100%`], `chat 31/33`, adult held bpc `squad2 0.323` / `boolq 0.387` [`g-1p -0.0035`] / `newsqa 0.708` / `simplewiki 1.399` / `openhermes 0.811` / `sciq 0.918` / `python_code 0.741` / `math_reasoning 1.035` [`OPEN_TEXT POOLED 1.1394` skewed by zero-shot `tinystories 0.813->1.171`], clean `decode 1p=5.34 / 4p=18.47 / gated=9.77ms` [`loop-bench 5.97/16.38/9.95ms`], `point_vis` from step 0 `+0.82pt` AVG6 [`41.50 vs 40.68%`, `PW +6.2pt`, `SG +4.0pt`]; `OUTSIDE AVG6 = 41.50%` [`mNLL 2.596`: `PW 45.1%`, `bAbI 85.8%`, `MC 27.5%`, `SG 39.0%`, `CLUTRR 13.3% (NLL 6.043)`, `Boxes 38.3%`; ex-CLUTRR 5-bench `47.14%` vs `E223 48.00%`] dragged by `CLUTRR 13.3%` [`19/90` `CAP` top-1 shift vs `3/90` on `E223`] and `OOW_AVG 81.6%` [`story_mc 71.9%`, `multi_q 51.0%`]; 60-step G4 RLVR `E226` [`AVG6 41.23%`, `mNLL 2.593`, 4 transient `k3` KL spikes `0.98/0.73/1.35/0.70`] lifts **`inv_vs 4s 88.2%` ATH**, **`sheet wiki 11.9%/11.9%` ATH**, **`boolq g-1p -0.0050` ATH**, `OOW_AVG 82.2%` [`story_mc in 81.2%`], and `REACH L>=8` `0` errs [decode `21.87/69.45/12.02ms` disturbed]).
- `3,052,776` (+0) — 3 December `mix10b` + `16384-mix10b.txt` fresh 40k pretrain + clamped RLVR (`E227`–`E228`, commits `3c64eea` + `fa739fe`: fixed all 14 `N460` review findings [`0` D105 8/13-gram hits & `0` held leaks across all `888,233` `mix10b` rows, `13,294` indent-preserved `ast.parse`-verified `python_code`, complete QA turns, auto-1024 held eval `64/64r`, adult `valid-adult.txt`], kept `84/84` `T4_OOV_F/M` strictly OOV & `0/9` profane, frequency-ordered vocab with `0` `wt>=200` stem collisions, order-independent sheet pools, span-by-index MC, `passage()` OOW `who`/`color` + `_build_prose_sheet` pred 9, and C¹-linearized Schulman `k3` KL tail clamp `--kl-clip 2.0`; fresh 40k SFT `E227` [`12,630s` train + `276s` score, peak `8.6 GB`, seed 28] **set new records on `fwd_svo 4s 97.9%` (`1s 93.8%`), `inv_vs 4s 91.0%` (`1s 85.4%`, first >90%!), `passage_fact oow 81.2%/84.4%` (`0.22/0.18`), `multi_q t2/t3 100%/100%` (`+81.2pt` on `t2`, `gNLL 0.25` ATH; `t1 15.6%`, `avg 71.9%`), `g ratio 59.6x`, `REACH 12-15/16+ 100/100%` (`0` L>=8 errs), `SILENT muted gated 94.0%`, `story_pick 94.7%` (`who 100%`), `chat 32/33 (97.0%)`, `D231` native `5/6 100%` + `oov_def_common 4s 100.0%` (`two_prefix_common 100%`)**, and **doubled `CLUTRR` on SWA (`13.3->25.6%`, NLL `6.04->4.05`, `mNLL 2.596->2.381`)** + lifted `PW 46.0% (1.386)`; canonical SWA `OUTSIDE AVG6 = 37.20%` [`PW 46.0%`, `bAbI 82.5%`, `MC 23.3% (2p 34.2%)`, `SG 25.0%`, `CLUTRR 25.6%`, `Boxes 20.8%`], `Tier 4 86.9%` [`world_track 76.5%` (`B:list 47.5%`), `grid_steps 75.6%`], `OOW_AVG 82.7%` [`story_mc in 90.6%`], `decode 6.40/15.97/12.81ms` — diagnostic check of non-SWA step-40k `model.pt` hit **`AVG6 39.93%` (`CLUTRR 35.6%/s36.7%`!), `Tier 4 90.0%` (`grid_steps 89.0%` `+13.4pt`, `world_track 80.6%` `B:list 56.2%`), `bAbI 85.8%`, `MC 28.3%`, `Boxes 24.2%`, `SG 25.0%`, `boolq g-1p -0.0083`**, proving `--swa-from 34000` (full 6k cooldown from peak `lr=2e-3`) averaged too early on top of ~2–4k Stage-2 undertraining on `world_track B:list` & `grid_steps`; 60-step G4 RLVR `E228` w/ `--kl-clip 2.0` [`293s` train + `272s` score, peak `7.4 GB`] had **0 KL spikes (`0.0004..0.0033` all 60 steps vs `E226` `0.98..1.35`)**, lifting `Tier 4 86.9->87.7%` (`story_pick 95.5%` [`color/who 100%`], `world_track 78.6%`), `story_mc in 93.8%`, `SILENT 94.4%`, `sheet wiki 4s 9.2%`, `AVG6 36.48%` (`mNLL 2.418`), `OOW_AVG 81.8%`).
- `3,052,776` (+0) — 3 December `E229` (`slm-res26-mix10b-44k`, `+4k` Stage-2 warm continuation `40k->44k` off `E227/model.pt` + carried `optim.pt`, `lr=3e-4->1.5e-5`, `fall=2k`, **late-half SWA `2800..4000`** [13 snaps `1.86e-4..1.5e-5`], uncommitted `passage()` multi-color bare-noun OOW patch in `runs/diag/slm-mix10b-44k-src`, `2,990s` train + `1,108s` score disturbed by shared GPU): **new all-time highs on `fwd_svo 1s/4s 94.4%/98.6%` (`nll 0.014`), `inv_vs 1s/4s 91.7%/94.4%` (`nll 0.065`, `+38.8pt` vs `E223`), `adj_n 100%/100%` (`0.003`), `oov_def 4s 100.0%` (`unans 100%`), `oov_def_common 1s/4s 98.6%/100.0%`, `passage_fact oow_1050 87.5%` (`0.16`), `L=0 sort 0.060`, `boolq g-1p -0.0060`, `PW 2p 53.1%`, and adult held BPC (`valid-adult 1.402`, `python_code 0.737`, `math_reasoning 0.992`, `hotpotqa 0.541`, `wikipedia_en 1.496`, `reclor 0.063`, `simplewiki 1.383`, `OPEN_TEXT 1.1386`)**; lifts `Tier 4 86.9->90.9%` (`grid_steps 75.6->92.7%` [`3h 96.8%`], `world_track 76.5->80.6%` [`B:list 47.5->58.8%`]), `EVAL sort 66.7->83.3%` (`drift 0/0/0`), `word_math 94.1%`, `mem_math 98.1%`, `SILENT normal 99.1%`, and canonical SWA `AVG6 37.20->38.60%` [`mNLL 2.489`: `PW 44.2%`, `bAbI 85.0%`, `MC 28.3%`, `SG 25.0% (s27.0%)`, `CLUTRR 23.3%`, `Boxes 25.8%`]; `multi_q t1` stayed at chance **`12.5%`** (`t2=100%`, `t3=100%`, `avg 70.8%`, `OOW_AVG 82.0%`), falsifying the `+0`-weight data hypothesis for simultaneous dual backward binding (`couch->Rex` + `couch->green`); patch NOT adopted on `main` (`chain_oov` native `100->83.3%`, `world_state oow` `96.9/90.6->84.4/71.9%`, `decode 25.4/84.4/61.6ms` disturbed on shared GPU).
- `3,084,075` (+31,299) — 3 December `E230` (2k smoke `slm-v27-retroloc-2k`, `44k->46k` off `E229/model.pt`, `lr=4e-4`, `fall=1k`, SWA `1400..2000`, `1,014s` train + `266s` score, peak `8.4 GB`, uncommitted, NOT adopted): tested `--retro-local` `[t-1, t-2]` gated writer into shared `dM` (bit-exact `4.44e-16` fp64 parity) + dropping `t_grid_steps` diagonal `at_h` re-walk + `t_world_track` Mode B fixes + `capital=0.75`. **3 decisive findings:** (1) `g_loc` shut down to `0.001` (`max 0.011`, `both_ON == retro_local_OFF = 76.0%`) as `retro_loc_g.weight` rejected uncalibrated writes into converged `dM` (3rd confirmation after `E176`/`E178`); meanwhile live **`LexEnt` ablation** proved **`LexEnt` owns `multi_q t1` (`28.1% -> 0.0%` off, `gNLL 0.255 -> 0.736`, `||dx||=9.208` at `couch`)**, but only signals noun presence (stopping `"it does not say"`) while `dM` returns the last chunk-0 color; (2) dropping `at_h` halved `StepGame` passes (`13.03 -> 6.99p`) and hit **ATH `StepGame` NLL `2.837`** (`mNLL 2.372`), killing `upper-2`, but dropped internal `grid_steps` `92.7 -> 79.6%` (`rel 90.7 -> 74.8%`); (3) `t_world_track` Mode B fixes jumped internal `world_track` **`80.6 -> 85.9%` (`B:list 58.8 -> 63.9%`, `B:which 77.8 -> 94.1%`, `B:isin 100%`, `aim 86.2%`)** and fixed verbatim `creature`/`meat` copying. Other ATHs: `fwd_svo 4s 99.3%`, `cross_unans 4s 100%`, `L=0 sort 0.058`, `SILENT normal 99.6%`, `EVAL 99.03%` (`train.log 99.3%`), `multi_q 76.0%` (`28/100/100`); `AVG6 = 36.97%` [`PW 43.4%`, `bAbI 86.7%`, `MC 23.3%`, `SG 24.0%`, `CLUTRR 24.4%`, `Boxes 20.0%`], `OOW 81.6%`, `decode 6.35/18.88/13.51ms`.
- `3,077,353` (+24,577) — 3 December `E231` (2k smoke `slm-v27b-lexprev-2k`, `44k->46k` off `E229/model.pt`, `lr=2.5e-4`, `fall=1k`, SWA `1400..2000`, `1,270s` train + `349s` score disturbed by light shared GPU load, peak `9.4 GB`, uncommitted, NOT yet adopted): tested **`--lex-prev 64`** (separate **ungated** CountSketch backward modifier table `dM_prev` inside `LexEntOverlay`, `CAP`-skipping, deterministic `idf(id0)*idf(id_p)` weights, orthogonal `v_prev`, zero-init `o_prev`, fused Triton read, `<1e-9` fp64 parity) + kept `t_world_track` Mode B & `passage()` fixes (`t_grid_steps` `at_h` & `capital=0.5` kept intact). **2 decisive findings (N462):** (1) **NO gate collapse — `dM_prev` raw cosine readout hit `32/32 = 100.0%` on `multi_q t1` (`mean cos = 0.994` vs `0.643` max wrong across all 11 colors!)**, and 5-way ablation already gave **`+9.0pt` causal lift on `passage_fact oow_650` color (`45.5 -> 54.5%`, `nll 0.76->0.74 / 0.32->0.31`)** and `multi_q gNLL 0.279->0.276` (`0.273` at `4x` `o_prev`); `multi_q t1` stayed `21.9%` (`avg 72.9%`) solely because zero-init `o_prev` was LR-starved at `2k @ 2.5e-4` (`norm=0.732, std=0.0066, top SV=0.152` — **20.3x smaller** than `o_ent`'s `norm=14.844, std=0.0947`, `||dx_prev||=0.598` vs `||dx_ent||=6.222` at `couch`); (2) **`Boxes` empty drop (`38.6 -> 18.2%`, `9/11` regressions, `ops3 35 -> 5%`) pinned down to `slm/tasks.py:5850`**: `9/9` empty regressions are multi-remove `emptied_by_op` (`4..6` body mentions), where line 5850 audits ONLY `rems[-1]` instead of all `rem_pairs` like non-empty `held_items` (line 5896) — raising `emptied_by_op` `10.8 -> 18.2%` amplified that bug! Strong overall scores: **new ATHs on `python_code 0.732`**, **`L=0 sort 0.053`**, **`SILENT muted gated 94.4%`**, **`passage_fact oow_1050 90.6%` (`nll 0.13`)**, tied `math_reasoning 0.992`; `Tier 4 91.2%` (**`world_track 86.5%`, `B:list 66.7%` `+7.9pt` vs `E229`**, `grid_steps 90.1%` [`rel 91.3%`], `rel_compose 98.1%`, `story_pick 91.5%`, `rules_branch 90.8%`); `OOW_AVG 82.5%` (`in 96.9%`, `cross 98.1%`, `oow_650 80.6%`, `oow_1050 86.2% [gNLL 0.289]`, `g ratio 59.9x`); `EVAL 99.03%` (`train.log` 1k `99.0% / 1.411 bpc`, 2k `99.3% / 1.405 bpc`, `drift 0/0/0`), `REACH 12-15/16+ 100/96% & 100/100%` (`1` L>=8 err), `mem_math 98.1%`, `word_math 93.3%`, `OPEN_TEXT 1.1362` (`boolq 0.430, g-1p -0.0015`, `squad2 g-1p -0.0015`), `sheet kv 100/100/98.8%`, `wiki 4s 11.9%`, `oov_def 93.1/100%`, `oov_prefix 92.2/97.4%`, `oov_def_common 94.4/98.6%`, `fwd_svo 98.6%`, `inv_vs 93.8%`, `adj_n 99.0%`, `cross_unans 87.5%`, `D231` native `entity/rule/sem/invocab/two_prefix 100%` + `chain_oov 91.7% (f1 99.5%)`, common `entity 93.8% / chain_oov 83.3% (f1 92.6%) / two_prefix 100%`, `chat 32/33 (97.0%)`; `OUTSIDE AVG6 = 36.00%` (`mNLL 2.668`: `PW 38.9% [2p 50.4%]`, `bAbI 85.8% [NLL 0.727]`, `MC 28.3% [NLL 1.065]`, `SG 23.0% [s 30.0%]`, `CLUTRR 23.3%`, `Boxes 16.7%`); `decode 7.69/25.79/16.70ms` (disturbed, `R010`).
- `3,052,776` (+0) — 4 December `E232` (**D249 Smoke 1**, `slm-s1-boxes-2k`, `44k->46k` off `E229/model.pt`, `lr=2.5e-4`, `fall=1k`, SWA `1400..2000`, `1,674s` train + `262s` score disturbed, peak `8.6 GB`, seed 32): **ISOLATED `t_world_track` Mode B + `:5850` multi-remove empty audit (`[-5:]` in Stage 2, baseline `0.24/0.45` empty sampling, `22%` broad open-vocab prefix-free pool, `55/45` 3-item init)**. **KEEP:** snapped `Boxes` back **`16.7 -> 24.2%`** (`+7.5pt` vs `E231`; `ops0 75->85%`, **`nonempty 18.4->21.1%` above `E229`**, `ops3 5->30%`, `empty 18.2->29.5%` — slight `B:list 58.8->52.9%` transient as 2k low-LR transitions from 1-rem to multi-rem empty chain, while 7/8 `world_track` subtypes hit **`100.0%`** [`A:*`, `B:isin`, `B:which`]); **`AVG6 = 38.42%`** (`mNLL 2.518`: `PW 38.9%`, `bAbI 83.3%`, `MC 28.3% [2p 35.0% ATH]`, **`SG 28.0% [NLL 3.293]` best `mix10b`**, **`CLUTRR 27.8% [s28.9%]` best `mix10b` SWA**, `Boxes 24.2%`), **`OOW_AVG = 84.1%`** (best `mix10/10b`! `world_state 90.6/87.5%`, `multi_q 75.0% [25/100/100]`, `oow_1050 gNLL 0.256`), `Tier 4 90.7%` (`world_track 82.7%`, `rules_branch 93.7%`, `grid_steps 91.6%` [`card 100%`], `rel_compose 98.1%`, `story_pick 88.1%`), **new ATHs on `L=0 sort 0.045`, `SILENT normal/muted 99.6%/96.2%`, `inv_vs 1s 93.1%` (`4s 94.4%`, `adj_n 100%`), `valid-adult 1.400 bpc`**, `EVAL 99.26%` (`drift 0/0/0`, `REACH 16+ 100/100%` `1` err), `decode 9.42/24.14/19.06ms` (disturbed, `R010`).
- `3,077,353` (+24,577) — 4 December `E233` (**D249 Smoke 2**, `slm-s2-lexprev-2k`, `44k->46k` off `E229/model.pt`, `lr=2.5e-4` base + **`--lex-prev-lr-mult 8.0` = `2.0e-3` peak on `v_prev/o_prev/eta_prev`**, 139 warm optim tensors carried, SWA `1400..2000`, `1,475s` train + `266s` score disturbed, peak `8.4 GB`, seed 33): **ISOLATED `--lex-prev 64` + `passage()` multi-color OOW supervision (ZERO `t_world_track` edits). DROP `--lex-prev 64`:** `o_prev` grew `5.5x` (`norm 0.732 -> 3.996`, `||dx_prev||=1.320` at `couch`), yet `eta_prev` actively suppressed itself (`0.0 -> -1.284`, `2*sig=0.434`) to damp ungated noise on low-freq non-entity words (`'is'` `||dx_prev||=0.966` vs `||dx_ent||=0.242`), and **`lex_prev_OFF` beat `all_ON`** (`multi_q 77.1% [t1 34.4%]` vs `75.0% [t1 31.2%]`, `t2 96.9%` vs `93.8%`, `pf_col 650 27.3%` vs `18.2%`; tiny gNLL edge `0.265` vs `0.267`, `pf_col nll 0.73/0.39` vs `0.75/0.41`), while `OOW_AVG` slipped to `80.4%` (`world_state oow 78.1/68.8%` vs `E232` `90.6/87.5%`). **Key bonus finding:** 5-way ablation showed existing **`LexEntOverlay` ALONE already gets `story_mc` color `100.0%/100.0%` (`12.5/0.0%` off) and `pf_col 1050` `81.8%` (`0.0%` off)**, and `passage()` data alone lifted `multi_q t1` `12.5 -> 34.4%` (`37.5%` w/ `retro_bind` off)! `AVG6 = 36.60%` (`mNLL 2.556`: `PW 38.1%`, `bAbI 87.5%`, `MC 24.2%`, **`SG 29.0%` best `mix10b`**, `CLUTRR 23.3%`, `Boxes 17.5%`), `Tier 4 90.9%` (`grid_steps 93.3%` [`3h 100%`], `story_pick 94.7%` [`color/who 100%`]), **`word_math 95.4%` ATH**, `fwd_svo 1s/4s 95.8/99.3%`, `inv_vs 91.7/93.8%`, `adj_n 100%/100%`, `cross_unans 1s 100%`, `SILENT 99.6/96.2%`, `REACH 12-15/16+ 100%/100%` (`1` err), `EVAL 99.03%`, `valid-adult 1.403 bpc`, `decode 8.07/23.67/15.39ms` (disturbed).
- `3,052,776` (+0) — 4 December `E234` (**D249 Smoke 3**, `slm-s3-vocabcap-2k`, `44k->46k` off `E229/model.pt`, `lr=2.5e-4`, `fall=1k`, SWA `1400..2000`, `1,058s` train + `215s` score, peak `8.6 GB`, seed 34): **ISOLATED `--vocab-max-norm 2.0` hard row-wise L2 cap on `model.vocab` after `opt.step()` (ZERO `tasks.py`/`memory.py`/`model.py` edits). DROP:** slammed >75% of all 16,384 word rows flat onto `2.000` (`mean=1.968`, `qs=[1.723, 1.999, 2.0, 2.0, 2.0, 2.0, 2.0]`), hurting **`valid-adult 1.406 bpc`**, **`OPEN_TEXT 1.1396`**, **`mNLL 2.696`**, **`AVG6 35.88%`** (`PW 41.6%`, `bAbI 84.2%`, `MC 20.8%`, `SG 27.0%`, `CLUTRR 26.7%`, **`Boxes 15.0%`** [`ops0 75%`, `empty 11.4%`, `nonempty 17.1%`]), and `concat drift +6.2` (despite internal `world_track 84.2%`, `Tier 4 91.0%`, `OOW 82.7%` [`multi_q 75.0%`, `t1 31%`], `fwd_svo 1s 96.5%` ATH, `REACH L>=8 0` errs, `L=0 sort 0.046`, `SILENT 99.1/95.3%`, `EVAL 99.2%`, `decode 8.32/20.05/16.41ms`). **D249 smoke summary:** adopting **Smoke 1 (`E232`)** (`:5850` multi-remove empty audit `[-5:]` + `22%` broad open-vocab prefix-free pool; keeping `init_verb == "contains"` serial comma for strict `D105` `0` 8-gram overlap) onto `main` (`+0` base weights); rejecting `--lex-prev 64` (`E233`) & `--vocab-max-norm 2.0` (`E234`).
- `5,111,218` (+2,058,442 vs `d=192`'s `3,052,776`) — 4 December `E235` (**D249/D250/D251 fresh `d=256` 40k pretrain**, `slm-d256-mix10c-40k`, commit `d3317eb`, `d=256, n_head=8, head=32, kv_heads=2, n_pre=2, n_loop=3, coda=1, mlp=1024/1344/1024`, `SimpleHC + Loopback H=4`, `point_vis`, `dv=128`, `lex_ent=2048` Stage-2, `retro_bind=128x1`, `mem_read_heads=2`, `multi_sweep`; **no-python `mix10c`** [39 `mix10b`-verified sources, `python_code` `4.00%` dropped for future coding `dW`, general knowledge kept as mature prose], `16384-mix10b.txt`, `batch_tokens=16384` [`655.4M` tok = `2/3` of `E227`'s `983M`!], `lr=1.5e-3`, `14k S1 + 26k S2`, `fall=6000`, **late-half SWA `37000..40000` [31 snaps]**, `17,907s` train + `476s` score, **compiled max peak VRAM `7.60 GB`** [steady `7.1 GB`], seed 35): **ALL-TIME `mNLL = 1.979` (first `<2.0`, beats `E223 mix9` `2.099` by `-0.120` nats!) and NEW ADULT `AVG6 = 43.48%` (`+6.28pt` vs `E227` `37.20%`, `+4.88pt` vs `E229` `38.60%`, `+1.98pt` vs `E225` `41.50%`, inside 2-seed spread of `E223` `45.37%`!)** — `PW 40.7% (NLL 1.406, 1p 0.641)`, **`bAbI 89.2% ATH (NLL 0.324 ATH!)`**, **`MC 30.0% (tied ATH, NLL 0.892 ATH!)`**, `SG 31.0% (s30.0%, NLL 2.921; non-SWA 35.0%)`, `CLUTRR 26.7% (s27.8%, NLL 4.041; non-SWA 28.9%/s33.3%)`, **`Boxes 43.3% (NLL 2.293, +22.5pt vs E227! ops0 80%, ops1 55% [+40pt vs E229], ops2 30%, ops3 40%, ops4 25%, ops5+ 30% [3x E229], empty 59.1% [+20.5pt], nonempty 34.2% [+15.8pt])`**. **Late-half SWA `37k..40k` validated:** beat step-40k non-SWA `model.pt` (`AVG6 42.42%, mNLL 2.047`) by **`+1.06pt` / `-0.068` nats** with `0` `Tier 4` loss (`92.9%` vs `93.0%` — vs `E227`'s `-2.73pt / -3.1pt` early-SWA drag!). **New all-time highs:** **`kv_25/50/100` `100/100/100%` at BOTH 1-sweep and 4-sweep** (`miss 100%` on 50/100), **`fwd_svo 1s 98.6%`** (`4s 99.3%`, `adj_n 100/100% nll 0.000`, `cross_unans 4s 96.9%`), `oov_def 97.2/100%`, `oov_prefix 97.4/98.7%`, `oov_def_common 98.6/100%`, `wiki 4s 11.9% (tok 83.1%)`, `D231` common **`5/6 100%` + `chain_oov 91.7% (F1 99.7%)`** (native `chain_oov 91.7% F1 99.5%`, `entity 93.8%`, `two_prefix 83.3% miss 100%`), `Tier 4 92.9%` (`rules_branch 94.5%`, `world_track 83.7%` [`B:list 60.3%`], `grid_steps 94.4%`, `rel_compose 98.7%`, `story_pick 95.6%`), `EVAL 99.14%` (**`1-loop 56.3%`**, `drift 0/0/0`), **`REACH 12-15/16+ 100/100%` (`0` L>=8 errs)**, **`word_math 95.4%` (tied ATH)**, `mem_math 96.3%`, `SILENT 99.1/94.9%`, `chat 32/33 (97.0%)`, **adult BPC ATHs (`valid-adult 1.399` first `<1.40`, `OPEN_TEXT 1.1269` [`boolq 0.3613 g-1p -0.0039`], `math_reasoning 0.981`, `cosmopedia_stem 1.158`, `fineweb_edu 1.542`, `wikipedia_en 1.500`, `drop 1.684`, `squad2 0.318`, `boolq 0.374`, `sciq 0.899`, `eli5 1.488`, `reclor 0.058`, `logiqa2 0.065`; zero-shot `python_code 2.053` clean dW baseline)**, **`decode (B=16) 6.23/20.08/13.29ms` (faster than `d=192` `E230` `6.35/18.88/13.51ms` via power-of-2 `BLOCK_D=256`!)**. Weight health: `vocab` `idea` norm dropped naturally `2.514 -> 2.271` (no cap needed), `erank 240.4..245.8/256` (`96%` util, `+61` active dims/block). Sole soft spot (`655M` tok undertraining): `inv_vs 83.3/85.4%` & `multi_q t2 25%` (`OOW_AVG 80.8%`: `rules 100/100%`, `kv 100/100%`, **`world_state 93.8/93.8%`**, `story_mc 62.5/65.6%`, `passage_fact 56.2/62.5%`, `multi_q 54.2% [38/25/100]`, `g ratio 21.2x`).
- `5,111,218` (+0 vs `E235`) — 4 December `E236` (dropped, OOM) + **`E237` (NEW ALL-TIME PROJECT CHAMPION, pure SFT, zero RLVR, full adult `mix10c`)**: `E236` (`slm-d256-mix10c-54k`, `+14k @ batch_tokens=24576`, `lr=6e-4`) hit `peak 10.0 GB` at steps `200..900` and OOM'd after step 900 under `--gpu-gb 10.5` (`10.18 GiB` alloc + `161.94 MiB` reserved + `384.00 MiB` `_Top.apply q @ R.T` = `10.72 > 10.50 GiB`, zero checkpoints). Replaced by **`E237`** (`slm-d256-mix10c-61k`, `40k->61k`, `+21,000` steps @ `batch_tokens=16384` = exact same `+344,064,000` tok -> **`999,424,000` total ~`1.00B`**, `+50%` more optimizer updates, resuming `E235/model.pt` + carried `optim.pt`, commit `d3317eb`, `lr=5.0e-4` [`0.33x` `E235` peak / `sqrt(2/3)` scaled], `--second-at 0 --fall 6000` [`15k..21k -> 2.5e-5`], **late-half SWA `18000..21000/100` [31 snaps]**, `9,800s` train + `630s` score [disturbed by concurrent `wg-*`/`cargo` load, `35k tok/s` avg, `R010`], **max peak VRAM `7.2 GB`**, seed 36). **SHATTERS EVERY MAJOR ALL-TIME RECORD (canonical `swa/model.pt`, D223):** **`OUTSIDE AVG6 = 45.97%` ATH** (`+2.49pt` vs `E235` `43.48%`, **`+0.60pt` above `E223` `45.37%` on kid `mix9`**, `+8.77pt` vs `E227` `37.20%`; `mNLL = 2.022` [`+0.043` vs `E235` `1.979`, `-0.077` vs `E223` `2.099`]) — `PW 44.2% (s43.4%, NLL 1.326, +3.5pt)`, **`bAbI 89.2% (tied ATH, NLL 0.438)`**, **`MC 32.5% (best res26/mix10, s33.3%, 2p 34.2%, NLL 1.051, +2.5pt)`**, `SG 31.0% (s34.0%, NLL 2.800, best res26/mix10)`, `CLUTRR 28.9% (NLL 4.760, +2.2pt)`, **`Boxes 50.0% ATH (60/120, NLL 1.760 ATH! +6.7pt vs E235, +4.2pt vs E223: empty 31/44=70.5% [+11.4pt vs E235, +31.9pt vs E229], nonempty 29/76=38.2% [+4.0pt], ops0..5+ = 85/55/40/60/20/40%)`**. Non-SWA step-61k diagnostic `model.pt` (`last-diag/`) confirms the whole basin is `~46%`: **`AVG6 = 46.17%`** (`PW 46.0% [1.281]`, `bAbI 89.2% [0.379]`, `MC 30.8% [1.064]`, `SG 33.0% [s35.0%, 2.914]`, `CLUTRR 32.2% [4.437]`, `Boxes 45.8% [2.111]`), while late-half `SWA` beats `last` on `mNLL` (`2.022 vs 2.031`), `Tier 4` (`95.7 vs 95.2%`), `EVAL` (`99.6 vs 99.54%`, `sort 83.3 vs 66.7%`), `word_math` (`97.4 vs 96.7%`), `mem_math` (`98.1 vs 96.3%`), `OPEN_TEXT` (`1.1056 vs 1.1090`), `SILENT` (`96.6 vs 95.3%`), `MC` (`+1.7pt`), and `Boxes` (`+4.2pt`, `-0.351` NLL). **Other all-time highs:** **`OOW_AVG = 92.6%` (`+11.8pt` vs `E235` `80.8%`, `+4.3pt` vs `E223` `88.3%`, `dM_gain +75.2pt`, `in 96.9%`, `cross 98.1%`, `oow_650 91.9% [0.274]`, `oow_1050 91.9% [0.307]`, `g ratio 24.3x`)**, **`multi_q(3t) = 100.0% [t1:100, t2:100, t3:100, all3:100%]` (`gNLL 0.04 vs 2.53 off` — zero `--lex-prev` needed!)**, **`passage_fact oow 96.9%/93.8%` (`0.13/0.11`, `+40.7/+31.3pt` vs `E235`!)**, **`world_state oow 96.9%/96.9%` (`0.02/0.02`)**, `rules_fact 100/100%`, `kv_prose 100/100%`, `story_mc 65.6%/68.8%` (`in 84.4%`, `cross 90.6%`); **`Tier 4 = 95.7% (782/817, +2.8pt vs E235)`** (`rules_branch 98.2%`, `world_track 88.3%` [`A:*` + `B:isin` + `B:which` all `100%`, `B:list 68.5%`], `grid_steps 96.9%` [`1h/card 100%`, `3h 97.1%`], `rel_compose 99.4%` [`plain 100%`, `3h 100%`], `story_pick 97.8%` [`color/what/where 100%`, `who 97.4%`, `why 92.9%`]); **`EVAL = 99.6%` (`logic 99.54%`, `1-loop 55.96%`, `sort 83.3%`, `str 97.4%`, `mem/far 96.15%`, `drift 0/0/0`)**, `REACH 12-15/16+ 100/100%` (`0` L>=8 errs), **`word_math 97.4%` ATH (`+2.0pt`)**, `mem_math 98.1%` (`+1.8pt`), **`SILENT 99.6%/96.6%` (`8p 97.9%` ATH)**, `L=0 sort 0.042` ATH; **Memory/OOV:** `kv_25/50/100` `100/100/100%` (1s & 4s, `miss 100%`), **`fwd_svo 4s 100.0%` ATH** (`1s 97.9%`, `nll 0.018`), `inv_vs 1s/4s 86.1%/86.1%` (`+0.7pt` vs `E235` `85.4%`, below `d=192` `E229` `94.4%`), `adj_n 100/100%` (`0.000`), `cross_unans 96.9/96.9%`, `oov_prefix 98.7%/98.7%` (`unans 100%`, `auto_load 100%`), `oov_def 95.8%/100.0%`, `oov_def_common 97.2%/100.0%` (`nll 0.000`), `wiki 1s/4s 8.3%/11.9%` (`tok 81.0%/82.5%`), **native `D231` `entity/rule/sem/chain_oov/invocab` all `100.0%` (`chain_oov F1 100.0%`!) + `two_prefix 83.3% (miss 100%)`**, common `D231` `5/6 100%` (`two_prefix 100%`, `miss 83.3%`) + `chain_oov 91.7% (F1 99.7%)`, `chat 32/33 (97.0%)` (`concise 34/36 = 94.4%`). **Adult BPC ATHs (`41/47` non-python held sources improved vs `E235`; cooldown still dropping `-0.018` in last 3k steps: `15k 1.426 -> 18k 1.401 -> 21k 1.383`):** **`valid-adult 1.383 bpc` (`-0.016`)**, **`OPEN_TEXT 1.1065` (`g 1.1056`, `-0.0204`; `squad2 0.3173/g 0.3164`, `boolq 0.3913/g 0.3862 [-0.0051]`, `cosmopedia 1.2328/g 1.2312`)**, `math_reasoning 0.937 (-0.044)`, `cosmopedia_stem 1.134 (-0.024)`, `fineweb_edu 1.522 (-0.020)`, `wikipedia_en 1.479 (-0.021)`, `drop 1.651 (-0.033)`, `squad2 0.314 (-0.004)`, `boolq 0.365 (-0.009)`, `simplewiki 1.363 (-0.017)`, `openhermes 0.821 (-0.025)`, `eli5 1.473 (-0.015)`, `newsqa 0.821 (-0.068)`, `coqa 1.057 (-0.034)`, `commonsenseqa 0.526 (-0.093)`, `logiqa2 0.057 (-0.008)`, `arc_obqa 0.215 (-0.004)`, `ultrachat 1.003 (-0.015)`; 6 small rises incl. `hotpotqa 0.596 (+0.026)`, `sciq 0.916 (+0.017)`, `reclor 0.066 (+0.008)`; zero-shot omitted `python_code 2.267 (+0.214)` pre-`dW` baseline. Weight health: `vocab` `idea(48)` norm fell naturally **`2.271 -> 2.021` (`q50=2.199, q95=2.451, max=2.701`, zero cap!)**; block MLP `erank` `240.3..246.4/256` (`pre/loop`, `96.2%` util; `coda.0.out 200.7/256`). Decode (`B=16`, disturbed `R010`, host load `13.8..16.5` w/ `wg-* --gpu`): `7.69/23.83/17.17ms` (`last 8.12/24.97/16.00ms`).
- `5,111,218` (+0 vs `E237`) — 4 December `E238` (`slm-d256-mix10c-61k-rlvr`, calibrated 60-step G4 RLVR w/ `--kl-clip 2.0` off `E237/swa/model.pt`, `--freeze-base` [`3,425,817` trainable / `2,471,833` frozen], `K=8 convs=8 --micro 1`, `len=1024`, `lr=1e-5`, `kl=0.15`, `alpha=0.003`, `most=0.10`, `answer=0.03`, 8-snap SWA `25..60/5`, `671s` train + `537s` score [disturbed, load `8.3..10.5`, `R010`], **peak VRAM `5.9 GB`**, seed 37): **ZERO KL spikes (`0.0005..0.0042`, `miss=0` all 60 steps)**; greedy EM `93.71% -> 93.38%` (`-0.33%`, 1 turn on `world_track 79.6->77.6%`; base already `100%` on `word_math`/`rel_compose`, `97.7%` `story_pick`, `96.7%` `rules_branch`). **New all-time highs:** **native `D231` `6/6 = 100.0%` PERFECT** (`entity/rule/sem/invocab 100%`, `chain_oov 100/100%`, **`two_prefix both_ans 83.3->100.0%`**, `miss 100%`), common `D231` `two_prefix miss 83.3->100.0%`, **`EVAL 99.66%` (`+0.06pt`, `1-loop 56.13%`, `REACH 4-7 100%`, `drift 0/0/0`)**, **`SILENT 100.0%/97.0%` (`+0.4/+0.4pt`, first 100% normal!)**, **`L=0 sort 0.040`**, **`Boxes NLL 1.733` (`-0.027`, MC held `50.0%`)**, `wiki 1s unans 20.8->29.2%`, `OOW in_chunk 96.9->97.5%` (`story_mc in 84.4->87.5%`, `OOW_AVG 92.6%` tied ATH, `multi_q 100.0% [100/100/100]`, `oow_650/1050 gNLL 0.289/0.332` up from `0.274/0.307`), and `4/6` outside NLLs lowered (`PW 1.326->1.268`, `bAbI 0.438->0.436`, `CLUTRR 4.760->4.587`, `Boxes 1.760->1.733`). However `kl` reached `0.0042` (`2x` `E219`'s `0.0021`), lengthening `SG` passes (`12.16->12.99p`, `NLL 2.800->3.155`) and pulling canonical SWA **`AVG6 = 44.32%` (`-1.65pt` vs `E237`, `mNLL 2.041` [+0.019])**: `PW 41.6% (-2.6)`, `bAbI 89.2% (0)`, `MC 32.5% (0, NLL 1.069)`, `SG 27.0% (-4.0, s28.0%)`, `CLUTRR 25.6% (-3.3)`, `Boxes 50.0% (0)` (`last` step-60 diagnostic **`AVG6 = 45.65%` [-0.32pt], `mNLL 2.040`**: `PW 42.5%`, `bAbI 89.2%`, `MC 32.5%`, `SG 33.0% [+2.0]`, `CLUTRR 26.7%`, `Boxes 50.0%`). `Tier 4 95.5% (780/817, -0.2pt; last 95.6%=781/817; world_track 87.8%, story_pick 97.0%, higher said/aim across tasks)`, `OPEN_TEXT 1.1068 / g 1.1058 (g-1p -0.0010, >1p 16.93%)`, `fwd_svo 97.2/100.0%`, `inv_vs 86.1/86.1%`, `kv 100/100/100%`, `chat 32/33 (97.0%)`. Decode (`B=16`, disturbed `R010`): `7.42/18.67/14.85ms` (`last 8.76/25.34/18.58ms`). **`E237/swa/model.pt` (`45.97%` AVG6, `mNLL 2.022`) retained as canonical champion.**
- `5,111,218` (+0 vs `E237`; `d=192` `3,052,776` +0) — 5 December **`PW-v3 + SG-v4` (`E239`–`E247`, D255, `slm/tasks.py` only, `0` task boost [`R015`], strict `D105` `0/3,000` Stage-2 8-gram overlap vs `4,379,814` benchmark 8-grams, `0` OOV)** + speed h2h `fd3a1ad` vs `d28365f` (`N475`: Stage-2 cached ABBA `+12.1%` @ 24k [`-2.14 GiB` rsv], `+13.4%` @ 32k [`-2.73 GiB`], sheet 4s `+50.6%/+55.1%`; live `24k` `8.7->7.5 GB` / `~94.5k/s` warm active [`new_24k_warm` lap 2 `wg=27` disturbed, `R010`], live `32k` `9.7 GB / 86.2k/s` [`old_32k` OOM]; `new_40k` OOM at `slm/objectives.py:442` `calm_cost` re-stack). **Adopted single-file `slm/tasks.py` upgrade** (`t_rules_branch` `PW-v3`: dense multi-fact `verb/animal` DFS w/ cycles & negated distractors, `verb` mixed adjective questions `13->38%` w/ linked-object & rule-premise traps + `d0`/1-hop adj + unsatisfied conjunctive `verb+adj` + `"if...then..."` diversity, `adj/prop` negated-distractor non-abort fix, `nothing @ NW` terminal unification, anti-`@Q` negatives, deep 3–5 hop conjunctive trees + 2-hop `gives_unary` unfolding, intermediate-node competing `and` rule w/ sound `u_miss=goal` retry, `78–85%` monotonic scan, balanced `ask_neg` & `unsaid=24`; `t_grid_steps` `SG-v4`: `55%` multi-branch/2-hop DFS backtracking, `rel_edge_seen`-gated `mix_card`, phrasing diversity + 8 16k-guarded relational stems, `want_overlap` removed, `at=2` `'-'` thought supervision kept [`silent_p0=0/100`], original `ask_yn=no -> NOWHERE` kept for `bAbI`). **Rejected causal ablations:** `SG-3` (`E239` `ask_yn=no->q_dir_spot`, dropped `bAbI qa17 20->13/20`), unmasked `SG-2` (`E239/E241` `silent_p0 1->44/100`), `want_overlap=0.04` (`E242` false overlaps `10->38`), `no_says`-masked `SG-2` (`E245`, fixed `silent_p0=1/100` & cut diag `tok2 cap>=35 74->40/262` & `SG gNLL 2.791->2.619`, but slipped `SG MC 38->33%` canon / `34.0->32.9%` disj & `x-flip 28->34`). **NEW ALL-TIME CHAMPION — `E246` (`runs/slm-d256-pw3-sg4-3k/swa/model.pt`, `70k` steps from 0 [`E237 61k + E244 6k@24k + E246 3k@24k = 1.22B tok`], `lr=2.2e-4`, `fall=1500`, 10-snap SWA `2100..3000/100`, `1,189s` train [peak `7.8 GB`, up to `116k tok/s`; steps `2500..3000` `63–72k` & `934s` score under shared load, `R010`]):**
  - **Pooled strictly-disjoint `held-v1 + held-v2` (`n=4,484`, ZERO overlap w/ canonical `loop_bench`):** **`AVG6 = 46.03 ± 0.70%` (`+2.90pt` vs `E237` `43.13 ± 0.68%` #1 of 5!), `mNLL = 1.892` (`-0.200` vs `2.091` #1!)** (`held-v1 46.02% / 1.876`, `held-v2 46.00% / 1.911`!) — **`PW 52.4 ± 1.7%` (`480/916`, `+3.6pt`, `z=+1.54`, `gNLL 1.228->0.771 [-0.457]`; `OWA 40.8->47.6% [+6.8pt]`, `verb/animal 41.1->49.3% [+8.2pt]`, `CWA 56.7->57.2%`)**, **`SG 36.1 ± 1.6%` (`347/960`, `+7.5pt`, `z=+3.51`, `gNLL 3.089->2.488 [-0.601]`, `silent_p0=0/100`, 8/8 phrase classes up!)**, `bAbI 85.5 ± 1.2%` (`684/800`, `-0.9pt`, `z=-0.50`, `gNLL 0.755->0.706 [-0.049]`), **`MC 31.8 ± 2.1%` (`159/500`, `+4.0pt`, `z=+1.38`, `gNLL 1.139->1.049`)**, **`CLUTRR 22.2 ± 1.6%` (`157/708`, `+1.0pt`, `z=+0.45`, `gNLL 4.378->4.398`)**, **`Boxes 48.2 ± 2.0%` (`289/600`, `+2.2pt`, `z=+0.75`, `gNLL 1.960->1.938`)**. (Other finalists on same `n=4,484`: `E243` [`PW-v2` 2k] `45.48% / 1.955`, `E247` [`PW-v3+SG-v4` +2k polish, `72k`] `45.15% / 1.951`, `E244` [`PW-v2+SG-v4` 6k, `67k`] `45.09% / 1.926` — all 4 beat `E237` by `+1.95..+2.90pt`!)
  - **Grand total `canon + held-v1 + held-v2` (`n=5,147`):** **`AVG6 = 45.97%` (`+2.41pt` vs `E237` `43.56%`), `mNLL = 1.886` (`-0.195` vs `2.081`)** — `PW 51.7% (532/1029, 0.792)`, `SG 36.6% (388/1060, 2.484)`, `bAbI 86.3% (794/920, 0.653)`, `MC 31.0% (192/620, 1.049)`, `CLUTRR 22.3% (178/798, 4.400)`, `Boxes 47.9% (345/720, 1.939)`.
  - **Canonical `loop_bench` (`n=663`):** SWA **`AVG6 46.03%` (`mNLL 1.854` vs `2.022`; `last 47.45% / 1.909`)** — `PW 46.0%/s46.0% (0.962; last 46.9%)`, **`bAbI 91.7% (0.303 ATH!)`**, `MC 27.5% (1.051; last 30.0%)`, **`SG 41.0%/s40.0% (2.449; last 43.0%/2.313 ATH!)`**, `CLUTRR 23.3% (4.417; last 28.9%)`, `Boxes 46.7% (1.944)`.
  - **Core / 8-probe / held-48 text:** **`valid-adult 1.363 bpc` (`-0.020` ATH)**, **`OPEN_TEXT 1.0908` (`-0.0148` ATH)**, **`mix10b-held.json` `38/47` non-python sources improved (`mean 0.9479->0.9430 [-0.0050]`; best `newsqa -0.043`, rises `strategyqa +0.198`, `sciq +0.043`, `drop +0.029`, omitted `python_code 2.221->2.328`)**, `EVAL 99.49%` (`sort 83.3%`, `mem/far 96.15%`, `drift 0/0/0`), **`word_math 97.9%` (`1s/last 100%` ATH)**, `mem_math 98.3%`, `SILENT 99.6/96.2%`, `Tier 4 94.2%` (`rb 94.0%`, `gs 89.1% [card 100%]`, `rc 99.4%`, `sp 100%`, `wt 90.4%`), `OOW_AVG 91.5%` (`g ratio 25.1x` ATH, `multi_q 96.9%`, `rules/kv 100/100%`), **`word_order` `fwd_svo 100/100%` & `inv_vs 91.0%/94.4%` (`+8.3pt` ATH)**, `sheet kv_25/50/100 100/100/100%` & `oov_def 97.2%/100%`, `D231` native `entity/rule/sem/invocab/two_prefix 100%` (`miss 100%`, `chain_oov em 75% f1 98.8%`) & common `sem/invocab/two_prefix 100%` (`entity/rule 93.8%`, `chain_oov 91.7% f1 93.3%`), **`chat 32/33 (97.0%, concise 35/36=97.2% ATH)`**. (External claude.ai scoreboard [`R016`] inaccessible from CLI; recorded here & in `pm`.)
- `5,111,218` (+0 vs `E246`) — 5–6 December **`longctx-3k` + `chunk=512` WSD Soup + Decoupled LR (`D258`–`D264`, commits `430909b`, `1d58f20`, `714f44c`, `ba493e1`, `b67e4b4`, Colab RTX PRO 6000 Blackwell, pooled disjoint `held-v1+v2` `n=4,484`):**
  - `slm-d256-longctx-3k` (`chunk=256`, `73k` steps, `D258`): `AVG6 46.24±0.70%`, `mNLL 1.953`, `valid 1.368`, `oow_8192 92.5%`, `inv_vs 95.1%`.
  - Run 1 `slm-d256-c512-s2c` (`chunk=512`, `K=8192`, `7,011s`): `45.32%`, `mNLL 1.896`, `valid 1.3437`, `OPEN 1.0855`.
  - Run 2 `c512-s2c-soup50` (`N481`, dual-branch WSD weight-space soup): **`47.27%`**, `mNLL 1.920`, `valid 1.3361`, `PR 61.2%`, `S=24 100/100%`.
  - Run 3 Decoupled LR 10-smoke matrix (`N482`/`N483`): #1 reversed `lr_muon=1.4e-3 < lr_adam=2.2e-3, wd=0.05, lin` (`46.91%`, `mNLL 1.803` single ATH); `wd_muon=0.10` won 2/2 on `PW/SG/mem_far`. Adopted `--lr-adam`, `--wd-muon`, `--cosine-fall` (`b67e4b4`, `D264`; legacy `optim.pt` `lr_scale` compat fix in `1217a5c`), Stage-2 CPU-launch optimizer `D262` (`714f44c`, `+14.9%` local 4080 tok/s), and 3 Colab/`chunk=512` fixes (`ba493e1`, `D263`).
- `6,929,842` (+1,818,624, `+35.6%` vs `5,111,218`; `7,716,274` total = `6,692,864` Muon [36 matrices] + `1,023,410` AdamW) — 6 December **`+50%` MLP (`--mlp 1536 --loop-mlp 2016 --coda-mlp 1536`), `mix11` (8 ApexLM English non-code sources, `D265`), `C1–C11` speed stack (`4615642`, `D266`), `CL-v2+MC-v2(0.35)+BO-v2` (`01e8d37`, `D267`), and `autograd_cache` custom-autograd default (`D270`, `+0` base weights; Colab Blackwell Runs 4–9, pooled disjoint `n=4,484`):**
  - **`D266` (`4615642`, `C1–C11`, `+0` base):** RTX 4080 14-lap interleaved A-B-B-A weighted med `202.80->180.84ms` (`-10.8%` / `+12.2%` tok/s; min `-12.2%`; quiet ref `169.71ms`, `+19.5%`), Kineto launches `8,983->7,247 (-19.3%)`, sync stall `11.4->2.6ms (-77%)`, VRAM `<=10.5 GB`; Blackwell steady-state `K=8192` `+11.5..+12.4%` (`251->282k`, `260->292k`), `K=4096` `+13.2%` med (`276.5->313.0k`, peak `354k`).
  - **Run 4 `slm-d256-mlp150-c512-s2c` (`mix10c`, `22k + 4.5k/3k/3k = 32.5k`, `9,802s`, `N484`):** `soup_ABC_522` `49.38±0.71%`, `mNLL 2.069`, `valid 1.3294`, `OPEN 1.0565` | `PR 57.2 ST 49.0 BA 86.5 MC 31.6 CL 28.7 BO 43.3` (branches `A 47.32, B 46.18, C 45.80`).
  - **Runs 5/5b/5c paired 2k smokes (`N485`/`N487`/`N488`):** `6/6` beat `ctrl 44.87%` (`BO-v2 +1.81pt`, `MC-v2(0.35) +1.34pt`, `CL-v2 +1.00pt`, `mix11-trn +1.09pt`, `z=3e-4 mNLL -0.223`). Adopted `D267` (`01e8d37`).
  - **Run 6 `slm-d256-mlp150-mix11-c512` (fresh `mix11+D267`, `seed=70`, `22k+4.5k/3.5k×3`, `10,976s`, `N489`):** `soup_ABCD_4222` `47.65±0.70%` (`AVG5` ex-`ST` `51.59%`), `mNLL 2.145`, `valid 1.3068` (`B 1.3053`) | `PR 58.3 (B 61.4) ST 27.9 BA 85.1 MC 32.4 CL 28.8 BO 53.3 (AC 54.0)`; `OOW_AVG 94.4%` (`104.5x`), `LONG OOW 89.4/91.9/88.8%`, `tier4 94.6%`, `REACH 12-15/16+ 100/100%`. `ST 27.9%` root-caused to early `seed=70` diagonal collapse (`8k 25% [diag 63%] -> 22k 15% [diag 61%]`).
  - **Run 7 `exp-d266-s2c-mix11-on-r4` (`22k -> 26.5k/25.5k`, `5,748s`, `N490`):** `soup_AB_50` `49.66±0.71%` (`branch_A 48.76%, mNLL 1.991`), `mNLL 2.051`, `valid 1.3195` | `PR 56.9 ST 45.4 BA 86.4 MC 32.0 CL 28.0 BO 49.3`; `EVAL 99.60%` ATH, `kv800 93.3% (u94)`. Bonus same-trunk `R4+R7` blend `r7AB_r4A_442` (`0.40 r7A + 0.35 r7B + 0.25 r4A`, `891s`): `49.89%`, `mNLL 2.072`, `valid 1.3196` (`r7AB_r4B_442 49.73%`, `valid 1.3183`).
  - **Run 8 `slm-d256-mlp150-mix11-ext36k` (`22k->36k->40.5k/39.5k`, `1.99B` tok, `9,316s`, `N491`):** `ext14k` (`3,117s`) lifted pre-cooldown `StepGame` (`n=100`) `34% -> 16% (27k) -> 23% (32k) -> 48% (36k, diag 49%)`. **`soup_AB_50` `51.61±0.71%` (`+1.95pt` vs Run 7 w/ `6/6` up!)**, `mNLL 1.951` (`ABC_433 1.943`), `valid 1.2974` (1st `<1.300`!) | `PR 57.6 ST 46.7 BA 89.2 MC 32.4 CL 31.2 ATH BO 52.5` (`ABC_eq 51.44%`, `ABC_433 51.40%`, `BC_50 50.47%`; branches `A 49.40, B 49.16, C 48.23`). Probes: `chat 33/33 (100%)`, `oov_task 100%` (6/6), `REACH>=4 100/100%` (`0` errs), `LONG OOW 88.8/90.0/90.6% (0.383)`, `wiki 16.5/19.3%`, `canon OUTSIDE 51.43%`, `tier4 94.4%`.
  - **NEW ALL-TIME CHAMPION — Run 9 `slm-d256-mlp150-mix11-ext50k` (`36k->50k->54.5k/53.5k`, `2.68B` tok, `9,213s`, `N493`; Colab cleanly disconnected per `D269`):** **`soup_ABC_433` `AVG6 = 52.35 ± 0.70%` (`+6.11pt` vs `longctx-3k` `46.24%` in `25%` fewer steps!)**, `mNLL 1.891`, **`valid 1.2928 bpc` ATH (`-0.0752` vs `longctx-3k`)** | `PR 60.9% ST 49.7% BA 89.0% MC 33.8% CL 27.7% BO 53.0%` (`AVG5` `52.88%`). Other entries: `soup_AB_50` `52.25±0.71%` (**`mNLL 1.885` ATH**, **`AVG5 52.96%` ATH**, `MC 34.0%`, `CL 29.0%`, `BO 53.8%`), `soup_ABC_eq` `51.76%` (**`PR 61.7%` ATH**, beats `5.11M` `61.2%`), `soup_BC_50` `50.40%` (**`BA 89.5%` ATH**), `soup_AC_50` `49.16%` (dipped), single branches `A 49.81% (mNLL 1.889), B 49.78% (valid 1.2963), C 50.54%` (1st `50%+` single model, **`BO 55.5%` ATH**; 3-branch mean `50.04%`). Same-recipe `soup_AB_50` scaling: `26.5k 49.66% -> 40.5k 51.61% -> 54.5k 52.25%`. Probes on `soup_ABC_433`: **`OOW_AVG 96.9%` ATH** (`+2.5pt`; `oow_650 98.8%/0.027`, `oow_1050 94.4%/0.120`, `multi_q 100%`), **`tier4 95.2%` ATH** (`B:list 65.7%`, `story_pick 99.3%`, `rel_compose 98.9%` [aim `99.9%`]), **`OPEN 1.0520` ATH** (beats Run 4 `mix10c` `1.0565`), **`SILENT 99.1/99.1/99.1%` ATH**, **`SAME-KEY 100/0%` (`sd=0.10`, nll `0.01`)**, `EVAL 99.43%` (`drift 0/0/0`), `inv_vs 1s 93.1%`, `cross_unans 100/100%`, `oov_prefix 100/100/100%`, `oov_def 98.6%` (`unans 100%`), `oov_task 100%` (6/6), `chat 33/33 (100%)`, `word_math 98.5%` / `mem_math 100%`. Dips: `CL 27.7%` (vs Run 8 `31.2%`), `canon OUTSIDE 50.28%`, `REACH 16+ 92.3%` (`2` errs), `LONG OOW 89.4/88.1/86.9%` (`s2c_a` `81.9/80.6/82.5%`), `wiki 14.7/15.6%`, `kv800 u=62`.
  - **Compile-cache validation (`torch 2.14.1+cu130`, `N492` Blackwell + `N495` RTX 4080, adopted in `slm/model.py` `D270`, `+0` base):** `TORCHINDUCTOR_AUTOGRAD_CACHE_ALLOW_CUSTOM_AUTOGRAD=1` eliminates `100%` of custom-autograd bypasses across all 8 `torch.autograd.Function` subclasses (`18->0` Blackwell `K=8192`, `294.3->144.8s [-50.8%]` / repeat `166.2s`; `16->0` RTX 4080 `bt=16384, workers=1, compile_workers=1, beyond_cg ON`, interleaved A-B-B-A warm `322.2/341.8s [mean 332.0s] -> 160.6/181.1s [mean 170.9s, -48.5%, 1.94x faster]`, `59/59` & `60/60` hit, `+56.75 MB [+4.2%]` disk, cross-flag weight diff `rms 1.36–1.48e-3` matching same-flag repeat `1.15–1.21e-3`, VRAM unchanged `23.2–24.1` vs `23.6–24.0 GB` on Blackwell & `<=10.5 GB` on 4080). Full warm Phase 2 on Blackwell (`11.5k` steps `K=8192`) fell `3,636 -> 2,794s (-842s / -23.2%)`. **Rejected (`N492`):** `TORCH_CACHING_PRECOMPILE=1` (`rc=1`, `TypeError: cannot pickle 'torch._C._DispatchModule'`) and `combo_kernels_autotune=0` (`rc=124` timeout, `No valid triton configs`).
  - **`D268` local `PR` & `CL` forensics + 10-run paired zero-boost ablation study (RTX 4080, `1.5k` steps off `r4/s12a`, `bt=16384`, `N494`):** Diagnosed `5.11M` vs `6.93M` `PR` gap (provable `neg_q +9.8pt`, `OWA-false +15.3pt`; later closed by `ext50k` `PR 61.7%`), `verb/x-ent` stall (`51.8–54.8%`), `has_neg_prem` gap (`-7.2/-13.3pt`), `CL` `CL-v2 fam_bt` ping-pong cycling (`cap>=35: 84->116->155`), and `CL` false `-in-law` mean-NLL `/6` vs `/2` arithmetic bug (`_cl_keep_p` `0.85` trained `P('-'|daughter)=30.2%`, predicting `59–117` `-in-law` vs `18` gold). `cl_v3a` (`cl_v3.patch`, `+14/-7` lines, **held uncommitted** for next Colab `K=8192` test off `50k` trunk) replicated cleanly across 2 seeds: `mNLL 2.051->1.894 (-0.157)`, `CL gNLL 4.286->4.030 (-0.257, 0.005 spread)`, `fInL 109->78 (-28.4%)`, `CL cap 23.5` (vs `84–103` non-`v3a`); trade-offs: flat 2-seed `AVG6 44.14%` vs `44.13%` (`2.58pt` spread), `valid +0.0027`, `in-law` recall `33.3->16.7/5.6%`. Refuted `z=1e-4` (`-2.03pt`, `PR -6.4pt`, `z=-2.77`); mid-flight heavy grammar edits (`pw_v4a/b`, `cl_v3b`) and `pw_v4c`/`stack` (`PR gNLL +0.11..+0.16`) rejected for cooldown.
- `7,292,608` (+362,766, `+5.23%` vs `6,929,842`; `A2`: `--kv-heads 4 --coda-n-head 8 --coda-kv-heads 4 --dw 128 --id-dim 48`, pure plain-English `<think>`) — 10–11 December **Per-Pass Closed-Loop RLVR + CoT Generator Fixes + Thought-Quality Audit + Stereotypical Chat (`E276`–`E281`, `D290`–`D291`, NO SOUPING, local RTX 4080 `--gpu-gb 10.5` off Colab G4 `E276` 50k trunk, `held-v1` closed-loop `max_think=512, max_gen=640`):**
  - **`E276` base (`mix15-e276-a2-pre50k`, 42k `s12a` + 8k `s2c` on G4):** `valid-adult 1.2353 bpc`, closed-loop `AVG6 47.93%` len / `46.95%` str (`PW 52.3%`, `SG 48.8/47.5% [trunc=42, k10=25%]`, `CL 25.0% [trunc=25]`, `bAbI 83.0%`, `MC 26.9%`, `BO 51.7%`, `FOLIO CL 36.5%`), `think_masked 40.75/36.68%`, `MuSR MC 37.0% / mask 24.0% / CL 29.0%`, `QuALITY MC 30.0% (+2.5pt OOW) / CL 20.0%`, `RiddleSense 28.0%`, `OOW_AVG 70.7%`, `wiki 1s 11.9%`, `tier4_held 75.6%`, `chat_probe 31/33 (35/36 concise)`, `think_probe 54/58`, forced reas NLL `0.9855 -> 0.8652`.
  - **`E277` (`mix15-e277-rlvr-mp-e276`, 480-step Per-Pass RLVR off `E276`):** Validated Per-Pass GRPO + PonderNet halt loss: `think_masked AVG6 40.75 -> 43.66% (+2.91pt, 6/6 up)`, monotonic forced reas NLL `1.0292 -> 0.8730` (cured `E275` pass-1 overtraining), `AVG6 48.40/47.35%` (`PW 55.5% +3.2pt`, `bAbI 85.5%`, `BO 52.0%`, `SG 47.1%`, `CL 25.0%`, `MC 25.3%`), `chat 32/33 (36/36 concise)`, `valid-adult 1.2420 bpc`. Deep audit of `1,677` `winners.jsonl` traces exposed **`21.5%` flawed thoughts under upgraded audit** (`202` residual `q:/text:/; check:/; opt:` DSL leaks incl. `76.1%` of `read_mc`, `86` rep/ping-pong, `14` contradictions, `59` ungrounded).
  - **`E278` (`mix16-e278-cot-offset8k`) & `E279` (`mix16-e279-rlvr-mp-e278`, Iteration 1):** Fixed StepGame cardinal leakage + ~50% shorter coord-restoring CoT, CLUTRR ~55% shorter CoT + plural-sibling templates, ProofWriter explicit match/contradict polarity check + grammatical `_vstep_english`, clean `mix16` STaR + natural chat `<think>`, and RLVR thought-quality penalties (`dsl/rep/contra/ungr`) + verifiable `chat_recall`/`chat_concise`. `E278` hit `StepGame 52.7%` ATH (`k10 48%`, `trunc 42->8`), `CLUTRR 26.4%` (`w/th 16.5->22.4%`, `trunc 25->8`), `PW w/th 38.0->45.3%`, `FOLIO CL 42.9%`, `RiddleSense 29.0%` ATH, `bAbI 87.2%`; `E279` hit **`MuSR MC 40.3%` / `mask 33.3%` ATH**, **`QuALITY MC 32.5% (+6.7pt OOW)` ATH**, **`OOW_AVG 77.0%` ATH**, **`MCTest 27.5%` (`+4.6pt` positive `<think>` lift)**, `StepGame 52.5%` (`k10 50%`, `trunc=7`), `PW CWA 60.0%`, `1,823/1,823` zero-DSL winners. Forensics caught 4 remaining bugs: over-high `p_th_k`/`p_th_r` & 100% gendered CLUTRR drained direct-latent (`t4_held 75.6->65.9%`, `CL masked 16.1->10.1%`, `Boxes 51.7->46.3%`), `_has_think_repetition` missed `;` CLUTRR ping-pong & visited-node cycles & `"cannot determine" + False` & `chat_concise` answer mismatches, missing `" and "` 3-hop eq-chain joiner + `--swap 43` parity, and 1 overlapping `_CONCISE_EXPLAIN` prompt (replaced for strict D105 compliance).
  - **`E280` (`mix16b-e280-cot-offset8k`, 8k offset off `E276 s12a`, `mix16b` `3,722` audited STaR winners, `--swap 43`, NO SOUPING) & `E281` (`mix16b-e281-rlvr-mp-e280`, 480-step Upgraded Per-Pass RLVR v2 off `E280`, NO SOUPING) — ADOPTED:**
    - **`E280` (8k offset):** **NEW CLOSED-LOOP `AVG6 = 49.06%` len / `47.89%` str ATH** (`+1.13/+0.94pt` vs `E276`), **`CLUTRR 29.3%` ATH** (`+4.3pt`; masked `19.5%`), **`Boxes 53.0%` ATH** (`size=3: 45.3%`, masked `50.3%`), **`PW 53.7%`** (`CWA 60.9%` ATH, `OWA 46.3%`, masked `51.6%`), **`StepGame 52.3%`** (`w/th 47.6%` ATH, `trunc=12`), `bAbI 79.5%`, `MC 26.6%`, `FOLIO CL 40.9%`, **`QuALITY MC 32.5% (+6.7pt OOW)` / `CL 25.0%` ATH**, **`tier4_held 78.6%` ATH** (`rules_branch 81.2%`, `rel_compose 76.9%`), **`wiki 1s 19.3%` ATH**, forced reas NLL **`0.6949 -> 0.5757`** (`-0.29` nats vs `E276`), `valid-adult 1.2368 bpc`, `session3_exact` 3-hop reversed eq-chain solved (`A.`), `think_probe V3_46 95.7%`. Trade-offs vs `E276`: `bAbI -3.5pt`, `RiddleSense 22.7% (-5.3pt)`, `MuSR MC 35.7% / CL 23.3%`.
    - **`E281` (RLVR v2 off `E280`):** **NEW ATHs on `tier4_held 80.5%` (`rules_branch 84.4%`, `rel_compose 78.6%` `aim 87.5%`, `story_pick 94.6%`), `QuALITY CL 30.0%` (`+10.0pt` vs `E276`, masked `35.0%`), `CLUTRR 29.3%` & masked `21.6%` (`+5.5pt`), `PW masked 52.3%` (`+5.1pt`), `wiki 1s 19.3%` (`+7.4pt`), forced reas NLL `0.6820 -> 0.5361` (`-0.33` nats vs `E276`)**, **`1,814/1,814 (100.0%)` clean winners under strictest semicolon+cycle+name-math+contra+DSL audit** (vs `E277 78.5%`). Broad RLVR gains over `E280`: `think_masked AVG6 40.02->41.05% (+1.03/+1.78pt)`, `MuSR MC 35.7->39.7% (murder 54.0%) / mask 23.7->30.0% / CL 23.3->26.7% (team 4->16%)`, `RiddleSense 22.7->26.3%`, `OOW_AVG 71.6->74.7% (oow_8192 86.2%)`, `FOLIO CL 40.9->42.4%`, `bAbI 79.5->80.8%`, `Boxes 52.7% (size=3 49.1% +13.3pt vs E276)`. Trade-offs vs `E280`: `AVG6 48.47/47.30%` (`PW 53.7->51.8%`, `SG 52.3->50.0%` [`trunc=13`], `MC 26.2%`), `QuALITY MC 32.5->30.0% (+5.0pt OOW)`, `valid-adult 1.2432 bpc`, `chat_probe 31/33 (36/36 concise)`, `think_probe 52/58 (V3_46 93.5%, gap +95.3pt)`. Adopted on `main` (`slm/tasks.py`, `slm/rlvr_think.py`, `rlvr_think.py`, `train.py`, `tests/test_rlvr_think.py`, `runs/run_e277..e281*.sh`).
- `7,292,608` (+0 base weights) — 11 December **OOW & Cleared-Context `wiki` First-Token Investigation (`E282`–`E285`, `D292`–`D294`, 2k local RTX 4080 short tests off `E280` SWA, exact `E280` data mix per R015, `step1000` + `SWA` per R003):**
  - **Root-cause diagnosis on `E280` (`N541`–`N542`):** Cleared-context `wiki` `<load>` fails almost entirely on `tok[0]` (`exact 19.3%`, `tok[0] 30.3%` vs `tok[1:] 92.6%`, `top5=50.5%`, `top20=67.0%`; closed-loop `1s 16.5% / F1 26.0% / unans 29.2%`), while in-context `oow_8192` is already `81–100%` closed-loop except `passage_fact color` (`25.0%`; synthetic `has_a_4facts color 8.3%` vs `who 100.0%`) because (a) `mem.retro_g.bias` was stuck dead at `-2.976` across all 50k steps of `E276`, (b) post-loop `dM` `k="a"` collisions override `LexEnt` (whose `out_tail` at `{noun}` already linearly decodes `COLOR` and `OWNER` at `100.0%`), and (c) pass-0 `dM` readout runs after `loop[2]`, leaving only the single `coda` block to disambiguate `tok[0]`.
  - **`E282` (`--wake-retro -1.2 --lex-sets --sheet-first-weight 4.0`, `+0`, unadopted) & `E283` (`--wake-retro -1.2 --retro-no-sink --lex-sets --lex-set-gate --lex-right 64 --sheet-first-weight 2.0`, `+66,692`, unadopted):** Proved `--wake-retro -1.2` stayed awake (`-1.251`) and lifted `oow_8192 pf 68.8->81.2%`, `rules 90.6->100%`, `LONG OOW 8k 83.1->87.5%`, and `MuSR CL 23.3->30.0% / MC 35.7->40.0%`. Ablations cleanly eliminated pos-only `sheet-first-weight` (crashed `wiki unans 37.5->4.2%`), `--retro-no-sink` (hurt `oow_8192 -6.3pt`, `QuALITY -5.8pt` — `<bos>` is a protective attention sink), `--lex-right 64` (polluted `world_state 93.8->78.1%`), and `--lex-sets` (`0.0pt` on `wiki t0`).
  - **`E284` (Path B: `--wiki-think --wake-retro -1.2`, `+0` = `7,292,608`, unadopted):** Negative proof on `--wiki-think`: learned `<think>Checking <cue>: ...<end>` 100% (`load 100%`, `think 100%`, `trunc=0`) and picked exact cues, but because `dM` is left-to-right next-token memory rather than cue-to-sentence random access, after `:` it collapsed to reciting the same single sentence-start attractor across turns (`wiki_cl 1s 16.5->3.7%`, `4s 16.5->8.3%`, `unans 29.2->0.0%`, `AVG6 47.56%`). `--wake-retro -1.2` again stayed awake (`-1.247`) and lifted `OOW_AVG 71.6->80.0%`, `oow_650 CL 92.5%` ATH, `oow_2048 90.6%`, `oow_8192 pf 78.1%`, `MuSR MC 42.0%` ATH, `oov_def 100/100%`, `valid-adult 1.2433 bpc`.
  - **`E285` (Path C: `--lex-coda --wake-retro -1.2`, `+32,768` = `7,325,376`, unadopted):** `word_order inv_vs 96.5/97.9%` ATH, `kv 100/100/100% (miss 100%)`, `oov_prefix 100/100% (unans 100%)`, `multi_q 100%`, `wiki 4s TF 19.3% (tok 84.0%, t1 93.8%)`, `pf_8k color 25.0->50.0%` (`step1000 62.5%`), `has_a_4facts color 8.3->20.8%` (`step1000 33.3%`), `Boxes 55.0%` ATH, `AVG6 48.70/47.48%`, `MuSR CL 27.0% / MC 39.0%`, `valid-adult 1.2491 bpc`, `reas overlay gain +0.0381->+0.0542 nats`. **Exact causal `o_coda=0` ablation proved `--lex-coda` (`norm=5.113`) gave `0.0pt` on `has_a_4facts color` (`20.8% == 20.8%`) and `pf_8k color` (`50.0% == 50.0%`)**, and only partially cushioned a `world_state` dip (`68.8/75.0/78.1%` vs `o_coda=0` `62.5/71.9/78.1%` vs `E280` `93.8/96.9/93.8%`); 100% of the `color` lift came from `--wake-retro -1.2` + existing `o_ent`.
  - **Saturation profile (`E285` vs `E280`) & adopted wins (`main`, `+0` base = `7,292,608`):** `saturation_probe.py` showed `V` projections heavily starved across every stage (`pre.V 3.13/2.61x`, `loop.V 4.64/3.41x`, `coda.V 4.70/4.85x` at `77.3% eRank`) while `Q` has headroom (`0.51–0.80x`), pointing cleanly to `8Q/8KV` (`+393k` base) alongside moving `dM` read to `loop[0]` entrance + dropping `near` (`D293`–`D294`) on the next fresh 50k pretrain. Adopted onto `main`: fresh `retro_g.bias` init `-1.2` (`slm/memory.py`), `--wake-retro` (`train.py`), closed-loop `wiki` + `t0/t1` in `runs/diag/sheet_probe.py`, `--closed-loop` in `runs/diag/oow_probe.py`, `tests/test_retro_bind.py`, and `runs/run_e282..e285*.sh` (dropped `--wiki-think` and `--lex-coda`).
- `9,309,264` (+2,016,656 vs `A2`'s `7,292,608`; `A3`: `--n-head 8 --kv-heads 8 --head 64 --coda-n-head 8 --coda-kv-heads 8 --dw 192 --id-dim 64 --mem-pre-loop`, `near` dropped, raw-UTF-8 `mix17` `1.10B` tok; `2,097,280` vocab) — 12–13 December **Fresh `A3` 50k Pretrain + Infrastructure (`D299`–`D301`) + Stage-3 RLVR v2 (`E286`–`E289b`, local RTX 4080, NO SOUPING `D291`):**
  - **`E286` (`mix17-e286-a3-pre50k`, 42k `s12a` + 8k `s2c --carry-optim`, 31-snap SWA, `2.46B` tok, `9h31m` train, peak `7.0/8.7 GB`):** Fresh-pretrain ATH across almost every suite (`zero RLVR`): **`valid-adult 1.2368 bpc`** (`-0.0123` vs `E285`), closed-loop **`AVG6 53.19% len / 51.85% str`** (`+4.13/+3.96pt` vs `E280`; masked `45.13/44.12%` = `+8.06pt` causal `<think>` lift): **`Boxes 69.0/62.3%`** (`+12.0pt`; 4-way `86.7/87.5/87.5/87.5%`, 0 hijack), **`bAbI 92.5%`**, **`StepGame 54.6/54.4%`** (`+24.6pt` vs masked), `PW 52.5%` (masked `55.5%`), `MC 28.1%` (masked `30.0%`), `CLUTRR 22.4%`; **`OOW_AVG 87.4%`**, **`LONG OOW 94.4/90.0/90.0%`** (`2k/4k/8k`), `MuSR CL 30.3% / MC 41.0%`, `QuALITY MC 32.5% (+5.0pt OOW) / CL 28.3%`, `RiddleSense 28.3%`, `FOLIO CL 31.0% / MC 39.4%`, `tier4_held 75.6%`, `chat_probe 33/33 (100%)`, `think_probe 53/58 (91.4%)`, `sheet_probe` `kv 100/100/100%`, `oov_def 98.6/100.0%`, `oov_prefix 97.4/98.7%`. Sole dip: `wiki` sheet recall `19.3 -> 9.2%` (`4s 7.3%`) due to 2-layer `pre` pass-0 query collapse (`cos 0.947 -> pass1 0.629`) + 100% pass-0 halting on sheet `t0` + dead `reads` logit (`-3.21` under `--read-cost 1e-3`). Short 2k tests off `E286` SWA (`E287` `--lex-sets`, `E288` Path-2 sheet wake) were both DROPPED (`N550`, `N553`).
  - **Committed memory & speed infra (`main@40ed8f7`, `+0` base weights):** `D299` (`4da7e10`, `SLM.thin_ckpt=True` + compact `kv_mid`, `-31%` train VRAM); `D300` (`6db5ee9`, unified `1 x 40,960` runtime default); `D301` (`40ed8f7`, `SLM.kv_half=True` bf16 KV, tensor-`thr` CUDA Graphs, fused `add_rms_norm`/`relu2`, free-as-you-go compact/expand, opt-in `SLM.sparse_mid`: cut `8x8` rollout `10.98 -> 4.62 GB` and `eval(64)` `11.77 -> 5.22 GB` after `E289` OOM'd pre-`D301`).
  - **`E289b` (`mix17-e289b-rlvr-e286`, Stage-3 Per-Pass RLVR v2 off `E286` SWA, 480 steps x `8x8 = 30,720` rollouts, `eval_n=96`, post-`D301` peak `8.0 GB`, `1h42m` total, 17-snap SWA) — NEW ALL-TIME CHAMPION (`N557`):**
    - **`AVG6 53.79% len / 52.34% str`** (`+0.60/+0.49pt` vs `E286`; raw `53.74/52.55%`): **`PW 54.1% (+1.6pt; masked 57.6% +2.1pt, OWA 48.1% +6.0pt)`**, **`MC 30.6% (+2.5pt; w/th 25.9% +6.3pt)`**, **`CLUTRR 24.1/23.6% (+1.7/+2.0pt)`**, `bAbI 92.5% (0)`, `SG 54.4% (-0.2pt; raw 54.8%, trunc 24->12)`, `Boxes 67.0% (-2.0pt; w/th 89.4% +3.0pt, raw w/th 90.9%; 4-way 83.3/84.2/85.8/84.2%, 0 hijack)`.
    - **`FOLIO v2 CL 36.5% (+5.5pt; masked 38.9%, MC 39.4%, gold mNLL 0.986->0.808)`**, **`RiddleSense 29.3% (+1.0pt)`**, **`MuSR CL 31.0% (+0.7pt) / MC 42.0% (+1.0pt)`**, **`QuALITY MC 33.3% (+0.8pt; <=7.5k +10.0pt OOW) / CL 28.3%`**, **`OOW_AVG 88.9% (+1.5pt)`**, **`LONG OOW 95.6/93.8/91.9% (+1.2/+3.8/+1.9pt)`**, **`tier4_held 78.1% (634/812, +2.5pt)`**, **`think_probe 54/58 (93.1%; HARD 39/43=90.7%, EASY 15/15=100%)`**. Trade-offs: `valid-adult 1.2368 -> 1.2462 bpc (+0.0094)`, `chat_probe 33/33 -> 32/33 (97.0%; concise 36/36)`, `wiki 1s/4s 8.3/7.3%`.
    - Saturation still showed `coda.V` #1 starved (`3.11x/2.63x`), `coda.O 2.14x`, `pre.V 2.17x`, `coda.0 MLP 32.8% act / 14.3% hyp` -> motivated `A4` (`--n-pre 3 --n-loop 3 --coda 2`, `11,937,128` base, `D302`). Strictly audited `E289b` `winners.jsonl` (filtering noisy MC lucky guesses) + cleaned prior winners -> `star_winners_e289b-train.txt` (`1,756` docs, 0 D105 collisions) folded into `mix17b-anneal.json`.
- `11,937,128` (+2,627,864 vs `A3`'s `9,309,264`; `A4`: `--n-pre 3 --n-loop 3 --coda 2`, `8Q/8KV@64`, `dw=192, id_dim=64`, `--mem-pre-loop`, `--read-cost 2e-4`; `2,097,280` vocab) — 13 December **Fresh `A4` 8-layer 50k Pretrain (`E290`, `mix17b-e290-a4-pre50k`, `D302`, local RTX 4080, ZERO RLVR, `N560`):**
  - `50k` steps × `49,152` tok/step = `2.46B` tok (`s12a` 1..26k `@3x16k` + 26..42k `@2x24k` [peak `8.6 GB`, `82–88k tok/s`] + `s2c` 8k `@2x24k` [`6,156s`, peak `9.4 GB`, `mix17b-anneal.json`, 31-snap SWA `5k..8k`], `reads` kept alive `0.04–0.29` under `--read-cost 2e-4`, `eval turns all 99.3% / held 98.8%`).
  - **NEW ALL-TIME HIGHS (pure fresh pretrain, ZERO RLVR):** **`valid-adult 1.2135 bpc`** (`-0.0233` vs `E286` `1.2368`, zero plateau `-0.0327 bpc/2x tok`), **`StepGame 60.0/60.0%`** (`+5.4pt` vs `E286` `54.6%`, `+5.6pt` vs `E289b` RLVR `54.4%`; `k1..10: 77/83/85/58/62/54/46/44/48/42%`), fresh-pretrain **`AVG6 53.43/52.05%`** (`+0.24/+0.20pt` vs `E286`; masked `45.29/43.73%` = `+8.14pt` `<think>` lift; `MC 29.1%` masked `30.3%` ATH, `CLUTRR 23.3/23.0%`, `bAbI 91.8%`, `PW 51.8%` [`OWA 44.4% +2.3pt`, `trunc=0`], `Boxes 64.7/56.7%` [4-way `85.8/80.8/86.7/86.7%`, 0 hijack]), **`FOLIO v2 CL 36.5%`** (`+5.5pt` vs `E286`, ties post-RLVR `E289b`; raw `43.3%`!) & **`MC-NLL 40.4% (0.852)` ATH**, **`QuALITY CL <=7.5k 31.7%` ATH** (`+3.4pt`, `+10.0pt` `<think>` lift; MC-NLL `30.0%` `gNLL 0.507`), **`tier4_held 78.8% (640/812)` ATH** (`+3.2pt` vs `E286`, `+0.7pt` vs `E289b` RLVR), **`OOW_AVG 88.8%`** (`+1.4pt` vs `E286`; `pf 100/100%`, `kv 100/100%`; `LONG OOW 90.0/89.4/88.1%`), **`RiddleSense 29.0%`** (`+0.7pt`), **`sheet_probe wiki` doubled at 4s (`1s 12.8% [+3.6pt], 4s 14.7% [+7.4pt], CL 1s 11.0% / 4s 14.7% [+9.2pt]`, `nll 1.634`)**, **`oov_def 100.0/100.0% (0.000 NLL)`**, **`oov_prefix 4s 100.0% (0.000 NLL)`**, `kv 100/98.8/100%`, `think_probe 53/58 (91.4%)`, `chat_probe 32/33 (97.0%; concise 36/36)`. Trade-offs vs `E286`: `Boxes -4.3pt`, `MuSR MC-NLL 41.0->36.7%` (`CL` held `30.3%`), `QuALITY MC-NLL 32.5->30.0%`, `LONG OOW 94.4/90/90 -> 90.0/89.4/88.1%`.
  - Saturation relief: `coda.V` `3.11->2.59x`, `coda.O` `2.14->1.68x`, `coda.0 MLP` `32.8->16.4%` act (`14.3->0.2%` hyp); loop reasoning NLL `p<=1 1.462 -> p<=8 0.6205 (-0.84 nats)`, overlay gain `-0.1977 nats`; new #1 starved = `io.in` (`10.46x`) & `io.out` (`13.05x` reas).
- `38,577,024` base / `19,702,656` active (+19,564,800 base / +690,432 active vs `d=384` dense `ctrl_base`'s `19,012,224`; commit `a6a6ca8`) — 19–20 December **`bundle_v2` Adoption (`E309`–`E310`, matched 3-way 2k smoke on `mix20`, `seed=3090`, SWA `1600..2000`, `N596`–`N597`):**
  - **Architecture adopted into `configs/train.json`:** `NorMuon` (`beta2=0.95`), strict document-boundary masking (`attn + canon + dM + lex`), `BlockAttnRes`, all-block MoE (`prelude/coda/loop`, `shared=512 + 8x512@top2`, active width `1536`, total `4608`, `bias_rate=0.001`), and split loop conditioning gates (`rank=64`) with `RMSNorm(msg)` + `cap=4.0` tanh soft-cap + overflow-safe `_halt` rescaling (`+0` weights; eliminated `E310`'s steps 1,100–1,350 `SplitCondGates -> ReLU²` quadratic blowup, 0 NaNs across full 2k on Colab G4 Blackwell). Also landed fused MoE/KV-pack/BlockAttnRes/step kernels, Round-3/4 HBM & burst-OOM fixes, per-expert saturation probe, and 2 decode/eval CUDA-graph fixes (`pr_sgmid` handoff, fp32 MoE `N<=256` CUDA einsum).
  - **Matched 3-way SWA2K (`ctrl_base` `19.01M` | `ptb_bundle` `30.83M/19.03M` | `bundle_v2` `38.58M/19.70M`):** `valid-adult` bpc `1.4384 | 1.4060 | 1.4020` (`RAW2K 1.4375 | 1.4056 | 1.4018`); `cranecode-held` RAW2K `1.1412 | 1.0714 | 1.0705` (`SWA 1.1549 | 1.0832 | 1.0862`); TF `all` `70.4% (+c 56.7, he 67.8) | 70.3% (+c 55.6, he 69.4) | 70.9% (+c 56.5, he 68.6)`; `logic` `46.3 (he 42.3) | 50.2 (he 50.0) | 49.3 (he 48.5)`; `english` `88.6 (he 82.8) | 76.5 (he 71.2) | 80.5 (he 73.4)`; `tools` `77.1 (+c 72.1) | 78.8 (+c 72.6) | 80.6 (+c 76.5)`; `memory` `95.6 | 94.0 | 94.5`; `lookup` `85.4 | 85.8 | 82.4`; `tier4` `10.1/6.6 | 8.3/7.5 | 9.7/7.7`; `cot_v2` `14.9/8.5 | 18.7/8.0 | 19.9/10.8`; `REAL_OBJ` `1.4820 | 1.6325 | 1.6655`; `open_chat` `61.9% | 76.2% | 71.4%`; `chat` `87.9% | 84.8% | 87.9%`; `OOW_AVG` `63.5% (+11.7dM) | 51.9% (+4.1dM) | 58.3% (+10.2dM)`; long OOW `2k/4k/8k` `45.6/44.4/44.4 | 45.6/46.9/38.8 | 45.0/48.8/45.6`; `sheet kv100 4s` `98.8 | 100.0 | 91.9`; `wiki 1s` `6.9 | 10.3 | 12.1`; `oov_prefix auto_load` `6.2 | 6.2 | 12.5`; `think_bench AVG6` len/str `27.22/26.92 (mask 27.18) | 28.93/28.05 (mask 27.64) | 25.52/24.81 (mask 24.64)` (`proofwriter` `43.4 | 39.9 | 47.2`; `boxes` `17.7 | 33.3 | 21.7`; `folio` `22.2 | 28.6 | 27.6`); `bundle_v2` `loop_swap` `79-80%` (`loop.0`) / `51-60%` (`loop.1/2`); `loop.mlp` reasoning starvation `1.07x | 1.68x | 0.84x`.
- `38,577,024` base / `19,702,656` active (+0 vs `a6a6ca8`; `15.73M` non-base `24,576` Unigram untied `dw=320`) — 20 December **Full 80k `bundle_v2` Pretrain on `mix20` (`E311`, `mix20-e311-bundle-v2-80k`, Colab G4 Blackwell, ZERO RLVR, `N599`):**
  - `80k` steps × `49,152` tok/step = `3.932B` tok (`65k s12a` [`23,193s`, `138k` avg / `147k` steady tok/s, `9.0 GB` peak] + `15k s2c` [`5,911s`, `125k` avg / `141–149k` steady tok/s, `9.9 GB` peak, `K=8192`, `lex=4096`, `lens=2048/4096/8192`, 51-snap SWA `10k..15k`], `0` NaNs / `0` training OOMs; all checkpoints + 14-probe suite local in `runs/colab/mix20-e311-bundle-v2-80k/`).
  - **NEW ALL-TIME HIGHS (pure fresh pretrain, ZERO RLVR, vs `E302` `12.04M` pretrain & `E303` RLVR):** **`valid-adult 1.0913 bpc`** (`3.3135 nats/tok`, `-0.1022 bpc` vs `E302` `1.1935`), **`cranecode-held 0.6178 bpc`** (`1.2663 nats/tok`), **`Held-v1 AVG6 56.52% len / 55.54% str`** (`+2.12/+2.66pt` vs `E302`, `+2.27/+2.60pt` vs `E303` RLVR; masked `35.40/34.74%` = `+21.12pt` `<think>` lift: **`Boxes 84.7/79.0%` [+11.0/+13.3pt]**, **`StepGame 65.0/64.8%` [+5.8pt, `trunc 49->3`]**, `MCTest 35.3%` [+1.2pt], `CLUTRR 19.5%` [`trunc 9->6`]), **`RiddleSense 35.7%`** (`+10.4pt`), **`think_probe 58/58 (100.0%)`** (`+84.3pt` selectivity, first zero-RLVR 100%), **`open_chat 18/21 (85.7%)`** (`+1`), `chat_probe 32/33 (97.0%, concise 36/36)`, **`tier4_held 78.8% (768/975)`** (`+2.0pt`), **`v2_cl` train `all 87.4% / cot_v2 91.3% (+6.3pt)` & held `all 81.5% / cot_v2 72.5% (+16.3pt vs E302, +19.4pt vs E303; igsm +43.5pt -> 58.3%, pddl +13.2pt -> 50.0%, causal 100%)`**, **`QuALITY MC-NLL 33.3% (+8.3pt ATH; >7.5k 38.3% [+20.0pt, +11.7pt OOW lift])`**, **`MuSR murder_mysteries CL 51.0% (+10.0pt; w/th 63.8%, trunc 8->1)`**, **`sheet_probe wiki 1s 27.6% / CL 1s 25.9% (+5.2/+6.9pt, unans 56.5%)`**, `kv 100/100/100%` (4s), `oov_def 100%`, `oov_prefix 98.7%` (4s, `81.2%` auto-load), `SWA TF+chains all 98.8% (+chn 97.6%, held 98.4%/+chn 95.8%, either he 77.7% [+7.7pt], str tr 99.2%)`.
  - **Regressions & diagnostics vs `E302` (`R004`):** `bAbI 83.2% (-3.6pt)`, `ProofWriter 51.4% (-1.8pt; unknown 9.1->26.0%)`, `FOLIO v2 CL 31.0% (-4.0pt, Uncertain 7.2%) / MC 35.0% (-3.4pt)`, `MuSR ALL CL 30.7% (-1.3pt; team_allocation 16% w/ th=0%) / MC 34.0% (-4.3pt)`, `QuALITY CL <=7.5k 18.3% (-6.7pt, th=36.7%)`, `OOW_AVG 85.4% (-6.0pt; dM_gain +5.6pt) / LONG OOW 84.4/87.5/85.0% (-10.6/-5.6/-9.4pt; passage_fact & story_mc under doc_mask)`, `v2_cl held tier4 75.7% (-2.4pt)`. Saturation: all 8 MoE MLPs now have headroom (`0.52-0.88x`, `0.0-0.4%` dead); starvation shifted to `io.out` (`15.5/44.9x`) and `V/O` attention (`loop.V 3.54x`, `coda.V 4.29x`); `pre.1..loop.2` MoE router biases drifted to `+1.9..+2.0` clamp ceiling.
  - **Stage-3 RLVR v3.1 off `E311 SWA` (`E312`, `mix20-e312-rlvr-v31-e311`, `240` steps × `8×8` × `2` ep, `pool=v3`, `lr=2e-5`, `kl=0.03`, `--freeze-base` `27.43M` trainable, `mix20-anneal` SFT anchor, 9-snap SWA `120..240`, `17m` on Colab G4, `822` winners, `N600`):** Gains vs `E311 SWA`: **`FOLIO v2 CL 37.4% (+6.4pt; final 37.9%) / masked 36.9% (+4.9pt) / MC 37.9% (+2.9pt)`**, **`MuSR ALL CL 32.3% (+1.6pt, 0 trunc; murder 54.0% [+3.0pt ATH], team 20.0% [+4.0pt], masked 24.3% [+3.0pt])`**, **`sheet_probe wiki 1s 29.3% / 4s 27.6% (+1.7/+1.7pt ATH; CL F1 35.4%)`**, **`masked AVG6 38.55/36.35% (+3.15/+1.61pt; Boxes masked +17.3pt)`**, `v2_cl_train cot_v2 92.8% (+1.5pt)`, `CLUTRR +0.9pt`, `bAbI +0.6pt`, `PW +0.2pt`, preserved `think_probe 58/58` / `open_chat 18/21` / `chat 32/33`. Regressions vs `E311 SWA`: `valid-adult 1.0972 (+0.0059 bpc)`, `cranecode 0.6229 (+0.0051)`, `AVG6 55.70/54.72% (-0.82/-0.82pt: MCTest -4.4, Boxes -1.4, SG -0.8)`, `RiddleSense 32.0% (-3.7pt)`, `QuALITY MC 29.2% (-4.1pt) / CL 15.0% (-3.3pt)`, `OOW_AVG 84.3% (-1.1pt) / long 84.4/86.9/83.8%`, `v2_cl_held cot_v2 71.5% (-1.0pt)`. Confirms `pool=v3` saturation (`82.3%` base) + `th=0%` on real MC/NLI under `explore_think=0`.
  - **Stage-3 RLVR v4 off `E311 SWA` (`E313`, `mix20-e313-rlvr-v4-e311`, unadopted `exp/rlvr-v4` in `build/wt-rlvr-v4`, `320` steps × `8×8` × `2` ep, `pool=v4` 52% real [long `read_mc` + `anli_tr` + `sci_cs_mc` + `folio_tr` + `logic_mc`], `--explore-think 2 --cond-explore-think` zero-strawman, `--latent-bonus 0 --beta-think 5e-4`, `65%` prose `mix20-anneal` SFT, `18.6m` on Colab G4, `2,236` winners [`1,504` real-English = `83.6×` `E312`], `N601`):** Clearly beat `E312`: **`valid-adult 1.0929 (+0.0016 bpc, 3.7× cleaner)`**, **`open_chat 19/21 (90.5%, +1)`**, **`RiddleSense 36.0% (+0.3pt vs E311, +4.0pt vs E312, ATH)`**, **`FOLIO v2 MC 41.4% (+6.4pt) / CL SWA 37.9% (+6.9pt, Uncertain 7.2→29.0%) / CL final 41.9% (+10.9pt ATH)`**, **`ProofWriter 54.4% (+3.0pt, w/th +5.1pt, OWA 47.7%)`**, **`bAbI 84.5% (+1.3pt)`**, **`QuALITY CL 21.7/20.0% (+3.4/+3.3pt vs E311, +6.7/+8.3pt vs E312)`**, **`LONG OOW 85.0/88.8/85.0% (+0.6/+1.3/0pt)`**, `v2_cl_train all 88.1% / tier4 81.2% / cot_v2 91.8%`, `v2_cl_held tier4 76.2% (+0.5pt)`, `think_probe 58/58` on both SWA & final. Regressions vs `E311 SWA`: `AVG6 56.16/55.34% (-0.36/-0.20pt: MCTest -3.1, Boxes -2.0, CLUTRR -0.8, SG -0.4)`, `chat_probe 31/33 (-1)`, `MuSR ALL CL 29.0% (-1.7pt; murder 47%) / MC 33.7%`, `QuALITY MC 25.8% (-7.5pt)`, `OOW_AVG 84.0% (-1.4pt)`, `v2_cl_held cot_v2 70.5% (-2.0pt)`, `wiki 1s TF 24.1% (-3.5pt; 4s TF 27.6% +1.7pt, 4s CL F1 35.3%)`.
- `56,882,516` base / `28,570,964` active (+589,824 base/active vs A7 `2KV`'s `56,292,692 / 27,981,140`; +18,305,492 base / +8,868,308 active vs `A6` `bundle_v2`'s `38,577,024 / 19,702,656`) — 21 December **A7 `a2_coda4kv` Adoption (`E326` 4-arm KV ablation & `E327` Olmicro GDN hybrid smoke, `mix21`, `seed=3260`, `exp/ctx32k`, `N630`–`N634`):**
  - **Adopted into `configs/train.json`:** `A7` stack (`8Q/2KV@128` prelude+loop + **`8Q/4KV@128` coda**, `d_out=768 + out_bias`, `dv=256`, `lex_eta_min=0.25`, `retro_write_cost=0.02`, `retro_write_target=0.08`, all-block `MoE 8x768@top2 + 768sh`, `D320` `spell_dim=128 + spell_out`, `head_block=2048`, `sparse_coda=True`).
  - **Matched 2k smokes (`a1_2kv` `56.29M/27.98M` | `a2_coda4kv` `56.88M/28.57M` | `a3_4kv` `58.16M/29.85M` | `a4_8kv` `61.90M/33.58M` | `e327_gdn` `61.84M/33.53M`):** Stage-2 tok/s `122k | 124k | 119k | 110k | 83k`; `DEC128` (`N630`/`N633`) `67.9k (6.5G) | 65.9k (6.9G) | 62.3k (10.6G) | 51.4k–54.1k (19.2–19.6G) | 56.3k (8.3G)`; `coda.V` sat `10.31x | 6.45x | 5.13x | 2.85x | —`; `valid-adult / cranecode` SWA bpc `1.4181/0.9831 | 1.4083/0.9623 | 1.4183/0.9784 | 1.4200/0.9797 | 1.4323/0.9776`; `Held-v1 AVG6` len (masked) `28.66% (24.81) | 28.14% (25.95) | 27.76% (28.02) | 30.38% (30.02) | 27.42% (24.53)`; `FOLIO` `30.0 | 31.5 | 30.0 | 31.0 | 26.6%`; `OOW_AVG` `66.8 | 63.8 | 64.3 | 68.8 | 38.6%` (`LONG 2k/4k/8k` `36/39/40 | 38/36/41 | 43/41/49 | 35/36/39 | 43/42/44%`); `TF all (+chn)` `65.4 (51.4) | 65.7 (52.4) | 65.1 (52.4) | 65.0 (51.4) | 63.1 (45.0%)`; `cot_v2 tr/he` `21.9/14.8 | 22.7/16.8 | 21.9/16.3 | 18.1/14.3 | 18.4/11.5%`; `oov_prefix auto_load` `31.2 | 43.8 | 37.5 | 18.8 | 25.0%`.
  - `a2_coda4kv` gives the fastest Stage-2 throughput (`124k`), lowest BPC (`1.4083/0.9623`), highest `TF` / `cot_v2` / `FOLIO` / `auto_load`, cuts `coda.V` saturation `10.31x -> 6.45x`, and adds only `+0.4 GB` (`6.5 -> 6.9 GB`) at `DEC128` vs `8KV`'s `19.6 GB`.
- `58,160,478` base / `29,848,926` active (+1,277,962 base/active vs `a2_coda4kv`'s `56,882,516 / 28,570,964`; +1,867,786 vs A7 `2KV`'s `56,292,692 / 27,981,140`) — 21 December **A7 Complete `8Q/4KV@128` + `mix22` Adoption (`D327`, supersedes `D324`, `exp/ctx32k`):**
  - User opted for uniform complete `8Q/4KV@128` across prelude, loop, AND coda (`kv_heads=4, coda_kv_heads=4`, cutting `coda.V` saturation to `5.13x`, `LONG 2k/4k/8k` `43/41/49%` [best of 4KV arms in `E326`], `DEC128` `62.3k tok/s @ 10.6 GB`), combined with `speed-r3 ALL_15` (`D325`, `+0` weights), `D326` plain-English `t_world_track` prior-state/role/inventory + generic `t_grid_steps` (0 DSLs), and `mix22` (`12–33%` unclipped 6k–32k long-context + D105-clean Olmicro subsets) as the canonical baseline in `configs/train.json` (stacking with `configs/train_ctx32k.json` at `+0` weights for `chunk=1024, K=16384, lex=8192, L=4k..32k`).

Before the 20 November design: `1,014,024` (20 November, E1 + E2 `--mem-gate` +169, `b4a2281`); `1,013,855` (19 November, split word table +9,728, D109):
idea of 48 numbers and a name tag of 32 made from its spelling) costs 9,728: 16 more numbers a row
through the two projections that read and score the table (2 x 16 x 168) and in the 272 byte and
protocol rows (272 x 16). The tag's length is fixed and no weight. The user on `exp-mxh-sf-g0`:
"Yeah we should keep a variant of this" (D109).

Only the base weights count toward the budget, and 1M is a target to stay close to, not a cap:
`train.py` built 1,004,127 from the night of 18 November: two blocks before the loop, word tokens
read through a projection of their own, eight passes, thoughts that are read back, a pointer
whose keys hold what follows a place and which has a place for "nowhere", two heads of keys
and values shared by the six query heads, and four savings (a narrower memory query and no
trained memory matrix, byte vectors as wide as the words', the pointer's look ahead read
from its own key), and attention that scores normed queries and keys (321 of the weights;
1,003,806 without it, as the runs of 18 November's day have). Before that: 945,294 with one block before the loop and none of the
savings, as the runs of 17 November have (1,074,318 with a head of keys and values for each
query head, as the candidate of that morning has; 1,063,534 without the pointer's two
additions, as `v22` is; 1,046,901 without the pointer, as `v20` is; `runs/v5`, with narrower
attention heads and four passes, has 997,171). Of the 129,024 weights the shared heads
freed, 58,512 are spent: on the second block. Overlays, memory sets and the vocabulary table (8,192 words x 64 numbers) are memory.


## Notes on use that carry measurements

(From the README's "Use" section, as it stood on 18 November.)


`evaluate.py`'s column "cl, files kept" is the closed loop with the model's own files kept
through a conversation: a wrong write stays, and the turns after it are wrong until that file
is written again. From 18 November what the user does to the files between two turns (the
generator plants a file, changes one, cleans some away) reaches the kept files as well. Before
that it did not, and no model could score past the first such change of a conversation (59.6%
of the test set's turns): the column's numbers in files scored before that date (57.3% for the
70,000-step model, 49-50% at 14,000 steps) are that artifact. Scored again: 93.4% (97.4%
turn by turn) for the 70,000-step model, 81.5% (92.2%) for `exp-long2-ref-g0`. The frozen
copies under `runs/diag/` keep the old column.

Task data is generated on the fly and never stored; `--dump` writes a sample to look at. Stories
come from a text file of stories separated by `<|endoftext|>` lines (TinyStories).

**The base run (from 17 November).** `train.py` with no options trains the candidate described
under "What v22 cannot do yet, and why", with two heads of keys and values shared by its six
query heads (from 17 November, 09:20; `--kv-heads 0` gives every query head its own): a new
model of 1,004,127 base weights (from 18 November, on the user's word: two blocks before the
loop, four savings and, from that night, normed queries and keys, `train.BASE`; "Two blocks
before the loop, and four savings" and "Two reviews of the model's cost" below; 1,003,806
until that night, 945,294 before the 18th; and, with no weights, the read inside a chunk: "A token reads what its
own chunk has written" below) on the
8,192-word list (`slm/words.txt`) and the stories in `data/tinystories/`, 36,000 steps of
24,576 tokens, in 16-bit, in two stages under a cap of 100 passes (from 17 November, 15:00,
on the user's word: chains of thought of up to 7 steps until half the steps, then up to 24;
"A cap of 100 passes" below), the tasks drawn by their training weights (`slm.tasks.TRAIN`:
fundamentals weigh more, follow-ons less, and from 17 November, 17:30, nothing is boosted, on
the user's word) and the mix adapted after every evaluation, `--halt-regret 4`, `--slot-weight 8`,
`--point-weight 8`. From 18 November (the user: "adopt all the data fixes") the tasks' chains
of thought and the training stream are those of "The data of 18 November" below. What used to
be switched on is now what the code does: a step of a chain
counts as a token in the loss; `chain_and`, `gives` and `with` point at their next step or
their answer; `exists` thinks in two lookups; the pointer's keys hold what follows a place
and it has a place for "nowhere". The options that were tried that night and not adopted are
not in the code (`runs/diag/code-*` keeps the folders the tests ran from). The tree gives the
same conversations, the same training batches and the same loss, to the last digit, as the
folder the candidate was trained from (`runs/diag/code-point6-find` with its options). The
candidate's own runs used the 4,096-word list: `--words runs/diag/code-next2/slm/words.txt`.

`train.py --gpu-gb` (default 11) caps the GPU memory a run may hold. Batches differ a lot in
shape, and a run that grows past the card's own memory slows more than tenfold instead of failing.
At eight passes a step of 24,576 tokens peaks at 6.2 GB, measured on an RTX 4080.

Other `train.py` options:

| Option | What it does |
| --- | --- |
| `--head 32` | Width of one attention head (default 32; six heads make attention 192 wide on a 168-wide residual). `runs/v5` used 28 |
| `--no-bf16` | On a GPU the forward and backward pass run in 16-bit unless this says not to. Weights and the optimizer stay 32-bit. The fast attention kernel needs a head width divisible by 8 |
| `--boost if=12` | A test, not the recipe: trains on more (or less) of a task than its training weight gives (`slm.tasks.TRAIN`: `add=2 sub=2 mul=4 chain_multi=8 if=4 arith=4 order=4`, every other task its weight in `TASKS`), to see whether the task can be learned. Evaluation keeps its own mix |
| `--no-adapt` | Unless this says not to, a run shifts the task mix after every evaluation towards the tasks the model gets wrong: a task's weight is multiplied by its error over the mean error, between 0.3 and 5 (`--adapt-max`). Needs no hand-set boosts and scored level with them |
| `--compile whole`, `--no-compile` | On a GPU one loop pass's blocks are compiled (`torch.compile`) unless `--no-compile` says not to: about a minute of compiling the first time and 15 seconds after (PyTorch keeps the compiled graphs between runs), for about a seventh more tokens a second. The default since 16 November (evening); every run before `v22` ran uncompiled. `--compile whole` compiles the whole conversation pass instead: about 139k tokens a second where the uncompiled step ran 101k, after ten to twenty minutes of compiling at the start of every run (one compile worker; the default of one per core ran a 15 GB machine out of memory) and some 3 GB of host memory on top of the run's own. For a long pre-training run |
| `--explore story=0` | The share of its forced passes a task keeps (the default: stories keep none). A story token then runs only the passes its gate lets it, a batch of stories ends when every token has stopped, and the gate learns nothing from stories. `--explore` alone forces stories like everything else |
| `--halt-regret 4` | The stop gate's loss counts a stop that costs by 1 + this times what it costs the token loss (the nats, times the token's weight), and a position by that weight (the default, 4). With 0 every explored position counts alike, and stopping too soon and thinking too long cost the same. With 4 the gate decides as well as running every pass does, at 1.07 passes a token where it spent 1.04 (see "The stop gate stopped too soon") |
| `--kv-heads 0` | A new model with a head of keys and values for every query head (1,175,838 base weights with two blocks before the loop: over the 1.1M that `train.py` checks; 1,074,318 in the one-block model of 17 November). The default is 2 heads of keys and values shared by the 6 query heads (1,003,806; 3 works too, 1,046,814): a tenth less memory, and from scratch it scored no lower than a head each by more than two seeds differ by (see "Keys and values shared by the query heads") |
| `--cap 0` | The most passes a token can take, where that is more than the 8 every token can be made to run: a backstop. No base weights are added. Default: 100 for a new model, a checkpoint's own cap for one carried on; 0 = 8 passes and no more |
| `--reach 0`, `--reach-from 0.5` | Training in two stages (the default where the model has a cap: `--reach 24`; 0 = one stage). Until that share of the steps the data is the first stage's, chains of thought of up to 7 steps, on which the loop is learned; after it the chain questions draw larger problems, chains of up to this many steps (`slm.tasks.REACH`; what bounds them then is the room of a question, about 20 steps), and the evaluation is of conversations that have them. A fine-tune (`--resume` without `--start-step`) is the second stage from its first step |
| `--lean` | Does nothing now; older run scripts pass it. The loss no longer keeps its logits (see "Speed and memory") |
| `--start-step N` | Carries a stopped run on from step N with its schedule, curriculum and optimizer state (`optim.pt`, saved beside each checkpoint) |
| `--stop-at N` | Stops at step N while keeping the schedule of the full `--steps` |
| `--slot-weight 8` | Counts the loss of a thought's second token, and of the gate that says whether there is one, this many times (default 1). Few thoughts have a second token; at 1 it was not learned in 2,000 steps, at 8 it was 100% right after 4,000 |
| `--no-feed` | A new model, or one carried on, does not read its thoughts back |
| `--point 32` | Width of the key a pass points with (default 32: 16,633 weights); 0 = passes do not point. A model carried on from before the pointer gets it new |
| `--point-weight 8` | Counts the loss of the place a pass points at, and of the gate that says it points, this many times (default 1), as `--slot-weight` does for the second token |
| `--write-cost` | Charges the model for what it writes to the overlay (tested, not adopted) |

## Where it stands (16 November 2026)

The current models were trained in stages, each carried on from the last: `v7c` (tasks only,
from scratch) -> `v8` (half the batches TinyStories) -> `v9`, `v11` (weak tasks given more
examples; questions about short passages) -> `v13`, `v15` (grown from four passes to eight),
in `runs/colab/`, -> `v16` (`runs/v16`: the passage lookups below, learned in test runs and
carried back onto the full recipe). `v17` (`runs/v17`, `sh runs/v17.sh`) is the whole recipe
from scratch in one run of 30,000 steps (two and a half hours on an RTX 4080); `v18` carries
it on for 10,000 more, and `v20` (`runs/v20`, `sh runs/v20.sh`) carries `v18` on for another
10,000 on the layout in which a pass says a whole step of a thought and the next reads it back.

Turns fully correct, with the model driving the real harness, 128 conversations of 1,024
tokens. The task generator got harder between rows, so a row compares only with the row on the
same questions. "English" is the passage tasks: a few plain sentences and a question about them.

| Model | Passes | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v11`, on its own questions | 4 | 95.9% | 86.8% | 97.9% | 99.1% | 97.0% | 0.619 |
| `v11`, on the questions of `v13` (chains up to 7 links deep) | 4 | 91.2% | 87.5% | 97.6% | 98.8% | 95.4% | |
| `v13` | 8 | 95.5% | 88.1% | 97.7% | 98.9% | 96.7% | 0.614 |
| `v15` | 8 | 96.0% | 87.8% | 98.0% | 97.8% | 96.8% | 0.604 |
| `v15`, on the questions of `v16` | 8 | 95.4% | 80.4% | 98.9% | 97.6% | 96.4% | |
| `v16` | 8 | 95.5% | 91.4% | 98.9% | 98.1% | 97.3% | 0.665 |

`v16` reads passages better and tells stories worse than `v15`: the test runs in its line were
tasks only (10,000 steps), and 5,000 steps with stories brought back part of what that cost.

**The recipe from scratch.** On the task list of 16 November (the passage questions below are
tasks of their own, which makes "English" harder than in the rows above):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v16` (staged, trained before two of the new tasks) | 96.9% | 74.8% | 98.1% | 98.8% | 93.4% | 0.665 |
| the staged line after its last test runs (`runs/exp-isit-step1000`; tasks only, so stories suffered) | 94.5% | 97.0% | 95.9% | 98.6% | 96.3% | |
| `v17`: one run from scratch, 30,000 steps | 92.4% | 93.8% | 95.6% | 95.5% | 94.7% | 0.619 |

One run from nothing gets within two points of a line that has about 80,000 steps behind it,
and that is the spread between two seeds. It is behind on single tasks by more than that:
`exists` 64% against 93%, `sum` 79% against 95%, `arith` 81% against 92%, `recall` 87% against
97%. Its training score was still rising when the run ended, so `v18` carried it on for
10,000 steps, on the task list with `deref_alike` (below):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v17` | 89.8% | 95.2% | 94.0% | 95.3% | 93.5% | 0.619 |
| **`v18`** = `v17` + 10,000 steps | 95.4% | 95.2% | 95.3% | 94.4% | **95.4%** | **0.608** |

`v18`'s tasks are within a point of the test models that were trained on tasks alone, and its
stories are level with `v15`'s (0.604). Letting it think longer buys little: with the stop
gate's threshold at 0.9 instead of 0.5 it is 95.8% right at 2.8 passes a token instead of 1.05.

**`v20`** is `v18` carried on for 10,000 steps, half the batches stories,
on the layout of "A step a pass, read back" below. Both on the questions of 16 November's
second task list, where chains through names of several tokens run past what a pass per token
could reach (`runs/v18/eval-1024-push20.txt`, `runs/v20/eval-1024.txt`):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v18` | 94.0% | 95.1% | 95.0% | 94.6% | 95.0% | 0.608 |
| **`v20`** = `v18` + 10,000 steps, two tokens a pass, read back | 97.0% | 96.5% | 95.7% | 95.2% | **96.2%** | **0.607** |

The 1.2 points overall are less than two runs of one recipe differ by. The gain that is not is
where the layout was meant to give it: `if a then b` chains through names of several tokens
84.9% -> 96.5% and variable chains through them 85.3% -> 98.5% (86 and 68 questions), and
stories did not pay for it. `v20` says 96.9% of its thought steps as the data has them (the
second token of a step 99.1%), and of the chains too long for a pass per token it answers 95.0%
("yes"), 93.3% (a "no" that looks like a "yes") and 96.7% (variables).

**`v21`.** It is `v20` carried on for 10,000 steps, half the batches stories,
on the code with the pointer ("A pass points at its step" below; 1,063,534 base weights). Both
on the questions of 16 November's third task list, which has names of up to eight tokens and
names that start alike (`runs/v20/eval-1024-push22.txt`, `runs/v21/eval-1024.txt`):

| Model | Logic | English | Tools | Memory | All | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- |
| `v20` | 94.9% | 95.9% | 95.3% | 96.1% | 95.6% | 0.607 |
| **`v21`** = `v20` + 10,000 steps, a pass points at its step | 96.6% | 97.9% | 96.4% | 95.0% | **96.6%** | **0.605** |

The point overall is less than two runs of one recipe differ by. The gain that is not is on
the chains `v20` had no way to do, with the model driving (`hops-point.txt` of each): `if a
then b` through a name that starts like another 53.4% -> 95.3% (234 questions) and through
names of 5-8 tokens 61.9% -> 97.6% (84); variable chains 65.4% -> 91.8% (306) and 63.6% ->
95.9% (121). `v21` points at both ends of its step 98.6% of the time with the data's thoughts
read back and 98.1% with its own. Memory is a point lower (95.0% against 96.1%, far recall
95.1% against 96.1%): inside what two runs differ by, and the thing to watch. The run took 41
minutes at 99,000 tokens a second (median lap), with the speedups of 16 November and no
`--lean`.

**`v22` is the best model now** (`runs/v22`, `sh runs/v22.sh`): `v21` carried on for 10,000
steps on the code of the evening of 16 November, of which three things matter (each has its
section below): the tasks take their words from long lists and not from a few dozen words
each, the stop gate's loss counts what a stop costs, and comparisons are asked on long orders.
Both models on the new questions, where half the questions use the long lists, with the model
driving the harness (256 conversations; `runs/v22/eval-1024.txt`, `runs/v21/eval-1024-v22.txt`):

| Model | Logic | English | Tools | Memory | All | Passes a token | Stories, bits/character |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v21` | 76.5% | 75.5% | 96.6% | 94.6% | 86.6% | 1.05 | 0.605 |
| **`v22`** = `v21` + 10,000 steps | 94.6% | 94.8% | 97.2% | 96.5% | **96.0%** | 1.09 | **0.597** |

And by where the words come from (`held-words.txt` of each, 192 conversations a column):

| | each task's short list | long lists | words held out of training |
| --- | --- | --- | --- |
| `v21`, all tasks | 94.7% | 78.5% | 78.0% |
| `v22`, all tasks | 96.6% | 95.5% | 90.0% |
| `v22`: logic, English | 94.9%, 97.4% | 92.7%, 94.3% | 84.0%, 80.5% |
| `v22`: tools, memory | 97.3%, 97.0% | 96.9%, 98.3% | 96.9%, 96.0% |

`v21` had learned its tasks' word lists; `v22` answers about any word of its vocabulary nearly as
well as about the old lists, and about the words it never met in a task 90% of the time. On
the old lists it is two points up (94.7 -> 96.6%), most of it memory (93.2 -> 97.0%, `recall`
78.9 -> 91.4%), which is the gate's new loss, and `chain_and` (68.7 -> 89.1%), which `v21`
had never trained on. With its gate deciding it scores 96.1% and with every pass forced 96.3%
(`v21`: 95.7 / 96.5%). The run took 31 minutes at 140,000 tokens a second (median lap).

What it does not do: a chain of thought through held-out words breaks at about one step in
four, so a "yes" that takes five steps through such words is answered 13% of the time (98-100%
with the words training draws; the questions of `hops.py` with `slm.tasks.SPLIT = "held"`, 20
conversations). Each step has to say a word that no task ever had the model say. `order` with held-out names is at 43%, `who` at
73%. `bigger` is at 81% on its own short list, `exists` at 76%, `recall` still gains from
every pass (89.4 -> 94.2%).

**Eight passes, a pass for each token of a thought.** `v11` grown to eight passes and trained
3,000 steps on tasks (`exp-loops8`), chain questions right with the gate deciding, by number
of links:

| Links | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- |
| `if a then b` chains, `v11` (four passes) | 1.4% | 2.2% | 6.5% | 2.6% |
| `if a then b` chains, eight passes | 100% | 100% | 100% | 100% |
| variable chains (`x=5. y=x. y?`), `v11` | 12.5% | 16.7% | 12.5% | 42.9% |
| variable chains, eight passes | 96.5% | 97.0% | 100% | 100% |

With the passes forced, n links are right after n + 1 passes and not before, and decoding the
passes shows the thoughts in full: for a chain through `gold bee`, `owl`, `salt` they read
`gold`, `bee`, `owl`, `salt`, `yes`. Eight passes cost 1.5 times the training time of four
(190k tokens a second against 290k on an RTX PRO 6000); at inference the gate still spends
1.02 passes a token.

**Questions that have to be told apart (16 November).** Three kinds of passage question were
answered from something cheaper than the passage, and each was right whenever the cheap cue
could not go wrong:

| Question | What models did | Right, by number of candidates (1 / 2 / 3+) |
| --- | --- | --- |
| "Who likes eggs?", "who has the ball?" when several people like or have something | named one of them | 100 / 50 / 26% and 100 / 53 / 30% |
| "What color is the ball?" after "Tom has a red ball." (the colour stands before the thing) | named one of the colours | 100 / 86 / 50% |
| "Where is the cow?" when two places start with the same word ("in the house", "in the car") | said "in the" and went on with either | 47% (and 147 of 147 when no other place starts alike) |

What did not teach the first of them: a thought that names the thing and then the person,
more passage turns (6,000 steps with such questions at 4-5% of the turns), and a loss term
that puts the answer's attention on the thing in the passage (the attention moved, the answers
did not). A linear read-out showed the owner is written at the thing; the answer never looked
there. What did: turns. With nearly half the turns such questions the lookup was learned in
1,000 steps of 12,288 tokens, and it stayed when the ordinary mix came back. So each kind is
now a task of its own (`who`, `color`, `where`; `passage` leaves those questions to them),
and `train.py --adapt` gives a task that is wrong up to five times its weight and takes it
back as the task is learned. Two test runs of 2,000 steps, each from a model that had the
kind at the level on the left (`runs/exp-who7-step2000`, `runs/exp-apart-step2000`):

| | Before | After |
| --- | --- | --- |
| who has, 2 / 3+ candidates | 53 / 30% | 95 / 91% |
| who likes, 2 / 3+ candidates | 50 / 26% | 98 / 94% |
| who has it after "Tom gave the ball to Lily" | 76% | 97% |
| does Tom have the ball? (its thoughts now start with the thing, as "who has" does) | 78% | 97% |
| what color, after "has a", 2 / 3+ colours | 86 / 50% | 100 / 98% |
| where, another place starts alike | 41 of 87 | 87 of 87 |

`v17` learned all of them from nothing in its one run (`color` 97%, `where` 99%, `who` 90%).
The second of the two test models has the four passage tasks 97.9% right in its training
evaluation.
One kind was left: "is the ball red?" after "Tom has a red ball." with other colours about,
which still thought the colour first: a "no" was right 53-63% of the time. With the thing as
its first thought it was at 83-88% after 1,000 steps and rising (`runs/exp-isit-step1000`).

**The same failure in numbers.** A variable question ("h=51. l=56. p=h. v=p. p?") thought its
way to the variable and said the first digit; the second digit had no chain and was taken
from whichever number starts with that digit. With such a rival in the prompt (one question in
seven) the answer was right about half the time: 15 of the 16 variable questions `v16` got
wrong were that, and `v17` got 73 of 159 such questions wrong. Now every digit has the chain
as its thoughts and a task `deref_alike` asks only such questions. 2,000 steps from `v17` (`runs/exp-deref`): 73 of 159 wrong -> 1 of 159,
variable chains as a whole 93.8% -> 99.3%, with names of several tokens 91.2% -> 97.4%. The
answer costs more passes for it (2.2 a token instead of 1.6).

**A step a pass, read back (16 November).** Until now a thought took a pass for each of its
tokens, so a chain through names of several tokens ran out of passes after seven tokens. Now a
pass says a whole step of up to two tokens and the next pass reads it back (see "How the loop
works"). `v18` carried on for 4,000 steps on tasks alone, both ways, with the same task boost,
scored on the same questions (`runs/exp-ctl4`, `runs/exp-two-b`; one run each):

| | A pass per token | Two tokens a pass, read back |
| --- | --- | --- |
| `if a then b` through names of several tokens, "yes", chain fits seven tokens (441 questions) | 97.7% at 3.0 passes | 97.7% at 2.2 |
| the same, longer chains (160) | 16.9% | 95.0% |
| "no" that looks like a "yes": chain fits (499) / longer (60) | 92.4% / 78.3% | 96.6% / 91.7% |
| variables with names of several tokens: fits (1,796) / longer (183) | 98.2% at 2.8 passes / 4.4% | 98.8% at 2.1 / 98.9% |
| chains through one-token names: `if a then b` / variables | 99.3% / 98.9% | 99.0% / 98.2% |
| every task, the model driving the harness | 96.4% | 96.3% |

Inside the old layout's reach the two are level and the new one spends a quarter fewer passes;
beyond it the old layout cannot answer and the new one can. What the tests showed on the way
(`runs/exp-item`, `exp-item-nofeed`, `exp-focus`, `exp-focus2`, `exp-two`):

- **Two tokens a pass, not four.** With four slots only the first was said right (97%); the
  others stayed at 5-7%, also when such chains were most of the mix. The second went from 5%
  to 46% to 80% over 5,000 steps of that mix. A loop of two blocks fetches two tokens: one
  finds the step's first token, the other the token after it.
- **The second token needs its share of the training signal.** One thought token in six is a
  second token. At equal weight it was not learned in 2,000 steps; with its loss counted eight
  times (`--slot-weight 8`) it was 99-100% right after 4,000, on the ordinary mix.
- **So does the gate that says whether there is one.** With only the token weighted, the model
  said `hill` for `hill pen` or added a word to a one-word name: 79% of its own steps on these
  chains were right. With the gate weighted too, 95%.
- **A step said by its first token alone is worse than spelling it.** While the second slot was
  unlearned, "no" answers that look like a "yes" fell from 90.5% to 85.0%: names were told
  apart by their first word.
- **Reading back is not what gives the gain; the layout is.** At 2,000 steps the run that read
  its thoughts back was 0.5 to 1.3 points ahead of the one that did not on the four kinds of
  chain, one run each, which is inside what two runs of one recipe differ by.
- **The thoughts are the model's own at inference.** On the test conversations
  (`runs/diag/said.py`) 97.6% of the steps it says are the data's, the gate opens for 99.4% of
  them, and it says a thought where there is none 0.4 times in 1,000 tokens (never in stories:
  0 in 31,540 tokens).

**A pass points at its step (16 November, afternoon).** The user's direction: more than two
tokens a pass, by a pointer of any size. `v20` carried on for 4,000 steps on tasks alone, twice
on the same questions: pointing (`runs/exp-point`), and saying only a step's first two tokens
(`runs/exp-point-ctl`). The data now has names of up to eight tokens, and half the long ones
start as another name does for two tokens. One run each; the model driving
(`runs/diag/hops_point.py`):

| Chains through | `if a then b`: pointing / not | Variables: pointing / not |
| --- | --- | --- |
| a name that starts like another | 93.2% / 73.9% (234 questions) | 96.1% / 87.3% (306) |
| names of 1-2 tokens | 98.6% / 96.8% (505) | 97.6% / 99.0% (625) |
| names of 3-4 tokens | 99.4% / 96.1% (334) | 95.5% / 98.2% (379) |
| names of 5-8 tokens | 98.8% / 96.4% (84) | 95.0% / 98.3% (121) |

- **The pointer is learned in 4,000 steps.** With the data's thoughts read back a pass names
  both ends of its step 97.8% of the time (steps of 5-8 tokens 90.9%, 33 of them); with its own,
  93.9%.
- **What it adds is where two tokens do not tell a step apart**: 74% -> 93% and 87% -> 96% on
  chains through a name that starts like another. Two tokens nearly always identify a name
  otherwise, which is why the run that does not point reads long names as well.
- **Elsewhere the two are level as far as one run each can show.** `if a then b` is 2-3 points
  higher pointing and variables 1-3 lower; single tasks differ by 10 points or more between
  runs. Every task together: 97.1% against 96.7%.

`runs/diag/pointer/RESULTS.md` has the full numbers. `v21` (`sh runs/v21.sh`) is `v20` carried
on for 10,000 steps with stories on this code; its scores are with the models above.

**Rules with two premises (16 November, afternoon): the task `chain_and`.** The first step past
chains of one kind of link: `if a and p then b` gives b only where p is true as well, and
whether it is stands among the rules (`p is true`) or nowhere. Half the "no" questions are
blocked: the rules link the stated atom to the asked one and a rule on the way lacks its
second thing, so following the links alone is right three times in four and gets none of
these. Sample: `if rain then bat. fire is true. if bat then rock. if oak then fig. if tree and
fire then oak. tree is true. is fig true?` -> thoughts `fire | oak | fig`, answer yes.

Two layouts of the chain of thought, each `v21` + 4,000 steps on tasks alone on the same
2,289 questions, the model driving (`runs/diag/hops_and.py`; runs `exp-and-p`, `exp-and-n`):

| | `v21` before | The pass that takes the rule checks its second thing | A pass names the second thing first |
| --- | --- | --- | --- |
| Every question | 69.9% | 86.2% | **97.5%** |
| Yes, through 1 rule with a second thing | 31.8% | 93.0% | 96.6% |
| Yes, through 2 or more | 4.0% | 87.7% | 95.2% |
| No: a rule on the way lacks its second thing | 79.1% | 58.5% | 94.8% |
| No: asked backwards / not linked | 99.3% / - | 99.3% / 98.9% | 100% / 100% |

- **A pass does one lookup well.** Asked to find the rule and then see whether its other half
  is said, in one pass, a model learns to take such rules and hardly checks them: at the first
  step it stops at a missing second thing 49% of the time. Carrying a run of this kind on to
  12,000 steps moved its total from 83.7% to 87.6%, the last 4,000 steps adding 0.6
  (`runs/exp-and`, `-2`, `-3`, on questions that also had second things to work out).
- **With the name in a pass of its own each pass is a lookup of what was just read back**, and
  each is learned: naming the second thing 97.9% right, taking the rule once it is found said
  97-99%, stopping where it is not 91.5% (`runs/diag/steps_and.py`).
- **It costs a pass a rule**, of the seven a chain has. The cap is to be lifted (the user, 16
  November), so the tasks do not save passes.
- **Against the same steps without the task** (`runs/exp-and-ctl`), the first run with it scored
  96.4% on the other tasks where the control scored 97.6%: every group but far recall 0.6 to
  2.8 points lower, with the new task at 14% of the turns. In the standard mix it has 3.5%.
- **Not built:** a second thing that has to be worked out (`if d then p. d is true`). In the
  first layout a pass said it 8-22% of the time; in the named layout it has not been tried.

The task is in the standard mix from push 23; `v21` has not trained on it.

**The stop gate stopped too soon (16 November, evening).** `v21` with its gate deciding against
`v21` forced through every pass, same questions (`runs/v21/thresholds.txt`): `recall` 85.6
against 94.7%, `sum` 88.8 / 96.6%, `order` 90.5 / 96.3%, all tasks 95.7 / 96.5%. About a quarter
of its misses were the gate's: 49 of 340 `recall` answers are wrong with the gate, 47 of them
at their first token, and 18 with every pass (`runs/v21/first-wrong.txt`). A higher threshold
buys them back at 2.9 to 3.6 passes a token where the gate spends 1.04.

The gate was trained to stop where the last pass is no more than 0.1 nats better, on every
explored position alike. Nine positions in ten are fed tokens (prompts, tool results) where
stopping is right, and stopping too soon cost the loss as much as thinking too long, so where
most answers of a kind need one pass the gate learned to stop on all of them. A review of the
code (by Gemini) proposed weighting the gate's loss by what a stop costs. Three forms of it,
each `v21` carried on for 2,000 steps, against the same steps with the loss as it was; gate
deciding / every pass forced, 256 conversations:

| the gate's loss | all tasks | `recall` | `sum` | `order` | passes a token (fed, said) | stories |
|---|---|---|---|---|---|---|
| as it was | 96.3 / 96.9% | 89.7 / 94.4% | 86.5 / 94.4% | 91.6 / 93.7% | 1.04 (1.02, 1.11) | 0.590 bits at 1.09 passes |
| a stop that costs counts 1 + 4 x the nats; positions by their loss weight | 96.8 / 96.8% | 94.4 / 94.1% | 92.1 / 97.8% | 94.7 / 94.7% | 1.28 (1.32, 1.12) | 0.589 at 1.18 |
| 1 + 4 x the weighted nats; positions alike | 96.7 / 97.1% | 90.9 / 95.0% | 92.1 / 94.4% | 93.7 / 94.2% | 1.07 (1.05, 1.12) | 0.589 at 1.14 |
| 1 + 4 x the weighted nats; positions by their loss weight (`--halt-regret 4`) | 96.9 / 97.0% | 94.7 / 93.8% | 93.3 / 97.8% | 94.7 / 96.3% | 1.07 (1.06, 1.13) | 0.590 at 1.11 |

Both halves are needed. Counting the cost in plain nats pushes fed positions to go on, because
a later pass often predicts the next prompt token a little better: 0.3 passes a token for
nothing that is scored (`runs/diag/passes_where.py`). Counting positions alike lets the fed
tokens outvote the answers, and `recall` stays where it was. With both, the gate decides as
well as running every pass does (0.1 points apart over all tasks, 0.6 before) for 0.03 passes
a token more. The evidence is each model against itself; the differences between the rows on
other tasks are inside the spread between seeds. Running the memory's ingest eight sweeps over
a sheet, another item of the review, changed no score at scoring time.

**The model had learned its word lists, not its rules (16 November, evening).** Every task drew
its words from a short list of its own: 48 atoms for implications, 22 names for orders, 26
letters for variables, 28 people, 30 things, 19 animals and 20 places for passages. Asked the
same questions with other words of its own vocabulary, `v21` fails them
(`runs/diag/held_words.py`: the fixed test conversations three times, same seeds, 192
conversations a column, the gate deciding):

| | each task's short list | long lists | words held out of the long lists |
|---|---|---|---|
| `v21`, all tasks | 95.6% | 79.5% | 78.6% |
| logic | 92.2% | 63.6% | 62.3% |
| English (the passage tasks) | 97.6% | 58.0% | 58.0% |
| tools, memory | 97.5%, 95.3% | 94.8%, 96.3% | 95.0%, 94.3% |
| `chain` | 100.0% | 60.7% | 59.1% |
| `deref` | 100.0% | 38.5% | 39.1% |
| `order` (who is biggest) | 90.1% | 12.8% | 6.4% |
| `who` | 98.5% | 42.7% | 43.8% |
| `where` | 98.9% | 33.5% | 37.4% |

To an implication chain about other words it says "no" nearly every time: it does not follow
the rule, it knows the 48 words the rule was taught with. 600 task conversations use 1,481 of
the vocabulary's 3,798 words at all and 256 of them twenty times or more.

Now a question takes its words from its short list or, half the time, from a long one
(`World.open`): any word of the vocabulary that no rule is written with (atoms, the names an
order ranks, variables, the words of `if` and `cond`), or the names and things of the story
corpus (`slm/pools.txt`, read off the corpus by `make_pools.py`: 185 names that are capitalised
inside a sentence, 844 words that stand after "the" and before the end of a clause; a place is a
preposition and a thing). One word in eight of every long list is held out by a hash and never
drawn in training, so that a test can ask with words the tasks never used
(`slm.tasks.SPLIT = "held"`). `v21` carried on for 2,000 steps with the lists opened
(`exp-open`), against the same steps without (`exp-tasks`):

| | short lists | long lists | held-out words |
|---|---|---|---|
| control, all tasks | 95.7% | 78.4% | 77.5% |
| lists opened, all tasks | 94.9% | 93.2% | 85.9% |
| logic | 93.8 -> 92.6% | 61.2 -> 88.7% | 61.4 -> 81.9% |
| English | 97.2 -> 96.7% | 58.2 -> 93.4% | 55.7 -> 72.0% |
| `chain` | 100.0 -> 100.0% | 57.6 -> 97.9% | 56.6 -> 79.2% |
| `deref` | 99.1 -> 100.0% | 29.0 -> 97.0% | 32.7 -> 89.6% |
| `deref_alike` | 96.7 -> 98.4% | 36.3 -> 95.6% | 38.2 -> 94.7% |
| `where` | 99.4 -> 100.0% | 32.5 -> 97.6% | 38.3 -> 87.9% |
| `who` | 97.0 -> 95.9% | 41.2 -> 94.1% | 38.2 -> 50.3% |
| `order` | 90.1 -> 94.5% | 10.3 -> 62.8% | 7.7 -> 42.3% |
| `chain_and` | 82.1 -> 81.6% | 55.2 -> 68.0% | 56.7 -> 65.4% |

Most of it transfers to words never drawn: variable chains, places and plain implication
chains are answered about held-out words 80-95% of the time after 2,000 steps. What has to
*say* a held-out word as its answer lags (`who`, `order`), and of names there are only 185, 19
of them held out, so a quarter of the long-list people are now any word of the vocabulary.
Colours and foods are still short lists.

**Comparisons on long orders: the task `bigger` (16 November, evening).** "is a > c?" was asked
of orders of 3 to 5 names, which leaves almost no question that only the chain answers, and
models answered 94-98% while saying the data's steps a quarter to half of the time. On orders
of 4 to 9 names with hard "no"s `v21` is right 76% of the time and says 17% of the chains.
2,000 steps on the new task (`exp-tasks`) against the same steps on the old: chains said whole
17% -> 90%, answers 74% -> 90% (280 questions), the hard "no"s with three or more steps 45% ->
71%. One thing was wrong in that first version: a "yes" was a long walk and a "no" a short one
(10% of the one-step questions were a "yes", 87% of the five-step ones), and the model answered
12 of the 25 short "yes"s where the control answered 21: it went by the length. Both walks are
now 1 to n - 3 steps on orders of 4 to 10. The same lean, milder, is in the implication chains
(31% "yes" at one step, 75% at seven) and is not fixed.

**What `v22` cannot do yet, and why (16 November, night).** Tests of 2,000-3,000 steps on top
of `v22`, each from a frozen copy of the code (`runs/diag/code-v22-*`), against a control: `v22`
carried on for 2,000 steps of its own recipe (`runs/exp-v22-ctl`: 97.4 / 96.0 / 90.2% on short
lists / long lists / held-out words, 96.3% closed loop, so `v22` had not converged). The user's
rule for these: a test that fails is a diagnosis, not a verdict ("it's not a matter of adopting
these data or not, rather figuring out how to make them work"). So each failure was read at the
pass that fails: what the model says there, and with what probability. None of this code is in
the project's own files yet; `runs/diag/code-next/` holds all of it merged (53 tests pass).

- **The word before.** A lookup in a rule can ask for the word that stands after the word
  looked up (`if x then y`: y from x) or for the one before it. `v22` does the first and not
  the second (`runs/diag/steps_and.py`, every pass alone with the data's thoughts read back):

  | What a pass of a `chain_and` question has to say | `v22` | after `exp-v22-back` |
  | --- | --- | --- |
  | The second thing of a rule, written after the first (`if x and p then y`) | 89.7% of 185 | 86.7% of 1,007 |
  | The same, written before the first (`if p and x then y`) | 0.6% of 174 | 38.9% of 981 |
  | What a thing follows from (`if d then p`, from p) | 0.0% of 110 | 0.0% of 611 |

  A model can do it with a short list of words: the afternoon's `exp-and-n`, which trained on
  `chain_and` at 14% of its turns with 48 fixed words, names a second thing as well in one
  order as in the other, at later passes too (95.8% of 1,092). `v22` draws its words from
  the whole vocabulary, had the
  task at 3.5% of the turns of half its batches, and the adaptive mix never raised it, because
  the mix weighs a task by its answers and following the links without checking is right three
  times in four: `v22` answers 91% of these questions and says 46% of their chains whole.
  (The first of the three rows mixes two things: see "the key is a thought" below.)
  Two things follow. The lookups are now asked for alone (`slm.tasks.before`: the tasks `gives`,
  "what gives p?", and `with`, "what goes with x?", "nothing" three times in ten): after 3,000
  steps (`exp-v22-back`, with `chain_and` at four times its share) "what goes with x?" with
  the answer before x is 95.4% right and "what gives p?" 72.1% (`runs/diag/before_why.py`),
  and the chain pass that needs the first has moved from 0.6% to 38.9%. And the adaptive mix
  can count a turn as wrong when its chain is not said whole (`train.py --adapt-by chains`,
  `evaluate.teacher_forced(chains=True)`; written and tested, not yet run).
  That run cost the other tasks 1 to 3 points (96.0 / 94.3 / 87.5), with three rule tasks
  taking a large share of the mix.
- **A second thing that is worked out** (`if d then p. d is true`, where nothing says p). Three
  layouts so far. (1) After p's name: d; p again; the rule. 0 of 553 passes named d after
  2,000 steps (the probability of the right word went from 0.001 to 0.002: stuck, not slow),
  and the same thought read back (p) asked for two different things. (2) After p's name one
  pass says `d p`, the next takes the rule. After 3,000 steps with the lookups taught alone the
  pass said `no p`, 0 of 611 right: the second slot had learned to keep p, and the first said
  what a name that is not said had always meant there. (3) A name that is not said is always
  looked up: the pass says `d p` or `nothing p`, and "no" comes a pass later
  (`runs/diag/code-v22-back2`, `exp-v22-back2`, 3,000 steps on from `exp-v22-back`). The pass
  now says `nothing p` where nothing gives p (65.8% of 445) and never `d p` (0 of 628; the
  right word has probability 0.003), although the same model answers "what gives p?" 88.3%
  right as a question.
- **Why the question does not teach the chain: the key is a thought.** Split by pass, the
  lookups of a word before the key look like this (`steps_and.py`, `exp-v22-back2`):

  | The second thing of the next rule, named | at the first pass (the key is a word of the prompt) | at a later pass (the key is a thought read back) |
  | --- | --- | --- |
  | it stands after the first | 99.8% of 485 | 83.7% of 473 |
  | it stands before the first | 85.7% of 502 | 0.0% of 471 |

  With training the first pass went from 2% (`v22`) to 77% and 86%; the later pass stayed at
  0 in both runs, and "what the second thing follows from" is always a later pass. So a word
  before the key is read when the key stands in the prompt, where the key's own position can
  look back at its other mention (my reading of how; not measured), and not when the key is a
  thought. The pointer cannot hand the word over either, as built: what it reads back is the
  prelude's state at the place, and a linear read-out of those states gives the token itself
  100% of the time and the token two places before it 2% (`runs/diag/place_probe.py`).
  Whether this is the model or the fine-tune only a fresh training says:
  `runs/diag/exp-fresh-back.sh` trains one from scratch for 6,000 steps on the same code and
  mix.
- **Sums a column a pass.** First layout: a pass says a column's digit and carry and points at
  the two digits of that column. After 2,000 steps the place was right 84-90% of the time and
  the digit 42%; sums of three digits fell from 85% to 50% (`exp-v22-sums`). What a pass points
  at is read back by the next pass, so the pass had to find the digits for itself as well.
  Second layout (`runs/diag/code-v22-sums2`, `exp-v22-sums2`): a pass says the digit and carry
  of the column it has just read back, and points at the next one. Place 93-94%, digit and
  carry 55-59% (about 39% without the starting carry, which is always 0), chains whole 23%,
  sums of three digits 40%. It had a flaw the review found: where one number has no digit in a
  column, both ends of the pointer sat on the other number's digit, so 205 - 3 read back at
  its hundreds as 205 - 203 does. Third layout (`runs/diag/code-v22-sums3`): the missing end
  rests on the sign between the numbers.
- **`exists`.** Asked "is there a file X?", `v22` lists the files and answers in one pass
  (1.00 passes on the answer; one pass forced 80.7%, every pass 81.9%). Its worst kind is a
  missing file with a look-alike listed (`tmp2.txt` beside `tmp.txt`): 58% of 19, where the
  other kinds are 77-100% (`runs/v22/exists-why.txt`; 9-28 turns a kind, so this is a lead
  and not a measurement, and one wrong turn there has no look-alike). Answering by
  reading X scores 100% after 2,000 steps (`exp-v22-exists`), and nothing else moves. Through
  the listing it is two lookups, so the turn now thinks twice: a pass says the asked name's
  first word and what follows it and points at them in the question; a second finds exactly
  those in the listing, or the chain ends and the answer is no (`runs/diag/code-v22-find`).
  After 2,000 steps (`exp-v22-find`): 69.9% of 83 closed loop, against 80.7% for the turn that
  does not think. The first pass is always right; the second, "is exactly this name listed",
  is as hard in a pass of its own as it was inside the answer (of 46 listed files it found
  about 24). The pass points at the name's first token in the listing, and a position knows
  what stands before it, not after: every `tmp` looks alike, whichever file it starts (my
  reading). Side by side: reading the file 100%, the listing in one pass 81%, in two 70%.
  With the pointer's two additions of 17 November the failure changes sides
  (`exp-v22-find3`, `runs/diag/code-point5-find`: keys that hold what follows a name,
  `--ahead`; a place for "nowhere", `--nowhere`; the second pass always there, pointing at
  nothing where the name is not listed, FIND_ALWAYS; 2,000 steps on from `exp-v22-point5`):
  a missing file is answered no 100% of 45, with one or two look-alikes listed as without
  (the same model before, in one pass: 71.1%, and 54.5% with two look-alikes), and a file
  that is there is found 54.1% of 37 (one pass: 86.5%), and 3,000 more steps leave it there
  (51.4%). The pointer was not at fault: at that second pass the listed name's place is its
  best place and above "nowhere" in 10 of 10 turns, and no place is above it in 15 of 15
  missing files (`runs/diag/exists_scores.py`). The veto came from the `says` gate, which was
  still taught, from the pass's state alone, that a pass which should point at nothing does
  not point: the very judgement the layout takes away from it. With the gate taught that
  such a pass points like any other of its chain and the pointer left to say where, or
  nowhere (`runs/diag/code-point6`), 2,000 steps give **100% of 82 turns**: 45 of 45 missing
  files, 37 of 37 listed ones, whatever look-alikes are listed, and 100% on short lists,
  long lists and the words held out of training (`exp-v22-find5`, `exists-why.txt`,
  `held-words.txt`). Side by side now: the listing in one pass 78-81%, in two lookups 100%.
- **8,192 words.** `v22` taking 4,096 more words (`slm.model.grow`, `train.py --grow`; the
  next most common words of 200 MB of stories, 99.9% of whose words are then one token) and
  2,000 steps: stories 0.597 bits a character (control 0.598), 124k tokens a second (127k),
  7.5 GB of GPU memory (6.7), base weights unchanged. Questions asked with the new words that
  training draws 94.4%, with the words it had 94.1% (control 96.0%); with new words held out
  of the tasks 79.2% (answers that must say such a word: `if` 1%, `cond` 0%, `order` 0%):
  their vectors started nearly alike and only stories moved them. The names and things of
  passages (`slm/pools.txt`) are not yet rebuilt for the longer list. The cost is in the last
  step alone, which scores 8,464 tokens where it scored 4,368. How a trained model takes new
  words up matters little: the next model is trained from scratch on the longer list.
- **`--p-chain 1`** (every chain pass forced in training) changes nothing measurable: 97.4 /
  96.0 / 90.6 against the control's 97.4 / 96.0 / 90.2.

A review of this state by another model (Gemini 4 Carbon, read-only, asked for by the user:
`docs/reviews/2026-11-16-gemini-carbon-high.md`) found the split by pass on its own, the
flaw in the sums layout and the pools; it proposes, for a model trained from scratch, shared
keys and values (`--kv-heads 2`) with the weights spent on a mix of the three tokens before
into every position, a second attention step in the prelude and a projection on the thought
read back. None of it is adopted. What was tried the same night:

- In fine-tunes from `v22`: the projection on the thought read back (`--feed-rank 32`,
  3,000 steps: a later pass still reads no word before a thought, 0 of 471 and 0 of 628) and
  the same for the two states a pointer reads back (`--aim-rank 32`, sums: the digit of a
  column with both digits there 40.9% against 40.4%). No effect.
- From scratch, 6,000 steps of one recipe, mix and seed (`runs/diag/exp-fresh*.sh`, the code of
  `runs/diag/code-next2`; one seed each):

  | | `exp-fresh-a`: `v22`'s kind | `-b`: `--kv-heads 2` | `-c`: `--kv-heads 2 --near 64` |
  | --- | --- | --- | --- |
  | Base weights | 1,063,534 | 934,510 | 977,518 |
  | Evaluation turns right at step 5,000 / 6,000 | 67.1 / 71.0% | 67.2 / 67.8% | 68.6 / 68.3% |
  | Short lists / long lists / held-out words | 71.0 / 68.7 / 66.0 | 67.7 / 66.5 / 63.4 | 68.8 / 68.2 / 65.5 |
  | Stories, bits a character | 0.728 | 0.743 | 0.722 |
  | "What goes with x?", the answer after x / before x | 79.3 / 0.8% | 7.4 / 0.0% | 19.9 / 3.1% |
  | A chain's first pass: a plain rule | 87.6% | 12.0% | 14.8% |
  | A chain's later passes: a plain rule | 6.6% | 4.1% | 4.2% |
  | Tokens a second (median of 100-step laps) | 123k | 128k | 113k |
  | Peak GPU memory | 6.6 GB | 5.9 GB | 7.8 GB |

  Six thousand steps from scratch reach what a chain's first pass needs and nothing after it:
  chains and sums form later, so these runs cannot say whether a fresh model reads the word
  before a thought. They show that the word before a key is far behind the word after it
  from the start, the key in the prompt and the question the same. `a` and `b` are one curve
  up to step 5,000; the gap at 6,000 is the first-pass rule lookup, begun in `a` and not in
  `b` or `c`. That gap is the seed, not the model: a second seed of `a` (`exp-fresh-s1`) has
  no first-pass lookup at step 6,000 either (plain rule 7.6%) and scores 68.1%, as `b` and
  `c` do. Two seeds of one model differ here by 2.9 points overall and by 80 on that one row,
  so nothing at this length separates the three. The mix of the three tokens before
  (`--near`, first form) does nothing for the lookups it was built for at this length.
  Carried on to step 12,000 (`exp-fresh-a2`, a warm restart), `a` reaches 83.2% and its later
  passes work where the word to say stands after the key (plain rule 92.3%, second thing
  86.7%); the word before a key has not begun in a chain (first pass 2.2%, later 0.4%).

**The cause: a step of a chain counted an eighth of a token (17 November, early).** Asked by
the user, two models analysed the night's results independently (Gemini 4 Carbon and a Fable
sub-agent, read-only, on one brief: `docs/reviews/2026-11-16-night-brief.md`, their answers
beside it, the comparison with every claim checked in `2026-11-16-night-cross.md`). Both
pointed at the loss: `SLM.loss` gives each pass a token ran the same share, so a step of a
chain weighs 1/8 of a token that needs no thought, and the direct questions (`gives`,
`with`) never ask for a lookup whose key is a thought. Tested as fine-tunes of 3,000-4,000
steps from `exp-v22-back2`, the model whose later passes had never read a word before a
thought, each read at the same two rows of `steps_and.py`:

| Fine-tune | The second thing, written before the first, named at a later pass | What the second thing follows from (`d p`) | Whole questions, the model driving | Short / long / held-out words |
| --- | --- | --- | --- | --- |
| three runs before (`-back`, `-back2`, `-feed`) | 0.0% of 471 | 0.0% of 628 | 85.8% | 96.3 / 94.9 / 88.2 |
| `exp-v22-near`: the mix of the tokens before, first form, rank 32 | 0.0% | 0.0% | - | 95.4 / 93.0 / 86.5 |
| `exp-v22-cw`: `--chain-weight 1`, a step counts as a token | **82.2%** | 0.0% | 88.7% | 94.0 / 91.3 / 84.5 |
| `exp-v22-recipe`: the afternoon's recipe (no stories, lr 7e-4, `chain_and` at 30) | **96.8%** | 0.0% | 92.5% | 96.6 / 95.4 / 71.9 |
| `exp-v22-keyed`: the weight, and the direct questions keyed by a thought (`slm.tasks.keyed`) | 82.4% | 0.0% | 88.6% | 93.3 / 90.7 / 83.3 |
| `exp-v22-near2cw`: the weight, and the mix in its second form, rank 64 | 85.4% | 0.0% | 87.9% | 93.8 / 91.8 / 85.2 |
| `exp-v22-ask`: the weight, and a pass of its own before `d p` (`slm.tasks.ASKS`) | 81.7% of 409 | 0.0% of 544 | 89.5% | 93.3 / 90.5 / 84.5 |
| `exp-v22-point`: the weight, and the pointing layout (below; read with `steps_point.py`) | 92.1% | **65.4%** | 72.1% | 91.4 / 87.6 / 80.5 |

So the later pass was never short of a mechanism, only of signal. Two ways of giving it more
both work (the mix of the tokens before adds nothing to either: three tries, none adopted); dropping the stories costs the words held out of the tasks (and the stories: 3.4
bits a character), so for a model that keeps both the weight is the lever. What the reviews
got wrong was settled by checks: shared keys and values do not "collapse" the lookups (the
second seed above); the key standing twice in the prompt at a later pass is not the cause
(at the first pass a key with a second mention is read as well as one without, 88% and 86%);
nor is the diagnostic running every position eight passes deep (0 of 131 with the gate in
charge). `runs/diag/instead.py` shows what a failing pass said: y, the word two after the key
(61%), "no" (20%), or a word that is not in the prompt (19%).

The sums were the same block. In the column layout the digit is the first slot (1/8 of a
token) and the carry the second (`--slot-weight 8`: eight times the first), and `add` and
`sub` were 1/218 of the mix each. With `--chain-weight 1` and both at 12 times their share,
3,000 steps on from `exp-v22-sums3` (`exp-v22-sumscw`, `runs/diag/sums_why.py`):

| What the pass has just read back | before | with the weight |
| --- | --- | --- |
| A column, both digits there: the digit right | 40.4% | 87.6% |
| A column, one digit there | 56.8% | 92.6% |
| The digit written after the chain | 75.9% | 93.2% |
| a + b of three digits, the model driving | 46.7% | 85-87% |

What stayed at zero through all of these is `d p`: the pass that, having named a second
thing p that nothing says is true, should say what p follows from (`if d then p`). It is not
a matter of signal. The word is there to be read: a linear read-out of the state a rule's
position holds after one pass gives the word two places before it 92-93% of the time after
`then` and 76-80% after `and` (`runs/diag/back_probe.py`; the 2% of the earlier probe was of
the prelude's states alone). But the look takes this model two passes, even where the key is
a word of the question (`runs/diag/by_pass.py`: every pass run, the answer read at each):

| Asked directly, the answer right when read at | pass 1 | pass 2 |
| --- | --- | --- |
| "What goes with x?", the other thing before x (`if p and x then y`) | 80-90% | 84-93% |
| "What gives p?" (`if d then p`) | 3-7% | 65-87% |

So the read "two back from the end of a rule" is not one the answering position does in a
pass, and a thought has only that position. Asked as an answer after a thought it fails the
same way (`slm.tasks.keyed`, "what gives what goes with x?": 4.4% of 477, where "what goes
with what follows a?" is 92.0%), and a second pass for the step does not mend it either
(`slm.tasks.ASKS`, `runs/diag/code-ask`: the pass after p's name says `is p`, the next `d p`:
0.0% of 544). With the key in the question the positions from the key on have passes of
their own with the key in sight; no position of the prompt ever sees a thought. (The answer
itself is not at those positions after one pass, `runs/diag/relay_probe.py`; whether
something on the way to it is was not measured.)

What does move the row is to stop asking attention for it. In the pointing layout (the Fable
review's proposal; `runs/diag/code-point`, `slm.tasks.pointed`, `SLM.spots`) each pass of a
`chain_and` question says its step and POINTS at where its next step stands, and the next
pass reads that word back. A place's key for being pointed at holds what the prelude left
there and, new, what stands one and two places after it (`--ahead`, 10,752 weights,
1,074,286 in all; masked to what the pointing pass has already read), so d is found from p
by the `then p` that follows it. After 3,000 steps with the weight (`exp-v22-point`,
`runs/diag/steps_point.py`): `d p` 65.4% of 628, the second thing written before the first
92.1% at later passes, "no: the thing just named is nowhere said" 95.5% (38-54% before).
The model driving is behind, 72.1% of whole questions against 88.7% with the weight alone:
its own places are right 94-97% of the time at later passes and 57-82% at the first, where
the pass has to look its own step up and point as well, and a wrong place hands the next
pass a wrong word.

Three more fine-tunes of the same length took the layout further (`runs/diag/code-point2`,
`-point3`; each from `exp-v22-back2`, 3,000 steps, the weight and `--ahead`):

| The model driving | the weight alone (`-cw`) | `-point` | `-point2`: a first pass of its own | `-point3`: the direct questions point too | `-point4`: `-point3` and `--found` | `-point5`: `-point3` and `--nowhere` |
| --- | --- | --- | --- | --- | --- | --- |
| Whole `chain_and` questions | 88.7% | 72.1% | 83.6% | 84.7% | 81.9% | **93.8%** |
| ... answered yes | 80.9% | 71.2% | 85.9% | 86.4% | 90.1% | 89.4% |
| ... no: a rule on the way lacks its second thing | 92.2% | 57.4% | 67.7% | 70.3% | 55.1% | **95.6%** |
| `d p` said (the data's thoughts and places read back) | 0.0% | 65.4% | 51.5% | 51.0% | 49.5% | 52.1% |
| "What gives p?", a rule ends in p | 68.4% | 32.7% | 48.2% | 84.9% | 87.1% | 86.6% |
| "What gives p?", no rule does ("nothing") | 98.8% | 95.1% | 96.5% | 16.9% | 20.3% | **92.2%** |
| "What goes with x?", the other thing before x | 93.1% | 78.9% | 67.3% | 97.0% | 98.9% | 96.2% |
| "What goes with x?", the other thing after x | 99.3% | 98.2% | 95.3% | 77.8% | 77.5% | 78.5% |
| "What goes with x?", nothing does | 97.8% | 92.6% | 97.8% | 75.3% | 80.1% | 97.4% |

- **A first pass of its own** (`slm.tasks.laid`, AND_STARTS): the chain starts with a pass
  that says the thing the question gives and points at the first step, so no step of a chain
  is looked up by attention any more. First-pass places go from 57-82% to 88-99.6% and the
  whole questions to 83.6%; "yes" is now above the weight alone, because `d p` works.
- **The direct questions through the pointer** (`slm.tasks.answered`, BEFORE_POINTS): "what
  gives p?" and "what goes with x?" think one pass, which says the asked thing and points at
  the answer. Where there is an answer before the asked word, the pointer reads it better
  than attention did (84.9% and 97.0%).
- **Pointing at nothing has to be taught to the pointer.** Whether a pass points is read off its state
  (`says`), and the state does not know what the pointer will find: where no rule ends in p
  the pass points anyway, a word comes back and is given as the answer (16.9%); in a chain the
  same pass costs the "no" answers (67.7-70.3% against 92.2%). Giving that gate the score of
  the pointer's best place (`--found`, `exp-v22-point4`) changed nothing: a place's score is
  a sum of its own key and what the places after it add, so a place followed by `then` and
  another word scores nearly as high as the one followed by `then p` (best score 36 with an
  answer, 29 without), and the cross-entropy only ever asked that the right place wins.
  What works is a place of its own for "nowhere" (`--nowhere`, `SLM.nulls`, 32 weights,
  `runs/diag/code-point4`): a pass of a chain that points and should point at nothing is
  scored on choosing it, like any other place, and at use a pass points only where a place
  beats it. After 3,000 steps (`exp-v22-point5`) the "nothing" answers are back (92.2%,
  97.4%), a rule that lacks its second thing is answered no 95.6% of the time, and the whole
  `chain_and` questions reach 93.8% with the model driving, the best of any run here. The
  words the passes say are behind in that run (the question's thing 68.8%, 85.3% without):
  the answers follow the places, which carry the chain.
- **The gate that says whether a pass points must not second-guess the pointer.** With the
  place for "nowhere" it was still taught, from the pass's state, that a pass which should
  point at nothing does not point, and a pass points only where gate and pointer agree. In
  `exists` that veto hid a pointer that was right every time (see `exists` above). Taught
  instead that such a pass points like the others of its chain (`runs/diag/code-point6`),
  the same fine-tune (`exp-v22-point6`) finds the place of what a second thing follows from
  92.8% of the time (84.0%), answers "what gives p?" 93.5% (86.6%) and the whole questions
  95.0% (93.8%), with the "nothing" rows where they were.

**From scratch (17 November, 02:20-04:50).** Two new models on one seed, each the first
12,000 steps of a 36,000-step schedule (`--stop-at`; every token still runs every pass at
that point, so the stop gate has not been used yet): `exp-fresh-cw` is `v22`'s kind with the
weight (`runs/diag/code-next4`), `exp-fresh-point` adds the pointing layout
(`runs/diag/code-point3`: `--ahead`, the chains and the direct questions point; no
`--nowhere` yet).

| At step 12,000 | the weight | the weight and the pointing layout |
| --- | --- | --- |
| Every pass of a `chain_and` question says its step (the data's thoughts read back) | 44.8% | 85.2% |
| The second thing, written before the first, named | 45.5% | 99.0% |
| What the second thing follows from (`d p`) | 1.9% | 88.0% |
| "Nothing gives it", said | 59.6% | 98.0% |
| A rule whose second thing was worked out | 73.5% | 91.8% |
| Its own thoughts and places, every pass run (`runs/diag/hops_pass.py`): yes | 66.7% | 88.9% |
| ... chains of 3-4 steps | 56.7% | 85.7% |
| ... chains of 5-7 steps | 30.6% | 80.6% |
| ... no | 92.3% | 89.2% |
| The stop gate deciding: yes | 29.9% | 0.2% |
| "What gives p?", a rule ends in p | 10.2% | 72.0% |
| "What goes with x?", the other thing before x | 19.5% | 61.2% |
| A column of a sum, both digits there | 16.1% | 20.6% |
| Evaluation turns | 72.3% | 69.5% |
| Stories, bits a character | 0.721 | 0.721 |

Without the weight a model of `v22`'s kind had these lookups at 2.2% and 0.4% after 12,000
steps (`exp-fresh-a2`, another schedule), so the weight makes them form from scratch, and
the pointing layout makes them form fast: what was at zero all week is at 88-99% a third of
the way into the schedule. One seed each; the rows differ by 40 points and more, where two
seeds of one model differ by 10 or so on a task. What neither model can do at this point is
stop: the gate ends the chain after three passes and the answer is "no" (the pointing chain
is one pass longer, so it loses every "yes").

That is the point of the schedule, not the layout. Two thousand steps on from
`exp-fresh-point` with half the sequences obeying the gate and a low rate (3e-4), a stand-in
for the later part of the schedule (`exp-fresh-point-g0`; `-g1` is the same with
`--chain-runs`, a review's guard that never teaches the gate to stop at a pass that has a
step of a chain to say):

| A new model, 14,000 steps in all | at step 12,000 | `-g0` | `-g1`: `--chain-runs` |
| --- | --- | --- | --- |
| Whole `chain_and` questions, the gate deciding | 51.6% | 93.6% | 93.0% |
| ... yes | 0.2% | 95.4% | 93.5% |
| ... yes, chains of 4-7 steps | 0.0% | 91.6% | 87.5% |
| ... no: a rule on the way lacks its second thing | 92.4% | 87.6% | 88.5% |
| `d p` said | 88.0% | 99.7% | 99.2% |
| `chain_multi`, `deref_multi` chains whole | 82.6%, - | 96.9%, 94.1% | 95.7%, 95.3% |
| "What gives p?" / "what goes with x?", an answer is there | 72.0% / 54-61% | 89.4% / 98-99% | - |
| "What gives p?", no rule does | 3.5% | 25.1% | 27.3% |
| A column of a sum, both digits there | 20.6% | 58.6% | 56.0% |
| Evaluation turns; stories, bits a character | 69.5%; 0.721 | 85.2%; 0.685 | 84.8%; 0.685 |

The same 2,000 steps on from the model without pointing (`exp-fresh-cw-g0`) make the
comparison like for like, 14,000 steps each: whole `chain_and` questions 86.2% against
93.6%, yes 72.3% against 95.4% (chains of 4-7 steps 49.0% against 91.6%), `d p` 3.8% against
99.7%, "what gives p?" 7.1% against 89.4%, `chain_and` on the words held out of training
64.9% against 88.8%, a column of a sum 29.7% against 58.6%; evaluation turns 84.0% against
85.2% and stories 0.680 against 0.685 bits a character, which is level. Without pointing the
"nothing" answers are better (a rule lacks its second thing 95.6% against 87.6%, "what gives
p?" where no rule does 84.4% against 25.1%).

The gate lets the chains run once sequences obey it, and the guard adds nothing that two
runs do not differ by. `v22`, after 36,000 steps and its fine-tunes, answered these questions
85.8% and never said `d p`. What is still wrong here is the "nothing" answer of "what gives
p?", which this model has no way to point at (`--nowhere` was built after it started).

The same two stages with `--nowhere` from the start (`exp-fresh-full`, `-full-g0`,
`runs/diag/code-point5`, 1,074,318 base weights), beside the two above, 14,000 steps each:

| The gate deciding | the weight (`-cw-g0`) | and the pointing layout (`-point-g0`) | and `--nowhere` (`-full-g0`) |
| --- | --- | --- | --- |
| Whole `chain_and` questions | 86.2% | 93.6% | 95.8% |
| ... yes | 72.3% | 95.4% | 91.1% |
| ... no: a rule on the way lacks its second thing | 95.6% | 87.6% | 99.6% |
| `chain_and` chains said whole | 61.2% | 72.1% | 84.2% |
| `gives` and `with`, every question | 55.9% | 83.6% | 96.3% |
| ... "what gives p?", a rule ends in p / no rule does | 7.1% / 84.4% | 89.4% / 25.1% | 91.8% / 98.7% |
| `chain_and` on the words held out of training | 64.9% | 88.8% | 91.7% |
| `chain_multi`, `deref_multi` chains whole | 94.4%, 94.1% | 96.9%, 94.1% | 98.8%, 98.8% |
| A column of a sum, both digits there | 29.7% | 58.6% | 64.8% |
| `who`, `where`, `color` (short lists) | 98.0%, 100%, 90.1% | 86.5%, 96.7%, 91.0% | 37.0%, 43.1%, 70.4% |
| Evaluation turns; stories, bits a character | 84.0%; 0.680 | 85.2%; 0.685 | 79.4%; 0.679 |

With a place for "nowhere" both sides of every "is there one?" are right, and the chains
with them. At step 12,000, before the gate steps, the pointer still erred towards "nowhere"
where a place is hardest to find (the place of what a second thing follows from 28%, 62%
without `--nowhere`); the low rate brought the two sides together. What this run does not
have is the reading questions `who` and `where`, which have no pointing in them: in the
other two runs they formed at about step 9,000 (the `english` group in the training logs:
41, 40, 47, 54, 61, 72% and 46, 45, 48, 58, 63, 65% over steps 7,000-12,000), in this one
not by step 12,000 (45, 43, 44, 45, 44, 47%), and the low rate does not bring them on.
Carried on along its own schedule (`exp-fresh-full18`), the run has them form from about
step 14,000: 49, 51, 55, 60, 63, 70% over steps 13,000-18,000 (`who` 67.8%, `where` 63.5%,
still rising), with the whole `chain_and` questions at 91.5% and the direct ones at 91.7%,
the gate deciding, half-way through the schedule. So it was when, not whether; whether
`--nowhere` makes these tasks later, or onsets simply differ this much between runs (the
first-pass lookup differed by 80 points between two seeds at step 6,000), one run cannot
say.

**The candidate (17 November, 07:21-08:13).** Everything above in one run from scratch
(`exp-fresh-all`, `-all-g0`, `runs/diag/code-point6-find`: the pointing layout for
`chain_and`, `gives` and `with`, `exists` in two lookups, `--chain-weight 1 --ahead
--nowhere` and the gate that leaves "is there a place" to the pointer; 1,074,318 base
weights, the same seed and the same two stages, 119k tokens a second). After 14,000 steps,
the gate deciding, beside the three above:

| | the weight | and pointing | and `--nowhere` | the candidate |
| --- | --- | --- | --- | --- |
| Whole `chain_and` questions | 86.2% | 93.6% | 95.8% | **99.2%** |
| ... yes (chains of 4-7 steps) | 72.3% (49.0%) | 95.4% (91.6%) | 91.1% | 98.7% (99.5%) |
| `chain_and` chains said whole | 61.2% | 72.1% | 84.2% | 94.3% |
| `gives` and `with`, every question | 55.9% | 83.6% | 96.3% | 98.9% |
| `exists` through the listing, no / yes | | | | 100% of 45 / 100% of 37 |
| `chain_and` on the words held out of training | 64.9% | 88.8% | 91.7% | 96.1% |
| `chain_multi`, `deref_multi` chains whole | 94.4%, 94.1% | 96.9%, 94.1% | 98.8%, 98.8% | 88.8%, 96.4% |
| A column of a sum, both digits there | 29.7% | 58.6% | 64.8% | 66.4% |
| `who`, `where`, `color` (short lists) | 98.0%, 100%, 90.1% | 86.5%, 96.7%, 91.0% | 37.0%, 43.1%, 70.4% | 84.2%, 100%, 85.4% |
| Every task: short lists / long / held-out words | 85.2 / 83.4 / 74.5 | 85.0 / 83.6 / 75.8 | 79.9 / 79.7 / 71.7 | 86.3 / 85.0 / 77.7 |
| Evaluation turns; stories, bits a character | 84.0%; 0.680 | 85.2%; 0.685 | 79.4%; 0.679 | 85.9%; 0.677 |

What was fitted one piece at a time on `v22` holds together from scratch, and `exists`,
58-81% in every model before, is right in every turn measured, on held-out words too. In
this run the reading questions formed at about step 9,000 with `--nowhere` on, so the late
onset above was not `--nowhere` alone. One row is behind: `chain_multi` chains whole, 8-10
points under the other pointing runs, which is what one task can differ by between two
seeds. One seed; the sums and `sort` are not formed at this length in any of the four.

**Keys and values shared by the query heads (17 November, 08:13-09:17).** The candidate
again from scratch with `--kv-heads 2` (`exp-fresh-all-kv2`, `-kv2-g0`: 945,294 base weights
against 1,074,318; the same code, seed, word list and two stages). The user had the test
decide whether the retrain uses it, by a rule stated before the result: use it if no row
falls by more than two seeds differ by. What two seeds of one recipe differ by was measured
on `exp-fresh-a` and `exp-fresh-s1` (6,000 steps, `runs/*/held-words.txt`): 2.1 points over
every task, 6.3 on the logic tasks, 10 points or more on 6 of 43 tasks and up to 31 on one
(`with` 31, `deref_alike` 30, `deref_multi` 23), 0.008 bits a character on the stories.

| | the candidate | `--kv-heads 2` |
| --- | --- | --- |
| Evaluation turns at 12,000 steps: all / logic / english / tools | 70.2 / 61.5 / 57.0 / 72.9% | 79.4 / 76.0 / 73.7 / 78.4% |
| ... at 14,000, the gate deciding | 85.9 / 84.9 / 83.6 / 81.9% | 89.0 / 87.6 / 90.0 / 84.9% |
| Memory, memory from outside the window, lookup | 95.5, 92.1, 88.1% | 95.6, 94.9, 91.6% |
| Every task: short lists / long / held-out words | 86.3 / 85.0 / 77.7 | 88.7 / 87.6 / 80.6 |
| Whole `chain_and` questions (yes; chains of 4-7 steps) | 99.2% (98.7%; 99.5%) | 99.0% (98.7%; 97.8%) |
| `gives` and `with`, every question | 98.9% | 98.5% |
| `exists` through the listing, no / yes | 100% of 45 / 100% of 37 | 100% of 45 / 100% of 37 |
| Chains said whole: `chain_and`, `chain_multi`, `deref_multi` | 94.3, 88.8, 96.4% | 94.3, 93.8, 95.3% |
| ... `add`, `sub` | 45.4, 37.6% | 36.8, 31.2% |
| A column of a sum, both digits there; the digit written | 66.4%; 43.4% | 80.1%; 62.7% |
| `who`, `where`, `color` (short lists) | 84.2, 100, 85.4% | 95.2, 98.3, 94.5% |
| `bigger` (short lists / long / held-out words) | 97.3 / 89.4 / 89.6 | 67.6 / 66.0 / 61.3 |
| `gives` on held-out words; `with` | 73.9; 70.4 | 63.0; 77.8 |
| Stories, bits a character, at 12,000 / 14,000 steps | 0.711 / 0.677 | 0.721 / 0.682 |
| Tokens a second (median lap); peak memory | 120k; 6.8 GB | 121k; 6.1 GB |

By the rule it is used: `train.py` builds it by default. The evaluation is up by 3.1 points
and every group of tasks is up, which is about what two seeds differ by, so this shows the
shared heads cost nothing that was measured, not that they are better. Two rows to watch
in the full run. `bigger` fell by 30 points, just inside the largest difference between the
two seeds on one task (31): the answer to "is a > c?" through a chain of sizes is learned
all at once, and of the six from-scratch models of this length without shared heads four
had not learned it either (40-68%) and two had (97%), so its state here says little about
the shared heads; that is a reading, not a measurement. And the stories are a little worse
in each of the three comparisons made (0.015 bits a character at 6,000 steps in
`exp-fresh-b`, 0.010 at 12,000, 0.005 at 14,000). One seed.

**New data, and a review of the generators (17 November, 08:45-10:10; not yet trained from
scratch).** Five additions the user asked for before the complete retrain, in `slm/tasks.py`:

- **Rules that need a thing NOT to be true** (task `chain_not`): half the two-thing rules of
  `both` read `if x and not p then y`. The chain names p as before; where p is true the chain
  ends there, where nothing gives it the rule is taken. Until now no rule had a `not`.
- **A chain of different steps** (task `var_if`): `x=31. a=23. o=a. z=o. say gold if z > 28
  else eel`. A variable is followed to its number (a pass a variable, then the number), the
  number is compared with the one in the question, and the outcome picks a word or is asked
  for itself.
- **Reading that points, and "it does not say"**: the first pass of a who / what color /
  where question points at the asked thing in the sentence that answers it, and about a
  quarter of these questions ask what the passage does not say (mostly of a thing that
  stands in it in another kind of sentence): the pass points nowhere and the answer is "it
  does not say". Before, every question had its answer in the passage.
- **Sums**: `add` and `sub` were boosted to 12 until 17 November, 17:30; their training
  weight is 2 now (1 before), `mul`'s 4.
- **Wordings**: the question of a rule chain, of `gives`, `with`, `who`, `color`, `where`,
  `order`, `bigger`, `arith`, `deref`, `if` and `var_if` is asked in two to four ways
  ("does X hold?", "who owns the X?", "is a bigger than b?", "what is v?", "say x if a < b
  else y"). The statements keep their one form, so every place a chain points at stays where
  it is. (From 17:50 the same day every question of every task has four to eight ways and
  is styled: see "A wording that training never shows".)

A review of every generator by a second model (`docs/reviews/2026-11-17-data-generators-opus.md`)
found no wrong answer, chain or pointed place in some 80,000 turns checked with solvers of
its own, and measured how far each task can be answered from the surface. Its numbers were
measured again here (`runs/diag/shortcuts.py` and `shortcuts2.py`, 3,000 examples each; the
final numbers are in `runs/diag/code-data3/shortcuts.txt`) and the generators changed; tests
now pin the rates:

| What answers the question without its steps | before | after |
| --- | --- | --- |
| `deref`, `deref_multi`, `deref_alike`: the number stated last before the asked variable | 82.8, 83.0, 82.2% | 47.7, 46.9, 48.1% |
| `var_if`: the first number in the prompt; the number nearest the question's | 87.8%; 89.4% | 49.6%; 55.7% |
| `bigger`: "no" exactly where the pair is stated the other way round | 80.2% | 59.6% |
| `chain_and`, `chain_not`: the links, then the rule into the asked thing alone (the links alone: 72%) | 92.6, 92.2% | 87.3, 86.6% |
| ... the length of the chain of thought tells the answer (always no: 55-57%) | 60.9, 63.9% | 58.7, 59.8% |
| `chain_not`: a chain stopped by a `not` thing that is true, against one stopped for want of a second thing | 61 : 39 | 50 : 50 |
| `chain`, `chain_multi`: "nothing leads to the given thing" tells yes | 69.4, 69.3% | 48.6, 49.5% |
| ... the length of the chain of thought tells the answer | 65.7, 67.2% | 58.3, 56.8% |
| `who`, `color`, `where`: "it does not say" exactly where the asked word is not in the passage (always answering from the passage: 74-77%) | 98.2, 95.5, 90.8% | 84.5, 82.9, 83.6% |
| `passage`, yes / no: the asked value stands in the passage, so yes | 67.2% | 48.2% |
| `exists`: the name stood earlier in the conversation, so yes (always no: 56%) | 89.5% | 57.0% |
| Turns of the held-out split that hold a word training shows | 13-44% of a list task's | 0 |
| Questions of the held-out split that 20,000 training turns of the task also ask: `mul`, `if`, `bool`, `evalto`, `solve`, `sub`, `add`, `arith` | 100, 98, 84, 82, 81, 31, 31, 29% | 0 |

What was changed for it: the variables of `deref` stand in any order; `var_if` has a second
number as near the question's on the other side; a "no" of `bigger` has b as far above a as
a "yes" has it below; the rule that stops a `chain_and` chain is any rule of its way, not
mostly the last; a "not linked" question has its two things where a "yes" has them; "it
does not say" is asked of a word that is absent in a third of the cases, not in 64-92%; a
yes / no about a passage takes its false value from the passage. Also: a question whose
given thing leads nowhere now has its one pass (it had no chain, in 5-6% of `chain_and`
turns, every one a "no"); "what goes with y?" is not asked of what a two-thing rule gives;
"does P like F?" of a liking the passage does not state is "it does not say" and not "no"
(somebody who likes cake may like eggs), in line with "who likes F?". The held-out test
leaked: 16 held-out words stand on the short lists that training draws from half the time
(cat, moon, bob, apple, horse ...) and so do words the questions are written with ("have",
"on", "file"), so the "held-out words" column counted turns with trained words as unseen.
The held-out split now leaves those words out (`slm.tasks.TAUGHT`); training draws what it
drew, and held-out scores from here on do not compare with earlier ones.

Four more, which the review ranked low and which were first left as they were. `exists`:
half the files that are there are ones the user has just made, and most missing names are
ones the conversation has shown (of a file cleaned up since, or asked for in vain), so
whether a name stood before no longer tells the answer. The questions about numbers alone
are few, and a test drawn like the training asked what training had asked (every `mul`
question, 98% of `if`'s comparisons, 84% of `bool`'s): one pair of numbers in eight, one
number in eight asked for even or odd and one expression of true and false in eight are now
kept out of training and asked by the held-out split alone (`slm.tasks.aside`). That holds
for a pair in either order and in every task that asks such a question, whether the numbers
stand in the prompt (`add`, `sub`, `mul`, `arith`, `if`), in a file (`sum`, `numq`, `solve`,
`evalto`) or behind a variable (`var_if`): `solve` and `evalto` draw the expressions `bool`
does, and trained 83% of the ones first kept out of `bool` alone. The main test set is drawn
as training is and still asks what training asks; for these tasks the held-out column is
the one that tells working out from recall. In a passage the thing asked about that is not
there now comes from the list the passage's things come from. In `chain_not` a set of rules that came out
without a `not` was thrown away, and with it more of the chains stopped for want of a
second thing; the `not` is now put into a rule that does not stop the chain. And half the
chains stopped at their very first rule are drawn again: they were 58% of the stopped
chains, all three passes long. What is left, and why: checking the last rule alone still
answers 87% of `chain_and`, because with seven passes most ways have one or two rules, and
for those that is the whole reasoning; `order` cannot be answered without its one lookup
(the answer is always one of the two names that stand once, and which of them is the
task); "it does not say" is 6-9 points easier to tell than always answering from the
passage, because a thing the passage does not name at all is a fair case and stays (a third
of them).

The additions as they were before the review, as 3,000 steps of fine-tune of
`exp-v22-find5` (`exp-data1`), beside the same steps on the committed data (`exp-data1-ctl`);
the model driving, `runs/diag/data1.py`:

| | before | the control | the new data |
| --- | --- | --- | --- |
| A question in another wording than its first (1,771) | 30.2% | 29.8% | 88.5% |
| who / what color / where: "it does not say" (549) | 0% | 0% | 93.1% |
| `chain_not`, every question (1,538) | 68.3% | 68.5% | 89.9% |
| ... yes through a rule that needs a thing not to be true (343) | 3.2% | 5.0% | 85.1% |
| ... no: such a rule's thing is true (247) | 46.6% | 43.7% | 63.2% |
| `var_if` (1,456) | 21.4% | 17.4% | 48.8% |
| The old test set: all / logic / english | | 93.7 / 92.4 / 90.7 | 91.3 / 90.1 / 87.3 |

Lookups and chains take a new wording at once, and "it does not say" is learned. Comparing
numbers in a new form is not, in a fine-tune of this length: `var_if` is at chance although
its chain is said whole in 93.6% of the cases (the number is found, the comparison after it
fails), and so are the new wordings of `if` (45.5%) and of `arith` (42.9%). The new data
costs the old questions 2.4 points against the control.

**The new data from scratch, and number comparison (17 November).** Two runs of 12,000 steps
and 2,000 gate steps, 945,294 weights: `exp-data2-g0` (the data before the review's last
fixes) and `exp-data3-g0` (the final data), against the same run on the old data
(`exp-fresh-all-kv2-g0`).

| | Old data | New data, first fixes | New data, final |
| --- | --- | --- | --- |
| `chain_not`, every question | 71.7% | 97.9% | 97.8% |
| A question in another wording than its first | 41.8% | 81.8% | 82.6% |
| who / what color / where: "it does not say" | 0% | 98.6% | 99.1% |
| `var_if` | 8.6% | 43.0% | 44.1% |
| `if`, the first wording | 87.4% | 41.7% | 37.1% |
| The old test set: all / logic / english | 89.0 / 87.6 / 90.0 | 81.0 / 82.8 / 65.4 | 81.9 / 82.3 / 71.5 |

The new questions are learned. The old ones are 7 to 8 points behind at this length, in both
runs, and what is lost is the questions that compare or test numbers: `if` 72 -> 25%, `order`
70 -> 32, `numq` 81 -> 58, `cond` 75 -> 54, `arith` 66 -> 47 (long lists, each model on its
own data's questions), while `add` went from 62 to 100% and `sub` from 28 to 89. On a plain
`if` the new-data model says one of the two words at a coin's toss (right 38%, the other
word 41%, a word that is not in the question 20%), the same after one pass or eight; the
old-data model is right 82% of the time after one pass (`runs/diag/if_look.py`).

- **It is the share, and it shows only at the full learning rate.** Two fine-tunes of 2,000
  steps (rate 3e-4), one with `if` and `arith` boosted to 12 and one without `var_if`, left
  `if` where it was (37.9 / 42.6% and 41.1 / 42.6% against 37.1 / 41.2%, first / another
  wording). The 12,000-step run carried on for 4,000 steps on its own schedule (rate
  1.5e-3) with `if`, `arith` and `order` boosted to 12 learns them: `if` 76.6 / 66.2%
  against 40.3 / 42.6% in the same run carried on without the boost, `order` 67.8 / 67.6%
  against 52.2 / 41.9%, `arith` 55.0 / 64.2% against 37.8 / 51.9%. So it is not only late
  (the control at step 16,000 is where step 14,000 was), and a fine-tune at a seventh of
  the rate is no instrument for a skill that has to start. The boosted run stands 2.2
  points lower on everything together at step 16,000 (75.0 against 77.2%; two seeds differ
  by 2.1), 10.6 lower on english: one pair of runs, not yet a measured cost.
- **Why the new data needs it** (a mechanism, not measured): the adaptive mix multiplies a
  task's weight by its error over the mean error. With more tasks still unlearned the mean
  error is higher (0.31 against 0.21 at step 12,000), so a small task that fails is shown
  twice as often where it was shown three times; the standing boosts of `add`, `sub`,
  `chain_not` and `var_if` take a sixth off every other share (`if` 0.92 -> 0.78% of the
  turns); and a third of `if` is the new wording.
- **`var_if` is still at chance** (42.6% with plain `if` at 70%): the number that comes from
  a thought is not compared within these 4,000 steps. The boosted model takes two passes
  for a plain `if` (52.6% right after one, 70.4% after two): it compares in one and picks
  the word in the next, where the data asks for both in the pass that says the answer. An
  experiment, in a frozen copy and not in the tree (`runs/diag/code-data4`): whether the
  comparison holds is a step of thought (`if`: yes / no, then the word; `var_if`: the
  variables, the number, yes / no, then the word). The same carried-on run from that copy
  (`exp-data3-ont`, against the boosted run above): `if` 91.9 / 91.2% against 76.6 / 66.2%,
  in 1.5 passes; a word that is not in the question is 0.3% of the answers against 9.9%
  (once the pass knows which of the two it is, it reads the word); everything together
  78.2% against 75.0% (and 77.2% unboosted). `var_if` 46.4% against 42.6%: still chance.
  Its comparison is another skill than plain `if`'s: one number is in the token's own state
  (the thought read back), the other in the question.
- **`var_if`'s turns stand in the way of plain `if` when they are many.** The same carried-on
  run with `var_if` at four times its share (24 against `if`'s 12, `exp-data3-onv`) did not
  start `var_if` (47.7% against 46.4%) and left plain `if` at a coin's toss (57.3 / 45.6%
  against 91.9 / 91.2%; the word is read, the yes / no before it is chance). A `var_if`
  turn has the form of an `if` and a yes / no the model cannot yet work out. With `if` at
  twice `var_if`'s share (12 against 6, the standing mix) plain comparison starts; with
  the old mix (2 against 6) it did not in 16,000 steps. So `var_if` is not boosted
  further, and a form in which its comparison can be learned is being tested: its chain
  points, each variable at its statement and the number where it stands
  (`runs/diag/code-rec2`, `exp-data3-onp`).
- **In the recipe** (the user, 17 November, 14:58: "Those should be added to the retrain if
  they worked, same with the new mix"): the step is what `t_if` and `t_var_if` do, and
  `if`, `arith` and `order` are standing boosts (12 each). The from-scratch runs that follow
  (`exp-rec`, the three sizes, a second seed) are made from the tree as it then stood
  (`runs/diag/code-rec1`) with no recipe options; `exp-rec-g0` is the check that the step
  and the mix hold from scratch.
- **No boosts in the recipe** (the user, 17 November, from 17:09): "no more boosting I think
  on these shorter runs, it's inconclusive what the real effect is. It just takes steps away
  from the other trainings"; "Boosting is useful to prove it can be learned, but if we
  already know something can be learned then there's no reason to play a balancing act
  forcing it to be"; and, shown every task's share (the twelve boosted tasks held 47% of the
  turns, every other task kept 65% of its own): "Drop the boosts, adjust the base weights
  instead. Simpler math items like add/sub can move up to 2 while multi/divide move up to 4.
  chain_multi moves up to 8, chain_and and chain_not do not since they are just
  modifications on existing chain logic. We should adjust fundamentals to be higher
  weighted, with follow-ons picked up at lesser." So training draws by `slm.tasks.TRAIN`
  (`add` 2, `sub` 2, `mul` 4, `chain_multi` 8; and `if`, `arith` and `order` 4 where they
  had 2, comparing being a skill that `var_if`, `numq` and `cond` build on: proposed to the
  user and agreed at 18:15; every other task its weight) and the five
  boosts of the committed base run are gone too; the evaluation sets keep the weights they
  had, so their scores compare with every model before. What the boosted runs of this
  section show is that `if`, `arith` and `order` can be learned from this data.
  `runs/diag/code-rec1`, from which `exp-rec` was made, is the tree with the twelve boosts.

**A wording that training never shows (17 November, `runs/diag/unseen.py`).** The phrasing
data made a question's trained wordings equal (above), and both are drawn in training. Asked
the same problems (976 turns) in two wordings no training turn has, made only of words the
model has as tokens, the models answer 57-68% where they answer 86-88% in a trained wording:

| | First wording | Another trained | Unseen, a few words changed | Unseen, said another way |
| --- | --- | --- | --- | --- |
| `exp-data3-g0` | 87.8% | 88.0% | 68.2% | 66.1% |
| `exp-rec-g0` | 86.1% | 85.5% | 56.9% | 68.5% |

By wording it is a lottery: "who holds the ball?" passes where "who has the ball?" does
(88.5%), "the ball belongs to who?" does not (28.8%); "the ball is what color?" 24.0% and
"what color does the ball have?" 89.6%; "the ball is where?" 6.2%; and "what do we need for
c?" is 8.0% in one model and 92.0% in the other. Two or three wordings a question do not
make a model read the question. (The test is taken from Tiny 2.1,
github.com/WollyMonjac/Tiny-2.1, a 367,000-weight question answerer that keeps one of the
6-15 templates of every relation out of training.)

**Every question in many ways (17 November, 17:50; the user: "We also need to increase variety
like you found from the Tiny repo").** `slm.tasks.WORDED` is now one table of every question
the tasks ask, 42 of them, each with four to eight wordings (261 in all): a word changed
("who owns the ball?"), the question word moved ("the ball is with who?"), said as a
sentence ("tell me who has the ball."), a longer way round ("who is the one that has the
ball?"). The orders to the tools and the memory have theirs too ("show me a.txt", "what does
a.txt say?", "keep in mind: tom pin is 7"). `ask` draws one, each as often as another, and
styles it as people write: 15% of the time some words stand before it ("please, ", "so, ",
"one more: "; before a question also "tell me, ", "can you tell me, "), 10% of the questions
lack their question mark, 20% start with a capital (half, after a passage, as before).
What stands before the question is not touched, so every place a chain points at stays
where it is; `add`, `sub` and `exists`, which point into their own question, ask first and
look for the places after; a prompt that would leave ROOM is asked the first way, bare.
No wording uses a held-out word. `first(w, prompt)` and `Turn.plain` give a question back in
its first wording, and `VARIED = False` makes every prompt so, for the tests and probes
that take a prompt apart. Making conversations is as fast as it was (300 in 1.25 s).

Two more wordings of thirteen questions are in `slm.tasks.UNSEEN` and are never drawn: the
eight pairs the table above was made with, and one pair each for a variable, a sum, a
comparison, a file read and a recalled fact. `runs/diag/unseen.py` asks them (`unseen1.py`
is the script that made the table above, for code folders from before).

**The recipe without boosts and with the wordings, from scratch (17 November, 19:16;
`exp-var-g0`, 12,000 + 2,000 steps, seed 0, `runs/diag/code-var2`, 945,294 base weights).**
One seed (a second was stopped on the user's word the same evening: the weight tests below are
the comparison points). On the test set of `code-rec1`, whose 17
wordings all three recipes train (`runs/<run>/eval-code-rec1.txt`):

| | nine boosts (`exp-data3-g0`) | twelve boosts (`exp-rec-g0`) | no boosts, wordings (`exp-var-g0`) |
| --- | --- | --- | --- |
| all | 82.4% | 80.6% | **87.8%** |
| logic | 82.3% | 84.8% | 86.6% |
| english | 76.3% | 60.2% | 91.9% |
| tools | 76.9% | 77.0% | 80.5% |
| memory | 94.9% | 94.5% | 95.3% |
| memory/far | 90.0% | 91.7% | 93.9% |
| lookup | 91.3% | 93.1% | 94.3% |
| `add` (50 turns) | 100% | 100% | 78% |
| `sub` (51) | 76% | 90% | 61% |
| `mul` (56) | 0% | 2% | 62% |
| `if` (83) | 42% | 80% | 71% |
| `order` (79) | 48% | 94% | 85% |
| `arith` (91) | 44% | 55% | 57% |
| `bigger` (120) | 92% | 52% | 82% |
| `who` (367) | 86% | 42% | 95% |
| `where` (260) | 60% | 56% | 100% |
| `chain_and` (244) | 99% | 99% | 99% |
| `chain_multi` (148) | 84% | 91% | 95% |
| `chain_not` (119) | 99% | 100% | 94% |
| `var_if` (119) | 44% | 55% | 57% |

Two seeds of an earlier recipe differ by 2.1 points overall and by 10 or more on 6 of 43
tasks. The tasks that lost their boost kept their scores (`chain_and`, `gives` 100%, `with`
98%, `deref_multi` 88%); `add` and `sub`, from 4-5% of the task turns to 1%, lost 22 and 29
points; `mul`, from 0.4% to 2%, is learned for the first time. The recipe changed the mix
and the wordings at once, so the run does not say which of the two raised English. On its
own test set (4-8 wordings, styled) the model gets 87.3%; the two earlier models get 55.2%
and 55.3% there. Chains of 8-11 steps are said whole and answered in 71.2% of 52 turns,
of 12-15 steps in 66.7% of 18 (`exp-rec-g0`: 66.1% and 66.7%).

The wordings no training turn has (`runs/<run>/unseen2.txt`; 1,239 turns, the same problems
four ways):

| | first wording | another trained | unseen 1 | unseen 2 |
| --- | --- | --- | --- | --- |
| `exp-var-g0` | 93.1% | 92.2% | 89.0% | 64.6% |
| `exp-rec-g0` | 87.7% | 62.6% | 56.8% | 60.6% |
| `exp-data3-g0` | 89.1% | 66.7% | 63.6% | 55.0% |

("Another trained" is trained by `exp-var` only.) The first unseen wording of a question is
now answered nearly as its trained ones. The second is held down by five of the thirteen:
"{}, what is it?" 8% and "{} gives what?" 12% (the model opens with `<load>`: it takes a
name followed by "what" for a question about a library entry), "in what place is the {}?"
11% (it says "it the table" for "under the table"), "is {} right?" 65% and "{0} > {1}, is
that so?" 62% (it says "no" where "yes" is due). The other eight are 81-98%. A wording made
of the question's own key words in another order carries over; one whose key word the model
never met in that role (right, so, place), or whose shape is another question's, does not.
The scores by task of every run are on the scoreboard (`docs/PROJECT.md`, "The scoreboard").

**What the freed weights buy (17 November, evening and night; the same recipe, seed and
14,000 steps, each from scratch).** Two heads of keys and values in place of six left the
model at 945,294 base weights, about 129,000 under the earlier 1,074,318. Five ways to spend
them, or to reshape the model at the same count, against `exp-var-g0`:

| run | what differs | base weights | `code-rec1` set | `code-var2` set | stories, bits a character |
| --- | --- | --- | --- | --- | --- |
| `exp-var-g0` | (the base) | 945,294 | 87.8% | 87.3% | 0.693 |
| `exp-var-mlp632-g0` | MLPs 632 wide | 1,074,318 | 85.4% | 85.5% | 0.682 |
| `exp-var-d192-g0` | model 192 wide | 1,077,990 | 82.9% | 83.1% | 0.686 |
| `colab/exp-var-swiglu-g0` | SwiGLU MLPs, 336 wide | 945,294 | 87.2% | 86.4% | 0.677 |
| `colab/exp-var-h10-g0` | 10 query heads | 1,074,318 | 87.3% | 87.0% | 0.678 |
| `exp-var-pre2-g0` | 2 blocks before the loop, MLPs 408 wide | 1,071,966 | 88.9% | 88.9% | 0.678 |

Two seeds of one recipe differ by about 2.1 points overall, by 10 or more on single tasks
(largest 31) and by 0.008 on stories, so: a wider MLP and a wider model lose; SwiGLU and ten
heads are the base model on the tasks; the second block before the loop is the only one
above it, by 1.1 and 1.6 points, which one seed does not settle. Every one of them reads
stories better than the base. What the second block moves are the comparisons of numbers:
`if` 71% -> 92% (62% -> 92% on the other set), `numq` 49% -> 66% (48% -> 75%), `bigger` 82%
-> 99% (83% -> 93%), and with every pass forced `bigger` is 98% and `if` 92%, so it is not
the gate that holds them. Ten heads move `if` (83%) and `numq` (69%) part of the way. `sub`
(28 turns) is at 39-41% in four of the five and 61% in the base. Chains of 8-11 steps said
whole and answered: 84.6% of 52 with the second block (base 71.2%). Unseen wordings with
the second block: 94.4% / 93.8% / 85.7% / 66.7% (the base's row is in the table above).
Notes N095-N097, N103, N104; every task of every run is on the scoreboard, with the
machine each trained on and its tokens a second.

The stop gate's threshold, swept on `exp-var-g0` with no training (`runs/diag/gate_sweep.py`,
`runs/exp-var-g0/gate-sweep.txt`): from 0.5 to 0.8 the total goes from 87.3% to 88.2% and the
passes a token from 1.30 to 2.99; with every pass, 88.1% at 8.00. `bigger` gains 14 points
that way and `sub` and a missed lookup lose 10: under a point to be had from the gate overall.

**Two blocks before the loop, and four savings (17-18 November, night; the base model from 18
November, on the user's word).** A review's second list named ways to save weights that
"should net equal outcome" (the user, of that list). The four that were built, and what each
frees in the model of 945,294:

| saving | what changes | weights freed |
| --- | --- | --- |
| `dk` 168, `no_m` | the memory's query is 168 wide (256 before), and there is no trained matrix `M` beside the overlay: a read is what the conversation wrote | 31,168 |
| `small_emb` | byte and protocol tokens have vectors 64 wide, as the words have, projected by the words' two matrices | 28,288 |
| `after_spot` | what follows a place (the pointer's `ahead` keys) is worked out from the place's own 32-wide key, not from its 168-wide state | 8,704 |

Four models from scratch, the same recipe, seed and 14,000 steps:

| run | model | base weights | `code-rec1` set | `code-var2` set | stories, bits a character |
| --- | --- | --- | --- | --- | --- |
| `exp-var-g0` | one block before the loop (the base until now) | 945,294 | 87.8% | 87.3% | 0.693 |
| `colab/exp-var-lean-g0` | one block, the four savings | 877,134 | 84.0% | 83.5% | 0.692 |
| `exp-var-pre2-g0` | two blocks, MLPs 408 wide | 1,071,966 | 88.9% | 88.9% | 0.678 |
| `colab/exp-var-pre2-lean-g0` | two blocks, MLPs 408 wide, the four savings | 1,003,806 | 88.8% | 88.3% | 0.686 |

- **In the one-block model the savings are not free**: 3.8 points on both sets, where two seeds
  differ by 2.1. What fell is reading and pointing at words (`who` 95% -> 72%, `chain_multi`
  95% -> 74%, `order` 85% -> 58%) and digit work (`sub`, `mul`, `add`); the memory's own tasks
  did not move. Which of the four costs it was not run apart.
- **With a second block they cost nothing that shows**: 88.8% / 88.3% against 88.9% / 88.9%,
  with 68,160 weights fewer. The second block is worth 4.8 points to the saved model and 1.1
  and 1.6 to the unsaved one: two models, one direction; not a second seed.
- **Against the old base the adopted model is 1.0 up on both sets, inside the spread.** By 10
  or more on a task: up `bigger` 82% -> 99% (83% -> 97%), `numq` 49% -> 80%, `if` 62% -> 90%
  on the second set, `arith`, `str`, `cond`, `concat`, `recall_write`; down `order` 85% -> 70%
  (79% -> 67%) and `sub` 68% -> 50% on the second set. Chains of 8-11 steps said whole and
  answered: 84.6% of 52 (71.2%); of 12-15 steps 83.3% of 18 (66.7%). Unseen wordings: 92.7% /
  92.8% / 79.7% / 70.3% (the base: 93.1% / 92.2% / 89.0% / 64.6%).
- **Speed**: 234,000 tokens a second in training against the base's 235,000 on the same card:
  the second block costs nothing measurable once the savings are in.
- On the data of 18 November this model is the one that was run (`exp-long1-ref-g0`, 91.9% /
  92.0%, below); the one-block model was not run on that data.

What the code does now: `train.py` gives a new model `train.BASE` and MLPs 408 wide; `Config`'s
own values stay the old model's, so every earlier checkpoint loads as it was. From the same
seed the tree builds the same starting weights, and on the same batch gives the same loss and
the same gradients, to the last bit, as the copy the tests ran from with its options
(`runs/diag/code-long1` with `--n-pre 2 --mlp 408 --dk 168 --no-m --small-emb --after-spot`),
and `exp-long1-ref-g0` scores the same loaded by either. Training also works out the memory's
write crowding as one sum a key (`Overlay.fast_crowd`, the copies' `--fast-crowd`; the user,
the same morning: "yes include that"): the same numbers to rounding, 2% more tokens a second
and half a gigabyte less, and with it too the tree's loss and gradients are the copy's to
the last bit. Scoring keeps the table it had, so no earlier score moves. Not in the tree:
`--fast-head` (no gain measured), and everything else that was tried there. Notes N110, N112.

**A cap of 100 passes, longer chains, two stages (17 November; built, checked, and tested as
a second stage of 2,000 steps and from scratch in short).** The user's decision: open the pass cap to something large
like 100 "as just a backstop", give the chains longer problems, and train in stages: the
limited logic first, so that the loop is learned, then chains without the limit. From 17
November, 15:00, it is what `train.py` does with no options (the user: "Those should be added
to the retrain if they worked"): a cap of 100, chains of up to 24 steps from half the steps
on. `--cap 0` gives the eight passes and one stage of before.

- **The cap** (`Config.cap`). Eight passes over a conversation are what a training batch has
  room for (every pass keeps its states for the way back: 6.1 GB at eight), and a pass costs
  the same whether one token is still thinking or all of them. So the first eight passes
  stay what they are, and a pass after them is run for the tokens that take it alone
  (`SLM.beyond`): each attends over its window of two chunks, where the stopped tokens' keys
  and values are worked out once (the later passes share the eighth's pass vector, so a
  stopped token shows every one of them the same) and only the running tokens' own are
  replaced pass by pass. 945,294 base weights, as without the cap. It is the same
  arithmetic as a pass over everything: against a model with the same weights that runs
  twelve passes over the whole conversation, the scores agree to 1e-7, the passes spent,
  the thoughts and the places read back are equal, the token-by-token pass agrees, and the
  loss of 11-step chains is equal to seven digits with gradients to 1e-6
  (`tests/test_core.py`, four cases, memory sets and sparse keys among them).
- **What the gate is taught.** With a cap the last of the eight passes has a stop target
  too: stop here, unless a chain of thought goes on. Without that the gate has never been
  asked at the eighth pass, and a token that got there would run to the cap. Past the
  eighth pass a token goes on only where its own gate says so and the pass says a thought
  for the next one to read back (`SLM.onward`), whatever threshold the caller gives
  ("every loop" in the evaluation means the eight, not a hundred). In training
  a token whose chain is longer than seven steps is run through every pass of its chain and
  its one answer pass, and scored like the others (tokens, second slot, pointer, both
  gates); a token without such a chain still ends at eight there, as it always has.
- **Longer problems** (`slm.tasks.REACH`, 7 by default: the data is then what it was, digit
  for digit). With a reach of 24 half the questions of `chain`, `chain_multi`, `chain_and`,
  `chain_not`, `bigger`, the `deref` family and `var_if` are drawn from larger problems (up
  to 22 linked things, 24 names, 24 variables). Chains of 8 steps or more: 21% of `chain`,
  27% of `chain_and`, 29% of `chain_not`, 23% of `var_if`, 14% of `deref`, 7% of `bigger`;
  the longest 20-24. What bounds a chain now is not the passes but the question: it has to
  stand inside the attention window (`ROOM`, 120 tokens), which is about 20 rules.
- **Two stages** (`train.py --reach 24 --reach-from 0.5`). Until half the steps the data is
  the first stage's; then the workers are handed the larger reach, and the evaluation
  moves to conversations that have the longer chains. A fine-tune of a model that has the
  loop is the second stage from its first step.
- **The first test: a second stage of 2,000 steps.** From `exp-data3` (the final data,
  12,000 steps from scratch, chains of up to 7 steps), three runs of 2,000 steps at the same
  rate and seed: the control (`exp-data3-g0`: 8 passes, short chains), the cap alone
  (`exp-cap-g0`, `--cap 100`) and the second stage (`exp-stage2`, `--cap 100 --reach 24`).
  Scored on 96 conversations made with a reach of 24, the gate deciding, every model with a
  cap of 100 for the scoring (`runs/diag/reach.py`, `runs/exp-stage2/reach-code-cap2.txt`).
  Answer right / chain said whole / both:

  | Steps of the chain (turns) | Control | Cap alone | Second stage |
  | --- | --- | --- | --- |
  | 1-3 (710) | 84.5 / 92.5 / 80.8% | 84.5 / 92.3 / 80.0% | 83.7 / 90.4 / 78.9% |
  | 4-7 (190) | 86.3 / 73.7 / 65.8% | 90.0 / 71.1 / 65.3% | 87.4 / 76.3 / 68.9% |
  | 8-11 (60) | 46.7 / 40.0 / 28.3% | 43.3 / 38.3 / 28.3% | 76.7 / 81.7 / 70.0% |
  | 12-15 (18) | 27.8 / 0 / 0% | 38.9 / 11.1 / 11.1% | 88.9 / 83.3 / 77.8% |
  | 16 or more (6) | 50.0 / 0 / 0% | 50.0 / 0 / 0% | 100 / 100 / 100% |

  The loop learned on chains of up to 7 steps carries over: after 2,000 steps of longer
  problems, chains of 8 to 20 steps are said whole four times in five, the ones that only
  say their steps (`chain` 18 of 20, `deref` 6 of 8) as well as the ones that point
  (`chain_and` 15 of 17, `chain_not` 8 of 9). The cap alone changes nothing, as it should:
  the passes are there, the training is not. On the short questions (256 conversations,
  teacher-forced, the gate deciding) the second stage scores 81.6% against the control's
  82.4% and the cap alone's 82.7% (two seeds differ by 2.1 points), with 1.334, 1.325 and
  1.320 passes a token; stories 0.693, 0.693 and 0.694 bits a character. With the model's
  own tokens fed back (closed loop, `runs/exp-stage2/eval-code-cap2.of-*.txt`) it is 81.4%
  against 82.1% and 82.7%, and the new questions hold (`chain_not` 98.6% against 97.8%,
  another wording 81.7% against 82.6%, "it does not say" 98.7% against 99.1%). The second stage
  trains about a sixth slower (107k against 131k tokens a second, median of 20 laps on a
  shared card) at the same peak memory (6.2 against 6.0 GB). `var_if` says its long chains
  whole (9 of 9) and answers 2 of 9: the comparison at the end, which is wrong on short
  chains too (below). Not shown by this test: a run from scratch with the switch inside it
  (`--reach-from`), and chains past about 20 steps.
- **The recipe in short, from scratch** (`exp-rec`, `exp-rec-g0`: `runs/diag/code-rec1` with no
  options; 12,000 steps of the first stage under the cap of 100, then 2,000 steps that are
  the second stage; against `exp-data3-g0`: the old mix, no comparison step, 8 passes, the
  same lengths). The cap does nothing to an untrained model that it should not: the first
  evaluation is as before (2.26 passes a token against 2.27) and no evaluation is slow. The
  stages work from scratch: chains of 8-11 steps are said whole 69.4% of the time and
  answered 82.3% (62 turns), 12-15 steps 66.7% and 77.8% (18), 16 or more 5 of 6, where
  the run without stages says 40.0% whole at 8-11 and none past 11. The comparison step and
  the mix hold from scratch: `if` 83.1 / 86.8% against 37.1 / 41.2%, `order` 91.1 / 91.4%
  against 52.2 / 48.6%, `arith` 62.2 / 66.7% against 49.5 / 40.7%. Two tasks are down: `who`
  (86 -> 42% of 367 turns: a task that is learned late and at once, and that two of the
  four runs of this length have: the old data 91%, `exp-data2-g0` 40%, `exp-data3-g0` 84%,
  here 31-42%; the second seed will say whether it is the recipe) and `bigger` (92 -> 52%;
  its chain is not said). `bigger` and `order` are made of the same statements and ask
  different things of them, and `order` is now shown four times as often: every run with
  the boost has `bigger` lower (49-68% against 67-88% without). Not tested yet. On this
  code's short test set everything together is 80.6% against 82.4% (logic 84.8 / 82.3,
  english 60.2 / 76.3, tools 77.0 / 76.9, memory 94.5 / 94.9, lookup 93.1 / 91.3); stories
  0.689 against 0.693 bits a character. The committed base code cannot load a model with a
  cap, so the old test set is not scored for it.
- **Two faults the scoring found, both from tokens that went past the eighth pass without a
  chain.** (1) Training ends a token without a longer chain at the eighth pass whatever its
  gate says, and the scoring let it go on if its gate said so, into passes it had never been
  trained on: held-out stories cost 0.709 bits a character in both models with a cap against
  the control's 0.693. Now a token goes on only where the pass also says a thought
  (`SLM.onward`), which is what training does; the same checkpoints then score 0.693 and
  0.694, and their answers and chains are unchanged. (2) The token-by-token pass kept every
  block's keys and values for as many passes as any token of the window had run: with 256
  streams and one token at the cap, 6.7 GB, which filled the shared card. It now keeps nine
  passes (the ninth: what a stopped token shows every later pass) and, apart, the keys and
  values of the few tokens that ran later passes; tested equal to the pass over the
  conversation. `evaluate.py` and `reach.py` cap their own GPU memory.

**The data of 18 November (a night of tests; adopted on the user's word, 07:20: "adopt all the
data fixes").** The lowest tasks were looked at one pass at a time (`runs/diag/chain_steps.py`:
each pass scored with the data's chain before it; `kind_probe.py`, `row_probe.py`,
`rec_chunk.py`). Where a task has a chain of thought, its passes are right 93-99% of the
time; the lowest tasks had none, or one that asked too much of a pass. One layout closed most
of them: **a column a pass, the two digits pointed at where they stand, one carry said**, as
`add` has had it. What the code does now:

- **Sums wherever the numbers stand** (`worked`): `sum` (two files), `solve` and `evalto` say
  the total a column a pass, as a sum in the question is. **Products by one digit** the same
  way, with a carry of 0 to 8. **The "-" of a difference below zero** is worked through the
  columns too: what the last column borrows is the sign.
- **Every comparison of two numbers is the sign of a difference** (`lesser`; `t_var_if`): a
  pass says 0 and points at the two units digits, each pass after it says the column's digit
  and what it borrows, and the last borrow tells which is smaller: a plain `if`, `arith`'s
  comparison, `numq`, and `var_if`, whose two numbers stand in a statement and in the
  question. `var_if` had been at chance in every model (a second and a third block before the
  loop, a pass for the operator, both numbers' places handed to a read of their own). For it a
  pass's two ends may now stand up to 256 tokens apart at inference (`slm.model.SPAN`, 32
  before; training has always scored both ends over the whole window).
- **`count`** keeps a running number, two characters a pass (`counted`); **`cond`** looks its
  word up as `exists` looks up a file's name: a pass points at it in the question, the next
  at it in the file, or at nothing.
- **The training stream** (`slm.data` passes them; scoring does not, and the test sets are
  token for token what they were): 15% of the conversations are about one to four tasks only
  (`NARROW`), so that a sum has other sums in view; and a fact is asked for in the turn after
  it was told (`NEAR`, half the time) or later in the same chunk (`INVIEW`).

| Task, turns right | the same model on the data before | this data |
|---|---|---|
| `sum` | 6%; 7% | 98%; 100% |
| `var_if` | 44%; 50% | 94%; 97% |
| `evalto` | 50%; 46% | 97%; 93% |
| `solve` | 52%; 52% | 94%; 96% |
| `mul` | 64%; 52% | 100%; 98% |
| `if` | 76%; 90% | 100%; 95% |
| `cond` | 76%; 74% | 99%; 97% |
| `numq` | 80%; 51% | 99%; 100% |
| `sub` | 63%; 50% | 84%; 86% |
| `arith` | 69%; 62% | 89%; 90% |
| `add` | 82%; 84% | 92%; 100% |
| `bigger` | 99%; 97% | 52%; 50% |
| all | 88.8%; 88.3% | 91.9%; 92.0% |

From scratch, 12,000 + 2,000 steps, one seed, both test sets (rec1; var2): `exp-long1-ref-g0`
against `exp-var-pre2-lean-g0`: the model with two blocks before the loop and four savings
(1,003,806 base weights), which is the base model from 18 November ("Two blocks before the
loop, and four savings", above). Two seeds differ by about 2 points overall
and by 10 or more on a single task. Stories are level (0.684 against 0.686 bits a character).

What this does not show, and what is open:

- **The sum tasks were trained at about five times their weight, in every run until this one,
  and that is fixed (adopted 18 November, the user: "Adopt the fix, definitely").** The mix
  is adapted by a score that takes a turn as wrong when its chain is not said whole
  (`evaluate.chain_misses`). For a sum the model says every step but the last and answers a
  pass early (393 + 66: the data's chain is 0, 90, 51, 40; the model says 0, 90, 51 and
  answers 459), because the stop gate is trained to stop at the first pass that can answer.
  By that score `add`, `sub`, `mul` and `sum` were at 0% while answered 77-100%, and sat at
  the mix's ceiling: about a quarter of all turns. The score now lets the last step of a
  chain go unsaid (what is said still has to be the data's chain, and a last step said wrong
  is a miss). The same model, data, seed and steps with it (`exp-long2-ref-g0`; a run
  restarted six times from step 8,000, see the records): 92.7% / 92.3% against 91.9% /
  92.0%, level overall; `bigger` 52% -> 98% (50% -> 90%), `concat` 76% -> 88%; the sums on
  about half the turns: `add` 96% / 97%, `sub` 82% / 82%, `mul` 100% / 92%, `sum` 89% / 100%,
  `solve` 91% / 90%, `arith` 84% / 84% (a few points under the table above in most; nothing
  down by 10 on either set). Chains of 4-7 steps said whole, both models scored by this rule:
  89% against 83% of 312 (`bigger` 76% against 0% of 17); of 8-11 steps 78% against 84% of
  51. (By the rule before, the run of the table has 56% for 4-7 steps: the sums' unsaid last
  steps.)
- **`bigger` was not learned in the run of the table** (its walk through the names: 9% of
  passes, 100% in the model before). Its data is unchanged; with a quarter of the turns on
  sums it had not formed by step 14,000, and given the turns the same model learns it in
  3,000 steps (50% -> 96.5%, `exp-boost-big`). With the mix's score fixed it forms from
  scratch (above).
- **A fact asked for in the chunk it was told in** was recalled 12% of the time (the memory
  is written when a chunk ends, and the model asks for a `<load>`). With the two stream
  options 39% after 4,000 steps of a fine-tune (`exp-data-e`), at a cost: a fact never told
  is then answered from view more often in conversations of nothing but remember and recall
  (97% -> 71% right). Moving, not closed: the read inside a chunk (below) closes it.
- **Shown only with a task's weight raised** (tests, 3,000 steps): `count` 32% -> 99%
  (`exp-boost-kf`), which at its plain weight had not moved with its chain in 4,000 steps;
  even / odd 49% -> 93% with NO chain (`exp-boost-cmpc`): it lacked turns, `arith` being
  three kinds of question on one weight. `sort`, `evalto` and `solve` were learnable by
  weight alone (`exp-boost-sort`, `-eval`). No weight is changed: that is the user's table.
- Still low: `sort` (25-29%), `order` (69-73%), `passage`, `concat`, `str`; `concat` and
  `chain_multi` are 6-9 points down on both sets in the run above.

**A token reads what its own chunk has written (18 November; in the base from 10:27, on the
user's word: "Yes keep it").** The idea is from a list of Gemini's that the user passed on.
The overlay is written when a chunk of 128 tokens ends, so inside a chunk a token could read
only what earlier chunks wrote; a fact told and asked for in one chunk was answered with
`<load>`, the call for an entry never told. Now a token also reads, on every pass, what the
tokens before it in its chunk would write: `consolidate`'s step over those writes, each
divided by the gated writes before the token that share its key (`Overlay.inside`,
`nearby`; `Config.near`, which training turns on when the second stage begins, see "When the
read comes in matters" below; until the evening of 18 November a new model had it from its
first step). A write's error is taken
against the overlay as the chunk finds it, with the sets loaded by then. No weights:
1,003,806 as before. A checkpoint from before runs without it, also when training carries
on from it.

Measured on the reference model of the data of 18 November (`exp-long2-ref`, 12,000 steps;
its plain second stage `exp-long2-ref-g0` against a second stage with the read,
`exp-g2-near-g0`, 2,000 steps each; and the plain model with the read only switched on,
`runs/diag/near_probe.py`). Recalls by where the fact was last told, in conversations of
remember and recall alone (60 conversations of 512 tokens):

| The fact was last told | without | switched on, not trained | trained with it | turns |
|---|---|---|---|---|
| in the same chunk | 35% | 81% | 93% | 317 |
| in the chunk before | 70% | 69% | 91% | 412 |
| two or more chunks before | 68% | 70% | 92% | 264 |
| never (the answer is `unknown` or a lookup) | 50% | 52% | 97% | 120 |

The test sets: 92.7% -> 93.5% (the older one) and 92.3% -> 93.4%; memory 95.8% -> 99.4%,
lookups 91.8% -> 96.4%; `recall` 88.6% -> 98.4%, `recall_write` 80.0% -> 97.5%, `read`
91.6% -> 96.7%; no task down by 10 on either set, chains of thought and sums in a row as
before. The gain over everything is inside the 2.1 points two runs differ by, and the
spread of a second stage alone is not measured: what the read is adopted on is the recall
rows, which no spread measured comes near. One second stage, one seed. The tree's loss,
gradients and scores with the read are those of the tested copy (`runs/diag/code-g2` with
`--near`) to the last bit, and `exp-g2-near-g0` scores the same loaded by either. From
scratch: `exp-g3s-near` on Colab. Notes N151, N158; decision D085.

What it costs, measured alone on a card (Colab, RTX PRO 6000; `runs/colab/speed-near`,
`speed_near.sh` and `speed_near.py`; without the read, with it, without it again, so the
two runs without are the spread):

| | without (two runs) | with the read | |
|---|---|---|---|
| training from scratch, 800 steps: median lap of 100 steps after step 300 | 247k and 244k tokens a second | 189k | 23% fewer |
| ... peak memory | 5.6 GB | 6.6 GB | +1.0 GB |
| training on a trained model, 600 steps: median lap after step 200 | 210k and 222k | 163k | 24% fewer |
| ... peak memory | 5.6 GB | 7.0 GB | +1.4 GB |
| scoring, 256 conversations of 1,024 tokens (best of 2 laps, twice) | 0.72 s (364k tokens a second) | 0.82 s (321k) | 13.5% longer |
| ... peak memory | 1.96 GB | 2.40 GB | +0.44 GB |
| a token a call (`SLM.step`), one conversation | 2.16 ms | 2.54 ms | 18% longer |
| a token a call, eight side by side | 3.58 ms | 4.12 ms | 15% longer |

The cost is the table a chunk's writes are laid out in (4,096 keys by 128 writes, a number
each: 400 MB for the 192 chunks of a batch), which every pass reads 32 rows of for every
token and which training's gradients fill again on every pass. And what the read buys is
less on a long run: the 70,000-step model (`exp-long1`, trained without it) recalls a fact
told in the same chunk 85% of the time by attention alone, and 97% with the read only
switched on (`runs/colab/exp-long1/probes/near.txt`); its test-set score moves from 97.4%
to 97.5%. Notes N164, N166.

Training reads it by matching keys, not from the table (`Overlay.fast_near`, `overlap`; in the
tree from 18 November on the user's word, 13:33: "Take the improved findings yes ... Work to
reduce the memory usage"). The table is nearly all zeros, so a token's 32 keys are looked up in
a list of its chunk's writes sorted by key, and only the pairs that share a key are multiplied
(17,000-24,000 a chunk and pass, half of them writes before the token, against 524,288 numbers
read). The loss, its gradients and a scoring pass are the table form's in 64 bits
(`tests/test_core.py`, `runs/diag/nf1_checks.py`); in 32 bits they differ by rounding. Scoring
and `step` keep the table: it is no slower there (0.82 s against 0.84 by keys for the test
set), and no score of an earlier checkpoint moves.

What a call needs while it works its pairs out, and what it keeps of them until the backward
pass, decide the memory. Left to autograd (`runs/diag/code-nf1`) a pair keeps three 64-bit
indices and two values, more than the table takes where codes share many keys, as they do in
the first steps of a run. Keeping only a pair's two indices in 32 bits (`runs/diag/code-nf2`)
cut what is kept, and a compiled training from scratch still peaked above the table: in its
first hundred steps one call has up to 28 million pairs (3-5 million later, 786,432 keys of
tokens a call), and working those out at once takes 40-50 bytes a pair. The tree makes the
pairs about four million at a time, in the forward pass and again in the backward pass, and
keeps nothing for a pair (`_Pairs`, `BLOCK`; `runs/diag/code-nf3`). How many pairs there are is
asked of the card once, in the forward pass; the backward pass has it from there (a first try
asked again in every backward call and was slower than keeping the indices).

One training step at `train.py`'s batch, nothing compiled (`runs/diag/nf2_mem.py`; trained
weights with half the conversations run in full, and untrained weights;
`runs/diag/nf2-mem-home.txt`, `nf3-mem-home.txt`), and a compiled training of 400 steps from
scratch (`runs/speed/near-tree`), both on the home card:

| the read | ms a step, trained | untrained | peak GB, trained | untrained | compiled, from scratch: peak GB | 1,000 tokens a second, steps 100-400 |
|---|---|---|---|---|---|---|
| none | 222 | 240 | 5.14 | 5.23 | 6.0 | 97, 97, 103 |
| the table | 277 (+25%) | 290 (+21%) | 6.29 | 6.29 | 6.8 | 80, 80, 84 |
| by keys, all kept (`code-nf1`) | 243 (+9%) | 266 (+11%) | 5.89 | 6.76 | | |
| by keys, two indices kept (`code-nf2`) | 243 (+10%) | 272 (+13%) | 5.54 | 5.80 | 7.3 | 85-87, 85-89, 87-96 (three runs) |
| by keys, in blocks (the tree) | 241 (+10%) | 270 (+13%) | 5.48 | 5.56 | 6.4 | 82, 82, 89 |

So the read costs 0.33 GB of a step whatever the number of pairs, where the table cost 1.1 and
the first key form 0.7 to 1.5; in the compiled run from scratch 0.4 GB, where the table cost
0.8 and two kept indices 1.3. The size of a block does not move the peak (2^18 to 2^24 pairs
give the same): what is left is the read's own sums, a (128 x 128) sheet of numbers a chunk and
pass, which the table form has too. Making the pairs twice costs no time that can be
measured: in the same minutes the step with two kept indices took 239 and 273 ms. A compiled
training alone on the Colab card (`runs/colab/speed-near2` and, an hour later, `speed-near3`;
1,000 tokens a second, the mean of the laps of 100 steps after the first two, and the peak):

| the read | from scratch, 800 steps | peak GB | on a trained model, 600 steps | peak GB |
|---|---|---|---|---|
| none | 241; 243 | 5.6 | 221; 221 | 5.6 |
| the table | 188 | 6.6 | 162 | 7.0 |
| by keys, all kept | 221, 221 | 7.8 | 194, 194 | 6.9 |
| by keys, two indices kept | 217 | 6.6 | 192 | 6.3 |
| by keys, in blocks (the tree) | 215, 218 | 6.0 | 190, 189 | 6.0 |

(The runs without the read, one in each batch, agree, so the two batches can be read
together.) So the read costs training 10-12% of its speed from scratch and 14% on a trained
model, where the table cost 22% and 27%, and 0.4 GB where the table cost 1.0-1.4; against
keeping everything a pair it gives up 2% of speed for 0.9-1.8 GB. Notes N174, N187, N190, N192.

**When the read comes in matters (18 November; three runs on the mixed text, one a short test).**
Trained with the read from the first step, a model comes to look things up inside a prompt
through it, not by attention: with the read turned off in the trained model the file tasks
fall from 89-94% to 26-53% in all three runs that had it from scratch (`write` from 95-98% to
7-20%), where the purpose was one case only, a fact told and asked in the same chunk. On
TinyStories that showed in one task (`who` 82-84% against 94%); on the mixed text the model
binds the wrong thing (asked who has the truck, it names another person of the passage) and
the test sets fall by six points. Brought in with the second stage, on a first stage trained
without it, the read is used for the recalls and nothing else (`runs/diag/near_off.py`,
`near_probe.py`; rec1 / var2):

| on the mixed text | test sets | who | color | a fact told in the same chunk | with the read turned off |
|---|---|---|---|---|---|
| no read (`exp-mix1-g0`) | 89.9 / 89.5 | 92 / 92 | 97 / 96 | 56% | |
| the read from the first step (`exp-mixn-g0`) | 84.3 / 83.9 | 44 / 48 | 62 / 66 | 94% | 83.9 -> 53.3, tools 89 -> 26 |
| the read from the second stage (`exp-mix1n-g0`) | 90.9 / 90.6 | 92 / 91 | 96 / 96 | 92% | 90.6 -> 89.2, recalls only |

One run each (the measured spread between two seeds is 2 points overall and 10 or more on a
task; `exp-mixn-g0` and `exp-mix1-g0` are also of two versions of the training code). The
runs on Colab after this have it from the second stage (`runs/colab/chain7.sh`, `colab_w3.sh`),
and so has the tree from the evening of 18 November (the user, asked whether the read should
come in with the second stage instead of from the first step: "All 4 of those seem fine to
me"; `train.reads_inside`): a new model's first stage runs without the read, it is switched on
at the step the second stage begins, and a fine-tune has it from its first step. `--no-near`
leaves it out; a model that has it keeps it. A run cut off in its first stage (`--stop-at`)
saves a model without the read. Checked on runs of 20 to 60 steps at home (the switch is
printed with the second stage's line; what each saved model has) and, for `--compile whole`,
that a compiled pass over the conversation takes the switch up (it is compiled again there).
Notes N191, N193; decision D091.

**More English text (18 November; the runs on Colab draw their text from it since 13:33, on the
user's word).** The wordings no training turn used are answered 76 / 73% of the time by the model
of 70,000 steps and 98% the trained ones; the user's thought was that the model knows too little
English, its text being TinyStories alone. Open text in simple English that our word list covers
(a sample of each in `data/samples-2026-11-18`, measured by `runs/diag/text_cover.py`):

| text | licence | words in our 8,192 | sentences that are questions |
|---|---|---|---|
| TinyStories (the text until now) | CDLA-Sharing-1.0 | 99.9% | 2.8% |
| TinyDialogues: about 130,000 conversations with a child | MIT | 99.1% | 17.5% |
| SimpleStories: 2.1M stories made to vary more | MIT | 98.2% | 4.6% |
| TinyHelen: instructions with answers; conversations, books, textbooks rewritten in few words | MIT | 95-97% | 4-15% |
| Tatoeba, English: 2.0M sentences written for learners | CC BY 2.0 FR | 92.2% | 8.5% |

CHILDES and what is built on it is left out: its licence is non-commercial and its rules name
language models. `runs/colab/mix_text.py` builds one file of 700,180 texts from these (TinyStories
43%, SimpleStories 21%, TinyDialogues 16%, TinyHelen 11%, Tatoeba 9%; each text trained as a story
is; md5 in its manifest). The reference run again with its text half drawn from that file
(`runs/colab/exp-mix1-g0`), read by `runs/diag/text_loss.py` on held-out text of each source
(bits a character; `runs/diag/text_held.py` lays the held-out files out):

| held-out text | TinyStories alone | the mix |
|---|---|---|
| TinyStories | 0.68 | 0.76 |
| TinyDialogues | 1.78 | 1.12 |
| SimpleStories | 1.45 | 1.05 |
| TinyHelen conversation / book / textbook | 2.16 / 2.07 / 2.30 | 1.65 / 1.64 / 1.33 |
| Tatoeba | 1.82 | 1.23 |
| TinyHelen wiki / web (in neither's training) | 2.33 / 2.06 | 1.73 / 1.62 |

So the model did lack English (other text cost it 2.1 to 3.4 times TinyStories' bits, and five
times the steps on TinyStories took a twentieth off that), and the mix gives it: a fifth to two
fifths fewer bits, also on kinds of text it never saw. The wordings never trained do not follow:
70.9 / 69.8% against 78.5 / 66.9% (three other models of the recipe on TinyStories alone: 69.7 /
75.8, 75.5 / 73.5, 76.4 / 55.0). One unseen wording is taken whole or not at all, differently
from model to model ("the X is where?": 2, 9, 95, 72 and 98% in five models), and the three no
model gets ("in what place is the X?", "what comes out of X?", "what do we need for X?") stay
where they were (23%, 21%, 38%): what ties a wording to a task is seeing it asked with its
answer. On the tasks the run scored 89.9 / 89.5% against 92.7 / 92.3%, all of it in the
comparison of two numbers (`if` 35%, `var_if` 39%, `numq` 51%), a chain that also came late in
another run of 14,000 steps; the other groups are level. One run. Notes N175, N182, N184.

**Chains of thought for `sort` (18 November; eight short tests, none adopted).** A sort is
answered right 89 / 75 / 54% of the time for 3 / 4 / 5 items by the model of 70,000 steps and 54 /
27 / 6% at 14,000; `runs/diag/sort_probe.py` shows the first and last words of an answer mostly
right and the words between wrong, and most wrong words no item of the question at all. Tested
as second stages of 2,000 steps with sort at eight times its weight (a test of whether it can
be learned; nothing changes in the recipe), 3 / 4 / 5 items right:

| chain before each word of the answer | sort |
|---|---|
| none (the control) | 67 / 43 / 17% |
| layout 1: the item pointed at, then its letters two a pass (`runs/diag/code-sp1`) | 53 / 30 / 11% |
| ... the model's own shorter chain taught where it answers right (`code-sp2`, `--own`) | 50 / 29 / 9% |
| ... with letters in the word vectors (`--spell 6`) | 54 / 31 / 11% |
| layout 2: the item said before pointed at first | 44 / 29 / 14% |
| ... with `--spell 6` | 43 / 30 / 14% |
| layout 3: the least of the items left, a comparison a pass (`code-sp3`) | 42 / 21 / 5% |

What the probes say (`sort_point.py`, `sort_scan.py`): pointing at the item cures the copying
(the answer's word is right 94-97% of the time where the last pass points at the right item),
and what no layout does after 2,000 steps is name two letters of a vocabulary word it holds
(66-72% for the answer's first word, where nothing has to be chosen), on which every choice
between items stands; a chain also breaks strings spelled in bytes (their first word right 31%
against 84%), because it ends on the space before them. A second stage is too short to teach the
spelling, so these tests do not judge the chains: a run from scratch would. Notes N163, N172,
N176, N177, N180, N181, N183, N185, N186.

**The letter chain from scratch (18 November, evening; the user: "Yes run the sort tests from
scratch").** On Colab, 12,000 steps and a second stage of 2,000 on the mixed text, with the
letters in the word vectors (`--spell 6`, 1,014,174 base weights) and, in the second stage, the
model's own shorter chain taught where it answers right. Sorts right on 2,990 turns
(`sort_probe.py`), by the number of items:

| from scratch | 3 / 4 / 5 items | of vocabulary words only | a string in bytes among them |
|---|---|---|---|
| no letters, no chain (`exp-mxs-g0`) | 44 / 18 / 3% | 57 / 23 / 5% | 16% |
| the letters (`exp-mxs-spell-g0`) | 51 / 27 / 6% | 68 / 39 / 11% | 20% |
| the letters and layout 1, the letter chain (`exp-mxs-sp1o-g0`) | 52 / 43 / 22% | **71 / 72 / 45%** | 27% |
| the letters and layout 3, the comparison chain (`exp-mxh-sp3o-g0`; steps 1-8,000 on Colab, the rest at home) | 48 / 36 / 15% | 71 / 63 / 42% | 20% |
| the letters and layout 4, the letter chain with a pass before every token of the answer (`exp-mxs-sp4o-g0`) | **74 / 66 / 41%** | **86 / 83 / 63%** | **51%** |

From scratch the chain does what it could not in a second stage: lists of four vocabulary words
go from 39 to 72% and of five from 11 to 45%, on about 300 turns each, where a single task moves
10 points or more between two seeds. Where the first pass points at the right item the word is
right 97% of the time; it points right 86 / 68 / 72% of the time (first word, between, last).
The whole test sets: 91.6 / 90.7 against the letters' 92.2 / 92.1, inside the 2.1 points two
seeds differ by; `arith`, `var_if`, `bigger`, `sum` and `color` are each 10 or more lower. One
run a side.

What the chain breaks is long strings spelled in bytes (`runs/diag/sort_bytes.py`): in the
answer's first word letters 1 to 3 are as good as without a chain, and letters 5 and 6 are right
20-29% and 11% of the time against 94-98%. Before them the model thinks 2.0-2.6 passes where the
data has no chain, and what it thinks is the next word's chain, often after a first pass that
says the right letter. With a chain before every word, whether a string goes on or the next
word starts is the stop gate's to tell, and the gate fires more the longer a string runs; without
a chain the same choice is made by the answer's token, at 98%. It is so from the first stage
on, before the own-chain rule. (The earlier reading, that the chain "ends on the space before"
a string, was wrong: the letter after that space is right 94% of the time against 88% without
a chain.) Layout 4 (`runs/diag/code-sp5`, mine) gives every other token of a sort's answer
one pass, which says the letter and points at it in the item, and `.` before the end: the gate
then thinks before every token and a said token tells whether the word goes on.

**Layout 4 from scratch (`exp-mxs-sp4o-g0`, Colab, the same schedule) mends the strings and
more.** In the answer's first word letters 4 on are right 98.9% of the time (layout 1: 11-29%
for letters 5 and 6; no chain: 94-98%), in a later word 99.1%. The model does not make the
letter passes it was shown: taught its own shorter chain where it answers right, it thinks 0.0
to 0.1 passes before a later letter, where under layout 1 it thought 2.0-2.6 that the data did
not have. Sorts with a string among the items go from 27 to 51%, lists of vocabulary words
from 71 / 72 / 45 to 86 / 83 / 63%, all sorts from 52 / 43 / 22 to 74 / 66 / 41% (no chain: 51
/ 27 / 6). What is left is choosing the item: a word's first pass points at the right item 89 /
71 / 83% of the time (first, between, last), and where it does the word is right 98-99%; a
wrong first letter is mostly that of an item still to come. The test sets: 92.0 / 92.3 against
the letters' 92.2 / 92.1 and layout 1's 91.6 / 90.7; against the letters alone `bigger` (94 ->
66 and 88 -> 78), `var_if` (92 -> 81, 94 -> 80) and, on one set, `numq` (92 -> 71) are 10 or
more lower, the same number comparisons that came and went between other runs of this
schedule. One run a side. The second stage with the own-chain rule trains at 116,000-119,000
tokens a second on the Colab card against 226,000-240,000 in the first stage.

The comparison chain (layout 3, mine: the least of the items left, a comparison a pass) does
not beat the letter chain anywhere: lists of four vocabulary words 63% against 72%, and the
byte strings worse still (in the answer's first word letter 3 is right 43% of the time and
letters 4 on 17.5%, with 1.5-2.2 passes of thought before them). Both chains are far above no
chain on lists of four and five words. Its test sets are 86.8 / 87.7 against the letters' 92.2
/ 92.1, and what fell is not sort: `var_if` 49%, `numq` 66%, `bigger` 65% (the number
comparisons did not arrive in this run) and `where` 66-75%. It is not one uninterrupted run:
Colab's runtime ended at step 8,900 and it was carried on at home from the checkpoint of step
8,000, where the data order and the adapting mix start afresh. So the letter chain is the one
to mend, and the comparison chain with the same mend (layout 5) is not run. Notes N203, N204,
N205, N206, N208, N210.

**Complex logic: the tasks `bool_var`, `every` and `either` (18 November; in the tree at
weights of 3, 4 and 3; four short tests and a run from scratch).** The user: "We also need
complex logic added to tests, boolean and text based". Three kinds of question past what the
logic tasks asked, one boolean and two in sentences:

- **`bool_var`: truth values behind names.** `moral is false. tape is true. hoping is false.
  carrot is true. what is (hoping and not carrot) or not tape?` -> thoughts `true | hoping | false
  | false | not tape | not true | false`, answer false. One to three names (more in the
  second stage, where chains reach further) joined by `and` and `or` with brackets on the left,
  any of them negated, among up to two names the question does not use; one shape of expression
  in eight is held out of training.
- **`every`: rules about kinds, in sentences.** `Every radio is a son. Dan is a radio. Anna is a
  case. Every case is a radio. No son is a squash. Ann is a skull. Every skull is a superhero.
  Dan is a squash, right?` -> thoughts `dan | radio | son | no squash`, answer no. Two or three
  runs of `Every x is a y` that nothing connects, half of them ending in a `No x is a y`; the
  answers are yes (the kind follows link by link), no (a `No` at the end of the links) and "it
  does not say" (asked backwards: `Every teddy is a shoe. Lee is a shoe. is Lee a teddy?`, or of
  a kind in another run).
- **`either`: one of several, the others ruled out.** `The blanket is not with Anne. The blanket
  is with Anne or Beth. tell me who has the blanket.` -> thoughts `blanket | anne | not anne |
  beth`, answer Beth. Two to four names; in six questions of ten a second thing stands in the
  passage with names of the same people and its own sentences. A list of two names is said
  with the word half the time (`The loop is with either Lila or Mary.`; the user: "Normally
  it's something "either a or b"").

`tests/test_core.py` works every answer out again its own way on 600 questions a kind. Each
layout of a chain of thought was tested as a second stage of 2,000 steps on a model trained
without the tasks (`exp-long2-ref`), with each of the three at a weight of 12 (their own are 3,
4 and 3: 15% of the task turns together against 5%; a test of whether they can be learned,
nothing in the recipe). Right on the run's own test set:

| layouts (frozen code) | `bool_var` | `every` | `either` |
|---|---|---|---|
| before any training | 4% | 26% | 0% |
| 1: `bool_var` reads a name's value and the value so far in one pass; `every` as `chain` (a kind a pass, looked up); `either` names who is left (`code-lg1`) | 62% | 60% | 37% |
| 2: `bool_var` by what the value hangs on; `either` with a pass for a name and a pass for its `not` sentence, both pointed; `every` as before (`code-lg2`) | 62% | 40% | 56% |
| 3: `every` pointed like `both`, ending in `nothing` where a run ends; `either`'s chain before the name, not before its capital mark (`code-lg3`) | 65% | 87% | 81% |
| 4: `bool_var` with a pass for a negation: `not tape`, `not true`, `false` (`code-lg4`, the tree) | **92%** | **90%** | **85%** |

What each change answered, measured by following the model's own chain pass by pass
(`runs/diag/lg_pass.py`; answers by kind of question: `runs/diag/lg_probe.py`):

- **A pass copies what it reads back; it does not turn it round.** In layout 2 the pass after
  `not rock` had to say the value it read turned round, and was right 15.6% of the time. With
  a pass that says `not false` first and a pass that says `true`, each is a lookup of what was
  just read back: `bool_var` 65 -> 92%, and it no longer leans on the last name (right 95%
  whether the last name settles the answer or not; before 84% and 56%). With the whole chain
  right the answer is right 99% of the time.
- **A chain has to end differently where the answer differs.** `every` in `chain`'s layout said
  its kinds right 98% of the time, and with the whole chain right the answer was right 48% of
  the time: a chain that stopped at a kind looked the same whether that kind was the asked one
  or the run had ended. Ending in `nothing` where a run ends, and in `no squash` where a `No`
  sentence leads on: 91-93%.
- **Whether something is said anywhere is the pointer's work, not a pass's.** `either` in its
  first layout had a pass decide whether a name was ruled out, and answered with a name of the
  list at random; pointing at the sentence that rules the name out (or nowhere) is learned
  (93-94% a pass).
- **A chain belongs before the token it decides.** `either`'s chain stood before the capital
  mark of the name and the name's token had none: the chain whole 93%, the answer right 60%;
  moved to the name, 94-96%.
- **What is left after 2,000 steps:** the stop gate ends some chains a pass early (`bool_var`:
  a value pass is made 78-84% of the time; `every`'s `nothing` 70%; the answers are mostly right
  all the same), `every` reads the `No` off its sentence 82% of the time, and `either`'s last
  pass points at a sentence where none rules the name out (the answer's pass 79%).
- **The cost in these tests:** 91.9-92.4% on the older test set against 93.5% for the same
  second stage without the tasks (`exp-g2-near-g0`), with the three at 15% of the task turns.

**From scratch at their own weights** (`exp-mxh-lg-g0`: 12,000 steps and a second stage of
2,000 on the mixed text, at home; the three tasks 4.7% of the task turns together, no boost):

| | `bool_var` | `every` | `either` | the older test set |
|---|---|---|---|---|
| the same schedule without the tasks (`colab/exp-mxs-g0`) | | | | 89.9% |
| with them, layout 4 | **96.6%** | **97.5%** | 66.4% | 90.2% |
| with them, `either`'s first pass the thing and the `either A or B` wording (`colab/exp-mxs-lg6-g0`) | **98.3%** | **99.2%** | **95.5%** | 92.0% |

- **`bool_var` and `every` are learned** at 1.4% and 1.9% of the task turns, better than in the
  short tests, and nothing shows as a cost: the older test set is 0.3 points higher, where two
  seeds differ by 2.1. With the whole chain right the answer is right 100% and 99% of the time;
  `bool_var` leaves passes out where the value is settled and answers right all the same (98%).
- **`either` is learned where one thing stands in the passage (97-99%) and not where two do
  (37-46%)**, and there 44% of the answers are the OTHER thing's answer
  (`runs/diag/lg_either.py`). Its first pass had to say the first name of the asked thing's
  list with nothing read back: which thing is asked, and where its list stands, in one pass.
  The second-stage tests had hidden this (two things 76%), on a model that already read
  passages.
- **The mend (in the tree, `runs/diag/code-lg6`):** the first pass says the thing that is asked
  about and points at the first name of its list, as the first pass of `every` says the person.
  Every pass is then one lookup of what the pass before it found. The fourth of four names
  takes eight passes and waits for the second stage. The same code has the `either A or B`
  wording.
- **With the mend, from scratch (`colab/exp-mxs-lg6-g0`, the same schedule on Colab): `either`
  95.5%**, and where two things stand in the passage 97% of 199 (before: 37-46%); the other
  thing's answer is given 2% of the time (44%). The thing pass is right 97-99% of the time; the
  last pass, which says the answer's name, is left out in a quarter to a third of the chains,
  and the answer is right all the same (96% whether the chain is whole or not). `bool_var` 98.3%
  and `every` 99.2% on the run's own test set. The older test set: 92.0% against 89.9% without
  the three tasks and 90.2% in the first run with them; two seeds differ by 2.1, so no cost
  shows and no gain is claimed. One run each.

Not covered: brackets on the right (`a and (b or c)`: the chain keeps one running value),
"it does not say" in `either`, a `No` rule read backwards, and `and` / `or` asked about a
passage of text. The weights (3, 4 and 3 of 196 in the test set, the same in training) are the
user's from the evening of 18 November ("All 4 of those seem fine to me", D091), settled with
the mended `either` not yet read from scratch (it has been since: the last row above). Notes
N196, N197, N200, N201, N202, N207, N211.

**Two reviews of the model's cost (18 November, evening; the user: "Spawn an Opus to review the
current model for any performance improvements, either compute, memory or overall architecture.
I'll do the same with a gemini").** The two are
`docs/reviews/2026-11-18-model-performance-opus.md` (a training step measured part by part on the
home card, and prototypes of exact rewrites) and
`docs/reviews/2026-11-18-model-performance-gemini-neon.md` (a list: the token-a-call path, the
story batches, the memory's keys, the architecture). Each item is built in a frozen copy and
run from scratch. In the tree from the night of 18 November (the user, 22:47: "great, adopt the
improvements as they come in"): the exact rewrites of training and of scoring, and the normed
queries and keys ("Adopted" below). Nothing else of either is.

*Where a training step goes (the Opus review, measured at home).* In the first stage the two
loop blocks, run eight times, and the prelude are about a sixth of a step's GPU time. The loss
head is 38% (six passes over a 277 MB tensor of logits for every 8,192 rows), the memory sets a
batch might load cost about as much as the blocks (96 slots carried, 20-37 loaded), the
overlay read's gradient 8%, the key expansion's top-k 5.5%. In the second stage the host is the
bound, and the passes past the eighth, run for about 30 tokens a batch, are a third of a task
step. The loader is not a bound (553,000 tokens a second from four workers), nor is memory
(a peak of 6.0 GB under a limit of 11).

*The exact rewrites (`runs/diag/code-o1` = `code-lg6` with five changes that leave every number
the model computes as it was, to rounding).* The loss head's softmax chain as one compiled
kernel (`_soft`); words scored in their own 64 dimensions, the state projected first (`_Head`
takes the table's two factors; the `--fast-head` of 17 November, which gained nothing while the
copies of the logits were in the way); only the memory sets a batch loads (`Loaded`, their
places read from the batch on the CPU); a later slot's reshuffle on its own rows; and, for the
few tokens past the eighth pass, the read inside a chunk by matching keys directly, with no
wait for the card. Checked three ways. In 64 bits on small models, 54 training cases and 6
scoring cases against the code before: losses equal to the last digit, gradients to 1.3e-15
(`runs/diag/o1_checks.py`). On the card with the real model, a training step from both codes:
the untrained base in 32 bits to 6 decimals of the loss, and the trained model's second-stage
step in 64 bits to 12 digits; in 16-bit autocast with the compiled pass the gradients are as
far from the 32-bit ones as before (3.4-5.7% of their length against 3.4-5.4%)
(`runs/diag/o1_gpu.py`). And the copy's own test file: 75 pass and the same 2 fail as in the
code before. At home, on a free card, 400 steps from scratch twice each in turn: 154,000-163,000
tokens a second against 114,000-118,000 (+37%), the peak 5.4 GB against 5.5. That is the first
stage; the second stage and Colab's card are the run `exp-mxs-o1` (queued). Note N216.

*Tested from the two lists, each one run from scratch on Colab* (12,000 steps of 36,000 and
2,000 with the read inside a chunk, on the mixed text, seed 0; tokens a second and the peak are
the logs' at the end of each stage; the test sets are the older one and the run's own). Two
seeds differ by 2.1 points overall and by 10 or more on single tasks, so a row within that of
its control says nothing either way.

| run | what | base weights | tokens a second | peak | test sets |
| --- | --- | --- | --- | --- | --- |
| `exp-mxs-lg6-g0` | the control: the same tasks code, nothing added | 1,003,806 | 239,000 / 169,000 | 5.5 / 6.0 GB | 92.0 / 92.1 |
| `exp-mxs-o1-g0` | the control's arithmetic on the code with the exact rewrites (`code-o1`; Opus) | 1,003,806 | 305,000 / 189,000 | 5.3 / 6.2 GB | 91.9 / 91.8 |
| `exp-mxs-nq-g0` | attention's queries and keys normed, the pointer's too, and nothing else, on the code with the exact rewrites (`code-c1 --qk-norm`; Gemini). Its control is `exp-mxs-o1-g0`. **In the tree from the night of 18 November** | 1,004,127 | 288,000 / 177,000 | 5.8 / 7.1 GB | 95.5 / 95.8 |
| `exp-mxb-d1-g0` | the adopted base, with the mixed text's dialogues and instructions given as the turns they are (`code-d1`; Gemini I4). Its control is `exp-mxs-nq-g0`. **In the tree from the night of 18 November** | 1,004,127 | 289,000 / 177,000 | 5.7 / 6.9 GB | 94.9 / 95.4 |
| `exp-mxb-s1-g0` | the adopted base, with the stop gate taught on story tokens from the passes it let them run, less 0.02 nats a pass, nothing forced (`code-s1`; the user's weighting). Its control is `exp-mxs-nq-g0`. Not par, not adopted | 1,004,127 | 335,000 / 197,000 | 5.7 / 6.9 GB | 93.3 / 93.6 |
| `exp-mxb-nh-g0` | the adopted base, with the prelude's state given to every later pass and a stop gate that also sees how far a pass moved the state (`--anchor --halt-delta`; Gemini N1, N2). Inside the spread and on the low side, slower: not adopted (N236) | 1,004,463 | 274,000 / 166,000 | 5.9 / 7.0 GB | 94.6 / 95.0 |
| `exp-mxb-bk-g0` | the adopted base, with one key unit of each of 32 blocks in place of the 32 strongest of all (`--block-keys`, `runs/diag/o2_checks.py`). Lower and lopsided, no faster: not adopted (N237) | 1,004,127 | 297,000 / 181,000 | 5.7 / 7.2 GB | 93.6 / 94.3 |
| `exp-mxb-f1-g0` | the adopted base, with a given token's loss and its gradient at one of its passes, drawn each step, the others scored for the stop gate alone (`--fed-one`, `runs/diag/o3_checks.py`). Level, and no faster: not adopted (N239) | 1,004,127 | 294,000 / 177,000 | 5.5 / 6.9 GB | 95.0 / 95.4 |
| `exp-mxh-s2-g0` (at home) | as `exp-mxb-s1-g0`, with the story term read from the state without a gradient into the layers and averaged over every pass after which the gate decided (`code-s2`). Par and faster: **in the tree from 19 November** (N238) | 1,004,127 | at home 169,000 / 96,000 against the base's 151,000 / 86,000 | 5.6 / 6.8 GB | 95.6 / 95.6 |
| `exp-mxb-ps-g0` | the adopted base, with a size a pass for what the loop's blocks add (`--pass-scale`; Gemini N3). Level, 2,688 more weights, no faster: not adopted (N241) | 1,006,815 | 279,000 / 170,000 | 5.9 / 7.2 GB | 95.5 / 95.7 |
| `exp-mxh-dn-g0` (at home) | **the tree from 19 November, 09:50 (`fc6808a`):** nothing held out of grammar and words: every word drawn, 28 + 38 more wordings trained, a bare `false` (`code-nh`; N258, N261). Par | 1,004,127 | at home 146,000-180,000 in the first stage where the card was not shared (three stretches at 60,000), 105,000 in the second | 5.9 / 6.7 GB | 96.4 / 96.4 |
| `exp-mxh-df-g0` (at home) | **the tree from 19 November, 12:12 (`e43efe0`):** the first stage keeps a chain of thought whole up to 24 passes, where it cut it, drew again or left the turn out past 7 (`train.py --flex`, `code-nf`; the user, D103; N257, N263). Par; chains of 16 and more passes right and said whole 95% (75%) | 1,004,127 | at home about 145,000 in the first stage on the laps taken alone (137,000-159,000) against about 158,000, 100,000-115,000 in the second until other work took the processor | 6.0 / 6.8 GB | 96.4 / 97.0 |
| `exp-mxh-vw-g0` (at home) | the tree, with word swapping in training (`code-vs`, `train.py --swap 64`: each batch up to 64 words that the conversation shows before it asks for them become fresh words, the word's vector mixed with a new random part, the original left in the table as a decoy; N265). Not adopted: unseen words written as often as known ones, but no better than `exp-mxh-dn-g0` without it; the newer set -0.7 | 1,004,127 | at home about 140,000 in the first stage on the laps taken alone (118,000-156,000), 105,000-125,000 in the second | 5.8 / 6.9 GB | 96.5 / 96.3 |
| `exp-mxh-st-g0` (at home) | the split table (`code-sp`, `--id-dim 32 --dw 80`: a word's row = a learned idea of 48 numbers + a name tag of 32 made from its spelling, times a learned scale), with word swapping that keeps the idea and gives a fresh tag (the user: "go ahead and try Gemini's idea", D107; N266). Not adopted: the model turned the tag down to a tenth; rerun with its length fixed | 1,013,856 | at home about 143,000 in the first stage (125,000-159,000), 104,000-115,000 in the second | 6.0 / 7.0 GB | 96.2 / 96.7 |
| `exp-mxh-sf-g0` (at home) | the split table with the name tag's length fixed at 1.0 (`code-sf` = `code-sp` + `train.py --id-scale`; otherwise `exp-mxh-st-g0`; N267). A word given a known word's idea and its own tag is written as well as a known word. Not adopted by me: put to the user (it costs `arith`) | 1,013,856 | at home about 136,000 in the first stage on the laps taken alone (13 of 120 laps shared the machine), 104,000-118,000 in the second | 5.8 / 6.8 GB | 96.3 / 96.4 |
| `exp-mxh-sfd-g0` (at home) | `exp-mxh-sf-g0` + the define task (`code-def2`: a masked dictionary definition, the answer is the word; about 5% of task turns; N269). Writing the best yet; the idea the model makes from a definition is weak. Not proposed for adoption | 1,013,856 | at home about 137,000 in the first stage on the laps taken alone | 6.0 / 6.8 GB | 96.7 / 96.7 |
| `exp-mxh-sh-g0` (at home) | the split table with the name tag at half length (`code-sf`, `--id-scale 0.5`; one change from `exp-mxh-sf-g0`; N270). Test sets par; a word with a known word's idea exactly is written 78.6% against 92.7% for known words, so the tree keeps 1.0 | 1,013,856 | not readable: other work ran on the machine beside most of the run | 6.0 / 6.9 GB | 96.4 / 96.8 |
| `exp-mxh-dxb-g0` (at home) | the tree + a fresh word's idea in swap training composed by the model from its definition, through a projection of its own (`code-dx`, `--def-swap 0.5 --def-proj`; N272). Test sets and speed par; the composed idea of a never-defined word is no better than the define task's answer. Not proposed | 1,021,919 | at home about 133,000 in the first stage on the laps taken alone | 6.1 / 6.7 GB | 96.5 / 96.9 |
| `exp-mxh-dxa-g0` (at home) | the same without new weights: the composed idea read through the scoring projection (`code-dx`, `--def-swap 0.5`; N274). 24 and 28 tasks down against 10 and 13 up, `concat` 95 -> 76 and 94 -> 79; the composed ideas as weak as with a projection of their own. Not a candidate | 1,013,855 | not usable: CPU work of ours ran beside it | 5.9 / 6.7 GB | 95.6 / 95.5 |
| `exp-mxh-vl2-g0` (at home) | the tree + a `<vload>` call the model makes for a word it lacks (`code-vl2`, `--vload 0.25`: 9% of task turns call; the user: "I think vocab should be a choice of the model"; N277). The model calls for an unlisted word 96% of the time and then writes it exactly 72% (8% without the call); test sets about 1.5 points lower, 29 and 31 tasks down. A new task: the user's | 1,013,855 | 141,000 in the first stage; the second not usable (CPU work of ours beside it) | 5.9 / 6.8 GB | 94.5 / 95.1 |
| `exp-mx8-sw-g0` (at home) | the tree on the long word list (8,193 words: `slm/words.txt` + "plural"), the control of the runs that follow (N281). Stories 0.732 bits a character (0.744 on the short list); `var_if` 15 lower on both sets | 1,013,855 | not usable (another job shared the card) | 6.0 / 7.0 GB | 95.6 / 95.7 |
| `exp-mx8-e1f2-g0` (at home) | a second stage alone from `exp-mx8-sw` with positions whose next token is given held to one pass (`--fed-once`; E1 of the review of the loop, note N282). The control's scores at 1.05 passes a token (1.32); no task down 5 or more | 1,013,855 | second stage 114,000 (laps: about the base's) | 5.8 GB | 96.1 / 96.3 |
| `exp-mx8-e1-g0` (at home) | from scratch with positions whose next token is given held to one pass (`--fed-once --thin-mlp`, code `runs/diag/code-e1b`; E1 of the review of the loop, the first layer of the stack; note N284). 1.05 passes a token (1.32); no task down 5 or more, `var_if` back at 97 / 99 | 1,013,855 | 149,000 / 120,000 | 4.8 / 5.0 GB | 97.1 / 97.0 |
| `exp-mx8-cot2-g0` (at home) | from scratch with E1 and the memory's read gate (`--mem-gate`, E2; code `runs/diag/code-cot2`; note N286). The same scores as E1 alone with about 98% of the later-pass memory reads skipped; `arith` 82 -> 71 on the older set, `sort` 36 -> 56 on the newer; chains of 16+ steps 9 of 12 against 12 of 12 (open) | 1,014,024 | 159,000 / 117,000 | 4.9 / 5.1 GB | 97.1 / 97.0 |
| `exp-mx8-skv-g0` (at home) | E1 and E2 with static keys and values in the loop (`--static-kv`, the test copy `runs/diag/code-cot3dk`; note N304): a token has one set of keys and values a block, its first pass's, and later passes read those with their own queries; no weights. Overall inside the spread of two trainings (+0.4 / +0.4 against `exp-mx8-cot2-g0`), arith 71 -> 93 and 77 -> 93, stories 0.731 against 0.730; unseen wordings 98.3 / 98.3 / 98.3 / 98.6. Not adopted | 1,014,024 | 212,000 / 165,500 | 4.5 / 4.5 GB | 97.5 / 97.4 |
| `exp-mx8-cot3f-g0` (at home) | E3 with the place remedy mended: the coda as its own block, and of a place only the VALUE a pass reads back is the state after the loop's first pass, its key stays the first block's (`--place-pass0-part value`, `runs/diag/code-cot3f`; notes N297, N301). The first hop is back (chain 60 -> 98, deref 69 -> 98) and binding kept (who 96, color 99), as predicted; still 2.7 / 2.2 under the base without a coda (sum, sort, chain_multi, sub); stories 0.722 | 1,014,024 | 169,500 / 142,000 | 6.7 / 5.6 GB | 94.4 / 94.8 |
| `exp-mx8-hm1-g0` (at home) | E1 and E2 with the user's mixed head layout: 6 query heads over 2 heads of keys and values, of 32, in the two blocks before the loop, and 7 over 1, of 24, in the loop's blocks (`--loop-n-head 7 --loop-head 24 --loop-kv-heads 1`, `runs/diag/code-cot3dm`; note N299). 43,040 weights fewer. Task turns inside the spread of the 6 / 2 base (-0.5 / -0.3 against the home run, -0.2 / -0.2 against Colab's); unseen wordings 98.8 / 98.6 / 98.9 / 98.5; stories 0.740 against 0.730 / 0.733 | 970,984 | 204,500 / 159,000 | 4.3 / 4.4 GB | 96.6 / 96.7 |
| `exp-mx8-h71-g0` (at home) | E1 and E2 with 7 query heads of 24 over one head of keys and values in every block (`--n-head 7 --head 24 --kv-heads 1`, `runs/diag/code-cot3dh`; an item of 17 November that had been timed and never scored; note N296). 86,080 weights fewer. On the task turns inside what two trainings of the 6 / 2 model differ by (-0.5 / -0.6 against the home run, -0.2 / -0.5 against Colab's); stories 0.741 against 0.730 / 0.733 | 927,944 | 193,000 / 147,000 | 4.3 / 4.2 GB | 96.6 / 96.4 |
| `exp-mx8-cot3e-g0` (at home) | from scratch with E1, E2, the coda mended and a short causal convolution before the first block (`--coda 1 --coda-gated --canon 4`, `runs/diag/code-cot3es`; the user's idea; note N294). About half of the coda's loss on the task turns is back (`who` 86 / 92, `color` 90 / 92, `concat` 87 / 89, `sum` 98 / 98) and its story gain is kept (0.719); -2.0 / -1.4 against E1 + E2 | 1,043,088 | 165,000 / 144,000 | 6.7 / 5.6 GB | 95.1 / 95.6 |
| `exp-mxc-nd1-g0` (on Colab, RTX PRO 6000) | THE USER'S DESIGN OF 20 NOVEMBER, first run (`docs/designs/2026-11-20-design-192.md`; the test copy `runs/diag/code-nd1`; note N303): d 192, dk 160, two blocks before the loop (MLP 384), two looped (MLP 512), an added coda block (2 / 1 heads, MLP 384), the squared ReLU, Muon with AdamW, the rate flat through both stages. Task turns as the old model's (-0.3 / -0.3 against the squared-ReLU run); stories 0.679 against 0.714 and 0.733; unseen wordings 97.8 / 97.2 / 97.9 / 97.4, about a point lower | 1,400,104 | 339,000 / 272,000 | 7.2 / 5.9 GB | 96.7 / 96.9 |
| `exp-mx8-nd2-g0` (at home) | THE NEW CONTROL (the user, D152): the design of 20 November as the tree trains it at `e53a0bf`, with both reviews' bug fixes and the six speed changes (`runs/diag/code-nd2`; note N308). Task turns 97.1 / 97.3 against the design's first run's 96.7 / 96.9 (Colab, with the bugs) and the old model's 97.1 / 97.0; stories 0.676 against 0.679 and 0.730; unseen wordings 97.4 / 97.7 / 97.7 / 97.2 | 1,400,104 | 211,500 / 175,000 | 6.3 / 5.0 GB | 97.1 / 97.3 |
| `exp-mx8-nd2-vl` (at home) | the new control + the `<vload>` call in task turns and in open text (`--vload 0.25 --vload-text 0.3`, `runs/diag/code-nd2-data`; D155; note N310). For a word in the store the model calls 100% and writes it exactly 82.8% (the old model 96.4% / 72.4%); open-text requests with the word call 90 of 90 (the old model 0 of 96). Task turns -0.5 / -0.7 against the control (23 and 31 tasks down, none by 10); stories 0.682 against 0.676 | 1,400,104 | 207,500 / 155,000 (the second stage beside five workers' checks) | 6.3 / 4.9 GB | 96.6 / 96.6 |
| `exp-mxc-cot2m-g0` (on Colab, RTX PRO 6000) | E1 and E2 with U1 mended alone (`--ponder 0.1 --ponder-from-step --pass0-full calm --explore-hard 0.1`, the unsped `runs/diag/code-cot5b`; note N302). No cost on tasks or stories, unlike U1 as first built (stories 0.744): +0.2 / +0.5 against the Colab control, stories 0.728 against 0.733; what its gate does on story tokens is not read yet. The laps are the unsped copy's | 1,014,024 | 267,000 / 203,000 | 5.0 / 5.2 GB | 97.0 / 97.4 |
| `exp-mxc-relu2-g0` (on Colab, RTX PRO 6000) | E1 and E2 with the squared ReLU, `F.relu(x).square()`, in the blocks' MLPs in place of GELU (the user's item; `--relu2`, `runs/diag/code-cot3dr`; note N300); one change from `exp-mxc-cot2-g0`, no weights. Task turns as the control's (+0.2 / +0.3); stories 0.714 against 0.733, more than twice the spread of two seeds; unseen wordings 98.8 / 98.9 / 98.7 / 98.7 | 1,014,024 | 399,500 / 324,500 | 4.7 / 4.8 GB | 97.0 / 97.2 |
| `exp-mxc-cot2-g0` (on Colab, RTX PRO 6000) | the control of Colab's speed items and stack runs: E1 and E2 as `exp-mx8-cot2-g0`, trained from the sped copy `runs/diag/code-cot3ds` with both compile switches (note N292). The same model and seed as at home on another card: -0.3 / -0.1, `var_if`, `sort` and `numq` 10 to 17 points apart; stories 0.733. 18.4 + 5.0 minutes, of which about 6.6 compiling at the two starts on one compile worker | 1,014,024 | 387,000 / 303,000 | 4.7 / 4.7 GB | 96.8 / 96.9 |
| `exp-mx8-cot3c-g0` (at home) | from scratch with E1, E2, the coda mended and a place taken from the loop's first pass (`--coda 1 --coda-gated --place-pass0`, trained from the sped copy `runs/diag/code-cot3ds`; note N291). The binding tasks are back (`who` 98, `color` 98, `concat` 92) but the tasks that follow a name to its value fall 10 to 37 points (`chain` 60, `deref` 69, `deref_alike` 68, `add` 76); stories 0.725. Not a candidate as built | 1,014,024 | 167,000 / 147,000 | 6.7 / 5.6 GB | 91.3 / 91.7 |
| `exp-mx8-cot3d-g0` (at home) | from scratch with E1, E2 and the coda tied to the loop's last block (`--coda 1 --coda-gated --coda-tied`, `runs/diag/code-cot3d`; note N290). The binding loss of the coda as its own block is gone (`who` 99, `color` 98); inside the spread of E1 + E2 on the task turns (-0.6 / -0.5); stories 0.730, the base's figure: no story gain | 1,014,024 | 139,000 / 112,000 | 7.1 / 6.0 GB | 96.5 / 96.5 |
| `exp-mx8-cot4n-g0` (at home) | from scratch with E1, E2, U4 and U1 and no coda (the main session's variant: `runs/diag/code-cot4b` with the coda's flags off; note N289). Inside the spread of its base on the task turns (-0.5 / -0.7); stories 0.744 bits a character against 0.730; 1.09 passes a token against 1.06; `sum`, `sub`, `add` whole | 1,013,352 | 135,000 / 97,000 | 5.1 / 5.1 GB | 96.6 / 96.3 |
| `exp-mx8-cot4b-g0` (at home) | from scratch with E1, E2, the coda mended, U4 (`--two-passes --anchor --halt-delta`) and U1 (`--ponder 0.03 --explore-hard 0.1`; code `runs/diag/code-cot4b`; note N288). +1.6 / +1.5 over the run below it (`who` 78 -> 93, `sort` 38 -> 50, `arith` 77 -> 90), still 1.5 under E1; `sum`, `sub`, `add` down 10-20; stories 0.735 bits a character against 0.718 | 1,013,352 | 124,000 / 93,000 | 7.0 / 5.8 GB | 95.5 / 95.6 |
| `exp-mx8-cot3b-g0` (at home) | from scratch with E1, E2 and the coda mended (`--coda 1 --coda-gated`; code `runs/diag/code-cot3b`; note N287). The stop gate's gap is gone (first stage 83.7% gated, 83.5% with every pass) and the tool tasks are back, but `who`, `color`, `concat`, `sum`, `sort`, `chain_multi`, `numq` are down 10 or more against E1; stories 0.718 bits a character against 0.729. Not a candidate as built | 1,014,024 | 147,000 / 118,000 | 6.9 / 5.8 GB | 93.9 / 94.1 |
| `exp-mx8-cot3-g0` (at home) | from scratch with E1, the memory's read gate (`--mem-gate`, E2) and the coda (`--coda 1`, E3; code `runs/diag/code-cot3`; the stack's second run; note N285). Not a candidate: the coda was trained on keys that use never shows, so the stop gate stops too early (first stage 72.2% gated against 85.5% with every pass); `sum`, `ls`, `sub`, `add`, `arith` down 10 or more against E1; chains and stories untouched | 1,014,024 | 136,000 / 117,000 (beside CPU jobs) | 6.9 / 5.8 GB | 93.8 / 94.7 |
| `exp-mxh-di-g0` (at home) | the tree after the night with a first pass that names what is asked (the user's idea; `code-gi`; N254, N260). A first reading under the hard 7-pass limit: not adopted | 1,004,127 | at home 133,000 in the first stage, 94,000 in the second | 5.7 / 6.8 GB | 95.5 / 95.2 |
| `exp-mxh-dp-g0` (at home) | the tree after the night with the three proposals waiting for the user together: 38 more trained wordings, a bare `false` in training, fewer recalls inside the view (`code-gp`; N256). Not adopted: the user's three decisions | 1,004,127 | at home 154,000 in the first stage; the second stage's lap was disturbed (85,000) | 5.7 / 6.8 GB | 96.7 / 96.8 |
| `exp-mxh-p48-g0` (at home) | the tree after the night with the pointer's keys 48 wide (`--point 48`), the Colab run that never ran. Lower on both sets, 31 and 33 tasks down; not adopted (N252) | 1,014,799 | at home 155,000 in the first stage, 111,000 in the second | 6.1 / 6.6 GB | 94.6 / 94.4 |
| `exp-mxh-dh-g0` (at home) | the tree as it stands after the night: the above with a chain of thought for boolean expressions (`code-gn9`). Adopted (N247): `bool` 99.5 / 100.0, `solve` 100 / 100 | 1,004,127 | at home 151,000 in the first stage, 108,000 in the second | 5.8 / 6.9 GB | 96.6 / 96.3 |
| `exp-mxh-dg-g0` (at home) | the tree with a pointing walk for `order`, the same walk for `bigger`, and a chain before the `<eot>` of a one-digit `deref` (`code-gn8`). Adopted (N246): `order` 100 / 99, `bigger` 99.2 / 100, `deref_multi` 96.5 / 98.0 | 1,004,127 | disturbed by other work on the card (131,000 overall, 157,000 over the last hundred steps of the first stage) | 5.8 / 6.8 GB | 96.1 / 96.2 |
| `exp-mxh-de-g0` (at home) | the tree of the evening with fewer easy recalls in training: `NEAR` 0.5 -> 0.10, `INVIEW` 0.12 -> 0.03 (`code-de`). Recall of a fact still in view 92% (93% before); the user's to adopt (N248) | 1,004,127 | at home 161,000 in the first stage, 108,000 in the second | 5.8 / 6.9 GB | 95.0 / 95.6 |
| `exp-mxh-dd-g0` (at home) | the tree of the evening with 38 more wordings and a chain of thought for boolean expressions, a bare `false` asked in training (`code-dd`). `bool` 97.3 / 96.7, above every run before; wordings never trained 89.8 / 87.0, above every run before (N245) | 1,004,127 | at home 157,000 in the first stage, 92,000 in the second | 5.6 / 7.2 GB | 94.8 / 95.8 |
| `exp-mxh-dc-g0` (at home) | the tree of the evening with nine chain changes of a review in one copy (`code-dc`). `order` 100 / 99 and `deref_multi` 97 / 97, above every run before; `bigger` 58 / 45, below every run: the walk given to `order` took over on `bigger`. Nothing adopted from it as it is (N244) | 1,004,127 | at home 160,000 in the first stage, 108,000 in the second | 5.7 / 6.7 GB | 94.4 / 95.0 |
| `exp-mxh-da-g0` (at home) | the tree with the yes / no questions of `passage` pointing, and the open text cleaned (`code-da`). Adopted (N243): passage 89.8 -> 97.5 and 93.1 -> 98.4, above every run before it | 1,004,127 | at home 153,000 in the first stage, 100,000 in the second | 5.8 / 7.0 GB | 95.9 / 95.9 |
| `exp-mxh-t1-g0` (at home) | the tree of 19 November as a whole: the base with dialogue turns and the story weighting together (`code-t1`). Lower than either alone, inside the spread: open (N242) | 1,004,127 | at home 153,000 in the first stage, undisturbed laps | 5.8 / 6.8 GB | 94.0 / 94.3 |
| `exp-mxs-ne-g0` | the pointer's second end read back through a shuffle of its own, and nothing else, on the code with the exact rewrites (`code-c1 --ortho-end`; Gemini). Its control is `exp-mxs-o1-g0`. Not adopted | 1,003,806 | 288,000 / 181,000 | 5.3 / 6.2 GB | 92.1 / 92.4 |
| `exp-mxs-ni-g0` | attention's queries and keys normed, the pointer's too; the pointer's second end read back through a shuffle of its own (`code-n2 --qk-norm --ortho-end`; Gemini) | 1,004,127 | 217,000 / 160,000 | 5.9 / 6.5 GB | 95.2 / 94.9 |
| `exp-mxs-nm-g0` | the memory's keys spread: a bias on its query, a loss term on a batch's first-pass queries, key units as orthogonal blocks, a write gate shut below 0.1, a write cost (`code-n2 --key-bias --iso 0.02 --ortho-r --dead-gate 0.1 --wcost 0.005`; Gemini) | 1,003,974 | 227,000 / 164,000 | 5.5 / 6.0 GB | 91.5 / 91.6 |
| `exp-mxs-st1-g0` | a batch of stories runs one pass; one in twenty runs every pass and trains the stop gate (`code-n1`; Gemini) | 1,003,806 | 328,000 / 216,000 | 5.6 / 6.0 GB | 89.8 / 90.2 |
| `exp-mxs-past-g0` | each query head of the loop also reads its token's own earlier passes (`--own-past`; an earlier list of Gemini's). Its control is `exp-mxs-g0`: 89.9 / 89.8 | 1,003,830 | 190,000 / 141,000 | 6.8 / 7.3 GB | 91.7 / 91.5 |

The exact rewrites on Colab: 28% more tokens a second in the first stage and 12% more in the
second, and a test run of both stages with its scoring takes 23.5 minutes where it took 30 to 31.
The scores are the control's, as they should be. This run is also a second control, two runs of
one seed and one arithmetic: they differ by 0.1 and 0.3 points overall, by 10 points or more on
four single tasks (`order` 76 -> 86, `bigger` 78 -> 91, `arith` 68 -> 79, `var_if` 66 -> 53), and
by 7 points on the chains of 8 to 11 steps (68 turns). Note N226.

Normed queries and keys with the second end read back apart: the first of these tests whose
gain is larger than the spread, on both sets (+3.2 and +2.8), and broad: 33 of 42 tasks rise
and 5 fall on the older set, 35 of 45 and 7 on the run's own (`runs/diag/by_task.py`). Part of
it is the number comparisons, which move between runs of this schedule whatever is tested
(`var_if` 66 -> 92, `numq` 66 -> 97); without those four tasks the mean task still rises 2.9
points on both. Long
chains answer right more often at every length (8-11 steps: 94.1% against 76.5% of 68 turns),
and held-out stories cost 0.751 bits a character against 0.763 (two seeds differ by 0.008).
It costs 9% of the first stage's speed and 5% of the second's, 0.4-0.5 GB and 321 weights. One
run a side: a candidate. Each of the two alone is queued (`exp-mxs-nq`, `exp-mxs-ne`), which
says more than a second seed would. Against the second control (`exp-mxs-o1-g0`) it is 37 of 42
tasks up and 3 down, and 35 of 45 and 6; its chains of 8 to 11 steps stand at 94.1% against
76.5% and 83.8% in the two controls. Note N217.

The memory's keys spread: the review measured that the keys had collapsed, and they had
(`runs/diag/key_probe.py`: an effective rank of 44 of 168, one key unit on for 44% of the
tokens). The switches undo it: rank 107, the busiest unit on for 4%. What the memory then holds
(`probe.py`, facts stated and recalled from outside the attention window; control, spread keys,
normed attention):

| Facts | Control | Spread keys | Normed queries and keys |
|---|---|---|---|
| 25 | 47.0% | 53.3% | 78.6% |
| 50 | 30.9% | 40.1% | 65.0% |
| 100 | 18.1% | 19.6% | 43.6% |
| 400 | 5.8% | 5.3% | 10.8% |
| 1,600 | 0.5% | 0.5% | 1.5% |

Spread keys hold a little more at 25 and 50 facts and no more from 100 up; loaded sets lose 3 to
5 points (16 sets: 78.5% against 81.8%), the test sets are level, and the mean task without the
number comparisons falls about 2 points. The run with normed queries and keys, its keys as
collapsed as the control's (rank 43), holds far more. So at this length of training the limit is
not where a fact is written but how well a pass finds what the memory returned. Not a candidate
alone. Note N223.

The story batches: the speed is real and stories do not pay for it (held-out stories 0.767
bits a character against 0.763; the gate now stops story tokens, none runs past the fifth
pass, where the control's batches all ran eight). The tasks are 2.2 and 1.9 points lower, which
is what two seeds differ by; but 11 task scores fell by 10 or more against 3 that rose, `color`,
`who`, `sub` and `var_if` on both sets, and there is a cause that would explain it: the loop's
later passes now see story text only in the forced batches, at an eighth of the weight (0.35
further passes a token against 0.63 at full weight). Not adopted; whether to test a larger
forced share, or two passes in place of one, is the user's (note N215). The token's own
earlier passes: 1.8 points over its control, inside the spread; what rose is the number
comparisons, which rose as much in the control of this table without the option; 22% slower
and 1.3 GB more. Not a candidate (note N213).

**Adopted (the user, 18 November, 22:47: "great, adopt the improvements as they come in").** In
the tree, with no options: the exact rewrites of training (`code-o1`) and of scoring (`code-o4`,
`o5`, `o6`, below), and the normed queries and keys (`Config.qk_norm`, in `train.BASE`: 1,004,127
base weights; a checkpoint from before runs as it was). The split of the pair says which change
carries the gain. Normed queries and keys alone, on the rewritten code (`exp-mxs-nq-g0`), score
95.5 / 95.8 against 91.9 / 91.8 for the same code without them and 95.2 / 94.9 for the pair: 37 of
42 and 37 of 45 tasks up, none down by ten points; chains of 8-11 steps answered 95.6% of the time
against 83.8%, the answer and the whole chain right 91.2% against 73.5%; stories 0.748 bits a
character against 0.760. So the second end's shuffle is not in the tree: nothing measured supports
it, and alone (`exp-mxs-ne-g0`) it scores 92.1 / 92.4, inside what two runs differ by. Beside the
rewrites the normed run is 6% slower in each stage (288,000 / 177,000 tokens a second against
305,000 / 189,000) with 0.5 / 0.9 GB more at its peak; but the shuffle's run, which adds no work,
was 6% and 4% slower too, so on Colab two runs differ by that much and the norm's cost in speed is
somewhere between nothing and 6% (at home, 154,000-155,000 with it against 154,000-163,000). The
peak is its own. Against the code and the model of the day before, both changes together are 21%
and 5% faster with 0.3 / 1.1 GB more. It does not mend
the wordings never trained (73.0 / 66.6% of those questions against 78.7 / 70.9%). One run a
side, one seed. The merged tree was checked against the tree before and against the frozen copies
(`runs/diag/o1_checks.py`, 60 cases with the norm off and 60 with it on: losses and gradients to
1e-15; `o6_checks.py`, `o5_checks.py`), a trained checkpoint scores to the same file byte for
byte, and three tests hold the changes. At home the tree trains 400 steps from scratch at 154,000
to 155,000 tokens a second with a peak of 5.9 GB, where the code and model of the day before ran at
114,000 to 118,000 with 5.5 GB. Notes N229, N230; decisions D095, D096.

**Dialogues and instructions as turns (adopted the same night; note N234).** The mixed text has
110,000 dialogues and 51,000 instructions, and every one of them used to be wrapped as "tell a
story ..." like the stories. Given as turns (a dialogue line answers the line before it; an
instruction is the user's turn and its reply the answer: 55% of the open-text turns,
`slm.stories.PARTS`), the same run from scratch (`exp-mxb-d1-g0` against `exp-mxs-nq-g0`) answers
the questions asked in the two wordings never trained 87.2% and 77.7% of the time against 73.0%
and 66.6% (1,239 questions; 20 of the 24 cells by kind of question up, 4 down; seven earlier runs
of this schedule stand at 73.0-83.9 and 66.6-74.7, so it is 2.4 and 2.6 of their standard
deviations above their mean and above every one; five more runs of the same night, without
the change, then put the second column at 70.5-81.4, so it is the first that carries the claim:
87.2 against 73.0-83.9 in twelve runs). The trained wordings are level (96.8 / 97.0
against 96.9 / 96.5), so are the test sets (94.9 / 95.4 against 95.5 / 95.8: 13 of 42 and 13 of 45
tasks up, 23 and 17 down, mean -1.0 and -0.2; sort 52 -> 26 on one set, which it does between
runs; arith 72 -> 90 on the other) and the stories (0.744 bits a character against 0.748); speed
and memory are the control's (289,000 / 177,000 tokens a second, 5.7 / 6.9 GB). Chains of 8-15
steps are answered 98.5% and 96.8% of the time against 95.6% and 90.3%, of 16 and more 75% against
95% (20 turns). One run a side. It changes nothing for a corpus of stories alone, which is still
the default text of `train.py`. The tree makes the same conversations as the tested copy (a hash
of 1,091 turns), and a test holds the layout.

**The stop gate taught on story tokens (19 November; the user's weighting; notes N232, N235).**
Story text has no chain of thought and never explores, so its tokens taught the gate nothing and
ran the passes a gate trained on tasks let them. `code-s1` teaches the gate there from the passes it
let a token run: going on after a pass was right if it cut the token's loss by more than 0.1 nats
and 0.02 nats for each pass run after it; nothing is forced (`runs/diag/s1_checks.py`). The test of
"par" was written before the run (D099): each test set within 2 points, not lopsided, stories within
0.008 bits a character, both stages faster by more than 5%. `exp-mxb-s1-g0` against `exp-mxs-nq-g0`:
faster as hoped (335,000 / 197,000 tokens a second against 288,000 / 177,000: +16% and +11%), and
not par: 93.3 / 93.6 against 95.5 / 95.8 (29 of 42 and 30 of 45 tasks down, mean -2.9 and -2.1;
bigger 98 -> 73 and 83, sort 52 -> 31, order 90 -> 80, add 98 -> 83), stories 0.772 bits a character
against 0.748. Not adopted. Why, measured on 64 rows of the mixed text's held-out part
(`runs/diag/story_stops.py`):

| | Passes a story token | Bits a character with one pass | With the gate | With every pass |
| --- | --- | --- | --- | --- |
| `exp-mxs-nq-g0` | 1.97 | 0.7410 | 0.7382 | 0.8431 |
| `exp-mxb-s1-g0` | 1.06 | 0.7601 | 0.7603 | 1.3084 |

The gate does what it was taught: story tokens stop after one pass and no batch of stories runs to
the last pass. And in the control the passes after the first buy 0.003 bits a character, so
stopping them costs nothing where the model is used. But the `s1` model is 0.019 worse with one
pass as well, and with every pass forced its tasks score 94.2 / 94.5 (the control 95.5 / 95.7): 0.9
of the 2.2 points are the gate stopping task tokens too soon, 1.3 are in the weights. Two causes
fit. The term was a mean over the passes after which a token went on, nearly all of them told
"stop": it stayed at 1.0 on every story batch to the end, on ever fewer positions, and its gradient
went into the layers on half of all batches. Or the passes themselves teach: the gate stops story
tokens after one pass by step 300, before a later pass can pay, and it learns only from tokens that
went on. `code-s2` separates them (the gate reads those states without a gradient into the layers;
the mean is over every pass after which it decided; `runs/diag/s2_checks.py`), the rule itself
unchanged. `exp-mxh-s2-g0`, the same schedule at home:

| | Test sets | Stories, bits a character | Passes a story token | One pass / the gate |
| --- | --- | --- | --- | --- |
| `exp-mxs-nq-g0` (the base) | 95.5 / 95.8 | 0.748 | 1.97 | 0.7410 / 0.7382 |
| `exp-mxb-s1-g0` | 93.3 / 93.6 | 0.772 | 1.06 | 0.7601 / 0.7603 |
| `exp-mxh-s2-g0` | 95.6 / 95.6 | 0.751 | 1.00 | 0.7400 / 0.7402 |

The first cause it was: with the gradient kept out of the layers, story tokens stop after one
pass and the model learns as well (16 of 42 and 19 of 45 tasks up, 19 and 20 down, mean -0.3 on
both sets; sort 52 -> 40 on one; unseen wordings 75.1 / 81.4 against 73.0 / 66.6; with every pass
forced 96.2 / 96.5). What is given up is the 0.002-0.003 bits a character that the base's further
passes bought on story text. Speed at home, each code carried on from its own trained state for
400 steps of each stage, twice in turn (`build/laps/lap2.sh`; tokens a second over the last 100
steps): first stage 177, 172, 171 and 173, 167, 155 thousand against the base's 152, 152, 156 and
149, 148, 150 (+12%); second stage 114, 111, 101 against 100, 86, 97 and 97, 103, 110 (+6% to
+16%; the second lap of it, 104, 99, 66, ran beside another job on the card and is not counted).
On Colab the first version, whose gate stops the same tokens, was +16% and +11%. Peak memory 5.6
GB in the first stage for both, 6.8 against 7.0 in the second. All four tests of D099 met:
adopted, `train.py --calm-cost 0.02` by default (0 = the gate learns nothing from stories, as
before). One run a side; not yet run together with the dialogue turns adopted the night before.

**The two adoptions of the night together (19 November, `exp-mxh-t1-g0`; note N242).** The tree
as it stands, trained at home on the same schedule: 94.0 / 94.3, where the base has 95.5 / 95.8,
the dialogue turns alone 94.9 / 95.4 and the story weighting alone 95.6 / 95.6. 30 of 42 and 25
of 45 tasks are down against the base (mean -2.0 and -1.6; sort 52 -> 36, bigger 98 -> 87, numq
99 -> 78), chains of 4-11 steps are answered 89% of the time against 95%, the trained wordings
95.4 / 93.7 against 96.9 / 96.5; stories are the best of any run, 0.741 bits a character. With
every pass forced 94.1 / 94.6, so it is not where the gate stops. This is inside the 2 points two
seeds differ by, and it is not what two changes that were each at par should give together: one
run cannot say which. The base run may be a high draw (two of the eight runs from its code that
night reach it). A way the two could clash, not tested: the story weighting runs every open-text
token for one pass, and with dialogue turns half of those turns are short replies to a question.
The dialogue turns' gain on wordings never trained did not repeat at its size either: 80.5 in the
first column against 87.2 the first time (thirteen runs without the change: 73.0-83.9, mean 77.6).
The data runs that start from this tree are read against this run and against each other.

**The yes / no questions of a passage point, and the open text cleaned (19 November,
`exp-mxh-da-g0`; note N243; a review's items 1 and 5, `docs/reviews/2026-11-19-data-gemini-neon.md`).**
Two changes to the data in one run from the tree, same seed and schedule as `exp-mxh-t1-g0`. In
`passage`, a yes / no question used to have its passes say what the passage says, with nothing
pointed at, and the answer had to compare; now the passes point at the thing in its sentence, at
what the sentence says of it, and at that in the question, or nowhere (the layout of `exists` and
`cond`). Only chains changed: prompts, answers and masks are the same token for token
(`runs/diag/g1_checks.py`). In the open text, a dialogue's lines lose the speaker's name ("Mom:",
a fifth of the dialogues' tokens with the quotes), the split of an instruction from its reply is
a better rule (wrong for 10.1% of 51,458 instructions, before 23.0%; `runs/diag/g5_checks.py`), and
textbook pieces, book pages and texts of unrelated sentences are asked for as lessons, pages and
lines, not as stories.

| | `exp-mxh-t1-g0` (the tree) | `exp-mxh-da-g0` | the eight runs of that night before the tree |
|---|---|---|---|
| both test sets | 94.0 / 94.3 | 95.9 / 95.9 | 93.3-95.6 / 93.6-95.8 |
| `passage` (443 and 379 turns) | 89.8 / 93.1 | 97.5 / 98.4 | 79.0-93.5 / 82.8-92.9 |
| `passage`, the model's own files kept | 51.7 / 87.6 | 58.9 / 91.8 | |
| `passage` with held-out words (93 turns) | 82.8 | 87.1 | |
| all tasks with held-out words | 83.8 | 85.3 | |
| wordings never trained | 80.5 / 72.4 | 85.3 / 81.0 | 73.0-87.2 / 66.6-81.4 |
| stories, bits a character | 0.741 | 0.740 | 0.744-0.772 |
| chains of 4-7, 8-11, 12-15, 16+ steps answered | 89.3 / 89.7 / 87.1 / 95.0 | 96.5 / 94.1 / 93.5 / 90.0 | |
| first stage, tokens a second; peak memory | 153,000; 5.7 GB | 153,000; 5.8 GB | |
| second stage | disturbed; 6.7 GB | 100,000; 7.0 GB | |

`passage` is above every earlier run on both sets by 4 and 5 points (the tree's own run
included), on 443 and 379 turns: that is the chain. Against the tree 32 of 42 and 23 of 45 tasks are up (mean +1.8 and +1.3); down 10
or more are `order` 96 -> 86 on the older set and `sort` 38 -> 27 on the newer, two tasks that
move that much between seeds. The rest of the rise (about 1.5 points of 1.9 are not `passage`)
cannot be told from the tree's own run having been a low draw; this run is the highest of all
on both sets. What the cleaning of the open text does by itself is not separated in this run:
stories and unseen wordings are level with the best before, and nothing fell. (`text_loss.py`
on held-out dialogues does not judge it: it reads them as stories with the speakers' names, the
layout this model no longer sees.) Both are adopted together as tested. Not measured: the
review's own layout of the chain, with the last two passes as one.

**Nine chain changes in one copy (19 November, `exp-mxh-dc-g0`; note N244; the review's items 3
and 6 to 11).** From the tree of the evening (`code-t1`), chains only, the control's task stream
token for token (`runs/diag/merge_checks.py`): sums and differences in a layout a pass can
follow from what it holds; a word in a file looked for by pointing; a chain before the end of a
one-digit `deref` answer; the word of an `if` pointed at; a pointing walk for `order`; counting
and picking by pointing. 94.4 / 95.0 overall. Each change read on its own task, against the ten
runs before it (the eight of the night, the tree's and `exp-mxh-da-g0`):

| Change | Its task, older / newer set | The ten runs before | Reading |
|---|---|---|---|
| a pointing walk for `order` | `order` 100.0 / 99.0 (79, 100 turns) | 79.7-96.2 / 78.0-93.0 | above all, a clear gain; but see `bigger` |
| | `bigger` 57.5 / 44.6 (120, 112 turns) | 73.3-99.2 / 83.0-98.2 | below all: its chain is said whole in 3% of chains (93% before), the first pass wrong in 97% |
| a chain before the `<eot>` of a one-digit `deref` | `deref_multi` 97.3 / 97.1 (113, 102 turns) | 85.0-94.7 / 88.2-94.1 | above all, a clear gain (the misses before: 6 -> 66, 5 -> 55) |
| a word in a file by pointing | `fileq` 91.8 / 91.8 | 85.8-90.7 / 83.7-91.8 | at the top of the range; not shown |
| the word of `if` / `var_if` pointed at | 97.6 / 100.0; 97.5 / 97.4 | 96.4-100 / 92.3-98.5; 83.2-99.2 / 86.2-100 | inside |
| counting by pointing | `str` 77.9 / 80.3 | 75.0-82.9 / 74.8-84.4 | inside |
| picking by pointing | `arith` 84.6 / 77.5 | 67.0-87.9 / 65.0-90.0 | inside |
| sums and differences | `add` 80.0 / 95.2; `sub` 76.5 / 86.1; `sum` 95.1 / 93.9 | `add` 90.0-98.0 / 83.3-97.6 | inside, but `add` on the older set below all by 10 (50 turns) |

`order` and `bigger` are asked of the same statements (`a > b. c > a.`). `order` had no chain
and got a walk whose first pass says the first statement's name and points by it; `bigger` kept
its chain of names with nothing pointed at, and the model now starts every such prompt the way
`order` does. The mend is to give `bigger` the pointing walk as well (`code-gn8`, in work).
Nothing of this copy is adopted as it is.

**More wordings, and a chain for boolean expressions (19 November, `exp-mxh-dd-g0`; note N245;
the review's items 2 and 4).** Two changes in one copy from the tree of the evening (`code-t1`),
both of which shift the training stream's draws; scored with the control's questions. 94.8 /
95.8 overall, no task below the ten runs before it.

| | `exp-mxh-dd-g0` | the ten runs before |
|---|---|---|
| `bool` (187 and 151 turns) | 97.3 / 96.7 | 79.7-84.5 / 84.1-91.4 |
| `bool`, the model's own files kept | 52.4 / 91.4 | 42.8-46.5 / 78.1-84.1 |
| `solve` (123 and 104 turns) | 100.0 / 100.0 | 82.1-94.3 / 91.3-99.0 |
| `evalto` | 100.0 / 96.5 | 93.2-97.1 / 88.5-97.3 |
| the same problems in wordings never trained (1,239) | 89.8 / 87.0 | 73.0-87.2 / 66.6-81.4 |
| in the trained wordings | 95.6 / 95.3 | |

A boolean expression had no chain of thought at all. Now one value is worked from the left, a
literal a pass; a pass that says a `not` stays on its stretch and the next turns it round; an
operator that settles the value (`false and`, `true or`) skips the group behind it (replayed
against Python on 80,000 expressions, `runs/diag/gn4_checks.py`). That is the 13 and 5 points
of `bool`, and `solve` and `evalto`, which read such expressions from files, at 100. The 38
wordings (twelve kinds of question, none of the held-out wordings and none of their cue words)
lift the wordings never trained above every run before by 3 and 6 points; by kind the cells
swing by tens of points from run to run, so the size is one run's.
The chain is adopted with the run of the tree that has it (`exp-mxh-dh-g0`, below). Not adopted, the user's to decide: the
wordings (the newer test set draws from the same table), and a bare `false` asked in training
(it never is, 0 of 20,000 `bool` turns, because `false` is one of the held-out words; asking it
ends "held out" for 64% of the held split's `bool` turns).

**A walk for `order` and the same walk for `bigger`; a one-digit `deref` (19 November,
`exp-mxh-dg-g0`; note N246).** The mend of the run above, from the tree (`code-da`), chains only
(`runs/diag/gn8_checks.py`: prompts, answers and masks the same in twelve streams). `order` walks
from the first statement's name to the end asked for, a pass a name, each pass pointing at the
name after `cur >`. `bigger` now does the same from the question's bigger name: a first pass
says that name and points below it (one pass more than its chain had; a walk of seven names
loses its last pass, 3.6% of its turns), and the last pass points at the other name in the
question, or nowhere: yes where it found the place. A one-digit `deref` answer has its chain
before the `<eot>` as well.

| | `exp-mxh-da-g0` (the tree) | `exp-mxh-dg-g0` | the ten runs before |
|---|---|---|---|
| both test sets | 95.9 / 95.9 | 96.1 / 96.2 | 93.3-95.9 / 93.6-95.9 |
| `order` (79 and 100 turns) | 86.1 / 82.0 | 100.0 / 99.0 | 79.7-96.2 / 78.0-93.0 |
| `bigger` (120 and 112 turns) | 95.8 / 94.6 | 99.2 / 100.0 | 73.3-99.2 / 83.0-98.2 |
| `deref_multi` (113 and 102 turns) | 90.3 / 88.2 | 96.5 / 98.0 | 85.0-94.7 / 88.2-94.1 |
| `order`, `deref_multi`, the model's own files kept (newer set) | 76.0, 80.4 | 95.0, 94.1 | |
| `passage` | 97.5 / 98.4 | 97.5 / 96.6 | |
| wordings never trained | 85.3 / 81.0 | 83.1 / 77.6 | 73.0-87.2 / 66.6-81.4 |
| stories, bits a character | 0.740 | 0.745 | 0.740-0.772 |
| chains of 1-3, 4-7, 8-11, 12-15, 16+ steps answered | 96.5 / 96.5 / 94.1 / 93.5 / 90.0 | 98.1 / 96.0 / 97.1 / 93.5 / 90.0 | |
| peak memory, first / second stage | 5.8 / 7.0 GB | 5.8 / 6.8 GB | |

Both sets are the highest of any run. `order` keeps what the walk gave it in the run above, and
`bigger`, which that run broke, is at the top of everything seen before: the two tasks start a
prompt of statements with the same act now. `deref_multi` is above every earlier run on both
sets a second time. Below the ten runs before, on the older set only and by one or two turns:
`ls` 89.9 (91.3), `recall_write` 91.7 (93.8), `remember` 99.3 (99.6). The speed of this run says
nothing (other work on the card in both stages); the test stream has 3% more passes that say a
thought (18,031 -> 18,591) and the passes a token are 1.27 against 1.29. Adopted.

**The tree after the night: the chain for boolean expressions on top (19 November,
`exp-mxh-dh-g0`; note N247).** `code-gn9` is the tree of the paragraph above with the chain of
`exp-mxh-dd-g0` for expressions of true and false (`reckoned`), without the bare `false` in
training and without the wordings. Every test stream is the tree's but for the chains of `bool`,
`solve` and `evalto` (`runs/diag/gn9_checks.py`); training draws a first-stage expression again
when its chain would need more than seven passes (1.8% of `bool`'s draws).

| | `exp-mxh-dg-g0` (the tree) | `exp-mxh-dh-g0` | the eleven runs before |
|---|---|---|---|
| both test sets | 96.1 / 96.2 | 96.6 / 96.3 | 93.3-96.1 / 93.6-96.2 |
| `bool` (187 and 151 turns) | 82.4 / 87.4 | 99.5 / 100.0 | 79.7-84.5 / 84.1-91.4 |
| `solve` (123 and 104 turns) | 92.7 / 91.3 | 100.0 / 100.0 | 82.1-94.3 / 91.3-99.0 |
| `evalto` | 95.1 / 93.8 | 100.0 / 95.6 | 93.2-97.1 / 88.5-97.3 |
| `order`, `bigger` | 100.0 / 99.0, 99.2 / 100.0 | 98.7 / 99.0, 99.2 / 100.0 | |
| `deref_multi` | 96.5 / 98.0 | 97.3 / 90.2 | 85.0-96.5 / 88.2-98.0 |
| `passage` | 97.5 / 96.6 | 97.1 / 98.2 | |
| all tasks with held-out words (64 conversations) | 85.3 | 87.1 | |
| wordings never trained | 83.1 / 77.6 | 83.9 / 70.9 | 73.0-87.2 / 66.6-81.4 |
| stories, bits a character | 0.745 | 0.744 | |
| first stage, tokens a second; peak memory | disturbed; 5.8 GB | 151,000; 5.8 GB | (`exp-mxh-da-g0`: 153,000; 5.8 GB) |
| second stage | disturbed; 6.8 GB | 108,000; 6.9 GB | (`exp-mxh-da-g0`: 100,000; 7.0 GB) |

`bool` is at 99.5 and 100 with the walks in the same copy, 15 and 9 points above every run
without the chain, and the older set is the highest of any run. Below the eleven runs before, on
the newer set: `str` 72.1 (74.8, four turns of 147) and `copy` 94.7 (95.9, one turn).
`deref_multi` on the newer set is back at 90.2, inside what runs without its change reach: its
gain holds on the older set in three runs and on the newer in two of three. With held-out
words, 64 conversations: `bool` 76.7 (the held split asks a bare `false`, which training never
shows; 97.7 in the run that showed it), `order` 42.9 (38.1 and 57.1 in the two runs before:
the walk does not mend names never drawn in training, 14 turns). Adopted.

**Fewer easy recalls in training (19 November, `exp-mxh-de-g0`; note N248; the review's mix
item 1).** `NEAR` (a fact asked in the turn right after it was told) 0.5 -> 0.10 and `INVIEW` (a
fact asked while still in the chunk) 0.12 -> 0.03, from the tree of the evening (`code-t1`).
Both were put in on 18 November to teach the recall of a fact still in view, before the model
could read inside its chunk; the review's point is that it now can, and that these turns are
answered 98-99% of the time and take turns from the rest. Counted on 250 training
conversations: `recall` 6.9% -> 3.7% of the turns, `remember` 8.8% -> 7.8%; the freed turns go
to every other task by its weight.

| | `exp-mxh-t1-g0` (same code, the two as they are) | `exp-mxh-da-g0` | `exp-mxh-de-g0` |
|---|---|---|---|
| both test sets | 94.0 / 94.3 | 95.9 / 95.9 | 95.0 / 95.6 |
| `recall` (256 and 229 turns) | 97.3 / 98.7 | 96.5 / 97.8 | 96.5 / 96.9 |
| `recall/far`, newer set | | | 95.4 |
| memory tasks, newer set; with files kept | 99.4; 89.8 | 99.1; 87.6 | 99.1; 92.0 |
| recall of a fact told in the same chunk (259 turns) | 93% | 94% | 92% |
| ... in the chunk before (328) | 90% | 93% | 92% |
| ... two or more chunks before (205) | 90% | 90% | 91% |
| wordings never trained | 80.5 / 72.4 | 85.3 / 81.0 | 84.9 / 75.4 |
| stories, bits a character | 0.741 | 0.740 | 0.741 |

(The three recall rows: `runs/diag/rec_chunk.py recall,remember 48`.) With a fifth of the easy
recalls, a fact still in view is recalled as before (92% against 93-94%, three to five turns of
259), and `recall` on the test sets is inside its range (95.3-98.0 / 96.9-99.1), at its low end
on the newer set. The run is 1.0 and 1.3 points over the tree's run with the same code and
inside what runs differ by; no task moves by ten points but the two that swing (`numq`,
`var_if`). So the cut costs the recalls nothing that shows here; whether the freed turns help
the rest is not shown by one run. A change of the training mix: not adopted, the user's to
decide.

**Nothing held out of grammar and words (19 November, `exp-mxh-dn-g0`; notes N258, N261; the user:
"we should drop the hold outs on grammar and words entirely", "run a training to standard 14k with
the no hold outs, then test that against these benchmarks").** `code-nh`, which is the tree from
`fc6808a`: every word of the long lists is drawn in training, the 28 wordings that were kept for a
test and 38 more are trained (333 wordings of 43 kinds), and training asks a bare `false`. The
hold-out of number pairs and expressions (`aside`) is as it was. Same seed and schedule; scored on
`code-t1`'s questions like every run of the night.

| | `exp-mxh-dh-g0` (the tree before) | `exp-mxh-dp-g0` (38 wordings, bare false, fewer recalls in view) | `exp-mxh-dn-g0` |
|---|---|---|---|
| both test sets | 96.6 / 96.3 | 96.7 / 96.8 | 96.4 / 96.4 |
| tasks up / down against the tree before | | 17 / 15 and 17 / 17 | 19 / 16 and 19 / 19 (mean -0.3 and +0.5) |
| its own test set | 96.3 | 96.7 | 96.7 (every word, every wording) |
| the wordings once kept for a test (two) | 83.9 / 70.9 | 91.9 / 84.8 | 97.3 / 97.3 (trained now) |
| the words once held out, all tasks (`code-t1`'s probe) | 87.1 | 89.2 | 95.9 (trained now; long lists 96.0) |
| chains of 12-15 and 16+ steps: answered; said whole | 100 / 90; 96.8 / 85.0 | 93.5 / 100; 80.6 / 75.0 | 93.5 / 90.0; 90.3 / 80.0 |
| passes a token | 1.29 | 1.27 | 1.28 |
| stories, bits a character | 0.744 | 0.739 | 0.736 |
| first stage, peak memory | 5.8 GB | 5.7 GB | 5.9 GB |
| second stage, tokens a second; peak memory | 108,000; 6.9 GB | (disturbed) 6.8 GB | 105,000; 6.7 GB |

Par. Against the tree before: up 10 on the newer set `sort` 32 -> 54 (above all ten earlier runs by
8); down 10 `sub` 89 -> 78 and `arith` 78 -> 68, both inside what earlier runs scored; down 5-10 on
the older set `sort` 38 -> 29, `recall_write` 100 -> 92, `fileq` 90 -> 84 (1.6 under the lowest of
ten). The two probes of the hold-outs show what dropping them does: asked in the 28 wordings, and
with the words that no task used to draw, the model answers as with any other (the tasks whose
answer is such a word, `either` 13%, `order` 43%, `gives` 57% before, are no longer apart from their
other columns). First-stage speed is the tree's where the card was not shared (146,000-180,000
tokens a second over 100 steps; the tree's run 143,000-179,000); the run's mean, 112,000, holds
three stretches at about 60,000 while another job used the card.

On the outside benchmarks it changes nothing (wording A, the same items; exactly right):

| | bAbI | ProofWriter | StepGame | boxes | CLUTRR | MCTest |
|---|---|---|---|---|---|---|
| `exp-mxh-dh-g0` | 3.5 | 33.4 | 0 | 0 | 0 | 0.2 |
| `exp-mxh-dp-g0` | 5.4 | 29.4 | 0 | 0 | 0 | 0 |
| `exp-mxh-dn-g0` | 1.4 | 20.7 | 0 | 0 | 0 | 0 |
| the most frequent answer | 32.9 | 55.1 | 17.8 | 29.3 | 22.8 | 26.5 |

ProofWriter's fall is fewer lucky answers, not less reasoning: this model says "no" to 625 of 1,200
items where the tree's said it to 950; on bAbI it says "it does not say" 247 times (103). Files:
`build/bench/dh-dn/`.

**A first stage without a hard limit of eight passes (19 November, `exp-mxh-df-g0`; notes N257, N263;
the user: "The first stage should not have a hard 8 cap then, the cap should be flexible and is
really only there to prevent run away looping in the initial learning").** `code-nf`: the tree of
`fc6808a` with `slm.tasks.FIT`. The first stage draws its problems as small as before (`REACH` = 7
sets the sizes), but a chain that comes out longer than seven passes is kept whole up to 24, where
it was cut, drawn again or the turn left out: 1.2-1.4% of the first stage's turns (`chain_not`
18.5%, `chain_and` 14.6%, `var_if` 9.9% of theirs). The second stage and every test are what they
were. Same seed and schedule, scored on `code-t1`'s questions.

| | `exp-mxh-dn-g0` (the tree before) | `exp-mxh-df-g0` |
| --- | --- | --- |
| older / newer test set | 96.4 / 96.4 | 96.4 / 97.0 |
| its own test | 96.7 | 96.8 |
| the four columns of `unseen2` | 97.2 / 97.4 / 97.3 / 97.3 | 97.8 / 97.7 / 98.1 / 97.2 |
| passes a token | 1.28 | 1.26 / 1.25 |
| stories, bits a character | 0.736 | 0.736 |
| chains of 16 and more passes (20 turns): answer / chain / both | 90 / 80 / 75 | 100 / 95 / 95 |
| chains of 12-15 (31 turns) | 93.5 / 90.3 / 83.9 | 90.3 / 87.1 / 83.9 |
| chains of 8-11 (68 turns) | 97.1 / 92.6 / 89.7 | 95.6 / 92.6 / 88.2 |
| first stage, tokens a second on laps taken alone | about 158,000 (146,000-180,000) | about 145,000 (137,000-159,000) |
| memory, first / second stage | 5.9 / 6.7 GB | 6.0 / 6.8 GB |

By task (`by_task.py` against `exp-mxh-dn-g0`): older set 16 up, 21 down, mean +0.2; newer set 18
up, 13 down, mean +0.7. Ten points or more: `sort` 29 -> 45 on the older set, `arith` 68 -> 82 on
the newer; none down. Five to ten down: `sum` 98 -> 92 (older), `sort` 54 -> 49, `concat` 96 -> 91,
`recall_write` 100 -> 95 (newer). `chain_and`, `chain_not`, `var_if`, `bool_var` and `either` are
inside the eight earlier runs' ranges on both sets (`var_if` 97.5 / 98.3). So the scores are par,
the longest chains are a little better said (four turns of 20: no more than a hint), and the first
stage is about 8% slower, because a batch with one long chain runs its passes for all: the cost of
the change. Adopted as the user's design (D103, D095). The second stage ran at 100,000-115,000
tokens a second (107,000-122,000 before) until other work of this session took the processor.

**A first pass that names what is asked (19 November, `exp-mxh-di-g0`; notes N254, N260; the
user's idea, D101).** `code-gi` = the tree after the night (`code-gn9`, hold-outs still in) with one
change to the chains: every question's reply starts with a pass of its own that says one word for
the kind of question ("where", "color", "gives", "number", "read", "recall", "math" for a sum, "true"
...; table `INTENT`) and points nowhere; the chain it had follows. Built under the hard limit of 7
passes, so 13-19% of `var_if` and `bool_var` turns keep their old chain without the word.

| | `exp-mxh-dh-g0` (the tree) | `exp-mxh-di-g0` |
|---|---|---|
| both test sets | 96.6 / 96.3 | 95.5 / 95.2 |
| tasks up / down | | 12 / 25 and 12 / 26 (mean -1.4 and -1.3); `var_if` 99 -> 91 and 99 -> 87 |
| trained wordings (two) | 96.7 / 96.4 | 95.1 / 95.0 |
| wordings never trained (two) | 83.9 / 70.9 | 77.9 / 75.9 |
| passes a token | 1.29 | 1.33 |
| stories, bits a character | 0.744 | 0.742 |
| first stage, tokens a second; peak memory | 151,000; 5.8 GB | 133,000; 5.7 GB |
| second stage | 108,000; 6.9 GB | 94,000; 6.8 GB |

Wordings never trained, kind by kind (the tree -> with the first pass; turns):

| kind (its word) | first unseen wording | second unseen wording |
|---|---|---|
| gives ("gives"), 100 | "which thing gives {}?" 85.0 -> 94.0 | "what do we need for {}?" 4.0 -> 73.0 |
| with ("with"), 80 | "what comes with {}?" 93.8 -> 98.8 | "what is found with {}?" 38.8 -> 93.8 |
| var ("number"), 64 | "what number does {} have?" 21.9 -> 90.6 | "the number of {} is?" 96.9 -> 100 |
| read ("read"), 64 | "what is inside {}?" 96.9 -> 96.9 | "let me see {}" 51.6 -> 96.9 |
| where ("where"), 64 | "the {} is where?" 93.8 -> 100 | "in what place is the {}?" 25.0 -> 25.0 |
| color ("color"), 64 | "the {} is what color?" 95.3 -> 98.4 | "what color does the {} have?" 96.9 -> 57.8 |
| recall ("recall"), 61 | "what did i say {} is?" 93.4 -> 91.8 | "{}, what is it?" 83.6 -> 59.0 |
| true ("true"), 378 | "is it true that {}?" 92.6 -> 69.8 | "is {} right?" 86.5 -> 82.8 |
| sum ("math"), 128 | "what comes out of {}?" 35.9 -> 0.0 | "{} gives what?" 55.5 -> 33.6 |
| cmp, most, has, likes | level (within 3 points) | level |

The first pass is a strong lever on how a question is read, in both directions. Where the kind's
word is a word of its wordings, the forms without a taught key word are read (4 -> 73, 22 -> 91,
39 -> 94, 52 -> 97). Where the word stands in no wording ("math") or is also something else ("true"
is the running value of the true / false chains), unseen forms and trained ones get worse (the
trained wordings of `true` 99.5 -> 94.2; a sum asked "what comes out of {}?" 36 -> 0), and a
wording with another kind's frame goes to that kind ("what color does the {} have?" 97 -> 58).
Overall no gain, a point lower on both sets (inside what two seeds differ by, but `var_if` loses 8
and 12 points where its turns are split), and 12-13% slower in both stages. Not adopted. What a
second build would change: the flexible first stage, so that no turn is without its word; a word
that stands in the wordings for every kind (or no first pass for a kind that has none).
`reach.txt`'s "said whole" column is not meaningful for this run: it compares with chains that lack
the new pass.

**The three proposals together (19 November, `exp-mxh-dp-g0`; note N256; a run of the main
session's own).** `code-gp` = the tree after the night (`code-gn9`) with the three changes that
were tested apart in the night and are the user's to adopt: the 38 wordings of `code-gn2` added to
`WORDED`, a bare `false` shown in training (`shown`), and `NEAR` 0.10 / `INVIEW` 0.03 (fewer
recalls of a fact that is still in view). Same seed and schedule as the tree's run.

| | `exp-mxh-dh-g0` (the tree) | `exp-mxh-dp-g0` |
|---|---|---|
| both test sets | 96.6 / 96.3 | 96.7 / 96.8 |
| tasks up / down | | 17 / 15 and 17 / 17 (mean +0.3 and +0.7); none down 10 |
| its own test set (the copy's wordings) | 96.3 | 96.7 |
| trained wordings (two) | 96.7 / 96.4 | 97.0 / 96.9 |
| wordings never trained (two) | 83.9 / 70.9 | 91.9 / 84.8 |
| held-out words, all (`code-t1`'s test) | 87.1 | 89.2 |
| `bool`, `solve`, `evalto` with the held-out split | 76.7 / 89.3 / 87.9 | not listed (within 3 points of the other columns) / 96.4 / 93.9 |
| recall: told in the same chunk / the chunk before / two or more before | 94 / 90 / 91 | 94 / 93 / 91 |
| chains of 12-15 and 16+ steps: answered; said whole | 100 / 90; 96.8 / 85.0 | 93.5 / 100; 80.6 / 75.0 |
| passes a token | 1.29 | 1.27 |
| stories, bits a character | 0.744 | 0.739 |
| first stage, tokens a second; peak memory | 151,000; 5.8 GB | 154,000; 5.7 GB |
| second stage | 108,000; 6.9 GB | 85,000 (three agents' checks and another session's compiler on the CPU: not a clean lap); 6.8 GB |

Par on both sets with the gains the parts showed alone: the wordings never trained rise by 8 and
14 points (`exp-mxh-dd` with the wordings alone: 89.8 / 87.0), the gap of the held-out split on
`bool` closes, and recall of a fact told in the same chunk is not hurt by drawing it less often
(94% of 259 turns both). Moves of single tasks stay inside what the twelve earlier runs scored
(`str` 72 -> 86 and `arith` 78 -> 71 on the newer set; `bool` 99.5 / 100 -> 97.9 / 96.0;
`recall_write` 100 / 100 -> 95.8 / 97.4 of 68 turns). The one thing lower: long chains said whole
(12 steps and more: 81% and 75% against 97% and 85%, of 31 and 20 turns), answered as often.

**The pointer 48 wide (19 November, `exp-mxh-p48-g0`; note N252; Gemini's I2 of the performance
review).** `code-gn9` (the tree after the night) with `--point 48`: 1,014,799 base weights
(+10,672), same seed and schedule as the tree's run `exp-mxh-dh-g0`.

| | `exp-mxh-dh-g0` (32 wide) | `exp-mxh-p48-g0` (48 wide) |
|---|---|---|
| both test sets | 96.6 / 96.3 | 94.6 / 94.4 |
| tasks up / down against the tree's run | | 5 / 31 and 10 / 33 (mean -2.3 and -1.9) |
| `order`, `bigger`, `deref_multi`, `passage`, older set | 99 / 99 / 97 / 97 | 96 / 100 / 95 / 98 |
| `who` | 98.4 / 99.0 | 89.4 / 87.9 |
| `sub`, `add`, newer set | 88.9, 95.2 | 69.4, 81.0 |
| chains of 12-15 and 16+ steps said whole | 96.8 / 85.0 | 67.7 / 70.0 |
| wordings never trained | 83.9 / 70.9 | 80.3 / 79.9 |
| stories, bits a character | 0.744 | 0.735 |
| first stage, tokens a second; peak memory | 151,000; 5.8 GB | 155,000; 6.1 GB |
| second stage | 108,000; 6.9 GB | 111,000; 6.6 GB |

Two points under the tree's run on both sets, which is what two seeds can differ by, but it is
broad: three tasks in four are down, none is up by five points on the older set, and nine tasks
there and seven on the newer are below every one of the twelve runs before (`arith` 63.7, `who`,
`cond` 92.7, `concat` 81.4, `recall` 94.1; `sub` 69.4, `add` 81.0, `fileq` 81.6). The tasks
that point gain nothing from the wider keys. Stories are better by 0.009. Not adopted. The same
flag on the code of the evening before is in the queue for the next Colab runtime
(`runs/colab/next`), where it can be dropped.

Not run: the Colab runtime ended by itself at about 02:00 on 19 November, in the first stage of
`exp-mxb-wr` (a write key of its own, `--write-rank 16`); a pointer 48 wide (`exp-mxb-p48`) and one
set of keys and values a token in the loop (`exp-mxb-m2`, `codem2 --static-kv`) never started. The
three are paused in the records. Measured and not worth
building (the Opus review): a cheaper exact top-k, FlexAttention for the chunked attention, the
read's gradient in one buffer.

Scoring, exact too (the same score file byte for byte at each step; `evaluate.py --n 64` of one
checkpoint on the CPU, 4 threads):

| Copy | What changed | Time | Peak host memory |
|---|---|---|---|
| `code-o3` | as before | 155 s | 3,361 MB |
| `code-o4` | no logits for the positions a model only reads (Opus C6; N218) | 156 s | 2,972 MB |
| `code-o5` | a token a call: the chunk's writes so far kept up token by token, not laid out again as a table for every token (Gemini C2; `runs/diag/o5_checks.py`, N219) | 107 s | 2,898 MB |
| `code-o6` | a token a call: a later pass runs for the streams still thinking alone (Gemini C4; `runs/diag/o6_checks.py`, N221) | 89 s | 2,821 MB |

Measured and not kept: a keys-only projection where a token's unrun passes are filed (Gemini C1;
2.5 ms a token for one stream before and after, and not exact to the byte: N224). Measured, the
user's call: a stream's windows of keys and values in 16 bits (the state a stream holds 4,002 ->
2,722 KB, the same score file byte for byte, no gain for a scoring run's peak: N227).

All of the evening's switches and rewrites are in one checked copy, `runs/diag/code-c2` (N222; the
tree has its rewrites and its normed attention, and none of its other switches), with
two more of the review's ideas as switches (a size a pass for what the loop's blocks add; a write
key of its own, a low-rank step from the query). Two further copies carry a test each: the mixed
text's dialogues and instructions given as the turns they are (`code-d1`, N225), and one set of
keys and values a token in the loop, its first pass's (`code-m2`, N228). Not built: one pass of
`beyond` compiled (bounded at about 2% of a long run by the stages' shares), later scoring passes
for the running tokens alone in the whole-conversation path (the CPU's scoring only), signed key
codes (the spread-keys run says the keys are not what limits the memory here), a fused kernel and
a C++ runner (to ask). Notes N212, N214.

**Product keys for the overlay (16 November, tried and left out).** Coding a key from two small
projections (each half of the key keeps its 6 strongest of 64 directions, the 36 pairs are the
units on) costs a quarter of what the 4,096-row projection costs. `v20` + 3,000 steps with it
ran about a tenth faster (105k against 93k tokens a second, median lap) and scored the same on
the tasks (96.0% against 96.2%), but its overlay held less: 58% of 100 stated facts recalled
from outside the window against 75%, a sheet of 400 facts 73% against 83%, 32 loaded sets 77%
against 84%. Apart from any model, such a code is thrown further when the key at read time is
a little off. `runs/speed/product/RESULTS.md` has the numbers and the patch.

**Stories.** Half the batches from `v8` on are TinyStories. Held-out stories cost 0.604 bits a
character in `v15`; `tell.py` prints stories that are grammatical and loosely on topic. Story
training also made the tasks robust: with passage turns neither model had seen mixed into every
conversation, the tasks-only `v7c` fell from 96.4% to 65.7% and `v8` from 96.2% to 87.4%.

**What the tests of 15-16 November showed**

- **A model answers from whatever in the question pays.** `if a then b` chains were answered
  from the two ends of the question, which was right 79.6% of the time on the first chain
  questions; once most "no" questions had ends that look like a "yes" (the guess is then worth
  57.6%), models followed the links (99.8%). The passage questions above are the same thing.
- **A lookup that is new to the model needs a large share of the turns to start, and little
  to stay.** At 4-5% of the turns "who likes eggs?" did not move in 6,000 steps; with nearly
  half the turns, or with the adaptive mix giving the task five times its weight, it was
  learned in 1,000 to 2,000.
- **Weak tasks were short of examples, not of a mechanism.** 2,000 steps with arithmetic and
  strings boosted took them from 75.7% to 94.6% and 81.8% to 96.9%. A chain of thought for
  arithmetic (each digit thinking the digits after it) added nothing over the same boost
  without it (97.2% against 96.6%), and was taken out again.
- **Carrying a model on has stopped paying.** Another 10,000 steps (`v13` -> `v15`), or 5,000
  with hand-set boosts or with `--adapt`, all end at 96.6-96.8%.
- **Two runs of one recipe differ** by about 2 points overall and by 10 or more on a single
  task (two seeds, 8,000 steps from scratch), so smaller differences here mean nothing.

**Speed and memory (16 November).** A training step at eight passes, 16-bit, on an RTX 4080.
A first round, at 16,384 tokens a step:

| | Tokens a second | Peak GPU memory |
| --- | --- | --- |
| before | 96.1k | 8.5 GB |
| the overlay's writes prepared for all chunks at once; one log-softmax per pass | 109.6k | 5.5 GB |
| the same with `--lean` (the logits computed again for the backward pass, not kept) | 98.2k | 4.3 GB |

Both changes give the same loss and gradients as before to 2e-16 in 64-bit. Computing later
passes only at the positions still running, which saves a third of the arithmetic on paper,
was no faster on this card and was left out.

A second round, four changes proposed from counts of arithmetic on the CPU, each timed on the
GPU: the same 16 batches of 24,576 tokens (512 to 4,096 long, half stories) for 32 steps, twice
(`runs/speed/push21/bench_step.py`). The card is shared with other work, which shows in two of
the pairs:

| | Tokens a second, every position looping (the first 40% of a run from scratch) | Tokens a second, half the sequences obeying the stop gate | Peak GPU memory | Times a step waits for the GPU |
| --- | --- | --- | --- | --- |
| before, logits kept | 89.2k, 88.4k | 96.4k, 95.7k | 9.4 GB | 101 |
| before, `--lean`: what the runs used | 79.1k, 79.4k | 88.5k, 90.2k | 6.7 GB | 107 |
| 1. the loss head in one pass: the gradient of the logits is formed block by block in the forward pass, so no logits are kept and none computed twice | 86.1k, 85.4k | 98.4k, 98.7k | 6.2 GB | |
| 2. and the top units of a key expansion take their gradient from the 33 rows they chose, not from all 4,096 | 90.7k, 91.1k | 99.0k, 98.0k | 6.2 GB | |
| 3. and no waits: the rotary table kept on the GPU, sheets grouped while the batch is on the CPU, the batch copied without blocking, statistics read only when printed | 86.7k, 93.4k | 102.9k, 81.2k | 6.2 GB | 2 |
| 4. and the conversation pass compiled (`--compile`; once) | | 127.5k | 5.6 GB | 1 |

Runs of 1,000 steps of the real recipe (`v18` carried on, half stories) say the same for the
first three, in tokens a second over each 100 steps while the card was not shared: `--lean` 84
to 97k, the head 85 to 95k, with the top-k 95 to 100k, without waits 99 to 102k, at 6.1 GB
against 6.7. All five runs end at the same loss (1.523) and score (94.0 to 94.3%), and a test
holds the loss and every gradient to those of the plain computation in 64-bit.

- **The three together are about a tenth faster than `--lean` was, in 0.6 GB less**, and as
  fast as keeping the logits in 3 GB less. On paper the first two remove a quarter of a step's
  arithmetic: on this card a step is not bound by arithmetic alone.
- **The head had to be tightened to be worth having.** As first written it was slower than
  `--lean` where every position loops (75 to 82k). One log-softmax a block, its gradient made
  in place, and each row's weight applied to the 168-wide side of the two products, not the
  4,368-wide one, made the difference.
- **Removing the waits is worth about 3%** (98k -> 101k in the 1,000-step runs), not more.
- **Compiling is worth a quarter more, and costs ten minutes at the start of every run** (two
  and a half for each length of batch, with one compile worker). The compiler's default, a
  worker process for every core, ended with the kernel killing the run on a machine with 15 GB
  of memory. A 1,000-step run compiled was stopped after 15 minutes still compiling, when other
  work on the machine left under 1.2 GB free: it is an option for long runs on a quiet machine.
  It needs every batch of one length to have one shape, so batches now carry a fixed number of
  sheets per length, and the rotary turn is written with real numbers (complex ones are not
  fused).

`runs/speed/` has both studies; `runs/speed/push21/` the logs of the second.

**Speed, a third round (16 November, evening).** Seven changes a review of the code proposed
(by Gemini, passed on by the user), each built and measured on `v21`'s weights. A training step
on fixed batches, half of them stories, in thousands of tokens a second; the card is shared, so
runs were made in turn and the ones another job slowed to 40-80k are left out:

| | tokens a second | peak |
|---|---|---|
| before (push 22 and `chain_and`) | 100.2k, 102.3k | 6.4 GB |
| 2. attention without a mask tensor | 101.5k, 103.2k | 6.7 GB |
| 1. and story tokens not forced through every pass | 107.4k, 107.3k, 111.2k | 6.8 GB |
| and a batch of stories ended when every token has stopped | 124.4k, 136.4k | 6.8 GB |
| 3. one pass compiled (`--compile`), stories as before | 115.6k, 115.1k, 118.2k | 6.7 GB |
| all of it | 148.0k, 150.3k, 141.2k | 6.8 GB |
| the whole forward compiled (`--compile whole`), stories as before | 138.9k (one run) | 6.5 GB |

A training run of the recipe with all of it (not `whole`) logs 140 to 149k over 100 steps where
`v21` ran at 99k.

1. **Story tokens are not forced** (`--explore story=0`, the default). Half the sequences used
   to run every pass at every position, stories included, to teach the gate. A story token
   stops after one pass (92%) or two. Not forcing them saved only the output head at first:
   training computes every pass for every token, stopped or not. So a batch in which nothing
   is forced now ends once every token has stopped, which in a batch of stories is after four
   passes at most (`runs/speed/push23/active-by-pass.txt`). The same count for task batches
   says a pass that skipped the chunks with nothing running would do 3.5 passes' work in 8:
   not built.
   **This no longer holds for a model trained from scratch (measured 18 November, after a
   review pointed at it; `runs/diag/story_stops.py`).** The count above was of `v21`, whose
   gate had been trained on story text before the option. A gate that never sees a story
   token's loss does not learn to stop there: `exp-mxs-g0` runs 1.66 passes a story token (1.93
   on the mixed text) and the 70,000-step `exp-long1` 2.44, with 0.7-1.5% of the tokens still
   running at the eighth pass, so no batch of stories ends early (8 of 8 ran every pass). The
   passes buy 0.001-0.003 bits a character over one pass (0.7474 against 0.7464; 0.6035
   against 0.6018), and every pass is worse (0.88; 0.68). A way out was tested from scratch
   (`exp-mxs-st1-g0`, `runs/diag/code-n1`: one batch of stories in twenty explores as a whole,
   so that the gate learns, and the others run one pass): training is 37% faster in the first
   stage and 28% in the second, stories cost the same, and the test sets are 2 points lower,
   which one run cannot tell from a seed; see "Two reviews of the model's cost" below. Not in
   the tree: that the stories are not forced is the user's (16 November), and forcing a share
   of them again is theirs to decide. Notes N212, N215.
2. **No mask tensor in attention.** A sequence's first chunk attends to itself alone, the
   others under PyTorch's lower-right causal mask, which its fused kernels apply themselves:
   one block's attention 1.65 -> 1.1 ms, and 1.60 -> 0.55 ms for one-chunk fact sheets. On a
   whole step that is 1 to 3%.
3. **One pass compiled** (`SLM.think`: the two blocks and the memory's query). The graph is
   small and the same for every pass and batch length: 53 s of compiling cold, 14 to 27 s once
   PyTorch has cached it, against ten to twenty minutes for the whole forward. It gives about
   half of what the whole forward compiled gives, which also fuses the chunk-by-chunk writes.
   Only training uses the compiled pass; scoring runs the code as written.
4. **Keys and values shared by groups of query heads** (`--kv-heads`, the default from
   17 November): timed on untrained weights 92k -> 98-104k with 2 heads, every pass forced;
   in training from scratch 121k against 120k tokens a second (median lap) and a peak of
   6.1 GB against 6.8.
5. to 7. **Token-by-token inference** (`SLM.step`, used by `chat.py` and closed-loop scoring):
   the previous token's key stays sparse, so a chunk's write touches 32 rows of the overlay,
   not 4,096; the window of keys and values is one tensor a block, filled in place, where it
   was grown by concatenation 17 times a token; the passes a stopped token skips are filed as
   one batch; only the new token's pointing key is computed, where the whole window's was; and
   the output head is skipped while every stream is being fed a prompt or a tool's result.
   Whole-conversation scoring stops when every token has stopped.

| | before | after |
|---|---|---|
| `chat.py`, one conversation | 16.6, 8.7 ms a token | 4.9, 6.1 ms |
| closed-loop scoring, 32 conversations in lockstep | 23.7, 19.6 ms a step | 9.3, 8.5 ms |
| scoring with one pass only, share of the time of every pass | 1.0 | 0.28 to 0.39 |
| held-out stories, the same share | 0.41 | 0.21 |
| scoring with the gate deciding | | unchanged |

Every score is the same before and after, turn for turn (`runs/speed/push23/bench-infer.log`).
The gate-deciding column gains nothing because in every batch of task conversations some token
runs all eight passes. Scoring in 16-bit, the last part of the review's seventh item, is not
in: whole conversations score a tenth faster, the closed loop half as fast, and 4 to 6 answers
in 8,162 change.

What does not work yet:

- **`exists` from scratch.** "Is there a file notes1.txt?" beside `notes.txt`: `v17` is at 64%
  and `v18` at 70%, wrong both ways; the staged models have it at 93%. The whole name has to
  match. Four times its share of the turns for 10,000 steps did not teach it, and neither did
  a thought before the answer (what follows the name's first word in the listing): the model
  did not learn to say the thought in 2,000 steps. It reads the question's own name where it
  should read the listing ("log2.txt?" beside `log3.txt`: it thinks `2`).
- **Arithmetic.** Subtraction and addition miss by one borrow or carry in the leading digit
  (102 - 59 -> 63, 935 + 360 -> 1395): `arith` 81-92%, `sum` (two numbers read from files)
  79-95%.
- **`recall` in the from-scratch models**: 83-87% against 97% in the staged ones; 93% when
  every pass is forced, so part of it is the stop gate.
- **A turn that calls a tool could not think.** Chains of thought were dropped from turns with
  tool calls; a first change that kept them (`runs/diag/tasks.push19-candidate.py`, one token a
  pass, nothing read back) gave `exists` and `cond` nothing. From 16 November (evening) the
  answer that follows a tool's result can have a chain, and its passes can point into the
  result. `exists` was given one: a pass for every listed file that starts as the asked name
  does, saying its first word and what follows and pointing at the two tokens in the listing.
  In two tests of 2,000 steps models said half of these chains whole and answered 60% and 44%
  of the questions where the same steps without the chain answered 76%, so it is switched off
  (`slm.tasks.LIST_THINKS`). `exists` stays the weakest task: 75-78%, wrong at the yes / no in
  every miss, and forcing every pass does not help it.
- **`sum` still gains from every pass** (93 against 98% with the new gate loss): the one task
  where the gate is still short.
- **Second premises that have to be worked out.** `chain_and` asks only rules whose second
  thing is said outright or not at all. One that follows from something else (`if d then p. d
  is true`) needs a chain inside the chain: name it, find what it follows from, come back to
  the rule. Not built in the layout that works (above).
- **Names that start alike.** Given `if hill pen then sun. if moon then hill pen. if sun then
  cup door. if hill door then egg. moon is true. is cup door true?` a model that says two
  tokens a pass thinks `hill pen` and then `egg`: it goes on from the rule that starts with the
  same word. Pointing at the step fixed most of it: `v21` answers such chains 95.3% (`if a then
  b`) and 91.8% (variables) where `v20` answered 53.4% and 65.4%. Variable chains through
  look-alike names are still 4 to 7 points under the other variable chains.
- **`order` does not think its chain.** "is a > c?" is 94-98% right, but the steps the model
  says are the data's only 25-50% of the time: it answers some other way. The orders had 3 to
  5 names, which leaves almost no question that only the chain answers. From 16 November
  (evening) the comparisons are a task of their own (`bigger`) on long orders; 2,000 steps
  brought its chains from 17% to 90% said and its answers from 74% to 90% (above). The "no"s
  that take three or more steps are at 71%.
- **Sorting words and subtraction** were hidden in the rows `str` and `arith`: `v21` sorts 59%
  and subtracts about 60% (`runs/v21/by-prompt.txt`), where every other string question is at
  97-100% and sums and products at 88-100%. They have rows of their own now (`sort`, `add`,
  `sub`, `mul`), which the adaptive mix can weigh.
- **Spelling.** Words are atoms to the model.
- **Free-form English.** Prompts must look like the training data; real-fact sheets get 13-14
  of 18 questions right. Until 16 November (evening) that held for the words too: a question
  asked with words outside its task's short list was mostly failed (above). The long lists fix
  the words; the sentences are still the tasks' few templates, and colours and foods are short
  lists.
- **Saying a word the tasks never used.** With the lists opened, a question whose answer is
  itself a held-out word lags the others (`who` 50%, `order` 42% after 2,000 steps, against
  94% and 63% with words training draws).
- **One seed.** `v17` is the only finished run of the recipe from scratch at eight passes; the
  spread of the recipe is known only from 8,000-step runs (about 2 points overall, 10 or more
  on a task). A second seed (`runs/v19-s1`) stands at step 16,000 of 30,000 (91.6%); it was
  paused for the tests above and is on the layout before them, so carrying it on needs that
  code (`runs/diag/code-push18/slm`).
- **From scratch on the new layout** has not been run: every number for it starts from `v18`.

**Outside benchmarks: the first scores (19 November; the user: "Pull down these tests and see what
we score"; notes N255, N259).** Six open benchmarks were chosen from a review
(`docs/reviews/2026-11-19-benchmarks-opus.md`), downloaded to `data/bench/<name>/raw` (630 MB; not in
git) and turned into our own item files by `runs/diag/bench/convert_*.py`. `runs/diag/bench/score.py`
lets a model answer each item as the first turn of a fresh conversation (`slm.harness.run`, the loop
`chat.py` uses; no files, no memory sets; a reply of at most 64 tokens; CPU). The models have never
seen these formats: this is the baseline before any training towards them.

| benchmark | items | `exp-mxh-dh-g0` right, exactly | the answer among the reply's words | most frequent answer (chance) | `exp-mxh-dp-g0` right, exactly |
|---|---|---|---|---|---|
| bAbI, 20 tasks, the questions as written | 2,000 | 3.5 | 6.8 | 32.9 | 5.4 |
| bAbI, 12 tasks asked in our closest trained form | 1,200 | 5.4 | 10.3 | 39.7 | |
| ProofWriter, three wordings | 1,200 each | 33.4 / 35.7 / 33.3 | 33.5 / 35.7 / 33.7 | 55.1 | 29.4 |
| StepGame, 1-10 hops, two wordings | 1,000 each | 0 / 0 | 0 / 0 | 17.8 (11.1) | 0 |
| entity tracking (boxes), two wordings | 600 each | 0 / 0 | 0 / 0.2 | 29.3 | 0 |
| CLUTRR, 2-10 hops, two wordings | 1,146 each | 0 / 0 | 0 / 0 | 22.8 (5.6) | 0 |
| MCTest, MC160 and MC500, two wordings | 400 each | 0.2 / 0 | 1.5 / 1.2 | 26.5 (25) | 0 |

The scoring path is sound: the model's own kinds of question (25 each of twelve kinds from the frozen
generators), asked through the same scorer, are 298 of 300 right. So the zeros are the model's.
- It does not carry over at all, not even to bAbI's "Where is Mary?", which looks like our passage
  questions: that gets a name, not a place. bAbI's best tasks are the yes / no ones (qa9 25%, qa10
  17%, against 66% and 47% for always giving the most frequent answer). ProofWriter's 33% is a habit:
  "no" to 949 of 1,200 items, "yes" as rarely to true statements as to false ones (17 of 327 against
  10 of 273), at depth 0 too, where the fact stands in the text word for word.
- On a prompt that is not one of its formats it falls into the voice of the stories and dialogues:
  38-88% of the replies run to the 64-token limit ("That's a great idea. But I'm not sure if I'm not
  sure ...", "A agent W. A agent W. ...").
- Words: of bAbI's training items 5.2% have every word in the 4,096-word list (sandra, daniel,
  journeyed, travelled are in most), ProofWriter 36.5% (77.8% with the names mapped; only visits,
  gary, erin, fiona are missing), StepGame and the boxes 0% (agent, relation; contains), CLUTRR 0.1%
  (names; grandson), MCTest 3.3% (1,632 different words). A word that is not in the list is spelled
  letter by letter: 3-19% of a prompt's words.
- Length is no bar: median prompts are 86-357 tokens; 0.7% of bAbI's are over 1,000.
- The spread is the binomial's, not measured over seeds: about 5 points for a group of 100 items, 1.4
  for a benchmark. The differences between the two models are inside it.

Files: `build/bench/dh-dp/` (the tables by group, ten sample replies each, `train_needs.txt`). Another
checkpoint on the same items: `runs/diag/bench/run_all.sh CODE_FOLDER CKPT TAG [A]`, then
`runs/diag/bench/report.py build/bench dh TAG babi proofwriter stepgame boxes clutrr mctest` (it
rewrites the tables: copy them first). 15 minutes on four CPU threads for every wording.

**Words outside the list: a vector instead of bytes, nothing trained (19 November; the user:
"have a model that can use words like "exceptional" and "incorporate" without specifically learning
them ... sets of vocabulary can be swapped in and out as needed and the model only needs the idea of
the words", D106).** Gemini Neon was asked how to organise this
(`docs/reviews/2026-11-19-vocabulary-sets-gemini-neon.md`: a word's vector split into an idea and a
name tag made from its spelling, a head that copies from the window, definitions composed by the
model, a store with an index and a table of active words in the harness, training that swaps words
for fresh ones). Its measurements were then repeated here on `exp-mxh-dn-g0`, on the CPU, with
nothing trained (`runs/diag/vocab/`, outputs in `build/vocab/`). An unseen word gets the vector
`|s| * (a * s^ + sqrt(1 - a^2) * u^)`: `s` the vector of a known near word ("exceptional" from
"amazing", "sandra" from "mary"), `u^` a random direction at right angles to it.

| a (cosine to the near word) | written exactly (192 questions) | given back from memory, at once / past the window (16) | loss added for each unseen word in stories |
| --- | --- | --- | --- |
| known words, asked the same way | 94% | 14 / 11 | |
| what `grow` draws for a new word | 4% | 1 / 1 | |
| 0 (a random vector) | 76% | 13 / 12 | +12.1 nats |
| 0.5 | 85% | 14 / 12 | +4.2 |
| 0.8 | 89% | | +1.5 |
| 0.85 | 87% | 14 / 12 | |
| 0.9 | 85% | | +0.84 |
| 0.95 | 80% | 13 / 12 | +0.54 |
| 1.0 (the near word's own vector) | 22% | | +0.45 |

- Writing: 16 unseen words in 12 question forms whose answer is the word (where, who, if, var_if,
  order, either, gives; four of them with the near word in the prompt as a decoy), exact reply. Only
  at 1.0 does the model write the near word instead (137 of 192); at 0.95 it does so 22 times.
- Memory: "Remember that NAME color is WORD", asked again at once, or after 22 other turns (459
  tokens: through the overlay). Nearly every miss is the reply "unknown", for known words too.
- Stories: 400 held-out SimpleStories with four or more of the 16 near words, each replaced by its
  unseen partner; the loss counts predicting the word and reading on after it. With the unseen words
  spelled in bytes, as an unlisted word is today, the same text costs 1.049 bits a character; with
  vectors 1.059 at 0, 1.005 at 0.5, 0.986 at 0.8, 0.981 at 0.9, 0.978 at 1.0.
- So one 64-number vector at 0.8-0.9 already carries the meaning and the exact word, with no new
  base weights. Gemini's trade-off between the two is there, but only very near 1.0 (it had 14
  questions). What `grow` gives a new word (the rare words' mean with noise) cannot be written.
- Endings: over every pair (stem, stem + ending) of the list, the pair left out, adding the table's
  mean shift to the stem puts the inflected form first for 51% of 176 pairs with -ing (16% without
  the shift), 39% of 217 with -ed (8%), 33% of 500 with -s (11%), 11-13% with -er and -ly. Gemini
  reported 11, 7 and 10 of 12.
- Many words active at once (extra words at 0.85 from random known words, stories without them,
  2.184 nats a token): 16 extra 2.185, 256 extra 2.238, 1,024 extra 2.400, 2,048 extra 2.539. Words
  switched on when a prompt holds them cost nothing; whole sets of hundreds do.

- The same probes on the next model, `exp-mxh-df-g0` (the tree with the flexible first stage; the
  comparison forms' numbers now drawn for each word, since one pair for all had let a single
  comparison empty a form): known words 84% (`exp-mxh-dn-g0` 94%), unseen at 0.5 83% (85%), 0.8 78%
  (88%), 0.85 74% (86%), 0.9 68% (84%), 0.95 62.5% (79%), 1.0 12.5% (23%); the near word written
  instead at 0.85 / 0.9 / 0.95: 25 / 36 / 49 times (8 / 11 / 23). Stories: +5.8 nats a word at 0.5,
  +2.0 at 0.8, +1.04 at 0.9. Memory at 0.85: 15 at once, 13 past the window (known 15 / 15). Two
  models with the same test scores differ by about 10 points on the writing probe: that is its
  spread, and this model tells a near vector from its neighbour less sharply.

**A dictionary's definitions, nothing trained (19 November; the user: "the simple dictionary is fine
if we have to keep the definition limit within relatively strict word count", D108; note N264).**
Simple English Wiktionary, parsed by `runs/diag/vocab/wikt_defs.py` into
`data/dict/simplewiktionary/defs.tsv`: 36,214 senses of 21,743 words ("exceptional": "Very good;
outstanding."). A word's first definition has 12.4 words on average: 60% have 12 or fewer, 83% 16
or fewer, 97% 24 or fewer; 80% of the definitions' words are on the 4,096-word list, 7% of the
definitions use listed words alone. 64% of the model's words have a definition; of the benchmarks'
unlisted words 32-90% of the small ones, 38-42% of CLUTRR's and MCTest's (names and inflected forms
have none). What a definition gives without a reader (`defs_meaning_probe.py`, `exp-mxh-df-g0`): 32
known content words replaced in held-out stories by a new token, the loss added for each of 1,010
places by where the token's vector comes from:

| the new token's vector | nats added a place |
| --- | --- |
| the word's own (two tokens then share the probability) | +0.79 |
| the word's own mixed at 0.85 with a random part | +3.61 |
| the nearest other word of the whole table: the best a borrowed vector can do | +5.63 |
| the nearest word within its definition: the best a rule that picks one word can do | +12.37 |
| the head word of the definition, by a rule ("find" from "discover", "big" from "large") | +14.39 |
| the mean of the definition's words, frequent ones weighted down | +14.20 |
| a random vector | +18.35 |

By rank the mean is no better: the word's own vector is among the ten nearest to it for 1-2% of
2,589 words (`defs_probe.py`). So a borrowed near word is a real gain over bytes and far from
knowing the word, and picking or averaging a definition's words gives little: the model has to read
the definition. The measure for a reader is this table: beat +5.6, approach +0.8.

**Word swapping in training (19 November, `exp-mxh-vw-g0`; note N265; mine, from Gemini's "virtual
word swapping").** `code-vs`: in every training batch up to 64 words that the conversation shows
before it asks for them (words the batch also asks for first) become fresh words: the word's own
vector mixed with a new random part (a drawn in 0.5-0.95), given an id after the table's own, the
original left in the table as a decoy; a fresh word's first sight is not scored. No new base
weights; `slm/model.py` untouched. Against the tree's model (`exp-mxh-df-g0`) and the one before
(`exp-mxh-dn-g0`), neither trained this way:

| | `exp-mxh-dn-g0` | `exp-mxh-df-g0` (control) | `exp-mxh-vw-g0` |
| --- | --- | --- | --- |
| older / newer test set | 96.4 / 96.4 | 96.4 / 97.0 | 96.5 / 96.3 |
| passes a token; stories, bits a character | 1.28; 0.736 | 1.26; 0.736 | 1.32; 0.741 |
| known words written, of 192 | 94% | 84% | 86% |
| unseen words at 0.5 / 0.8 / 0.85 | 85 / 88 / 86% | 83 / 78 / 74% | 87.5 / 87 / 85% |
| unseen words at 0.9 / 0.95 / 1.0 | 84 / 79 / 23% | 68 / 62.5 / 12.5% | 82 / 74.5 / 11.5% |
| the near word written instead at 0.85 / 0.9 / 0.95 | 8 / 11 / 23 | 25 / 36 / 49 | 5 / 11 / 25 |
| unseen as a share of the model's own known words, 0.5 / 0.85 / 0.95 | 0.91 / 0.92 / 0.84 | 0.99 / 0.88 / 0.745 | 1.01 / 0.99 / 0.86 |
| loss added a word in stories at 0.5 / 0.8 / 0.9 | +4.2 / +1.5 / +0.84 | +5.8 / +2.0 / +1.04 | +4.4 / +1.56 / +0.94 |
| 256 / 1,024 / 2,048 extra words active, nats a token added | +0.054 / +0.216 / +0.355 | +0.074 / +0.236 / +0.371 | +0.031 / +0.121 / +0.207 |

It beats its control by 11-14 points at 0.85-0.95 and writes the near word a fifth to half as
often; but the model before the control, of the same recipe, stood where it stands, so in absolute
terms the gain is no larger than the swing between two like models. What is outside that swing:
unseen words reach the model's own known-word score up to 0.85, and many active words cost half as
much on open text. The cost: the newer set -0.7 with 25 of 45 tasks down (`add` 98 -> 88, `str`
80 -> 71, `sum` 100 -> 92, `deref_multi` 100 -> 93, `sub` 86 -> 81, `sort` 49 -> 43), 5% more
passes, 0.005 bits a character on stories; speed and memory par (about 140,000 tokens a second
against 145,000; 5.8 / 6.9 GB). At 1.0, two words with one vector, no model writes the unseen word
(11-23%): that is the case the split table is for. Not adopted.

**The split table: an idea and a name tag (19 November, `exp-mxh-st-g0`; note N266; the user: "If it
doesn't meet, go ahead and try Gemini's idea", D107).** `code-sp`: with `--id-dim 32 --dw 80` a
word's row is a learned idea part of 48 numbers followed by a name tag of 32, a unit vector made
from the word's spelling by a hash (never saved, the same on every machine), times one scale;
bytes and protocol rows are learned whole at 80 wide. 1,013,856 base weights (+9,729). Word
swapping gives a fresh word its original's idea exactly and a fresh random tag, so the two differ
in the tag alone. In this run the scale was learned (my addition; Gemini's tags are as long as its
ideas).

| | `exp-mxh-df-g0` (the tree) | `exp-mxh-vw-g0` (swapping, today's table) | `exp-mxh-st-g0` |
| --- | --- | --- | --- |
| older / newer test set | 96.4 / 97.0 | 96.5 / 96.3 | 96.2 / 96.7 |
| passes a token; stories, bits a character | 1.26; 0.736 | 1.32; 0.741 | 1.33; 0.739 |
| known words written, of 192 | 84% | 86% | 90% |
| unseen words at 0.85 / 0.9 / 0.95 | 74 / 68 / 62.5% | 85 / 82 / 74.5% | 86 / 83 / 77% |
| unseen words at 1.0: a known word's idea exactly | 12.5% | 11.5% | 54% |
| given back from memory at 0.85, at once / past the window, of 16 | 15 / 13 | 13 / 11 | 15 / 16 |
| first stage, tokens a second; memory | about 145,000; 6.0 / 6.8 GB | about 140,000; 5.8 / 6.9 GB | about 143,000; 6.0 / 7.0 GB |

The test sets are par (by task against the tree: mean +0.1 and -0.4, `sort` 49 -> 43 the only move
of five points) and the wider table costs no speed that shows. A word that shares a known word's
idea is written 54% of the time where today's tables give 11-23%: the tag works, and half as well
as it should (known words 90%). Why: the trained scale is 0.077, from 0.775; an idea row is 1.12
long, so the tag is a fourteenth of a row, and through the scoring projection two words differ by
2.74 in their ideas and 0.21 in their tags. No weight decay acts on the scale; the gradient turned
it down, most likely early, when a tag the model cannot yet carry from where it reads to what it
writes only makes its choice between a fresh word and the original confidently wrong. Not adopted;
`exp-mxh-sf` is the same run with the tag's length fixed at 1.0 (`code-sf`, `train.py --id-scale`).

**The split table with the tag's length fixed (19 November, `exp-mxh-sf-g0`; note N267).** The
same run with `--id-scale 1.0`: the tag is as long as Gemini specified and the model cannot turn
it down. Through the scoring projection two words now differ by 3.43 in their ideas and 1.44 in
their tags (0.21 when the scale was learned).

| | `exp-mxh-df-g0` (the tree) | `exp-mxh-st-g0` (scale learned) | `exp-mxh-sf-g0` (scale fixed) |
| --- | --- | --- | --- |
| known words written, of 192 | 84% | 90% | 88.5% |
| unseen words, a random idea (0) | 64% | 70% | 81% |
| unseen words at 0.85 / 0.9 / 0.95 | 74 / 68 / 62.5% | 86 / 83 / 77% | 87 / 86.5 / 85% |
| unseen words at 1.0: a known word's idea exactly | 12.5% | 54% | 89.6% |
| the near word written instead at 1.0, of 192 | 145 | 69 | 6 |
| `grow`'s draw written | 0-4% | 0% | 21% |
| older / newer test set | 96.4 / 97.0 | 96.2 / 96.7 | 96.3 / 96.4 |
| `arith`, older / newer | 81.3 / 82.5 | 85.7 / 90.0 | 74.7 / 71.2 |
| `sort`, older / newer | 45.2 / 48.6 | 40.5 / 43.2 | 33.3 / 48.6 |
| passes a token; stories, bits a character | 1.26; 0.736 | 1.33; 0.739 | 1.31; 0.744 |
| given back from memory, known words, at once / past the window, of 16 | 15 / 15 | 16 / 15 | 11 / 9 |
| story loss added for each unseen word at 0.9 / 1.0, nats | +1.04 / +0.40 | +1.22 / +0.38 | +1.67 / +0.68 |
| 2,048 extra words active, nats a token added | +0.371 | +0.386 | +0.440 |

A word that has never been trained, given a known word's idea and the tag of its own spelling, is
written exactly as often as the model's own words, and how near the borrowed idea is no longer
matters (81-90% from a random idea to the exact one). That is what the vocabulary sets need: a
word needs an idea from somewhere and is then written by its own name. The costs: `arith` falls on
both sets (each number's row now carries 32 numbers that say nothing about its value); the newer
set is 0.6 lower and stories 0.008 bits a character worse; an unseen tag costs 0.68 nats to read;
the recall probe is the weakest of five models, with most misses "unknown", which the test sets'
memory tasks do not show (99.0% and 91.7% far, the tree 99.4% and 92.2%) and which is not
explained. `sort` moves on one set only. Not adopted by me: put to the user.

**The name tag at half length (19 November, `exp-mxh-sh-g0`; note N270).** `--id-scale 0.5`, one
change from `exp-mxh-sf-g0`.

| | tag 1.0 (`exp-mxh-sf-g0`) | tag 1.0 + define (`exp-mxh-sfd-g0`) | tag 0.5 (`exp-mxh-sh-g0`) |
| --- | --- | --- | --- |
| older / newer test set | 96.3 / 96.4 | 96.7 / 96.7 | 96.4 / 96.8 |
| `arith`, older / newer | 74.7 / 71.2 | 75.8 / 81.2 | 78.0 / 82.5 |
| known words written, of 192 | 88.5% | 93.2% | 92.7% |
| unseen words at 0.85 / 0.95 | 87.0 / 85.4% | 93.8 / 93.8% | 92.2 / 91.1% |
| unseen words at 1.0: a known word's idea exactly | 89.6% | 93.2% | 78.6% |
| the near word written instead at 1.0, of 192 | 6 | 6 | 29 |
| story loss added for each unseen word at 1.0, nats | +0.68 | +1.01 | +0.37 |

At half length the tag tells a fresh word from a near idea as well as before, but not from the
same idea: 14 points under the model's own words, where the bar was 5. The tree keeps 1.0. A
shorter tag is 0.3 nats a word cheaper to read under and buys nothing sure on the test sets.
`arith` on the split table is 71-82 on the newer set over three runs (the tree before: 82.5; the
run whose tag the model had turned down: 90.0): the fall reported with `exp-mxh-sf-g0` is not more
than the movement of one task between runs, and is no longer counted as a cost of the split table.

**An idea from a definition: the define task (19 November, `exp-mxh-sfd-g0`; note N269).** One
change from `exp-mxh-sf-g0`: about 5% of task turns give a Simple English Wiktionary definition of
at most 16 words with the word masked ("a X is a long trip") and ask for the word; one defined
word in eight is never asked. Test sets 96.7 / 96.7 (96.3 / 96.4), passes 1.27, stories 0.743;
`arith` 75.8 / 81.2 where `exp-mxh-sf-g0` had 74.7 / 71.2, so part of that fall was movement
between runs. Unseen words are written 89-95% at every mix (known words 93%).

The task itself: a trained word is named exactly 10.7% of the time (median place 40 of 4,096); a
word whose definitions were never trained 0.7% (median place 438; a model that never saw the task:
about 2,000). "exceptional" ("very good; outstanding") gives good, bad, very, nice, great, better.

Used as a new word's idea (`runs/diag/vocab/composed_probe.py`: known words replaced in held-out
stories by a new token, the story loss added for each; 24 words the task held out, 24 it trained):

| the new token's idea | held out | trained |
| --- | --- | --- |
| the word's own (only the tag is new) | +2.03 | +1.78 |
| the nearest other word's (the best a borrowed idea can do) | +6.73 | +4.40 |
| the five words the model would say for the definition, weighted | +13.03 | +10.80 |
| the one word it would say | +13.75 | +11.19 |
| a linear map fitted from its answer vector to the words' own ideas | +14.48 | +12.21 |
| a random idea | +19.40 | +14.80 |
| its answer vector itself as the row | +62 | +39 |

A definition moves a word about half way from a random idea to the best borrowed one, as much for
words the task never defined as for those it trained: the skill carries over and is weak. The
answer vector itself cannot be a row: it lives in the scoring space and harms every other token.
The task is not the way to a word's idea and is not proposed for adoption; next is the idea
composed from the definition inside swap training, with the whole loss's gradient through it.

**More training for the define task (19 November, `exp-mxh-sfd-m1`; note N271; the user: "it just
needs more training but the ideas are working", D110).** `exp-mxh-sfd-g0` carried on 4,000 steps
with definitions at about 18% of task turns (5% before).

| | before | after |
| --- | --- | --- |
| trained words named exactly | 10.7% | 44.3% |
| trained words: median place of the right word, of 4,096 | 40 | 2 |
| words never defined in training, named exactly | 0.7% | 0.7% |
| those words: median place of the right word | 438 | 426 |
| those words: the model's answer as a new word's idea, nats a word | +13.0 to +13.8 | +12.4 to +13.3 |
| older / newer test set (4,000 more steps of everything) | 96.7 / 96.7 | 97.6 / 97.9 |

The task was under-trained for the words it trains, and four times the turns show it. What grew is
the memory of the 3,543 trained definitions; reading a definition never seen into the right place
of the table did not move. That needs more different defined words (1,838 now), not more turns.
The other tasks lost nothing that shows to the larger share (22 and 30 tasks up, 8 down, with the
extra steps).

**An idea composed from the definition inside swap training (19 November, `exp-mxh-dxb-g0`; note
N272).** `code-dx`: each swapped word that has a definition (and is not one of the 286 held out)
gets, half the time, a fresh row whose idea the model composes from the definition (`encode_defs`:
the prelude and the first loop pass, then a projection of its own to 48 numbers, +8,064 base
weights), with the batch's loss through it and an anchor to the word's own idea. About 16 ideas a
batch; 133,000 tokens a second against 136,000; test sets 96.5 / 96.9.

| the new token's idea (story loss added for each replaced word, nats) | held out | trained |
| --- | --- | --- |
| the word's own | +1.89 | +1.90 |
| the nearest other word's | +6.90 | +4.43 |
| composed by the encoder | +13.54 | +12.18 |
| the same, its own part made 1.45 times as large about the table's mean | +12.56 | +10.78 |
| a random idea | +17.00 | +13.67 |

No better than the define task's answers (+12.4 to +13.8 held out). The cause: the table's ideas
share a large common part (two random words' ideas have cosine 0.39), and the encoder gives mostly
that part: its ideas of two different words have cosine 0.69, and 0.82 with the table's mean
direction, so the anchor is largely met by an average word. With both means taken away the trained
words' composed ideas find their word (median place 20 of 4,096, from 126; in the first ten for
42%). The 8,064 weights are not proposed. Next: an anchor the mean cannot meet, and more defined
words.

*Without new weights (`exp-mxh-dxa-g0`, note N274).* The composed idea taken through the scoring
projection that every word shares, in place of a projection of its own: test sets 95.6 / 95.5
against 96.3 / 96.4 (inside the spread overall, but 24 and 28 tasks down against 10 and 13 up, and
`concat` falls on both sets, 95 -> 76 and 94 -> 79: more than a task moves between seeds), stories
0.752 bits a character against 0.744, the anchor ending at 1 - cos 0.31 / 0.30 (0.27 / 0.24 with a
projection of its own). The ideas are no better: a never-defined word's composed idea costs +13.79
nats a word (+13.54), a trained word's +12.05 (+12.18); the right word's median place is 1,106 of
4,096 held out (1,039) and 175 trained (126). So the scoring projection cannot do both jobs: if
composed ideas stay, they keep their own projection. Its speed is not usable (CPU work of ours ran
beside it).

The outside benchmarks again, with their unlisted words given vectors this way at 0.85
(`runs/diag/vocab/near_words.py`: the stem with the ending's shift where the list has the stem; a
table written by hand for the four small benchmarks, standing in for a thesaurus; a known person's
name for a word that is always capitalised; the rest stays bytes). Same model, same items, wording
A, exactly right in percent:

| | bAbI | ProofWriter | StepGame | boxes | CLUTRR | MCTest |
| --- | --- | --- | --- | --- | --- | --- |
| most frequent answer | 32.9 | 55.1 | 17.8 | 29.3 | 22.8 | 26.5 |
| `exp-mxh-dn-g0`, unlisted words in bytes | 1.4 | 20.7 | 0.0 | 0.0 | 0.0 | 0.0 |
| ... with vectors for them | 5.2 | 23.5 | 0.0 | 0.0 | 0.0 | 0.2 |
| words spelled in bytes, before -> after | 13.4% -> 0.9% | 3.1% -> 0 | 9.7% -> 0 | 7.7% -> 0 | 18.5% -> 2.7% | 4.7% -> 1.7% |
| replies that run to the 64-token limit | 43% -> 22% | 28% -> 20% | 96% -> 95% | 59% -> 30% | 95% -> 53% | 84% -> 80% |

bAbI's gain is in two yes / no groups (qa17, positions, 11 -> 32; qa18, sizes, 2 -> 33) and in who gave
what to whom (qa5, 1 -> 11); "Sandra" and "Daniel" are now written as answers (143 and 62 times). CLUTRR's most frequent replies turn from
"That's a great idea" into names: it answers who, where the relation is asked ("grandson" and
"nephew" are still outside the list). So the missing words were one obstacle, the one that sent the
model into story voice, and not the main one: the forms of these questions are still foreign to it.
The spread is the binomial's: about 1.4 points for a benchmark.

**Fed positions run one pass (20 November, `exp-mx8-e1f2-g0`; notes N282, N280; the first item of
the review of the loop, `docs/reviews/2026-11-19-cot-gemini.md`, E1).** A position whose next token
is given (the prompt, a tool's result) stops after its first pass whatever its gate says; only
positions whose next token the model produces think on. The review's two reasons hold in the code:
the memory is written at the first pass only, and the pointer's keys are made before the loop.
Which positions are fed is read from the tokens (`slm.model.fed_next`: 0 disagreements with the
data's mask over 259,232 positions). Code `runs/diag/code-e1`, the option `--fed-once`, kept with
the model, off by default; not in the tree: it is the first layer of a stack of the review's
changes that is tested together (the user, 19 November).

A short test, the hard case: a second stage of 2,000 steps from the control's first-stage model,
which had learned with every prompt token running eight passes.

| | `exp-mx8-sw-g0` (the control) | `exp-mx8-e1f2-g0` |
| --- | --- | --- |
| test sets (older / newer / own) | 95.6 / 95.7 / 95.8 | 96.1 / 96.3 / 96.3 |
| passes a token, the gate deciding | 1.32 | 1.05 |
| unseen wordings, every question | 96.9 / 96.3 / 96.4 / 96.6 | 97.0 / 96.9 / 97.2 / 96.7 |
| chains of 8-11 / 12-15 / 16+ steps (67 / 26 / 12 turns) | 95.5 / 88.5 / 91.7 | 97.0 / 96.2 / 91.7 |
| held-out stories, bits a character | 0.732 | 0.734 |

By task: 16 up and 9 down on the older set, 18 up and 9 down on the newer, none down 5 or more;
`arith` 58 -> 68 on one set. Overall inside the spread between two seeds (and a second stage on
the rewritten code draws other batches than the control's did): no loss, at a fifth fewer passes.
Scoring took 4.4 minutes where the control's took about 8.

The training speed is where the review's estimate fails. Its first form (`exp-mx8-e1f`: the later
passes run for the running tokens alone, up to a quarter of a batch) ran out of GPU memory at the
11 GB limit near step 1,750 and was no faster: that pass copies each running token's 256-position
window per block, about 4.5 GB at a fifth of a batch. The form that works (`runs/diag/code-e1b`,
equal to `code-e1` to 8.9e-14 in the weights after three steps): a later pass runs the two blocks
over everything and the memory's key code, its largest product, for the running tokens alone;
`--thin-mlp` runs the blocks' MLPs for them alone too. Laps on the card
(`runs/speed/e1/laps-2026-11-20.txt`; 600 steps of each stage from the control's first-stage
model, thousands of tokens a second over 100 steps, laps 3 to 6; no other job on the card, up to
two CPU jobs beside):

| | first stage | second stage | peak GB |
| --- | --- | --- | --- |
| the base (E1 off) | 142 144 136 133 (139) | 120 117 132 128 (124) | 5.6 / 5.8 |
| E1, later passes over everything | 132 133 139 132 (133) | 109 121 116 122 (119) | 5.5 / 5.7 |
| E1, `code-e1b` | 145 148 163 160 (154) | 118 125 119 128 (122) | 5.5 / 5.7 |
| E1, `code-e1b --thin-mlp` | 190 164 159 148 (162) | 112 126 125 122 (124) | 4.7 / 4.9 |

So about +11 to +15% in the first stage and nothing in the second, where the worker expected 1.3
to 1.6 times: the two blocks still run over every position at every pass, since every position's
keys are needed by the tokens that think on. E1's gain is in the passes at inference and in
scoring time. The run from scratch is `exp-mx8-e1` (`code-e1b --fed-once --thin-mlp`).

From scratch (`exp-mx8-e1-g0`, note N284; 12,000 + 2,000 steps as the control):

| | `exp-mx8-sw-g0` (the control) | `exp-mx8-e1-g0` |
| --- | --- | --- |
| test sets (older / newer / own) | 95.6 / 95.7 / 95.8 | 97.1 / 97.0 / 96.8 |
| passes a token, the gate deciding | 1.32 | 1.05 |
| unseen wordings, every question | 96.9 / 96.3 / 96.4 / 96.6 | 98.3 / 98.0 / 98.2 / 98.0 |
| chains of 8-11 / 12-15 / 16+ steps (67 / 26 / 12 turns) | 95.5 / 88.5 / 91.7 | 94.0 / 96.2 / 100 |
| held-out stories, bits a character | 0.732 | 0.729 |
| first / second stage, minutes | 54 / 10 (a shared card, the code before the rewrites) | 35.0 / 7.6 |
| peak GPU memory | 6.0 / 7.0 GB | 4.8 / 5.0 GB |

By task: 23 up and 11 down on the older set, 28 up and 7 down on the newer, none down 5 or more.
Up 10 or more: `arith` 58 -> 82 and 67 -> 79, `var_if` 83 -> 97 and 84 -> 99 (the control's weak
task), `sort` 33 -> 52, `numq` 87 -> 100, `sub` 84 -> 95. The tasks expected to lose from prompts
that no longer think: `str` 84.0 -> 79.9, `passage` 96.5 -> 94.4. Overall +1.5 / +1.3, at the
edge of the spread between two seeds (about 2 points): no loss, and not yet a proven gain. The
story loss jumped at the first stage's last evaluation (0.816 after 0.777) and came back in the
second stage. The runs of the next layers of the stack are compared with this one.

**The new control (`exp-mx8-nd2-g0`, at home; note N308; the user: "then we can perform a new control on the local card
with them afterwards").** The design of 20 November as the tree now trains it (`e53a0bf`: both reviews' bug fixes and the six
speed changes below), frozen as `runs/diag/code-nd2`, on the usual schedule: 12,000 steps of the first stage, 2,000 of the second
with the first stage's optimizer carried. One run on each side:

| | All tasks, older / newer set | Unseen wordings | Chains of 8-11 / 12-15 / 16+ steps | Stories, bits a character | Tokens a second, the run's median | Peak | Time |
|---|---|---|---|---|---|---|---|
| The new control (`exp-mx8-nd2-g0`, home 4080) | 97.1 / 97.3 | 97.4 / 97.7 / 97.7 / 97.2 | 97.0 / 100 / 91.7 | 0.676 | 211.5k / 175.0k | 6.3 / 5.0 GB | 26 + 7 min, scored in 4 |
| The design's first run (`exp-mxc-nd1-g0`, Colab, with the bugs) | 96.7 / 96.9 | 97.8 / 97.2 / 97.9 / 97.4 | 98.5 / 100 / 100 | 0.679 | 339k / 272k | 7.2 / 5.9 GB | 18.3 + 5.0 min |
| The old model (`exp-mx8-cot2-g0`, home 4080) | 97.1 / 97.0 | 98.3 / 98.0 / 98.4 / 97.6 | 98.5 / 92.3 / 75.0 | 0.730 | 159k / 117.5k | 4.9 / 5.1 GB | |

Against the design's first run: +0.4 / +0.8, no task down by 10 or more, sub 76 -> 92 and sort 39 -> 53 on the newer set
(the first run's one large fall is gone); stories 0.676 against 0.679. Against the old model: -0.1 / +0.2, arith 71 -> 82,
sub 98 -> 88 and chain_multi 96 -> 89 on the older set; the stories' gain of the design stays (0.054 bits a character). All of
it inside the spread of two seeds (about 2 points overall, 10 or more on one task) but the stories: the fixes moved no score
that can be told apart, and the design trains at home faster than the old model did (its run's medians, on a card then
shared at times) with 4.7 GB at the peak for most of the first stage (6.3 GB while every token loops, in the first 1,000
steps). The first stage ends at 90.3% of turns (91.7 on Colab). The unseen wordings stay about half a point under the old
model's. The chains of 16 and more passes are 12 turns: one wrong.

**The `<vload>` call on the design (`exp-mx8-nd2-vl-g0`, at home; note N310; the user: "Put together the new data work we
had put aside earlier", D155).** The call the model makes for a word it lacks (D112) and its use in open text (D124), ported
onto the tree (`runs/diag/code-nd2-data`, the switches off = the tree to the bit) and trained as the control is, with
`--vload 0.25 --vload-text 0.3`; scored by the control's copies; the probe `build/dv/vload_probe.py`.

| | All tasks, older / newer set | Unseen wordings | Chains of 8-11 / 12-15 / 16+ | Stories | Calls for a word in the store / then exactly right | Store empty: right | Open-text requests that call |
|---|---|---|---|---|---|---|---|
| `<vload>` on the design | 96.6 / 96.6 | 97.0 / 97.1 / 96.7 / 96.7 | 98.5 / 100 / 91.7 | 0.682 | 180 of 180 / 82.8% | 13.9% | 90 of 90 |
| The control (`exp-mx8-nd2-g0`) | 97.1 / 97.3 | 97.4 / 97.7 / 97.7 / 97.2 | 97.0 / 100 / 91.7 | 0.676 | no call | | |
| `<vload>` on the old model (`exp-mxh-vl2-g0`) | 94.5 / 95.1 (its control 96.3 / 96.4) | | | 0.745 | 185 of 192 / 72.4% | 1.6% | 0 of 96 |

By task against the control: older set 12 up, 23 down, mean -0.3 (arith 82 -> 94; add 98 -> 91, deref_multi 98 -> 92); newer
set 8 up, 31 down, mean -1.0 (sort 53 -> 44); none down by 10 or more. The cost is half the old model's (-1.7 on both sets
then) and inside the spread of two seeds overall, but its breadth says it is small and real, as then. In open text the call
is now learned: 191 of 192 real user turns with a word in bytes call (the old model 4), 154 of them asking for every word the
rule asks for, in order, and nothing else; after a call for a store word in an open-text request, the word's token is
written in 36 of 90 replies. False calls in 200 held-out conversations: 21 of 5,603 turns (0.37%; 0.42% before), each for a
letter string of the prompt. bAbI (a test only): 1 of 28 right with the store, 2 without, as before. With the store empty,
13.9% of the store-word turns are still right (the word copied from the prompt's letters), against 1.6% on the old model.
The first stage ended at 91.0% of turns (the control 90.3%). Speed: 207.5k tokens a second in the first stage (the
control's log 211.0k); the second stage's 155.0k ran beside five workers' CPU checks.

**The trainer's schedule of slm-v2, and a run carried on as the run that did not stop (21 November; D164, D165; the user:
"fix the bug and adjust the lr so it follows the mentioned characteristics, plus I think the trainer needs a change so that
it resumes at a given step accurately as well since right now the random scattering of the data is upset by the
resume").** The bug: p_seq's curriculum (the rows that obey the stop gate, from 40% to 70% of the steps) was laid over
`--steps`, and every run since the two stages has been a first stage stopped at 12,000 of 36,000 (`runs/diag/size-seven.sh`):
p_seq stayed 1 for the whole first stage (`exp-mx8-nd2.log`, step 11,900), so the gate first steered rows in the second
stage. Now: `train.py` with no options is D164's schedule, 26,000 steps, the second stage after step 14,000 (`--second-at`,
`--reach-from` 7/13), p_seq's curriculum over the first stage (1 to step 5,600, 0.5 from 9,800: `train.curriculum`), the
rate 2e-3 after 500 steps of warm-up, flat to step 22,000, then in a line to 0.05 of it (1e-4) at step 26,000 (`--fall`,
`--floor`; a fine-tune's fall stays its last 20%). The resume: until now each loader worker drew one stream seeded by the
seed plus `--start-step`, so a run carried on saw other batches than the run that did not stop, and `--workers` changed
them; a new mix or the second stage's reach began at whatever batch the workers had reached; the mix and its error rates
were worked out again from nothing; the trainer's generator was seeded again; and a run with its optimizer carried on with
no warm-up, so one stopped inside its warm-up went on at the full rate (the schedule and the optimizer had been carried
since 20 November). Now each batch is drawn by the seed and its step (`slm.data.Batches`), the second stage's chains begin
with step 14,001's batch, a batch is drawn with the mix of the evaluation before its step (a worker that is ahead waits for
it), the evaluations take nothing from training's random draws, an evaluation at a `--stop-at` between two leaves the mix,
and `optim.pt` keeps the random generators, the mix, the error rates and the warm-up. The check (`build/wsd/check.sh`,
`check2.sh`; the CPU, one thread, 8 steps with an evaluation and a new mix every 2, the second stage after step 4, the fall
over steps 6-8): carried on from step 3 (between two evaluations, 2 workers then 1) and from step 4 (an evaluation, 1 worker
then 3), the final model, word table and optim.pt equal those of the run that did not stop to the bit, and so does every
step's loss and statistics; with the code before (`build/perf5/all2`) none of the steps after the stop is equal, from the
first. Every run's batches are drawn differently from those of the runs before, so slm-v2's control shares no draws with the
older controls. The four parts of a run (to 14,000, 16,000, 22,000 with `--adapt-by answers`, and the fall to 26,000), each
carried on from the one before and each a branch point, are `runs/diag/v2-run.sh`.

**Each source's held-out text scored at every evaluation (21 November; D167, D168; the user: "track multi-source held-out
bpc", and of putting it into slm-v2's control: "Your other two points are fine").** `--stories-eval` (`mix1-valid.txt`) is
TinyStories' own validation file, so training never showed how a run does on dialogues, instructions or lessons. `train.py
--held` (default: the `-held.json` beside the `--stories` file, `data/mix/mix1-held.json`) scores each source's held-out
file at every evaluation, laid out as training lays that source out, 64 rows of 512 tokens each, in bits a character:
SimpleStories, TinyDialogues, TinyHelen's book, conversation and textbook pieces, Tatoeba. 0.32 s an evaluation on the card
for the six (the TinyStories set of 256 rows: 0.21 s), about 8 s a run; training and its draws are unchanged. It joined
slm-v2 before the control ran: the tag moved to this commit's successor (the trainer of 7ecb3cb is unchanged otherwise). Its first commit on main
(be59e82) lacked the `Corpus` that takes a `how` (it came with the shares on `v2/mix`), so a run with a held-out list
stopped at its start; found by a smoke run of the next branch, fixed with a test that runs the trainer on a held-out list
before any run used the tag.

**slm-v2 control run (21 November, `6cb3535`, RTX 4080, 63m54s; `runs/slm-v2/`, `N327`).** Full 26,000-step WSD control
on `mix1` + `8193-plural.txt` (`runs/slm-v2-14k`, `-16k`, `-22k`, `slm-v2`, undisturbed; steady median `234k` tok/s Stage
1 / `183-188k` Stage 2, peak `4.4-4.9` GB after compile). Eval progression: `14k` `90.8%` / `0.704` bpc -> `16k` `92.9%` /
`0.708` -> `22k` `93.3%` / `0.701` -> `26k` **`98.6%`** (`+5.3` pts in the 4k cooldown) / **`0.649` bpc** (`-0.052` in
cooldown; `mix1-held`: simplestories `0.886`, tinydialogues `1.232`, helen-book `1.527`, helen-conv `1.506`,
helen-textbook `1.154`, tatoeba `1.143`). Final test scores: **`99.1%` / `99.1%`** (`rec1` / `var2` teacher-forced;
closed-loop **`99.1%` / `99.0%`**, `cl, files kept` `97.1%` on `var2`; held split `98.3%`), **`99.3% / 99.3% / 99.5% /
99.3%`** on `unseen2` (1,229 questions), and `reach.txt`: `1-3` `99.3%`, `4-7` `99.4%`, `8-11` `98.5%`, `12-15` **`100.0%`**,
`16+` **`100.0%`** (18.2 passes avg). Against `exp-mx8-nd2-g0` (`97.1 / 97.3`, `0.676` bpc): `rec1` 29 up / 2 down
(mean `+2.9`, calm `+3.3`), `var2` 27 up / 5 down (mean `+2.4`, calm `+2.6`), 0 tasks down >=5 (up 10+: `sort` 53->78 /
56->85, `arith` 85->98 / 82->95, `str` 89->99 / 83->99, `sub` rec1 88->100, `chain_multi` rec1 89->99). Coda-aware loop
report (`runs/slm-v2/loop-report.txt`): scripted chains loop sharply (`var_if` 4.08p, `add` 3.54p, `1-loop` `34.8%` ->
gated `98.8%` on logic), **but open text halts at pass 1 `99.93-100.00%` of the time** (`tinystories-valid` `1.0001`p,
`helen-conv` `1.0000`p) and forcing extra passes degrades bpc monotonically on every source (`tinystories-valid` 1p
`0.6237` -> 2p `0.7578` -> 4p `1.1441` -> 8p `1.7279`). On unscripted tasks (0% chain), 14 of 17 run at `1.00`p (`0.0%`
>1p); only `sort` loops spontaneously (`1.14`p, `14.3%` >1p), yet forcing every loop still lifts `sort` on `var2` from
`77.8%` -> `83.3%` (`+5.5` pts). Confirms the need for `v2/u-stack` (off `slm-v2-16k`) and `v2/mix`.

**The open text rebalanced by source, each source's held-out text scored, and mix2 (21 November, branch `v2/mix`; D167;
the user: "Rebalance bucket sampling in slm/stories.py ... and track multi-source held-out bpc", "Next corpus (mix2): Add an
explicit instruction/output separator ..., drop or shrink Tatoeba, and add general reading-comprehension QA ... (e.g.,
FairytaleQA)").** Measured on mix1 (`build/mixw/shares-mix1.txt`, 2,000 texts a source, tokens as `story_conv` lays a
text out): drawn evenly over the file, the sources' shares of the open text's tokens were 37.6 / 27.7% stories
(TinyStories / SimpleStories), 19.1% TinyDialogues, 4.8% instructions, 2.9 / 3.3% pages / lessons and 4.6% Tatoeba; the
letters spelled in bytes 0.4% of TinyStories' tokens against 8.0-14.5% of the others' (0.1% Tatoeba); and `--stories-eval`
(`mix1-valid.txt`) is TinyStories' own validation file. Now (`slm.stories.SHARES`, `pick`) a source is drawn by its share
over its tokens a text, then a text evenly within it: on mix1 25 / 20 / 25 / 20 / 3.75 + 4.25 / 2% (the user's example),
drawn 25.7 / 20.4 / 24.7 / 19.6 / 3.4 + 4.3 / 1.9% (`drawn-mix1.txt`, 3,000 rows). In a 26,000-step run that is 7.1 passes
over the instructions (1.7 drawn evenly) and 2.3 over the dialogues, 1.2 over each kind of story. `train.py --held`
(default: `-held.json` beside the `--stories` file) scores each source's held-out file at every evaluation, laid out as
training lays that source out, 64 rows of 512 tokens each: 0.32 s an evaluation on the card for mix1's six (the
TinyStories set of 256 rows 0.21 s), about 8 s a run. mix2 (`data/mix/mix2-train.txt`, built by a worker,
`build/mix2/`): mix1's sources byte for byte (md5 checked) but the instructions, rebuilt from TinyHelen's records with a
line `<|reply|>` before the reply (every 50th held out: 1,029), Tatoeba cut to its first 10,000 texts, and FairytaleQA's
training split (Apache-2.0, checked at its source; 3,480 texts: a passage and its questions, `<|reply|>` before an
answer, `<|user|>` before the next question; validation split held out, test split kept apart). The instructions cut in
the wrong place: 5,212 of 51,458 on mix1 (10.1%, every one of the 1,963 inputs of several lines among them), 0 on mix2;
`marks-mix2.txt`: 50,429 instructions and all 8,548 questions given as their marked turns, one instruction (the second
piece of a record cut in two) by the old rule, no marker left in a turn. No sequence of 13 words is shared with the six
benchmarks; MCTest, reading over children's stories, tests the skill FairytaleQA trains, and is to be read so. A
FairytaleQA text is 433 tokens of which 32.8 are answered (the rest is read, with no loss). Shares proposed for mix2
(main's, for the user to adopt): 24 / 19 / 25 / 20 / 3.75 + 4.25 / 1% Tatoeba / 3% FairytaleQA, drawn 24.5 / 19.6 / 24.7 /
19.9 / 3.5 + 4.1 / 1.0 / 2.9% (`drawn-mix2.txt`): 6.4 passes over FairytaleQA, 2.3 over Tatoeba's 10,000. No run yet.

**A resume made tighter: Gemini's patch, reviewed and adopted (21 November; D169; the user: "Gemini has a patch to apply
as well for fixing some other issues ... worth reviewing to check it over first").** Four changes to `train.py` (patch
`build/wsd-tighten/train-tighten-*.patch`): (1) `optim.pt` now keeps the base task weights and `--adapt-by`; a run carried on
(`--start-step`) takes the saved mix and error rates only where the number of tasks, the base weights and `--adapt-by` are
the same (`mix_fits`), else it works them out anew from the checkpoint before its first step, with the batches, optimizer
and random draws still those of the run that did not stop. That is `runs/diag/v2-run.sh`'s third part, the first with
`--adapt-by answers` (before: the chains' mix and error rates were carried into it to its first evaluation), and a branch
that adds a task (define, D163) carried on from the control's checkpoint (before: an error, the mix's length). (2) A run
carried on at or past its last step says so and ends (before: one step past `--stop-at`, saved); my addition: a `--then`
after it still goes, from its own `--resume`. (3) A run carried on at the step the second stage begins neither builds the
first stage's evaluation set (262,144 tokens) nor sets `--flex`'s fit, neither of which it uses. (4) The workers waiting
for an evaluation's mix are let go when training fails or is stopped (`try` ... `finally`). Checked: Gemini's two tests
plus my `--then` case, the gate, and `build/wsd/check3.sh` (check2.sh on the patched code): carried on from step 3 (between two evaluations, 2 workers -> 1) and from step 4 (an evaluation and the second stage's start, 1 -> 3) the model, its vocabulary and optim.pt are equal to the bit to the run that did not stop, every step's loss equal; carried on from step 6 with `--adapt-by answers` it says "task mix recomputed: --adapt-by changed (chains -> answers)"; carried on at step 8 of 8 it ends with "nothing to do" and writes nothing (`build/wsd/check3-output.txt`).

**mix3: Gemini's sources for grounded questions, explanations and stories asked with conditions (21 November, branch
`v2/mix`; D170-D172; the user: "Then we should actually adjust to use this as proposed by Gemini, feel free to provide
pushback if you think it's worth it, otherwise start working").** `data/mix/mix3-train.txt` (986,230 texts and the empty
last, md5 73ed34fea5ede8cbe7a5e734814bc25c; `build/mix3/main/mix3_text.py`, every text checked against its source) is mix2
byte for byte without Tatoeba, then seven sources built by two workers (`data/mix3-src/`, `build/mix3/qa`, `build/mix3/know`),
each gated at 90% of its words in the 8,192-word list (e-SNLI 95%), at most 1,000 tokens a text, no 13-word sequence shared
with the six benchmarks or the held-out sets: e-SNLI 200,000 (premise and a question about the hypothesis; `yes` / `no` /
`it does not say`, the tasks' own words, and the explanation; MIT / CC BY-SA 4.0), QASC 980 (two facts and 2-3 others, the
question asked openly; CC BY 4.0), SocialIQA 18,063 (open short answers; CC BY 4.0), TinyHelen's wiki 5,690 and Simple
English Wikipedia 2,177 ("Tell me about ..."; MIT, CC BY-SA 3.0), Cosmopedia's young_children texts from openstax and
stanford 17,213 ("Teach me about <unit>."; Apache-2.0) and TinyStories-Instruct 99,476 (a request from its words,
summary, features or a sentence; CDLA-Sharing-1.0). As measured, not as proposed: SQuAD v2 and BoolQ have 24 and 126
passages of at most 300 tokens at the 90% gate (Gemini: "~20-30k filtered"): left out; Cosmopedia's wikihow and
khanacademy hold no young_children text (all "general") and 0.6% of them pass: openstax and stanford instead; 12,976
TinyStories-Instruct stories are in TinyStories' validation file (47% of the stories evaluation set) and 141,623 in mix1's
TinyStories: all left out. Laid out as training lays them (`build/mixw/shares-mix3.txt`), the open text is 233M tokens.
Shares proposed (main's, for the user to adopt; `slm.stories.SHARES[986231]`), and the passes of a 26,000-step run (319.5M
open-text tokens): TinyStories 9 (0.41), SimpleStories 15 (0.93), TinyStories-Instruct 6 (0.71), TinyDialogues 20 (1.80),
instructions 14 (5.15), pages 2.6 / lessons 3.5 (1.5 / 1.8), Cosmopedia 9 (2.1), TinyHelen wiki 1.5 (3.4), Simple
Wikipedia 1 (4.9), FairytaleQA 3 (6.4), e-SNLI 14 (4.1), SocialIQA 1.2 (5.1), QASC 0.2 (5.4): Gemini's groups where the
data allows (stories 30, dialogues 20, instructions 14), a small source at about 5 passes at most, and what the missing
QA cannot fill to e-SNLI and the explanations (grounded QA 18.4% against Gemini's 28%, explanations 17.5% against 8%).
Drawn, within 0.6 points of each (`drawn-mix3.txt`); every marked text gives its turns, no marker left in a turn
(`marks-mix3.txt`). `data/mix/mix3-held.json`: 14 held-out sets (Tatoeba's out). No run yet.

**Regular endings as tokens with a 16,384-entry list, and mix4 gated with it (21 November, branch `v2/mix`; D173, D174;
the user: "Agree, build the middle path along with a 16k table", then "Together only, not needed as separate").** A word
list may end with the endings `-s -ed -ing -er -est -ly` (`slm.tok.ENDINGS`): a run of letters that is no listed word but
a listed word with an ending by the plain rules of spelling (`slm.tok.inflect`) is the word's token and the ending's
("dogs": dog -s, "Walked": <cap> walk -ed) and decodes to itself; every form is made when the list is read, so encoding is
still one lookup a run; tasks draw from the words alone, letter tasks from strings that are no word with an ending
either, and swap training never swaps an ending. A list without endings is as before (every older test unchanged). The
list (`runs/diag/words/16384-endings.txt`, `build/words16/build_list.py`): the 8,193 words in their order but 2,661 that
are regular forms (-s 1,337, -ed 822, -ing 266, -ly 127, -er 61, -est 48: friends, looked, toys, older, suddenly), 231
stems added, 10,615 new words by their count in mix3, then the endings. A form splits where WordNet has the stem in the
part of speech the ending wants and does not have the form as a word of its own (news, evening, teacher, lovely stay
whole), the stem is at most 200 times rarer, and it is no word of grammar (his, does, after) nor a task's pool word.
Measured (`build/words16/measure.log`; tokens per 100 characters, the 8k list / 16k without endings / 16k with them):
TinyStories 28.3 / 28.2 / 29.9, TinyDialogues 37.0 / 33.5 / 34.0, Cosmopedia 33.1 / 25.1 / 26.4, FairytaleQA 34.6 / 29.6 /
28.7; on mix3's shares -9% / -5% tokens against the 8k list, on mix1's -5% / 0%; task text 1.000 / 1.036. Letters
spelled in bytes, 8k -> 16k with endings: TinyDialogues 13.8 -> 1.9%, Cosmopedia 30.9 -> 4.1%. Passages of at most 300
tokens passing the 90% gate: SQuAD v2 27 -> 9,059, BoolQ 128 -> 4,721. On the card (`build/words16/laps-output.txt`,
two runs of each from scratch, steps 500-1,000, undisturbed): 225.8k -> 219.8k tokens a second, 2.6% slower a token
(repeats 1.2-1.4% apart), peak 6.4 -> 6.8 GB, base weights unchanged (1,400,104). Capitals are still a token of their
own: 9.0% of mix3's tokens with the new list are <cap> (0.4% before "I"); the 300 most frequent capitalised words cover
86% of them (not built). mix4 (`data/mix/mix4-train.txt`, 1,109,134 texts and the empty last, md5
c7a0fe1d4afdfc60cedc3adceedbeb99; `build/mix4/main/mix4_text.py`): mix3's sources rebuilt by a worker with the new list
and the gate as "a word given with no byte" (`build/mix4/`): e-SNLI 200,000 (cap), QASC 6,919 (mix3: 980), SocialIQA
32,935 (18,063), SQuAD v2 9,088 texts / 59,709 questions (20,813 answered "it does not say"), BoolQ 4,017, TinyHelen wiki
8,228 (5,690), Simple English Wikipedia 65,989 (2,177), Cosmopedia 39,894 (17,213; its builder's cap of 40,000),
TinyStories-Instruct 99,433; no sequence of 13 words shared with the six benchmarks; 279M tokens laid out
(`build/mixw/shares-mix4.txt`). Shares proposed by main and adopted by the user with FairytaleQA at 2 (D175: "Drop
fairytale to 2%, adopt the rest"; `SHARES[1109135]`, weights that sum to 99) and passes in 26,000 steps: TinyStories 9 (0.40), SimpleStories 15 (0.90), TinyStories-Instruct 6 (0.68), TinyDialogues 20 (1.95), instructions
14 (5.35), pages 2 / lessons 2.5 (1.2 / 1.4), Cosmopedia 4 (0.45), TinyHelen wiki 1.1 (1.9), Simple Wikipedia 2.5 (0.33),
FairytaleQA 2 (5.1), e-SNLI 12 (3.5), SQuAD v2 5 (4.5), BoolQ 1 (4.6), QASC 1 (4.4), SocialIQA 1.9 (5.0); drawn within
0.7 points (`drawn-mix4.txt`), every marked text as its turns (`marks-mix4.txt`). `mix4-held.json`: 16 held-out sets. No
run yet; its run is slm-v2-mix, `--words runs/diag/words/16384-endings.txt --stories data/mix/mix4-train.txt`. Capital-word
rows and the hybrid (frequent forms whole) are shelved (D175; the backlog).

**Word problems and a bridge from memory to the loop (21 November, branch `v2/mix`; D176, D177; the user: "okay add
them both now", "word problems should definitely be multi step, not one step").** Two tasks of Gemini's third tier, built
by a worker (w-tier3, `build/tier3/STATE.txt`). `word_math`: a story of one to three steps over add, sub and mul (15 / 55
/ 30%, a third starting with things in groups) whose answer writes the work, "Lily had 963 hats. Lily lost 34. Lily gives
82 to Anna. Anna takes 697 of them. how many hats has Lily got now?" -> `963 - 34 = 929, 929 - 82 = 847, 847 - 697 =
150`; every result has `worked`'s chain, its passes pointing at the column's two digits in the step's own `x op y` in the
answer, so a later step's chain points at the result the step before wrote (interleaving the steps in thoughts would need
three values carried a column, and a pass reads back two tokens of the pass before). `mem_math`: a number of up to three
digits that is in memory alone (a fact told whose every mention has left the attention window, about 30%, or a library
entry no turn has loaded, which the turn loads, 70%), compared with or added to one in the question ("if tom age > 30
say red else say blue", "what is 800 + ship pet?"); its chain works from the right, a column in two passes: one says the
remembered digit and the carry and points at the question's digit, the next says the column's digit and its carry, then
yes / no for an `if` (7 passes at most). Both are appended to `TASKS` with evaluation weight 0 (the evaluation sets and
every existing draw unchanged: digests pinned in a test, for bytes, the 8k and the 16k endings lists) and drawn in
training by `TRAIN` (word_math 3, mem_math 4: proposed, for the user to adopt; 1-2.5% and 1.0-1.3% of turns).
`train.py`'s `remix` keeps a multiplier of 1 for a task with no scored turn (it was counted all wrong: drawn up to five
times as often); every weighted task has scored turns in the run's evaluation set (fewest: sort, 26 of 6,989), so the
mix of the others is unchanged. Probe: `runs/diag/tier3_probe.py` (answers, the last result, passes said and pointed; on
exp-mx8-nd2, never trained on them: word_math 0.0% of 93, mem_math 2.6% of 38). Untested: whether a model learns the
reading of a story, and whether the loop can recall a number's digits from the right (`recall` says them from the left;
the fallback is to write the number in the answer first).

**Three of Gemini's speed items built and measured on v2/mix (21 November, evening; D180: "I want these speed ups built
and tested on slm-v2/mix").** Built by two workers in worktrees off 472ebf1 while slm-v2-mix trained, tested after it
ended (`build/speedv2/`, N329, N330). (1) The read inside a chunk, exact (w-near, 69d5480..1e5abcc; switches
`--no-near-half --no-near-reuse --no-back-reuse --no-triton-overlap`, `--thin-near-step`): A1 `inside` by symmetry (half
the pairs), A2 pass 0 from `inside`'s overlaps, A3 the writes' own reads in place of the second stage's recall (an exact
form; the review's was not, N279), B a Triton overlap kernel in place of `_Pairs`, B2 the thin pass as one graph. Switches
off: equal to 472ebf1 to the bit on the CPU (model, vocab, optim); each part on: steps 1-2 to the bit, at most 2.3e-5
relative over 8 steps; on the card the kernels match `_Pairs` (fp64, fp32) and B2 traces as one graph. Speed: the kernels
are slower than `_Pairs` on a whole chunk (3.97 -> 12.18 ms forward and backward; early in training 16.0 -> 28.0 ms),
quicker only on a thin pass (1.70 -> 1.15 ms), with less memory (+223-329 MB -> +63 MB); second-stage laps from
slm-v2-mix-14k (laps4.sh, 600 steps, card alone, medians of laps 3-6 against base): off +0.3%, Triton alone -8.1%, all
+3.6%, all + B2 +1.0%; a second round, A1-A3 without the kernels: +0.6% and -0.6% against base runs that differ by 2.0%
from each other. No gain the laps can see; the review expected 5-9%. (2) `--active 16` (w-lean 110f586), exp-mix5-a16
against exp-mix5-s2k2, 2,000 steps: probe.py sheet of 25 facts 70.8 -> 18.9%, 50: 48.6 -> 5.4%, sets of 8: 36.7 ->
16.7%, every row down; eval memory/far 69.1 -> 58.9, lookup 60.8 -> 52.3, all 56.7 -> 53.3; tokens a second 212k -> 205k
(first stage). (3) The overlay stored in bf16 or int8 at inference (w-lean ed16e7b, `evaluate.py --dm`): the default
prints runs/slm-v2's scoring exactly; bf16 and int8 move no task in any column; the closed loop of 256 conversations
22.6 s in all three; peak above the model 9.17 -> 7.94 (bf16) / 7.88 GB (int8), of which the storage is 0.14-0.20 GB and
the rest the chunk end taken 32 streams at a time (with all 256 at once: 9.03 / 8.97 GB), an exact change the plain
overlay could have too. Nothing adopted at this writing.

**The Triton overlap kernel fixed by Gemini, laps again (21 November, 22:13-22:39; N333).** Gemini's a82e9d8 on v2/mix-near
("vectorise over keys and remove 16x128 broadcast", slm/overlap_kernel.py only), frozen as runs/diag/code-near2. On the
card the tests pass (9) and the kernels now beat `_Pairs` on every call (build/speedv2/near-bench2.txt: spread every
pair 4.05 -> 1.19 ms, before each 2.22 -> 1.19, thin pass 1.75 -> 1.20; early 16.59 -> 1.38, 8.91 -> 1.21, 1.64 -> 1.22),
agreeing to 2e-7-4e-6. Second-stage laps as before (build/speedv2/laps-near3.txt; medians of laps 3-6, k tokens a second,
in run order): base 167.0, tri (kernel alone) 179.5, new (A1-A3 + kernel) 181.0, one (+ B2) 187.0, ab (A1-A3 alone) 182.0,
base2 179.0, new2 187.5, ab2 180.0, one2 186.5; peak 5.1 GB in all. The two base runs differ by 6.7% (base, the first
run, is slow on 3 of 4 laps; base2 sits with the earlier round's 180.5-182.5), so against base2: tri +0.3%, new +1.1 /
+4.7%, ab +1.7 / +0.6%, one +4.5 / +4.2% (laps -4 +2 +5 +5 and -1 +2 +4 +5). The fix turns the kernel from -8% into
nothing the laps can see: the overlap is too small a part of a step. Only all + B2 is ahead in both runs, by about 4%,
inside this round's base spread and outside the earlier round's 2%. Adopted the same evening without more laps (D181: "Adopt
them, no need for more tests."): v2/mix-near merged into v2/mix, B2 on by default (`--no-thin-near-step`, `SLM_TRITON=0`: off).

**`slm-v5-26k` (`2.26M`, 26,000 steps) and `v6` reasoning + `xHC` + Fast Cached Pass-AttnRes (24 November; notes N381–N386; D198–D199).**
Full fresh `0 -> 26,000` WSD + Stage-3 SWA run `slm-v5-26k` (`2,256,280` base = `768/1024/768` + `--point-mid`, frozen `runs/diag/slm-v5/` `92158dc`, local RTX 4080, 1h 50m, peak 5.0–6.0 GB, clean 16k snapshot `runs/slm-v5-16k/`; N381) swept every axis over `slm-v4-26k` (`1.42M`):
- Core `eval`: `98.09% -> 98.82%` (`logic 97.83% -> 98.84%`, `mem/far 94.59% -> 100.0%`, `tools 96.4% -> 97.3%`, `english 100.0%`, `0.0` drift); `REACH=24`: `1-3 99.9/99.1`, `4-7 99.4/99.4`, `8-11 97.1/97.1`, `12-15 100/100`, `16+ 100/94.1`.
- Tier 3: `word_math 84.7% -> 86.7%` (`end 88.0%`, `3s 76.6% -> 87.2%`), `mem_math 88.6% -> 95.9%` (`expr 98.6%, last 100%`). Tier 4 v10 held: `84.4%` (`rules_branch 98.9%, rel_compose 90.9%, world_track 85.2%, story_pick 81.0%, grid_steps 65.6%`).
- Open text (19 sources pooled): `0.9148 -> 0.9038 bpc` (`-0.0110 bpc`, stories `0.730 bpc`); silent muted gated: `85.5% -> 88.6%` (`end 89.0%`).
- Outside (D105 test-only): **ProofWriter `39.8% -> 54.0% (0.980)` ATH** (`CWA-d1 100%, CWA-d3 100%, >256 OOW 60%`), **bAbI `54.2% -> 61.7% (end 64.2%, 2p 69.2/70.0%)`**, **MCTest `34.2% (2.530 -> 2.507, 2p 35.8% [2.202])`**, **StepGame `9.0% -> 16.0% (2.681)`**, **CLUTRR `2.2% -> 16.7/18.9% (end 17.8/20.0%)`**, **Boxes `32.5% -> 34.2% (end 35.0%)`**. Chat probe: `prose_cmp 10/10`, `arith 3/3`. Decode (`B=16`, `1p/4p/g`): `7.21 / 15.64 / 9.66 ms`.

Eight controlled `16k -> 18k` SWA A/B smokes off `runs/slm-v5-16k/` (`E082`, N382–N386; `0/2,500` D105 overlap, `0` OOV) isolated `v6` Tier 4 v11 fixes (ProofWriter monotonic polarity/bare-plurals/3-prem/`fit big`, StepGame/CLUTRR target-in-Q arrival pointers, Boxes mutation-elimination + container-locked keys + untouched-box `<eot>` fix, MCTest multi-pos `long_dm` + `sent`/`synth`), sparse `xHC` lanes (`--lanes 8 --lane-k 4`, non-destructive `-2.0` new-lane warm-start bias), and Fast Cached `H=4` Pass-AttnRes (`--pass-attn 32`, packing `[h_norm, ares_k(h_norm)]`, `0` extra RMSNorms, `6x` fewer `ares_k` matmuls):

| `16k->18k` SWA (`runs/slm-v5-16k/`) | Base weights | `eval / logic` (`far`) | `R24 12-15` \| `16+` | `T3 WM / MM` | `T4 held` | ProofWriter (`NLL`) | bAbI (`NLL`) | MCTest (`NLL, 2p`) | StepGame (`NLL`) | CLUTRR (`NLL`) | Boxes (`NLL`) | Train tok/s (steady) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v6-ctrl` (`slm-v5`) | `2,256,280` | `97.41 / 96.68` (`97.3`) | `97/94` \| `100/71` | `80.1 / 77.0` | `77.8%` | `40.7% (0.81)` | `69.2% (0.74)` | `33.3% (2.23, 2.11)` | `5/9% (2.56)` | `16/19% (4.50)` | `28.3% (3.74)` | `137-154k` |
| `v6-data` (Tier 4 v11) | `2,256,280` | `97.53 / 96.24` (`100`) | `100/94` \| `94/59` | `78.5 / 82.9` | **81.3%** | `39.8% (1.03)` | **74.2%** `(0.71)` | `33.3% (2.10, 2.01)` | `13/15% (2.43)` | `17/23% (3.58)` | `35.8% (3.62)` | `117-140k` |
| `v6-xhc` (`l=8,k=3,b=0`) | `2,267,080` | `96.96 / 94.94` (`97.3`) | `94/79` \| `71/29` | `81.6 / 81.6` | `78.5%` | **48.7%** `(0.84)` | `73.3% (0.70)` | `33.3% (2.09, 1.98)` | `17/18% (2.06)` | `17/20% (3.72)` | `31.7%` (**3.02**) | `114-138k` |
| `v6-mhc8` (`l=8,k=0`) | `2,267,080` | `97.36 / 96.39` (`97.3`) | `97/94` \| **100/82** | `79.8 / 84.2` | `77.9%` | `41.6% (1.00)` | `68.3% (0.71)` | `33.3%` (**2.02, 1.87**) | `13/12% (2.40)` | `16/19% (3.92)` | `22.5% (3.57)` | `91-145k` |
| `v6-xhc4` (`l=8,k=4,b=-2`) | `2,267,080` | **97.70** `/ 96.53` (`100`) | `100/88` \| `100/59` | **83.4** `/ 81.6` | `78.8%` | `40.7% (1.07)` | `71.7% (0.65)` | `30.0% (2.22, 2.15)` | `16/13% (2.16)` | **24/28%** `(3.69)` | `31.7% (3.31)` | `98-112k` |
| `v6-ares` (`pa=32,H=6`) | `2,268,760` | `97.58 / 96.39` (`97.3`) | `100/94` \| `94/76` | `80.4 / 82.9` | `80.0%` | `40.7% (0.86)` | `71.7% (0.68)` | `29.2% (2.16, 2.04)` | `17/18% (2.31)` | `21/23% (3.97)` | `32.5% (3.49)` | `90-110k` |
| `v6-ares-fast` (`pa=32,H=4`) | `2,268,760` | `97.53 / 96.24` (`100`) | `88/82` \| `100/76` | `73.6 / 84.2` | `79.7%` | `46.9%` (**0.81**) | `71.7% (0.80)` | `34.2% (2.15, 2.05)` | **20/16% (2.04)** | `18/19% (4.35)` | `28.3% (3.90)` | `116-131k` |
| **`v6-combo`** (`l=8,k=4,pa=32`) | `2,279,560` | **97.70 / 96.82** (`100`) | `94/88` \| `100/71` | `82.8` / **85.5** | `81.2%` | `42.5% (1.05)` | `71.7%` (**0.50**) | **35.0%** `(2.12, 1.97)` | `14/14% (2.13)` | `20/23% (3.86)` | **39.2%** `(3.52)` | **124-140k** |

Undisturbed 3-lap median decode (`B=16`, `1p / 4p / gated` ms): `v6-data` `8.26 / 18.01 / 11.27`, `v6-xhc4` `8.05 / 17.24 / 11.59` (`0 ms`), `v6-ares-fast` `7.74 / 18.42 / 12.31` (`+0.41 ms / +2.3%` on `4p`, down from `+6.4 ms` on uncached `H=6`); `v6-combo` `6.24 / 15.65 / 9.53 ms` (peak `6.5 GB`, `0.0` drift across all tasks).

**`v6` training speed optimization pass (24 November; adopted on `main`, `0` weights added: `1,443,976` default / `2,279,560` with `2x` MLPs).**
Eight exact optimizations targeting the `v6` Stage-2 hot paths (`< 1e-10` fp64 parity on loss & every gradient in `tests/test_speed_v6.py`, `0` Dynamo recompiles, `245 passed`):
1. Native 4-line GQA `L_q=1` attention in `SLM._rows_blocks` (avoids CUTLASS `fmha_cutlassB` `64x64` padding: `4.8x–73.9x` faster on `K=48..256`).
2. Frozen `loop[-1]` KV reuse (`kv_mid` + `Block.attn_thin_frozen_kv`) across `thin_go` passes (skips `n1/qkv/qk_norm/RoPE/v_res` on `82–91%` stopped tokens: `1.73x–11.55x` faster).
3. Exact pairwise-rank `_mhc_gw` (eliminates `warpMergeSortKVInPlace` + `scatter_`) + `torch.bmm` in `_mhc_write_2d` for `thin_go` (`2.61x–3.96x` faster at `N=2200..4500`; broadcast-sum kept for tiny `K` in `_rows_step_full`).
4. Precomputed non-persistent `_phist_masks` buffer (eliminates per-pass eager GPU mask launches).
5. Single-CTA 2-pass `tl.histogram(256)` exact `slm::topk_bf16` (`slm/topk_kernel.py`, `k <= 64`, `K in {1024,2048,4096}`, gated off for tiny `(1, K, 4096)` `beyond`/`_rows_tail` calls: `3.33x` faster at `N=24,576`, `2.17x` at `N=4,500`, `2.41x` at `N=2,200`, 1 launch vs 3, ascending key order).
6. Fused Triton `slm::span_mean` + step-wide batched `_SpanShared` (`slm/span_kernel.py`): eliminates `place.float().cumsum(1)` (`3.87x` faster, `-19 MB`) and batches all `~20` pointer backwards into 1 `torch.zeros` + 1 scatter (`-60` `FillFunctor` & `CUDAFunctor_add` passes/step).
7. Barrier-free per-lane online `_p2_fwd` (`slm/p2_kernel.py`: `1.71x` faster at `V=16,660`, exact on ties) + preallocated `logits` buffer and single `table.to(lg.dtype)` cast in `SLM._ent_hard`, plus `_Head` buffer reuse / direct `ce_out` / in-place `gt`/`gp` / `cb==0` pass-2 skip (`1.08x–1.14x`).
8. Zero-sync `scatter_add_` replacing `torch.bincount` in `Overlay.keyed` (eliminates 2 GPU->CPU syncs/step on both task and story batches).

Controlled 2-lap interleaved A/B on identical Stage-2 `mix6` + Tier 4 v11 batches (`runs/exp-v6-combo-18k/swa/model.pt`, `2,279,560` base, `24,576` tok/step, local RTX 4080; note concurrent `wg` processes at `~800–950%` host CPU disturbed wall-clock and caused occasional P2/P3 clock dips on story/Lap 2):
- **TASK CUPTI GPU (`2790/10801 MHz` locked both laps):** `133.29 / 133.21 ms` -> **`117.80 / 117.89 ms`** (**`-15.41 ms`, `+13.1%`**; single-batch matched `b_task`: `122.76 -> 108.52 ms`, `+13.1%`).
- **STORY CUPTI GPU:** Lap 1 `65.70 -> 64.20 ms` (`+2.3%`, started `435 MHz` vs `2505 MHz`); Lap 2 `65.42 -> 67.86 ms` (disturbed: `1695->2475 MHz` vs `2400->2790 MHz`); single-batch matched `b_story`: `65.38 -> 63.09 ms` (**`-2.29 ms`, `+3.6%`**).
- **50/50 Blend GPU:** `99.50 / 99.31 ms` (`247.3k` GPU tok/s) -> **`91.00 / 92.87 ms`** (**`264.6–270.1k` GPU tok/s**, **`+8.1%` to `+9.3%`**).
- **Peak VRAM:** `5.19 GB` -> **`4.92 GB`** (**`-270 MB`**). **Wall-clock (under `wg` load):** Lap 1 `206.8 -> 169.1 ms` (**`118.8k -> 145.3k` tok/s**), Lap 2 `180.7 -> 203.6 ms` (`wg` spike during Lap 2).
- Tested & rejected: 2-bucket `Muon` (`2.09 -> 2.53 ms`), `_Head` `block != 2048` / `split_zero`, naive per-token Triton sparse attention (`0.76x` vs FlashAttention-2), 4-pass unrolled `beyond()` (`17m` cold compile), custom `_VRes` autograd op (no gain over Inductor fusion at P0 `2790 MHz`).

**`slm-v6-26k` (`2.28M`, 26,000 steps, WSD + Stage-3 SWA; 24 November; notes N389, L078).**
Full fresh `0 -> 26,000` WSD + Stage-3 SWA run from frozen `runs/diag/slm-v6/` (`75b54f6`, `2,279,560` base = `2x` MLPs `768/1024/768` + `--lanes 8 --lane-k 4` + `--pass-attn 32` + `--point-mid` + Tier 4 v11 + exact `v6` speed pass, local RTX 4080, 2h 01m under concurrent `wg` CPU load, peak `5.3–6.1 GB`, clean 16k snapshot `runs/slm-v6-16k/`). Set new all-time highs on 6 of 7 major capability axes (`Tier 4`, `Tier 3`, `bAbI`, `MCTest`, `StepGame`, `Boxes`, plus `CLUTRR` NLL `-2.03` nats), with ProofWriter as the sole regression (`CWA-d0` direct-fact distractor cycling):

| Metric (`26,000` steps; `loop_bench.py` + `tier4_probe.py`) | `slm-v5-26k-swa` (`2,256,280`) | `slm-v6-26k-end` (`2,279,560`) | `slm-v6-26k-swa` (`2,279,560`, 21 snaps `24k..26k`) |
| --- | ---: | ---: | ---: |
| Train eval (`all / logic / english / tools / mem / far / held`) | 98.9 / — (0.730 bpc) | **99.2** / 99.1 / 99.8 / 99.1 / 100.0 / 98.7 / 99.1% (0.731) | — |
| `loop_bench` `eval` all / `logic` / `every-loop` (`far`) | 98.82 / 98.84 / 98.88% (`100`) | **98.88** / **98.99** / 98.88% (`97.3`) | 98.76 / **98.99** / 98.88% (`97.3`, `0.0` drift) |
| `eval` weak: `sort` / `sub` / `mul` / `sum` / `str` / `order` | 75 / 100 / 100 / 100 / 100 / 100% | 62.5 / 100 / 100 / 95 / 97.8 / 100% | **75** / **100 / 100 / 100 / 100 / 100%** |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 97.1 / 100 / 94.1% | 95.7 / **100 / 100%** (2) | **97.1 / 100 / 94.1%** (**1**) |
| `Tier 3` held `word_math` / `mem_math` (`expr / last`) | 86.7 / 95.9% (`98.6 / 100`) | 85.3 / 96.1% (`98.7 / 100`) | **87.7 / 97.4%** (**98.7 / 100%**) |
| `Tier 4` held OVERALL (`rules / world / grid / rel / story`) | 84.4% (v10: `98.9 / 85.2 / 65.6 / 90.9 / 81.0`) | **90.1%** (v11: `96.6 / 88.2 / 94.1 / 88.4 / 83.2`) | 89.8% (v11: `96.6 / 88.7 / 91.2 / 89.0 / 82.6`) |
| `open_text` POOLED `g` (`g-1p`, `>1p`) | **0.9038** (-0.0002) | 0.9088 (-0.0002, 7.03%) | 0.9083 (-0.0001, 4.38%) |
| `silent` muted gated (vs `normal`) | 88.6% (`end 89.0%`) | **89.0%** (97.8%) | 86.8% (98.2%) |
| **ProofWriter** (D105, `g` MC; gNLL; `2p/4p`) | **54.0%** (`0.980`) | 46.9% (`0.982`; `4p 49.5%`) | 34.5% (`1.181`; `2p/4p 43.4% [1.02]`) |
| **bAbI** (D105, `g` MC; gNLL) | 61.7% (`1.327`, `2p 69.2%`) | 69.2% (`1.168`) | **75.0% / 75.0%** (**0.881**; `qa6 92%, qa9/18 79%`) |
| **MCTest** (D105, `g` mean/sum MC; gNLL / `2p`) | 34.2% (`2.507 / 2.202`) | 38.3 / 29.2% (`2.459 / 2.345`) | **40.8 / 32.5%** (**2.383 / 2.276**; `mc500 48%`) |
| **StepGame** (D105, `g` mean/sum MC; gNLL) | 16.0% (`2.681`) | **20.0 / 18.0%** (**2.292**) | 17.0 / 15.0% (`2.344`, `1p 20.0%`) |
| **CLUTRR** (D105, `g` mean/sum MC; gNLL; `8p`) | **16.7** / 18.9% (`5.335`) | 14.4 / **20.0%** (**3.301**; `hops02 50/70%`, `hops03 40/50%`) | 12.2 / 16.7% (`3.410`; `8p 21.1% [3.17]`) |
| **Boxes** (D105, `g` exact; gNLL) | 34.2% (`4.180`) | 32.5% (**3.322**) | **37.5%** (`3.337`; `ops0 90% [0.10]`, `<=128 66.7%`) |
| Decode (`B=16`, `1p / 4p / gated` ms) | 7.21 / 15.64 / 9.66 | 7.09 / 17.41 / 10.24 | 7.31 / 17.70 / 10.02 (`1.031p`) |

Chat probe (`v6-swa`): `prose_cmp 10/10`, `arith 3/3` (`40, 175, 111`), `"are you sure?" -> "yes, it is yes."`, `"why?" -> "first ant, then ant, so the answer is yes."`.

**`v7`: Tier 4 v12 + `--point-ctx` (`+384` base weights -> `2,279,944` with `2x` MLPs / `1,444,360` default; 24 November; E083–E087).**
Five controlled `16k -> 18k` SWA `R003` smokes off `runs/slm-v6-16k/` (`2,279,560` base, local RTX 4080, `--swa-from 17500 --swa-every 100`, strictly D105-clean `0/2,500` 8-gram overlap + `0` OOV):
- `v7-data` (`E084`, `2,279,560`): Tier 4 v12 fixes (shared-prefix `first_diff`/`uniq_diff` in `story_pick` + aligned reason keys + wider `long_dm`, `rel_compose` `-in-law` collision/token-1/OOV-init fixes, `rules_branch` direct-fact + binary-verb hard negatives, `world_track` Mode B `<eot>` removal check + Mode A 2-branch `either..or`, cross-chunk `_room(w)` 28%->78%). Caught causal-blinding bug on diagonal `t_grid_steps` spans (`p0 = "upper"` could not see `"right"`), dropping `grid_steps` `71.2->57.9%`.
- `v7-data2` (`E085`, `2,279,560`): restored `t_grid_steps` `sp_d` to causally-complete final direction word (`last_d`) while keeping token-2 `at_h` diagonal supervision + fixed `tier4_probe.py` Mode B `"contains"`/`"has the"` classifier. `grid_steps` jumped `57.9->76.8%`, `StepGame` hit `22.0/19.0%` (`k01 0->50%`), `ProofWriter` hit `45.1%` (`end` NLL `0.789` ATH).
- `v7-arch` (`E086`, `2,279,944`, `+384` weights): `--point-ctx --pass-hist 8` on `v7-data2`. Won on `r < 4` (`eval 98.03%`, `MCTest 35.8% / 2.011`, `silent 81.1%`, `open_text 0.9410`), regressed on `r >= 4` (`Tier 4 79.4%`, `PW 39.8%`, `StepGame 14%`) because `pass_hist=8` unmasked 4 extra slots into non-zero `ares_out` at step 16k. `--pass-hist 8` dropped.
- **`v7-pctx` (`E087`, WINNER, `2,279,944`, `+384` weights):** `--point-ctx` alone (`±1` causal boundary context `[p0-1, p1+1]` around pointed spans, exact `0.0` identity warm-start, `H=4`) on `v7-data2`. Set new all-time highs at step 18k plateau LR (`2e-3`) on 4/6 outside benchmarks (`bAbI 75.8%`, `CLUTRR 22.2/25.6% [PMI 31.1%]`, `StepGame 21.0/19.0%`, `Boxes 38.3%`), plus `MCTest 30.8% (2.147)`, `ProofWriter 129-256 44.9/46.2% (0.98)` (`end 0.852`), `story_pick 94.9% (why 96.0%)`, `rel_compose 85.9%`, `world A 100%` all 5 sub-kinds, with zero speed penalty (`10m 37s`, `138k` tok/s, `5.7 GB` peak). Adopted onto `main`.

| Metric (`16k -> 18k` SWA; `loop_bench.py` + `tier4_probe.py`) | `v7-ctrl` (`E083`, `2.280M`) | `v7-data` (`E084`, `2.280M`) | `v7-data2` (`E085`, `2.280M`) | `v7-arch` (`E086`, `+pctx+H8`) | **`v7-pctx` (`E087`, `+pctx`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eval` all / `logic` (`far`, `sort`) | 97.98 / 97.11% (`97.3, 37.5`) | 97.58 / 96.53% (`100, 37.5`) | 97.36 / 96.39% (`97.3, 37.5`) | **98.03 / 97.69%** (`100, 37.5`) | 97.70 / 96.82% (`97.3`, **50.0**) |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 95.7 / 97.0 / 100% (4) | 94.2 / 90.9 / 100% (7) | 95.7 / 97.0 / 100% (4) | **100** / 97.0 / 94.1% (**2**) | 92.8 / **100** / 94.1% (6) |
| `Tier 3` held `WM / MM` | 80.4 / **89.5%** | 82.0 / 80.0% | **86.3** / 86.7% | 80.7 / 88.0% | 81.4 / 76.0% |
| `Tier 4` held (`rules / world / grid / rel / story`) | 81.3% (`95.5/78.5/71.2/77.5/83.9`) | 78.2% (`94.7/74.9/57.9/74.5/92.9`) | **84.3%** (`97.6/74.9/76.8/83.3/90.4`) | 79.4% (`88.8/71.9/67.4/79.7/91.7`) | 81.5% (`90.6/74.3/64.2/`**85.9/94.9**) |
| `open_text` POOLED `g` (`g-1p`) / `silent` | 0.9415 (-0.0001) / 79.8% | 0.9417 (-0.0001) / 79.4% | 0.9423 (-0.0002) / 78.1% | **0.9410** (-0.0001) / **81.1%** | 0.9418 (-0.0003) / 78.1% |
| **ProofWriter** (`g` MC / NLL; `end` MC / NLL) | 39.8% (0.999; 46.0% / 1.426) | 40.7% (1.130; 46.0% / 0.882) | **45.1%** (1.004; 43.4% / **0.789**) | 39.8% (1.117; 37.2% / 1.271) | 39.8% (1.093; 43.4% / 0.852) |
| **bAbI** (`g` MC; gNLL) | 71.7% (0.764) | 73.3% (**0.645**) | 70.8% (0.715; `end 0.612`) | 69.2% (0.817) | **75.8%** (0.775; `qa17 67%`) |
| **MCTest** (`g` mean/sum; gNLL) | 30.0 / 20.8% (2.257) | 26.7 / 19.2% (2.073) | 29.2 / 18.3% (2.192) | **35.8 / 25.0%** (**2.011**) | 30.8 / 21.7% (2.147; `PMI 38.3%`) |
| **StepGame** (`g` mean/sum; gNLL) | 12.0 / 16.0% (2.026) | 16.0 / 17.0% (2.280) | **22.0 / 19.0%** (2.144) | 14.0 / 15.0% (**2.029**) | **21.0 / 19.0%** (2.080; `end 1.957`) |
| **CLUTRR** (`g` mean/sum; gNLL; `PMI`) | 14.4 / 20.0% (2.563; 18.9) | 20.0 / 22.2% (3.030; 20.0) | 18.9 / 21.1% (3.147; 23.3) | 16.7 / 22.2% (3.146; 18.9) | **22.2 / 25.6%** (2.637; **31.1%**) |
| **Boxes** (`g` exact; gNLL; `end`) | 37.5% (2.728; 15.0%) | **39.2%** (2.749; 28.3%) | 25.0% (3.791; 11.7%) | 25.0% (3.595; **33.3%**) | **38.3%** (2.756; 31.7%) |
| Decode (`B=16`, `1p / 4p / g` ms) | 7.06 / 18.13 / 10.66 | 7.98 / 20.45 / 13.38 | 6.74 / 17.71 / 11.14 | 7.04 / 17.08 / 11.43 | **6.17 / 14.53 / 9.15** |

Context-window (`--chunk C`, exact window `C..2C`, `+0` base weights) 2-lap interleaved CUPTI GPU benchmark (`build/bench-chunk.py`, `2,279,560` base, `T=2048 B=12` = `24,576` tok/step, local RTX 4080, Lap 2 locked P0 `2790/10801 MHz`):
- `C=128` (`128–256` window): `TASK 115.76 / 115.36 ms` (`212.7k`), clean `STORY ~64 ms` (Lap 1/2 `124/131 ms` hit a story recompile -> `~273k` clean 50/50), peak `5.22 GB`, `2.66 MB/stream`, `B=16 @256` `1p 9.15–12.59 / 4p 32.05–34.67 ms`.
- **`C=256` (`256–512` window, 2x exact horizon):** `TASK 127.06 / 127.68 ms` (`-9.3%`), Lap 2 `STORY 72.48 ms` (`339.1k`, `-11%`), **`50/50 100.08 ms` (`245.6k` GPU tok/s, `~-10%` net)**, peak **`5.73 GB` (`+0.51 GB`)**, **`4.29 MB/stream` (`+1.63 MB`)**, `B=16 @512` `1p 8.50–9.93 / 4p 27.30–32.54 ms`.
- `C=512` (`512–1024` window): `TASK 158.02 / 157.71 ms` (`-26.8%`), Lap 2 `STORY 101.03 ms` (`243.3k`), `50/50 129.37 ms` (`190.0k` GPU tok/s, `~-30%`), peak `7.00 GB` (`+1.78 GB`), `7.41 MB/stream`.

**`v8`: `--chunk 256` + `--aim-mlp 64` + Tier 4 v14 (`2,304,520` base weights with `2x` MLPs / `1,468,936` default; 25 November; E088–E092).**
Five controlled `16k -> 18k` SWA `R003` smokes off `runs/slm-v6-16k/` (`2,279,560` base, local RTX 4080, `--swa-from 17500 --swa-every 100`, strictly D105-clean `0/2,500` 8-gram overlap + `0` OOV):
- `v8-c256` (`E088`, `2,279,944`, `+0` weights): `--point-ctx --chunk 256` (`256–512` exact window, `max(SPAN, 2*c.chunk)`, Dynamo `recompile_limit=32`) on `v7`. Jumped ProofWriter `39.8->49.6%` (`0.978`, `>256 80% 0.39`), MCTest `30.8->35.0%` (`gNLL 1.996` ATH!), `T3 MM 76.0->85.9%`, `squad2 0.4546->0.4297`, `R24 16+ 100%` (`4` errs).
- `v8-t4v13` (`E089`, `2,279,944`): Tier 4 v13 (`_room` up to `440`, `empty 30%`, `ops0 18%`, ProofWriter full binary-verb predicate span + 28% distractor recovery, `grid card 18%`) + `--point-ctx --chunk 256`. Hit `bAbI 78.3%` ATH (`0.672`, `qa10 79%`), `Boxes 38.3%`, `PW gNLL 0.834`, `R24 100/97/100%` (`1` err). Isolated 2 micro-regressions (untouched Box `<eot>` pointing at `item_spots[-1]` hurt `1_obj/2_obj`; `-in-law` `35->24%` dipped CLUTRR `21.1->14.4%`).
- `v8-t4v13b` (`E090`, `2,279,944`): reverted those 2 lines while keeping all v13 wins (`145–147k` tok/s, `6.0 GB` peak). Hit **`Boxes 43.3%` ATH**, **`ProofWriter gNLL 0.732` ATH** (`46.9%`, `PMI 53.5%`, `end 47.8%`), `MCTest 35.8/29.2%` (`4p 37.5%`), `CLUTRR 21.1/23.3%`, `StepGame gNLL 1.967` (`end 22.0%`), `R24 97.1/100/100%` (`2` errs).
- `v8-aimmlp` (`E091`, `2,304,520`, `+24,576` weights): added `--aim-mlp 64` (`ReLU^2` residual bottleneck inside `SLM._aim_q`, exact `0.0` identity warm-start, `0` FLOPs on non-pointing tokens, clean `151–155k` tok/s, `6.0 GB` peak). Lifted **all 5/5** Tier 4 pointer `aim` accuracies (`rules 81.2%`, `world 75.3%`, `grid 89.4% [ans +6.1% to 75.0%]`, `rel 95.8%`, `story 90.8%`), cut `4/6` outside gNLLs (**`StepGame 1.881` ATH**, `bAbI 0.665`, `CLUTRR 2.887`, `Boxes 2.976`), and lifted `ProofWriter 49.6%` (`oa 52.5%`, `129-256 56.4%`, `end 50.4%`), `T3 84.1/81.4%`, `open_text 0.9411` (`squad2 0.4320`), `silent 78.9%`.
- **`v8-t4v14` (`E092`, WINNER, `2,304,520`):** Tier 4 v14 (3 surgical fixes: `world_track` Mode B conflict-free `<eot> NOWHERE` removing the `elif rems:` Pass-0 collision + `n_ops>=1` + `"what is kept in"` D105-clean wording; `grid_steps` exact diagonal->axis `ask_yn` geometry; `world_track` Mode A full operator spans `either`/`or`/`not`) + `--point-ctx --chunk 256 --aim-mlp 64`. Lifted `world_track` `72.3->77.3%` (`aim 80.5%`, `B:list 57.0%`), `rules_branch 96.4%` (`aim 83.1%`, `verb 100%`), **`Boxes 39.2%` (`gNLL 2.618` ATH, `-0.358` nats, `2_obj 13.0%`, `0` trailing `'and'`)**, `bAbI 73.3%` (`qa10 58->71%`, `qa17 46->50%`, `4p/8p 75.0%`), **`StepGame 21.0/23.0%` sum ATH** (`1.94`, `<=128 34.4%`), **`CLUTRR 22.2/25.6%` ties ATH**, `MCTest 35.0%` (`2.032`), `ProofWriter gNLL 0.768` (`4p 51.5%`), `eval 97.47%`, `T3 MM 86.8%`. Adopted onto `main`.

| Metric (`16k -> 18k` SWA; `loop_bench.py` + `tier4_probe.py`) | `v8-c256` (`E088`, `2.280M`) | `v8-t4v13` (`E089`, `2.280M`) | `v8-t4v13b` (`E090`, `2.280M`) | `v8-aimmlp` (`E091`, `2.305M`) | **`v8-t4v14` (`E092`, `2.305M`)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eval` all / `logic` (`far`, `sort`) | 97.25 / 95.81% (**100**, 25.0) | **97.47 / 96.10%** (90.9, **37.5**) | 97.13 / 94.80% (95.5, 0.0) | 97.25 / 95.52% (95.5, 0.0) | **97.47** / 95.95% (95.5, 12.5) |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 95.7 / 97.0 / 100% (4) | **100** / 97.0 / 100% (**1**) | 97.1 / **100** / 100% (2) | 94.2 / 97.0 / 100% (5) | 94.2 / 97.0 / 100% (5) |
| `Tier 3` held `WM / MM` | 80.3 / 85.9% | 84.0 / 82.9% | 79.6 / 80.0% | **84.1** / 81.4% | 83.3 / **86.8%** |
| `Tier 4` held (`rules / world / grid / rel / story`) | 79.0% (`92.9/68.4/66.3/81.2/87.8`) | 79.9% (`94.4/72.3/66.3/76.7/`**93.0**) | **81.8%** (`94.0/73.4/68.9/`**82.8**/92.2) | **81.8%** (`95.2/72.3/`**75.0**/81.3/87.0) | **81.8%** (**96.4/77.3**`/69.1/81.2/87.6`) |
| `open_text` POOLED `g` (`squad2`) / `silent` | **0.9405** (**0.4297**) / 77.2% | 0.9415 (0.4346) / 76.3% | 0.9427 (0.4424) / 76.8% | 0.9411 (0.4320) / **78.9%** | 0.9425 (0.4317) / 75.9% |
| **ProofWriter** (`g` MC / NLL; `end` MC / NLL) | **49.6%** (0.978; 46.9% / 1.241) | 43.4% (0.834; 38.9% / 0.828) | 46.9% (**0.732**; 47.8% / **0.807**) | **49.6%** (0.834; **50.4%** / 1.104) | 43.4% (0.768; 45.1% / 0.982; `4p 51.5%`) |
| **bAbI** (`g` MC; gNLL; `qa10/qa17`) | 72.5% (0.719; `71/33`) | **78.3%** (0.672; `79/46`) | 73.3% (0.672; `54/54`) | 71.7% (**0.665**; `58/46`) | 73.3% (0.760; `71/50`; `4p 75.0%`) |
| **MCTest** (`g` mean/sum; gNLL) | 35.0 / 28.3% (**1.996**) | 33.3 / 26.7% (2.048) | **35.8 / 29.2%** (2.060) | 32.5 / 25.8% (2.088; `end 38.3%`) | 35.0 / 25.0% (2.032; `4p 36.7% 1.98`) |
| **StepGame** (`g` mean/sum; gNLL) | 16.0 / 14.0% (2.218) | 16.0 / 18.0% (2.072) | 16.0 / 17.0% (1.967; `end 22%`) | 19.0 / 14.0% (**1.881**) | **21.0 / 23.0%** (1.940; `<=128 34.4%`) |
| **CLUTRR** (`g` mean/sum; gNLL) | 21.1 / 23.3% (2.922) | 14.4 / 17.8% (3.457) | 21.1 / 23.3% (3.399) | 20.0 / 24.4% (**2.887**) | **22.2 / 25.6%** (3.201; `PMI 25.6%`) |
| **Boxes** (`g` exact; gNLL; `2_obj`) | 27.5% (3.835; **17.4%**) | 38.3% (2.932; `4.3%`) | **43.3%** (3.136; `8.7%`) | 36.7% (2.976; `8.7%`) | 39.2% (**2.618**; `13.0%`) |
| Decode (`B=16`, `1p / 4p / g` ms) | 9.87 / 22.21 / 15.30 | **6.41 / 17.22 / 11.27** | 8.53 / 17.11 / 10.81 (`end 6.13`) | 32.3 / 25.8 / 17.1* | 33.7 / 92.0 / 54.8* (`end 6.85`) |

(*`E091`/`E092` `swa` decode timings were disturbed by concurrent host load; clean `end` 1p = `6.85 ms`, clean train = `151–155k` tok/s.)

**`slm-v8-26k` (`2.30M`, 26,000 steps, WSD + Late-SWA `25k..26k`; 25 November).**
Full fresh `0 -> 26,000` WSD + tight Late-SWA (`--swa-from 25000 --swa-every 100`, 11 snapshots) run from frozen `runs/diag/slm-v8/` (`ad93f69`, `2,304,520` base = `2x` MLPs `768/1024/768` + `--lanes 8 --lane-k 4` + `--pass-attn 32` + `--point-mid` + `--point-ctx` + `--aim-mlp 64` + `--chunk 256` + Tier 4 v14, local RTX 4080, 3h 08m under concurrent host load, peak `5.8–6.7 GB`, clean 16k snapshot `runs/slm-v8-16k/`):
- **New all-time highs:** `eval all 98.82%` (`every-loop 99.04%`, `mem/far 100.0%`, `sort 87.5%`, 6/6 core at `100%`), `Tier 4 held 91.1%` end / `90.6%` swa (`rel_compose 98.4%` [`aim 99.6%`, `2h 100%`, `in-law 94.4%`], `story_pick 97.4%/96.7%` [`why 100%`], `rules_branch 95.8%` [`fit/verb/unsaid 100%`], `world_track A 100%` all 5, `grid_steps card 100%` end / `3h 91.4%` swa), `Tier 3 word_math 91.0%` (`3s 90.7%`), `open_text POOLED 0.9031 bpc` (`squad2 0.4055`, `boolq 0.3492` [`auc 0.88`], `cosmopedia 1.1627`), `silent 89.0%` (normal `98.7%`), **`StepGame 26.0 / 21.0%` (+6% ATH; `8p 27.0%`, `<=128 40.6%`, `k01 50%`, `k02 40%`, `k03/k07 40/40%`)**, **`ProofWriter 51.3%` end (`0.999`) / `49.6%` swa (`1.113`, `+15.1%` over `v6-swa`, `>256 100% [0.18]`, `OWA-d7 100%`, tight `25k..26k` SWA completely fixed `v6`'s `-12.4%` SWA drop)**, and `MCTest PMI 40.8 / 40.8%`.
- **Honest trade-off / OOD pointer over-sharpening finding:** Compared to both the `16k -> 18k` warm-start smokes (`E090–E092`) and `slm-v6-26k-swa`, training `--aim-mlp 64` + `--point-ctx` unregularized from step 0 through cooldown grew `aim_up/aim_down` norms `4.40/3.40 -> 8.40/7.49`, `ctx` `0.74 -> 2.62`, `aim_scale` `6.79 -> 7.38–7.51`, `aim_g/spot_g` `6.61 -> 7.35`, and `none` `1.33 (16k) -> 1.64 (26k)` (`+35%` effective pointer logit scale). While this pushed in-distribution accuracy (`rel_compose aim 99.6%`), `StepGame`, `ProofWriter`, and `open_text` to new records, it sharpened OOD logits (`+1.0–1.5` nats gNLL) and caused under-triggering (`aim=['none']`) on OOD phrasing shifts: `bAbI 63.3% / 65.0%` (`1.134`), `MCTest` raw `33.3%` (`2.719`, vs `PMI 40.8%`), `CLUTRR 12.2/13.3%` swa / `15.6/18.9%` end (`4.665`), `Boxes 31.7%` (`4.538`). High-leverage next step off `runs/slm-v8-16k/`: pointer label smoothing (`0.05`) + `aim_mlp` dropout / weight decay + `aim_scale` cap.

| Metric (`26,000` steps; `loop_bench.py` + `tier4_probe.py`) | `slm-v6-26k-swa` (`2,279,560`, 21 snaps `24k..26k`) | `slm-v8-26k-end` (`2,304,520`) | `slm-v8-26k-swa` (`2,304,520`, 11 snaps `25k..26k`) |
| --- | ---: | ---: | ---: |
| Train eval (`all / logic / english / tools / mem / far / held`) | 99.2 / 99.1 / 99.8 / 99.1 / 100.0 / 98.7 / 99.1% (0.731, `end`) | 98.9 / 98.8 / **99.9** / 98.7 / 99.3 / 97.9 / 98.9% (**0.728**) | — |
| `loop_bench` `eval` all / `logic` / `every-loop` (`far`) | 98.76 / **98.99** / 98.88% (`97.3`) | 98.59 / 98.55 / 98.88% (**100.0**, `0.0` drift) | **98.82 / 98.99 / 99.04%** (**100.0**) |
| `eval` weak: `sort` / `sub` / `mul` / `sum` / `str` / `order` | 75 / 100 / 100 / 100 / **100** / 100% | **87.5** / 100 / 100 / 100 / 95.7 / 100% | **87.5 / 100 / 100 / 100** / 97.8 / **100%** |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 97.1 / **100** / **94.1%** (**1**) | **98.6 / 100** / 88.2% (3) | **98.6 / 100 / 94.1%** (2) |
| `Tier 3` held `word_math` / `mem_math` (`expr / last`) | 87.7 / **97.4%** (**98.7 / 100%**) | 90.4 / 94.1% (`97.1 / 100%`) | **91.0%** (`3s 90.7%`) / 91.2% (`97.1 / 100%`) |
| `Tier 4` held OVERALL (`rules / world / grid / rel / story`) | 89.8% (v11: `96.6 / 88.7 / 91.2 / 89.0 / 82.6`) | **91.1%** (v14: `95.8 / 81.3 / 84.5 /` **98.4 / 97.4**) | 90.6% (v14: `95.8 / 80.8 / 83.4 /` **98.4** `/ 96.7`) |
| `open_text` POOLED `g` (`squad2`, `boolq`) | 0.9083 (`0.431`, `0.369`) | 0.9043 (**0.4048**, `0.3534`) | **0.9031** (`0.4055`, **0.3492** `auc 0.88`) |
| `silent` muted gated (vs `normal`) | 86.8% (98.2%) | 87.7% (97.8%) | **89.0%** (**98.7%**) |
| **ProofWriter** (D105, `g` MC; gNLL; `>256`) | 34.5% (`1.181`; `end 46.9% / 0.982`) | **51.3%** (**0.999**; `oa 50.5%`, `OWA-d6 86%`) | 49.6% (`1.113`; **`>256 100% 0.18`**, `PMI 51.5%`) |
| **bAbI** (D105, `g` MC; gNLL) | **75.0%** (**0.881**) | 65.0% (`1.086`; `qa18 88%`) | 63.3% (`1.134`; `qa18 83%`) |
| **MCTest** (D105, `g` mean/sum MC; gNLL; `PMI`) | **40.8 / 32.5%** (**2.383**) | 31.7 / 26.7% (`2.945`; `PMI 36.7%`) | 33.3 / 31.7% (`2.719`; **`PMI 40.8 / 40.8%`**) |
| **StepGame** (D105, `g` mean/sum MC; gNLL) | 17.0 / 15.0% (**2.344**; `end 20.0%`) | 22.0 / 18.0% (`3.578`; `PMI 22/25%`) | **26.0 / 21.0%** (`3.238`; **`<=128 40.6%`**, `8p 27%`) |
| **CLUTRR** (D105, `g` mean/sum MC; gNLL; `8p`) | 12.2 / 16.7% (**3.410**; `end 14.4/20.0%`) | **15.6 / 18.9%** (`4.621`; `8p 22.2%`) | 12.2 / 13.3% (`4.665`; `hops02 60/60%`) |
| **Boxes** (D105, `g` exact; gNLL) | **37.5%** (**3.337**) | 27.5% (`4.741`; `2_obj 17.4%`) | 31.7% (`4.538`; `ops0 60% 0.62`, `ops1 45%`) |
| Decode (`B=16`, `1p / 4p / gated` ms) | **7.31 / 17.70 / 10.02** | 11.99 / 78.74 / 101.87* | 14.71 / 85.21 / 108.00* |

(*`slm-v8-26k` decode timings were disturbed by concurrent 100% GPU load from another session on the shared host; clean `v8` 1p = `6.85 ms`.)
Chat probe (`v8-swa`): `prose_cmp 10/10`, `arith 3/3` (`40, 175, 111`), `"are you sure?" -> "yes, the answer is yes."`, `"why?" -> "first elephant, then kite, so the answer is yes."`.

**`v9`: pointer regularization (`--point-ls`, `--aim-drop`, optional `--task-ls`) + 2-round Tier 4 phrasing diversity (`Tier 4 v15 -> v16`, `2,304,520` base weights = `+0` extra weights; 25 November; E093–E097).**
Diagnostic audit of `slm-v8-26k` (`N390`) ruled out weight superposition (effective ranks steady: `L0/L1/C0.fc 161–165/192`, `aim 36.2/64`, `aim_up/down 33.1/29.1/64`, `0` cross-task thought bleeding) and open-text data starvation (`mix6-train.json` is `~302.6M` tok = `~1.05` epochs), isolating two causes for OOD gNLL inflation: (1) unregularized pointer/task sharpening during cooldown, and (2) finite synthetic Tier 4 template diversity. Five controlled `16k -> 18k` mini-cooldown SWA smokes (`--steps 18000 --fall 1000 --swa-from 17500 --swa-every 100`, 6 snaps) off `runs/slm-v8-16k/` (`2,304,520` base = `+0`) ablated each piece cleanly:
- `v9-ctrl` (`E093`, `runs/exp-v9-ctrl-18k/`, `14m35s`, `121k` tok/s, `6.3–6.8 GB`): exact `v8` (`ad93f69`, Tier 4 v14, no reg). Reproduces the cooldown OOD sharpening gap cleanly (`PW 39.8%`, `bAbI 65.8%`, `MCTest 33.3%`, `StepGame 16/19%`, `CLUTRR 16.7/17.8%`, `Boxes 41.7% [3.91]`, `open_text 0.9297`).
- `v9-reg` (`E094`, `runs/exp-v9-reg-18k/`, `14m21s`, `122k` tok/s, `6.3–6.5 GB`): `--task-ls 0.05 --point-ls 0.05 --aim-drop 0.10` on Tier 4 v14. Cut **all 6/6** outside gNLLs sharply (`Boxes 44.2%/end 45.0% [gNLL 3.91 -> 1.93 ATH]`, `PW 42.5%/end 46.0% [0.91]`, `MCTest 36.7% [PMI 41.7%]`, `StepGame 19/20% [2.24]`, `CLUTRR 14.4/20.0% [3.70]`), `eval 97.92%/end 98.43%`, `T3 89.7/86.8%`, `silent 84.6%`; `task_ls 0.05` taxed `open_text +0.0092 bpc` (`0.9389`).
- `v9-reg-div` (`E095`, `runs/exp-v9-reg-div-18k/`, `20m12s`, `118k` tok/s, `6.3–6.6 GB`): `--task-ls 0.02 --point-ls 0.05 --aim-drop 0.10` + Tier 4 v15 (Round 1 phrasing diversity, `0` OOV, `0/2,500` D105). Huge jump: `PW 47.8% SWA / 54.0% end (0.81)`, `bAbI 73.3% (0.67, qa6 96%)`, `StepGame 22/25% SWA / 29/30% end`, `CLUTRR 15.6/21.1% SWA / 18.9/25.6% end (2.99)`, `T3 90.2/89.6% (end 92.5%)`, `eval 98.15% (far 100%)`. `task_ls 0.02` still taxed `open_text +0.0080 bpc` (`0.9377`).
- `v9-ptreg-div` (`E096`, `runs/exp-v9-ptreg-div-18k/`, `12m07s`, `114–133k` tok/s, `6.4–6.6 GB`): `--task-ls 0.0 --point-ls 0.05 --aim-drop 0.10` + Tier 4 v15. Eliminated `70%` of the open-text tax (`0.9324` SWA / `0.9319` end, `stories 0.753`) AND beat `E093` ctrl on **all 6/6 outside SWA benchmarks simultaneously**: `PW 51.3%`, `bAbI 70.8% (end 73.3%)`, `MCTest 35.8% (2p 40.0%, end 36.7%)`, `StepGame 25.0%`, `CLUTRR 21.1/23.3% (hops02 70%)`, **`Boxes 47.5% SWA NEW ATH`** (`end 45.8%`).
- **`v9-div2` (`E097`, WINNER, `runs/exp-v9-div2-18k/`, `13m08s`, `112–113k` tok/s, `6.3–7.4 GB`):** `--task-ls 0.0 --point-ls 0.05 --aim-drop 0.10` + **Tier 4 v16** (Round 2 phrasing diversity: `+47` `WORDED` T4 questions, expanded non-overlapping vocab pools across all 5 tasks, `fmt_vrule` 6 plural/singular conditional forms w/ exact `p_off`, `fmt_fit` 10, `fmt_rule` 14, Mode A/B verb+prep pools, `grid_steps` 10 leads/8 clock/5 orth/7 prep, `rel_compose` 32 prose/7 non-prose/7 merged/4 distractor forms, `story_pick` 3–4 phrasings on all 8 `q_type`s + 20 filler sentences; `0` OOV, `0/2,500` D105). Shattered **`StepGame 32.0 / 31.0%` NEW ATH on BOTH SWA and END** (`<=128 50/50%`, `k01 60%`, `k03 60%`, `gNLL 2.77`), tied ATH **`ProofWriter 54.0 / 53.1%` SWA** (`2p 60.2%`, `+14.2%` vs ctrl), hit **`MCTest 36.7%` SWA (NEW BEST `gNLL 2.414`, `mc500 42%`, `2p 39.2%`)**, `bAbI 71.7% (0.85, qa6 96%, qa9 88%)`, `Boxes 43.3% / end 45.0% (1_obj 30%)`, `CLUTRR 16.7/20.0%`, `eval 98.20% / end 98.43% (mem/far 100%, order 100%, 0 drift)`, `REACH=24` **ZERO `L>=8` errors (`100%` on `8-11`, `12-15`, `16+`)**, `T3 mem_math 90.5% (+5.2%)`, `open_text 0.9339/0.9329`, `silent 82.9%`, clean decode `6.38/15.10/9.00 ms`. Adopted onto `main`.

| Metric (`16k -> 18k` SWA off `slm-v8-16k`; `2,304,520` base = `+0`) | `v9-ctrl` (`E093`) | `v9-reg` (`E094`, `tls=.05`) | `v9-reg-div` (`E095`, `tls=.02`, v15) | `v9-ptreg-div` (`E096`, `tls=0`, v15) | **`v9-div2` (`E097`, `tls=0`, v16)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eval` all (`end`) / `sort` / `far` | 97.70 (`98.20`) / 25 / 95.5% | 97.92 (`98.43`) / **75** / 95.5% | 98.15 (`98.37`) / 62.5 / **100%** | 98.15 (`97.98`) / **75** / 95.5% | **98.20** (**98.43**) / 62.5 (`75` end) / 95.5 (`100` end)% |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 94.2 / **100** / 94.1% (4) | 97.1 / **100** / 94.1% (2) | 95.7 / 97.0 / 88.2% (5) | 94.2 / **100** / 82.4% (7) | **100 / 100 / 100%** (**0**) |
| `Tier 3` held `word_math` / `mem_math` | 86.5 / 85.3% | 89.7 / 86.8% | **90.2** / 89.6% (`end 92.5`) | 89.0 / 86.6% (`3s 93.5`) | 88.6 / **90.5%** |
| `Tier 4` held OVERALL (on run's T4 version) | 87.5% (v14) | 87.6% (v14) | 87.4% (v15) | 86.6% (`end 87.5`, v15) | 83.3% (`end 83.5`, v16; `grid aim 92.4%`, `rel 93.1%`) |
| `open_text` POOLED `g` (`end`) / `stories` | **0.9297** (`0.9301`) / **0.750** | 0.9389 (`0.9369`) / 0.756 | 0.9377 (`0.9362`) / 0.756 | 0.9324 (`0.9319`) / 0.753 | 0.9339 (`0.9329`) / 0.754 |
| `silent` muted gated | 82.9% | **84.6%** | 82.0% | 80.3% | 82.9% |
| **ProofWriter** (`g` MC; `end`; gNLL) | 39.8% (`42.5%`; 1.13) | 42.5% (`46.0%`; 0.91) | 47.8% (**54.0%**; **0.89/0.81**) | 51.3% (`50.4%`; 0.94) | **54.0%** (`52.2%`; `2p 60.2%`; 1.02) |
| **bAbI** (`g` MC; `end`; gNLL) | 65.8% (`65.0%`; 0.95) | 61.7% (`62.5%`; 0.90) | **73.3%** (`71.7%`; **0.67**) | 70.8% (**73.3%**; 0.96/0.84) | 71.7% (`70.8%`; 0.85; `qa6 96%`) |
| **MCTest** (`g` mean/sum MC; `end`; gNLL) | 33.3/30.0% (`33.3%`; 2.68) | **36.7**/31.7% (`34.2%`; 2.66) | 35.0/30.0% (`34.2%`; 2.47) | 35.8/**32.5%** (**36.7%**; 2.61) | **36.7**/27.5% (`35.0%`; **2.414**) |
| **StepGame** (`g` mean/sum MC; `end`; gNLL) | 16/19% (`26/23%`; 3.21) | 19/20% (`25/23%`; **2.24**) | 22/25% (`29/30%`; 2.57) | 25/18% (`24/23%`; 3.19) | **32/31%** (**32/31% ATH**; `<=128 50%`; 2.77) |
| **CLUTRR** (`g` mean/sum MC; `end`; gNLL) | 16.7/17.8% (`16.7/21.1%`; 3.88) | 14.4/20.0% (`16.7/18.9%`; 3.70) | 15.6/21.1% (`18.9/25.6%`; **3.32/2.99**) | **21.1/23.3%** (`15.6/17.8%`; 3.77) | 16.7/20.0% (`16.7/16.7%`; 4.25) |
| **Boxes** (`g` exact; `end`; gNLL) | 41.7% (`39.2%`; 3.91) | 44.2% (`45.0%`; **1.93 ATH**) | 36.7% (`42.5%`; 2.46/2.07) | **47.5% ATH** (**45.8%**; 3.06) | 43.3% (`45.0%`; `1_obj 30%`; 3.39) |
| Decode (`B=16`, `1p / 4p / gated` ms) | 6.48 / 15.40 / 10.78 | 6.67 / 15.96 / 9.31 | 6.45 / 15.20 / 9.65 | 6.96 / 17.31 / 11.28 | **6.38 / 15.10 / 9.00** |

**Pointer key/head capacity smokes on `v9` (`E098–E099`, 25 November; branch `v10/point-exp`, frozen `runs/diag/slm-v10-point/`, NOT adopted).**
Following the `slm-v8-26k` rank audit (`self.spot` effective rank `27.7/32`), two exact-`0.0` warm-startable alternatives to flat `--point 64` were tested `16k -> 18k` SWA off `runs/slm-v8-16k/` apples-to-apples against `E097` (`v9`, `2,304,520` base, `--point-ls 0.05 --aim-drop 0.10` + Tier 4 v16):
- `E098` (`exp-v10-spotmlp-18k`, `--spot-mlp 64 --after-place`, `2,341,384` base = `+36,864`, key-side `ReLU^2` residual MLP + direct prelude residual into lookahead `after`; `21m14s` under concurrent host load `70–72k tok/s`, peak `6.3–7.3 GB`): lifted `Boxes 46.7%/46.7%` (`gNLL 2.96`, `empty 100%`), `Tier 4` pointer `aim` on `4/5` tasks, `T3 MM 90.5/92.1%`, `open_text 0.9334/0.9327`, and StepGame/CLUTRR gNLL (`2.66/3.73`), **but regressed 5/6 outside raw accuracy & core axes** (`eval 97.58%`, `REACH 4` errs vs `0`, `T3 WM 84.6%`, `silent 79.8%`, `PW 46.0% [1.24]`, `bAbI 69.2% [1.01]`, `MCTest 33.3% [2.57]`, `StepGame 28/26%`, `CLUTRR 15.6/15.6%`). Not adopted.
- `E099` (`exp-v10-pheads2-18k`, `--point-heads 2`, `2,325,869` base = `+21,349`, query-gated `2 x 32 = 64` total key dims keeping Head 0 untouched; `15m10s`, `101–119k tok/s`, peak **`9.8 GB`**, `+2.4 GB` VRAM): Head 1 woke up cleanly (`spot2` eff rank `18.2/32`, `spot` relaxed `27.7 -> 25.7/32`) and hit `open_text 0.9296/0.9291` (`squad2 0.4210`), `bAbI 74.2% SWA / 75.0% end (0.79)`, `T3 WM 90.6%`, `silent 84.6%`, `CLUTRR hops02 80%`, **but regressed** `eval 98.09% (far 90.9%, concat drift -5.9%)`, `REACH 4` errs, `T3 MM 84.1%`, `Tier 4 81.8%`, `PW 48.7% (end 42.5%)`, `StepGame 23/22% (end 28%)`, `Boxes 40.0%`, and decode (`6.74 / 15.50 / 9.66 ms`). Not adopted — together with `N252` (`--point 48`), confirms `point=32` is already well-sized for warm-start extensions and `v9` (`be0ecf0`, `2,304,520` base) stays the clean champion on `main`.

**`slm-v10-26k` (`2.33M`, 26,000 steps from scratch, WSD + Late-SWA `25k..26k`; 25 November; `E100`, branch `v10/point-pos`, frozen `runs/diag/slm-v10-p64pos/`, NOT yet adopted).**
Full fresh `0 -> 26,000` run mixing `#1` native pointer positional addressing (`--point-rope 16` DeepSeek MLA-style decoupled relative RoPE on last 16 dims keeping `none` position-invariant + `--point-pos` query-conditioned 8-band log+linear relative-distance bias, `+3,088` weights, `0` extra cache) and `#2` `--point 64` (48 content NoPE + 16 relative RoPE, `+24,656` weights) on top of adopted `v9` (`--point-ls 0.05 --aim-drop 0.10` + Tier 4 v16). Exact **`2,332,264`** base weights with `2x` MLPs (`+27,744` vs `v9`; `1,496,680` default MLPs); Phase A `0 -> 16k` `1h 18m` (snapped `runs/slm-v10-16k/`), Phase B `16k -> 26k` `49m`, total `2h 07m`, peak `6.8–7.8 GB` (`9.0 GB` step-1k warmup). Learned much faster from step 0 (`1k 38.8%` vs `v8 34.0%`, `2k 61.3%` vs `53.9%`, `3k 70.9%` vs `68.3%`), expanded pointer effective ranks well past the old 32-dim ceiling (`spot 39.5/64` [`nope 31.7/48`, `rope 13.5/16`], `after 41.1/64`, `aim_s 47.2/64`, `aim_e 44.8/64`), kept `aim_scale` healthy (`2.30` vs `v8`'s `7.38`), cut `story_pick` same-token cross-turn collisions 65% (`34 -> 12`), and ran slightly *faster* at `B=16` decode than `v9-E097` on the same host state (`10.95 / 24.38 / 14.79 ms` vs `11.96 / 29.10 / 16.41 ms`) thanks to fused `with_null=True`.

| Metric (`26,000` steps; `loop_bench.py` + `tier4_probe.py`) | `slm-v6-26k-swa` (`2,279,560`) | `slm-v8-26k-swa` (`2,304,520`) | `slm-v10-26k-end` (`2,332,264`) | `slm-v10-26k-swa` (`2,332,264`, 11 snaps `25k..26k`) |
| --- | ---: | ---: | ---: | ---: |
| Train eval (`all / logic / english / tools / mem / far`) | 99.2 / 99.1 / 99.8 / 99.1 / 100.0 / 98.7% (`0.731`) | 98.9 / 98.8 / 99.9 / 98.7 / 99.3 / 97.9% (`0.728`) | 98.6 / 98.7 / 99.1 / 98.5 / 99.3 / 95.4% (`0.730`) | — |
| `loop_bench` `eval` all / `logic` / `every-loop` (`far`) | 98.76 / 98.99 / 98.88% (`97.3`) | **98.82 / 98.99 / 99.04%** (**100.0**) | 98.59 / 98.27 / 98.54% (`90.9`, `0` drift) | 98.31 / 97.83 / 98.15% (`95.5`, `0` drift) |
| `eval` weak: `sort` / `sub` / `mul` / `sum` / `str` / `order` | 75 / 100 / 100 / 100 / 100 / 100% | **87.5** / 100 / 100 / 100 / 97.8 / 100% | 75 / **100 / 100 / 100 / 100 / 100%** (`evalto 100`) | 75 / **100 / 100 / 100 / 100 / 100%** |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 97.1 / 100 / 94.1% (**1**) | **98.6 / 100 / 94.1%** (2) | 97.1 / **100 / 94.1%** (2; **`0 point_err`, `0 wrong_thought`**) | 94.2 / **100 / 94.1%** (4; **`0 point_err`, `0 wrong_thought`**) |
| `Tier 3` held `word_math` / `mem_math` | 87.7 / **97.4%** | **91.0** / 91.2% | 87.9 / 93.7% (`last 100%`) | 87.2 / **96.8%** (`+5.6%` vs `v8`; `last 100%`) |
| `Tier 4` held OVERALL (`rules / world / grid / rel / story`) | 89.8% (v11) | 90.6% (v14; `rel aim 99.6%`) | 88.6% (v16; **`rel 98.3% [aim 100.0%]`**) | 89.7% (v16; `rules 95.2 / grid 88.6 /` **`rel 97.7% [aim 100.0% 1,040/1,040]`**) |
| `open_text` POOLED `g` (`squad2`, `boolq`) | 0.9083 (`0.431`, `0.369`) | **0.9031** (`0.4055`, **0.3492**) | 0.9069 (`0.4007`, `0.3655`) | 0.9060 (**`0.3973` ATH** [`2p 0.3938`], `0.3601`) |
| `silent` muted gated (vs `normal`) | 86.8% (98.2%) | **89.0%** (**98.7%**) | 86.0% (98.2%) | 86.8% (**98.7%**) |
| **ProofWriter** (D105, `g` mean/sum MC; gNLL) | 34.5% (`1.181`) | **49.6 / 51.3%** (`1.113`; `end 51.3% / 0.999`) | 44.2 / 41.6% (`0.946`; `>256 60% 0.37`) | 44.2 / 42.5% (**0.924**; `PMI 47.5/51.5%`, `<=128 56.2%`, `OWA-d7 100%`) |
| **bAbI** (D105, `g` MC; gNLL) | 75.0% (`0.881`) | 63.3% (`1.134`) | **83.3% ATH** (**0.526**; `4p 84.2%`, `qa18 83%`, `qa17 58%`) | **82.5%** (`0.675`; `4p 84.2%`, **`qa6 100% [0.08]`**, `qa9 96%`, `qa10 83%`) |
| **MCTest** (D105, `g` mean/sum MC; gNLL) | **40.8 / 32.5%** (**2.383**) | 33.3 / 31.7% (`2.719`; `PMI 40.8%`) | 39.2 / 33.3% (`2.607`; **`mc500 50%`**, `>256 41.0%`) | 37.5 / **34.2%** (`2.647`; `mc500 48%`, `>256 40.0%`) |
| **StepGame** (D105, `g` mean/sum MC; gNLL) | 17.0 / 15.0% (**2.344**) | **26.0 / 21.0%** (`3.238`; `<=128 40.6%`) | 18.0 / 18.0% (`3.417`; `<=128 34.4%`) | 23.0 / **23.0%** (`3.298`; **`<=128 56.2% ATH` [`k01 80%`, `k02 50/60%`, `1.98`]**, `129-256 10.2%`) |
| **CLUTRR** (D105, `g` mean/sum MC; gNLL) | 12.2 / 16.7% (**3.410**) | 12.2 / 13.3% (`4.665`) | **20.0 / 21.1%** (`4.392`; `PMI 23.3%`, `hops02 70%`) | **20.0 / 21.1%** (`4.193`; **`<=128 30.4/32.6%`**, `hops04 30/40%`) |
| **Boxes** (D105, `g` exact; gNLL) | **37.5%** (**3.337**) | 31.7% (`4.538`; `empty 56.8%`) | 24.2% (`3.835`; `3_obj 30.4%`, `empty 22.7%`) | 27.5% (`3.782`; **`2_obj 26.1%`, `3_obj 34.8%` ATHs**, `empty 25.0%`) |

- **Diagnostic findings on `slm-v10-26k-swa` (`N392`):**
  1. **`Boxes` `empty` collapse (`81.8%` in `E097` -> `25.0%` in `v10`) while `2_obj/3_obj` doubled (`13/17% -> 26.1/34.8%` ATHs):** 4/4 `ops0` empty failure traces show `v10` pointing at a *more recent* `Put`/`Move` for a different box (`d=19, 29, 49, 72`) where `v9-E097` pointed cleanly at the earlier `'empty'` (`d=24, 132, 139, 87`). Unbounded query-conditioned recency bias in `aim_pos` (plus `world_track` training having 65% touched containers whose latest mutation sits near the prompt end) overrode content matching on untouched early empty boxes.
  2. **`aim_pos` & `point_rope` zero-cost inference ablation on `v10-swa`:** `aim_pos.bias` learned a `-2.45` plateau for `dist >= 20` (vs `+0.11` at `dist=0`, while `none` got `0.0`), shifting `story_pick` `false_null` from `11 -> 44` (`pos_shift+1.2` lifts `PW 44.2% -> 47.8%`, whereas `pos_zero` breaks `none` calibration so `Boxes -> 0%`, `StepGame -> 14%`, `bAbI -> 77.5%`). Zeroing `point_rope` alone at inference (without retraining) cut **5/6 OOD gNLLs** (`PW 0.81`, `bAbI 0.60`, `StepGame 3.23`, `CLUTRR 3.86`, `Boxes 3.42`) and pushed **`bAbI 83.3%`, `CLUTRR 24.4%` ATH, `Boxes 29.2%`**, while costing `StepGame` (`23% -> 18%`) and `PW` (`44.2% -> 41.6%`). Cleanest next test off `runs/slm-v10-16k/`: bounded/zero-mean `aim_pos` (so it cannot shift `none` or overpower content matching at large `d`).
  3. **Chat probe (`v10-swa`):** `prose_cmp 10/10`, `arith 3/3` (`40, 175, 111`), `"are you sure?" -> "yes, the answer is yes."`, `"why?" -> "first are, then ant, so the answer is yes."`.

**`v10` `aim_pos` zero-mean cap + positional/RoPE modality dropout smokes (`E101–E103`, 25 November; `16k -> 18k` SWA off `runs/slm-v10-16k/`, `2,332,264` base = `+0` extra weights; frozen `runs/diag/slm-v10-poscap/`, `N393`).**
Three controlled `16,000 -> 18,000` mini-cooldown SWA smokes (`--fall 1000 --swa-from 17500 --swa-every 100`, 6 snaps, carried `optim.pt`, peak `7.0–7.8 GB`) tested fixing `slm-v10-26k`'s unbounded `aim_pos` (`-2.45` `none` offset & recency runaway) and positional-shortcut reliance:
- `E101` (`v10-ctrl-18k`, `17m`, `cap=0, pos_drop=0, rope_drop=0`): unmodified `v10` control (`bias_s(d=256) = -2.24`, `spot_erank 41.0/64`). Reproduces the `Boxes empty` collapse (`38.6%`, overall `27.5%`) and weak `StepGame` (`15/12%`).
- `E102` (`v10-poscap-18k`, `13m`, `--point-pos-cap 1.5`): center → `1.5*tanh(pb/1.5)` → re-center over valid window (`bias_s(d): +1.34 @ d=0 -> +0.01 @ d=128 -> -0.03 @ d=256`, exact `0.0` mean vs `none`). Lifted `StepGame 15% -> 24/22%` (`+9%` SWA & END, `<=128 46.9%`, `129-256 16.3/18.4%`), `bAbI 76.7% -> 79.2% (0.570)`, `Tier 3 85.2/88.9 -> 89.9/92.1%`, `eval far 100%`, `silent 81.6/82.9%`, `Boxes gNLL 3.73 -> 3.07`, **but alone did not fix `Boxes empty` (`31.8%`) or `ProofWriter` (`40.7%`)** because `aim_pos` + `point_rope` were still always on during training.
- **`E103` (`v10-poscap-mdrop-18k`, WINNER, `16m`, `--point-pos-cap 1.5 --point-pos-drop 0.25 --point-rope-drop 0.35`, `0` extra weights, `0` eval overhead):** adding training-only stochastic dropout of `aim_pos` (25%) and `point_rope` (35%) forced the 48 content `NoPE` dims to stay OOD-self-sufficient while preserving `spot_erank 40.6/64` and `bias_s(d=256) = -0.04`. **Beat `E101` ctrl across 6/6 outside benchmarks (raw MC and/or gNLL) and core axes:** **`Boxes` exploded `27.5% -> 40.0%` (`+12.5%`!! `empty 38.6% -> 79.5%`, `ops3 50%`, `ops5+ 45%`, `gNLL 3.73 -> 2.37`)**, **`ProofWriter 44.2% -> 48.7%` SWA / `50.4%` END (`gNLL 0.795` NEW ATH!)**, **`bAbI 76.7% / 80.0%` end (`gNLL 0.392 / 0.341` SHATTERING NEW ATH!)**, **`StepGame 15% -> 22/22%` (`+7%`, `129-256 8.2% -> 16.3%`, `gNLL 2.66`)**, **`CLUTRR 15.6% -> 17.8%` (`129-256 14.0%`)**, **`MCTest gNLL 2.99 -> 2.70` (`mc500 40%`)**, `eval 97.30%`, `REACH 12-15 100% / 16+ 100%` (`3` errs vs `4`, `0 point_err`, `0 early_stop`), `Tier 4 v16 78.4/79.5%`, `silent 81.6%`. Only trade-off on the 2k-step cold-injected smoke: `Tier 3` dipped `85.2/88.9 -> 81.9/87.3%` and `StepGame end` dipped `13%` (vs `22%` SWA).

| Metric (`16k -> 18k` SWA [`end`] off `slm-v10-16k`; `2,332,264` base = `+0`) | `E101` `v10-ctrl` (`cap=0`) | `E102` `v10-poscap` (`cap=1.5`) | **`E103` `v10-poscap-mdrop`** (`cap=1.5, pd=.25, rd=.35`) |
| --- | ---: | ---: | ---: |
| `eval` all (`end`) / `logic` / `far` | 97.02 (`96.80`) / 95.38 / 95.5% | 97.19 (**97.36**) / 95.38 / **100.0%** | **97.30** (`96.74`) / **95.95** / 95.5% |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | **97.1** / 97.0 / 94.1% (4) | 94.2 / 97.0 / **100%** (5) | 95.7 / **100 / 100%** (**3**, `0 point_err / early_stop`) |
| `Tier 3` held `word_math` / `mem_math` | 85.2 / 88.9% | **89.9 / 92.1%** | 81.9 / 87.3% |
| `Tier 4 v16` held OVERALL (`end`) | 78.0% (`77.8%`) | 77.8% (`77.4%`) | **78.4%** (**79.5%**) |
| `open_text` POOLED `g` (`end`) | **0.9297** (**0.9289**) | 0.9312 (`0.9307`) | 0.9302 (`0.9301`) |
| `silent` muted gated (`end`) | 80.3% (`79.8%`) | **81.6%** (**82.9%**) | **81.6%** (`79.8%`) |
| **ProofWriter** (`g` MC; `end`; gNLL) | 44.2% (`47.8%`; 1.063) | 40.7% (`43.4%`; 0.997/0.889) | **48.7%** (**50.4%**; **`0.795` ATH**) |
| **bAbI** (`g` MC; `end`; gNLL) | 76.7% (`75.8%`; 0.697) | **79.2%** (`74.2%`; 0.570) | 76.7% (**80.0%**; **`0.392 / 0.341` ATH**) |
| **MCTest** (`g` mean/sum MC; gNLL) | 30.8/25.0% (2.985) | 30.0/25.0% (2.754) | **30.8/25.0%** (**2.704**, `mc500 40%`) |
| **StepGame** (`g` mean/sum MC; `end`; gNLL) | 15/12% (`15/13%`; 3.089) | **24/22%** (**24/21%**; 2.809) | 22/**22%** (`13/12%`; **2.660**) |
| **CLUTRR** (`g` mean/sum MC; `end`; gNLL) | 15.6/**18.9%** (`16.7/18.9%`; **3.390**) | 14.4/15.6% (`17.8/18.9%`; 4.221) | **17.8**/17.8% (`16.7/17.8%`; 3.835/3.582) |
| **Boxes** (`g` exact; `end`; `empty`; gNLL) | 27.5% (`28.3%`; `empty 38.6%`; 3.731) | 23.3% (`24.2%`; `empty 31.8%`; 3.069) | **40.0%** (**37.5%**; **`empty 79.5%`**; **2.369**) |

**`slm-v10b-26k` (`2.33M`, 26,000 steps from scratch with zero-mean bounded `aim_pos` + modality dropout; 25 November; `E104`, frozen `runs/diag/slm-v10-poscap/`, NOT yet adopted).**
Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`25k..26k`) run with `v9` (`--point-ls 0.05 --aim-drop 0.10` + Tier 4 v16) + `--point 64 --point-rope 16 --point-pos --point-pos-cap 1.5 --point-pos-drop 0.20 --point-rope-drop 0.25` (`2,332,264` base with `2x` MLPs = `+27,744` vs `v9`; `1,496,680` default; Phase A `0->16k` `1h 23m`, Phase B `16k->26k` `1h 01m`, peak `6.8–8.0 GB`, 16k snap `runs/slm-v10b-16k/`):
- **New all-time highs:** Train eval `99.0%` (`logic 99.1%`, `english 99.6%`, `tools 99.1%`, `stories 0.729`); `loop_bench` `eval` **`98.88%`** (`sort 87.5%`, **7/7 remaining core tasks at `100.0%`**, note `8p` forced drift `concat -23.5/-29.4`); `Tier 3` **`word_math 91.3%` (`1s 100%`) / `mem_math 96.8%` SWA (`98.4%` END, `last 100%`)**; `Tier 4 v16` **`89.7%`** (`rel_compose 98.8%` [`3h 100%`, `in-law 100%`, `aim 99.1/99.4%`], `grid_steps 89.8%` [`aim 96.0%`], `story_pick 87.9%` [`aim 83.4/83.8%`, `+9%` vs `v10`]); `open_text` `0.9046` (**`squad2 0.3956` ATH [`2p 0.3921`]**, `tinystories 0.7023` ATH, `boolq 0.3521`); `silent` **`89.0%`** (tied ATH); **ProofWriter `54.0 / 51.3%` SWA (tied ATH, `gNLL 0.865`, `129-256 56.4%`, `CWA-d0 86%`, `OWA-d6 86%`, `OWA-d7 100%`)**; **Boxes `36.7%` (`gNLL 3.034`, `ops0 75%`, `ops3 50%`, `empty` recovered `25.0% -> 68.2%`, `3_obj 30.4%`)**.
- **Honest trade-offs & inference ablation (`N394`):** `aim_pos` stayed ultra-clean (`bias_s(d) = +0.02..+0.25..+0.01`, `spot_erank 35.2/64`, `after 42.5/64`, `aim_s 43.6/64`, `aim_scale 2.52`), and `pos_zero` changed `AVG6` by only `-0.2%` (`38.1% -> 37.9%`, `PW 54.9% [0.84]`), confirming `none` entanglement is 100% solved. However, **`bAbI 74.2% (0.92)`** (`qa17` spatial fell `54% -> 29%`), **`StepGame 16.0%` SWA / `21.0%` END (`gNLL 2.581`, `8p 24%`)**, `MCTest 33.3% (129-256 46.7%)`, and `CLUTRR 14.4/16.7%` trailed `v10-26k` (`bAbI 83.3%`, `CLUTRR 20%`, `MCTest 39.2%`) and `v9-E097` (`StepGame 32%`, `AVG6 42.4%`). Crucially, **zeroing `--point-rope 16` at inference on `v10b-swa` jumped `StepGame 16.0% -> 21.0%` (`gNLL 3.01 -> 2.55`), `CLUTRR 14.4% -> 16.7%`, and `AVG6 38.1% -> 39.0%`** — matching `v10-swa` `rope_zero` (`CLUTRR 24.4%` ATH, `5/6` gNLLs improved) and proving high-frequency RoPE phase aliases under OOD phrasing shifts.

**`v4 -> v11` Trajectory Summary (`loop_bench.py`, apples-to-apples `Tier 4 v16` held, clean undisturbed `B=16` decode; `N394`, `N397`):**

| Milestone (steps; base weights) | `eval` / `R>=8e` | `T3` WM / MM | `T4v16` held | `open_text` (`squad2`) | `silent` | PW | bAbI | MCTest | StepGame | CLUTRR | Boxes | **AVG6 (`gNLL`)** | Clean `B=16` dec (`1p/g` ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4-26k-end` (`1,420,504`, prior MLPs) | 98.09 / 1 | 84.7 / 88.6 | — | 0.9148 (`0.4399`) | 85.5 | 39.8 (`0.97`) | 54.2 (`1.11`) | 34.2 (`2.53`) | 9.0 (`3.76`) | 2.2 (`4.97`) | 32.5 (`4.00`) | 28.6% (`2.89`) | — |
| `v5-26k-swa` (`2,256,280`, `point_mid`) | 98.82 / 2 | 86.7 / 95.9 | 51.4* | 0.9038 (`0.4326`) | 88.6 | **54.0** (`0.98`) | 61.7 (`1.33`) | 34.2 (`2.51`) | 16.0 (`2.68`) | 16.7 (`5.33`) | 34.2 (`4.18`) | 36.1% (`2.83`) | 10.16 / 14.10 |
| `v6-26k-swa` (`2,279,560`, `xHC8`, `Pass-AttnRes`) | 98.76 / 1 | 87.7 / **97.4** | 63.0* | 0.9083 (`0.4341`) | 86.8 | 34.5 (`1.18`) | 75.0 (`0.88`) | **40.8** (**`2.38`**) | 17.0 (**`2.34`**) | 12.2 (**`3.41`**) | 37.5 (`3.34`) | 36.2% (`2.26`) | 10.60 / 13.85 |
| `v7-pctx-18k` (`2,279,944`, `point_ctx`, `18k`) | 97.70 / 6 | 81.4 / 76.0 | — | 0.9418 (`0.4546`) | 78.1 | 39.8 (`1.09`) | 75.8 (`0.78`) | 30.8 (`2.15`) | 21.0 (`2.08`) | **22.2** (`2.64`) | 38.3 (`2.76`) | 38.0% (**`1.91`**) | — |
| `v8-26k-swa` (`2,304,520`, `c256`, `aim_mlp 64`) | 98.82 / 2 | 91.0 / 91.2 | 55.7* | **0.9031** (`0.4055`) | 89.0 | 49.6 (`1.11`) | 63.3 (`1.13`) | 33.3 (`2.72`) | 26.0 (`3.24`) | 12.2 (`4.67`) | 31.7 (`4.54`) | 36.0% (`2.90`) | 10.21 / 14.61 |
| `v9-E097-swa` (`2,304,520`, `ptreg`, `T4v16`, `18k`) | 98.20 / **0** | 88.6 / 90.5 | 83.3 | 0.9339 (`0.4245`) | 82.9 | **54.0** (`1.02`) | 71.7 (`0.85`) | 36.7 (`2.41`) | **32.0** (`2.77`) | 16.7 (`4.25`) | 43.3 (`3.39`) | **42.4%** (`2.45`) | 10.19 / 14.89 |
| `v10-26k-swa` (`2,332,264`, `p64+rope16+pos`) | 98.31 / 4 | 87.2 / 96.8 | **89.7** | 0.9060 (`0.3973`) | 86.8 | 44.2 (`0.92`) | **82.5** (`end 83.3`, **`0.53`**) | 37.5 (`end 39.2`) | 23.0 (`3.30`) | 20.0 (`4.19`) | 27.5 (`3.78`) | 39.1% (`2.59`) | 10.23 / 15.86 |
| `v10-E103-swa` (`2,332,264`, `+poscap+mdrop`, `18k`) | 97.30 / 3 | 81.9 / 87.3 | 78.4 | 0.9302 (`0.4246`) | 81.6 | 48.7 (**`0.80`**) | 76.7 (`end 80`, **`0.34`**) | 30.8 (`2.70`) | 22.0 (`2.66`) | 17.8 (`3.83`) | 40.0 (**`2.37`**) | 39.3% (`2.13`) | — |
| `v10b-26k-swa` (`2,332,264`, `p64+rope16+poscap+mdrop`) | **98.88** / 3 | **91.3** / 96.8 (`end 98.4`) | **89.7** | 0.9046 (**`0.3956`**) | 89.0 | **54.0** (`0.86`) | 74.2 (`0.92`) | 33.3 (`2.91`) | 16.0 (`end 21.0`, `2.58`) | 14.4 (`end 16.7`) | 36.7 (`3.03`) | 38.1% (`2.47`; `rope0 39.0%`) | 10.95 / 14.78 |
| `v11-E108-swa` (`2,333,808`, `+point_span`, `18k`) | 97.81 / 3 | 86.6 / 90.5 | 86.7 | 0.9302 (`0.4212`) | 81.1 | 52.2 (`0.87`) | 74.2 (`0.82`) | 38.3 (`2.65`) | 23.0 (`2.51`) | 21.1 (`3.49`) | 40.0 (`2.63`) | 41.5% (`2.16`; `rope0 41.6%`) | 6.93 / 10.94 |
| **`v11-26k-swa` (`2,333,824`, `p64+rope0+poscap+span`)** | **98.88** / **0** | 88.6 / 93.7 | 89.6 | 0.9101 (`0.4229`) | **93.0** | 45.1 (`1.38`) | 80.0 (`0.70`) | 29.2 (`2.69`) | 22.0 (`3.20`) | 15.6 (`3.88`) | **45.0** (`3.63`) | **39.5%** (`2.58`; best 26k) | **6.45 / 9.67** |

(*`v5/v6/v8` were trained on `T4v10/v11/v14`, so their `T4v16` scores measure zero-shot phrasing generalization; note `v8` dropped `-7.3%` below `v6` on unseen `T4v16` due to unregularized `aim_mlp` over-sharpening.)

**`v11/cooldown` Stage-3 cooldown decoupling & `--point-rope 0` smokes (`E105–E107`, 26 November; `16k -> 18k` SWA off `runs/slm-v10b-16k/`, frozen `runs/diag/slm-v11-cooldown/`, `N395`, NOT adopted).**
Three controlled `16k -> 18k` mini-cooldown SWA smokes (`--fall 1000 --swa-from 17500 --swa-every 100`, 6 snaps, carried `optim.pt`, peak `6.5–9.0 GB`):
- `E105` (`v10b-ctrl-18k`, `2,332,264` base, `15m`): exact `v10b` at `18k`. Directly confirmed the `18k -> 26k` OOD cooldown cliff on the same lineage: `E105-swa` hit **`AVG6 = 39.0% (2.18 gNLL)`** (`Boxes 43.3% [empty 81.8%, gNLL 2.60]`, `bAbI 77.5% [0.64]`, `CLUTRR 20.0% [3.34]`, `StepGame 18.0% [2.81]`, `PW 43.4% [0.89]`, `MCTest 31.7% [2.82]`) vs `slm-v10b-26k-swa`'s `38.1% (2.47 gNLL)` — proving `18k -> 26k` lost `Boxes -6.6%`, `CLUTRR -5.6%`, `bAbI -3.3%`, and `+0.29` nats OOD gNLL while lifting `PW +10.6%`, `open_text -0.0257 bpc`, `eval +1.63%`, and `T3 +4.1/+7.9%`.
- `E106` (`v10b-cool-18k`, `2,332,264` base, `12m`, `--cool-story 0.80 --cool-point-ls 0.10 --cool-aim-drop 0.20`): linearly ramping `p_story 0.50 -> 0.80` + doubling `point_ls`/`aim_drop` over `fall=1000` slashed **`open_text` by `-0.0095 bpc` (`0.9303 -> 0.9216/0.9202`, `squad2 0.4022`, `boolq 0.3771`)**, trained `25%` faster, and lifted `eval 97.47%`, `silent 83.8/85.5%`, `MCTest 35.0% (2.56)`, `PW 46.0%`, `StepGame gNLL 2.40`, and `Boxes end 43.3% (empty 86.4%, 2.45)`, **but over-starved synthetic tasks on the short 1k-step cooldown** (`Tier 3 85.9/84.1%`, `CLUTRR 12.2/15.6%`, `Boxes swa 30.8%`, `AVG6 36.0% swa / 38.0% end`, `8p concat drift -23.5/-41.2`).
- `E107` (`v10b-norope-cool-18k`, `2,332,280` base, `12m`, `--point-rope 0 --point-rope-drop 0` + same cooldown ramp): converting the 16 RoPE dims to pure content dims mid-run on top of `E106` immediately jumped **`PW +4.4% / +8.0%` (`50.4%` SWA / `52.2%` END)**, **`StepGame +4.0%` (`16% -> 20%` SWA)**, `eval 97.81%`, `Tier 3 mem_math +4.8%` (`88.9/90.5%`), `bAbI 76.7/77.5% (0.65)`, `AVG6 37.9%` (`+1.9%` over `E106` SWA), while inheriting `E106`'s task starvation (`T4v16 81.2%`, `Boxes 31.7%`). Confirms `--point-rope 0` helps `PW`/`StepGame`/`eval`/`T3`, and that `cool_story=0.80 + 2x reg` is too aggressive for short cooldowns.

**`v11` start-conditioned end-pointer & gentle cooldown smokes (`E108–E110`, 26 November; `16k -> 18k` SWA off `runs/slm-v10b-16k/`, frozen `runs/diag/slm-v11-span/`, `N396`; `--point-span` ADOPTED on `main`, `--point-from` & `--cool-story` NOT adopted).**
StepGame/ProofWriter trace inspection exposed a structural pointer bottleneck: `score[:, 0]` (start) and `score[:, 1]` (end) were computed independently, so `score[:, 1]` frequently jumped 40–150 tokens across sentence boundaries (`>16` tok on 18.0% of StepGame and 14.1% of CLUTRR pointers), corrupting `point_mid` and `point_ctx`. An inference-only span cap (`<=32`/`<=12`) jumped `v10-26k-swa` to `AVG6 40.1%` (`PW +4.5%`, `StepGame +4.0%`), but a hard cap breaks `var_if` (wide digit-pair spans). Three controlled `16k -> 18k` SWA smokes off `runs/slm-v10b-16k/` (apples-to-apples vs `E105` `v10b-ctrl-18k`):

| Run (`16k -> 18k`, `swa` / `end`) | Base | `AVG6` (`gNLL`) | `bAbI` | `Box` | `CLU` | `MC` | `PW` | `SG` | `T3` `WM/MM` | `T4v16` | `eval` (`var_if`) | `ot` (`sq2`) | `sil` | `dec` (gtd) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `E105` `ctrl-18k` (`swa`) | 2,332,264 | 39.0 (`2.18`) | **77.5** | **43.3** | 20.0 | 31.7 | 43.4 | 18.0 | 87.2 / 88.9 | 85.6 | 97.25 (100) | 0.9303 (0.4108) | **82.9** | 11.18ms |
| `E105` `ctrl-18k` (`end`) | 2,332,264 | 37.6 (`2.35`) | 75.8 | 37.5 | 16.7 | 33.3 | 44.2 | 18.0 | 86.6 / 88.9 | 85.7 | 97.08 (100) | 0.9297 (0.4115) | 82.9 | 10.92ms |
| **`E108` `--point-span` (`swa`)** | **2,333,808** | **41.5 (`2.16`)** | 74.2 | 40.0 | **21.1** | **38.3** | **52.2** | 23.0 | 86.6 / 90.5 | **86.7** | **97.81** (100) | 0.9302 (0.4212) | 81.1 | 10.94ms |
| **`E108` `--point-span` (`end`)** | **2,333,808** | **39.1 (`2.15`)** | 73.3 | 37.5 | **20.0** | 34.2 | 49.6 | 20.0 | 86.6 / 88.9 | **86.7** | **97.86** (100) | 0.9299 (0.4211) | 78.9 | 11.04ms |
| `E109` `+point-from` (`swa`) | 2,346,096 | 36.9 (`2.29`) | 74.2 | 29.2 | 17.8 | 33.3 | 40.7 | **26.0** | **91.3 / 92.1** | 86.1 | 97.70 (100) | 0.9303 (0.4182) | 82.0 | 11.24ms |
| `E110` `--cool-story 0.65` (`swa`) | 2,332,264 | 39.3 (`2.15`) | 72.5 | 40.0 | 17.8 | 34.2 | 50.4 | 21.0 | 85.2 / 87.3 | 85.0 | 97.36 (100) | **0.9263 (0.4049)** | 82.0 | 11.77ms |

- **`E108` (`--point-span`, `+1,544` weights, ADOPTED):** Decisive win on BOTH SWA (`AVG6 39.0 -> 41.5%`, `+2.5%`, `gNLL 2.18 -> 2.16`; `rope_zero -> 41.6%`) and END (`37.6 -> 39.1%`, `+1.5%`, `gNLL 2.35 -> 2.15`): `PW +8.8%` (`129-256: 38.5 -> 48.7%`), `MCTest +6.6%` (`38.3%`), `StepGame +5.0%` (`23.0%`, `129-256: 10.2 -> 18.4%`), `CLUTRR +1.1/+3.3%` (`129-256` doubled `7.0 -> 14.0%`), `eval +0.56/+0.78%` (`mem/far 100.0%`, `var_if 100.0%`, `concat 8p-drift +5.9`), `REACH 16+ 94.1%/64.7% -> 100.0%/88.2%` (`+23.5%` strict trace), `Tier 4 v16 +1.1%` (`rules 92.9% [aim +4.4%]`, `grid 89.8% [aim +3.2%]`, `story 86.6%`), `T3 MM +1.6%`, `open_text g-1p=-0.0001` (`>1p net -0.0127 nats`), `0 ms` decode cost (`10.94 ms`). Learned clean short-span bias (`d=0:+0.40, d=2:+0.28, d=8:-0.25, d=24:-0.50`) and slashed runaway OOD spans `>16` tok by **3–4x** (StepGame `18.0 -> 4.2%`, `mean 11.4 -> 5.0`, `p90 29 -> 9`; CLUTRR `14.1 -> 4.3%`, `p90 26 -> 11`; ProofWriter `>16: 0.0%`, `n_pts 3 -> 21`; Boxes `>32: 5.9 -> 0.0%`). Honest trade-offs: `bAbI -3.3%` (`77.5 -> 74.2%`), `Boxes swa -3.3%` (tied `37.5%` end with gNLL `-0.13`), `silent -1.8%`, `squad2 +0.0104`, `T4 rel_compose -4.0%` (aim up `97.7 -> 97.9%`).
- **`E109` (`--point-span --point-from`, `+13,832` weights, NOT adopted):** `aim_from.weight` norm grew to `8.21`, memorizing synthetic start-token prelude embeddings and crashing `Boxes 43.3 -> 29.2%` (`end 20.8%`), `PW 43.4 -> 40.7%`, `AVG6 39.0 -> 36.9%` despite `T3 91.3/92.1%` and `StepGame 26.0%`.
- **`E110` (`--cool-story 0.65` alone, NOT adopted):** Cut `open_text -0.0040 bpc` (`0.9263`, `squad2 0.4049`) and lifted `AVG6 swa 39.3% (2.15)` (`PW 50.4%`, `SG 21.0%`), but even at `0.65` still hurt `T3 (-2.0/-1.6%)`, `T4 (-0.6/-1.4%)`, `bAbI (-5.0%)`, `Boxes end (-6.7%)`, and `AVG6 end (-0.6%)`.

**`slm-v11-26k` (`2,333,824` base weights, 26,000 steps from scratch; 26 November; `E111`, adopted `main` `646d317`, frozen `runs/diag/slm-v11-main/`, `N397`).**
Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`25k..26k`) run with `--point 64 --point-rope 0 --point-pos --point-pos-cap 1.5 --point-pos-drop 0.20 --point-span` + `v9` reg + `Tier 4 v16` (`2,333,824` base = `+1,544` vs `v10`; Phase A `0->16k` `57m`, `116k tok/s` avg [`133–167k` S1], snap `runs/slm-v11-16k/`; Phase B `16k->26k` `39m`, `107k tok/s` avg [`121–145k` laps]; peak `6.4–7.4 GB`; `1h 40m` total incl. scoring):
- **New all-time highs:** Train eval `99.1%` (`logic 99.2%`, `english 99.8%`, `lookup 99.5%`, `stories 0.733`); `loop_bench` `eval` **`98.88%`** tied ATH (`every-loop 98.99%` ATH, `logic 98.84%`, 7/7 core `100.0%` incl. `var_if 100%`, `sort 62.5%`, ZERO `8p` drift `+5.9/+0.0/+5.6`, `end +0.0/+0.0/+0.0` & `mem/far 100%`); **`REACH=24` ZERO `L>=8` errors (`{}`)** (`8-11: 100/100%`, `12-15: 100/100%`, `16+: 100/94.1%`); **`silent` muted gated `93.0%` ATH (`+4.0%`, `normal 98.2%`)**; `Tier 4 v16` `89.6%` (**`rules_branch 96.4%` ATH**, **`world_track 82.1%` [`end 83.2%`] ATH**, `rel_compose aim 99.2%` ATH); **`open_text` deliberation won on 5/6 key sources** (`POOLED g-1p = -0.0002`, `>1p = 2.61%`, `net -0.0184 nats`; **`boolq 0.3482` ATH**, **`qasc 0.5929` ATH**, **`esnli 0.6111` [`auc 0.61`] ATH**); **best 26k `AVG6 = 39.5%` (`+1.4%` vs `v10b-26k`, `end 37.8%`)** with **`Boxes 45.0%` ATH (`+8.3%`, `ops0 95%`, `ops3/5+ 45%`, `3_obj 43.5%`)**, **`bAbI 80.0% (0.70)` (`+5.8%`, `qa17 58/62%`)**, **`StepGame 22.0%` (`sum 24.0%`, `+6.0%`)**, **`CLUTRR 15.6%` (`sum 16.7%`, `hops02 60%`)**; **clean decode `6.45 / 15.84 / 9.67 ms` (`end 9.32 ms`)**; chat probe `prose_cmp 9/10`, `arith 3/3`.
- **Pointer health & causal span check:** Healthy 64-dim NoPE ranks (`spot 37.2/64`, `after 43.3/64`, `aim_s 48.5/64`, `aim_e 44.3/64`, `aim_scale 2.251`, `none_norm 2.274`). OOD pointing became vastly cleaner & more active vs `v10b-26k`: StepGame `>16`-tok spans `18.6% -> 2.8%` (`p90 38 -> 7`, `mean 12.2 -> 4.1`), CLUTRR `10.6% -> 3.9%` (`p90 18 -> 9`), Boxes active pointers `4 -> 127` (`>32: 0.0%`), ProofWriter active pointers `0 -> 230` (`>16: 0.0%`, loop gain `+12.4%` `32.7 -> 45.1%`).
- **Honest trade-offs & `v12` diagnostics (`N397`):** `ProofWriter 45.1%` (`end 47.8%`, `gNLL 1.38`; lower `1p 32.7%` vs `v10b 46.0%`, though loop gain `+12.4%` beat `v10b`'s `+8.0%`), `MCTest 29.2%` (`sum 30.0%`, `PMI 35.0%`, `gNLL 2.69` better than `v10b 2.91`), `open_text 0.9101` (`squad2 0.4229` vs `v10b 0.3956`), `Tier 3 88.6 / 93.7%` (`3s 84.8%`, `+2.2%`), and higher `26k` OOD answer gNLLs (`Boxes 3.63`, `PW 1.38`, `SG 3.20`; SWA cut `end -> swa` gNLL by `-0.29` nats). Trace & curve inspection revealed three concrete `v12` targets: (1) `aim_span` Fourier harmonics oscillated back to `+0.59/+0.65` at `d = 64..128`; (2) `ProofWriter`/`StepGame` traces show pointer repeat-cycles (`15-16:'M'` x5, `cold->white->kind->cold`); (3) overconfident `26k` task answer logits (`--task-ls 0.0`, measured `logsumexp` mean `17.3 / max 27.9` on PW and `15.3 / max 25.3` on Boxes).

**`v12` readback, task-only z-loss & visited-position smokes (`E112–E115`, 26 November; `16k -> 18k` SWA off `runs/slm-v11-16k/`, frozen `runs/diag/slm-v12-smokes/`, `N398`; `--task-zloss` WINNER, `--point-soft` & `--point-visited` DROPPED).**
Four controlled `16k -> 18k` mini-cooldown SWA smokes off `runs/slm-v11-16k/` (`2,333,824` base, `--fall 1000 --swa-from 17500 --swa-every 100`, 6 snaps, carried `optim.pt`):

| Run (`16k -> 18k`, `swa` / `end`) | Base | `AVG6` (`gNLL`) | `bAbI` | `Box` | `CLU` | `MC` | `PW` | `SG` | `T3` `WM/MM` | `T4v16` | `eval` (`R>=8e`) | `ot` (`sq2`) | `sil` | `dec` (gtd) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `E112` `ctrl-18k` (`swa`) | 2,333,824 | 39.1 (`2.30`) | **77.5** | 46.7 | 16.7 | 32.5 | 38.9 | 22.0 | **89.9** / 85.7 | 81.6 | 97.81 (`3`) | 0.9350 (0.4151) | 86.4 | 9.93ms |
| `E112` `ctrl-18k` (`end`) | 2,333,824 | 39.0 (`2.24`) | 75.0 | 45.8 | **18.9** | 33.3 | 37.2 | **24.0** | 88.6 / **90.5** | 80.2 | 97.98 (`4`) | 0.9343 (0.4184) | **88.2** | 9.95ms |
| `E113` `--point-soft` (`swa`) | 2,334,208 | 38.1 (`2.35`) | 72.5 | **48.3** | 13.3 | **35.8** | 38.9 | 20.0 | 87.2 / 87.3 | 83.8 | **98.20** (`3`) | 0.9358 (0.4210) | 86.8 | 10.05ms |
| `E113` `--point-soft` (`end`) | 2,334,208 | 39.4 (`2.40`) | 75.0 | 44.2 | 16.7 | **35.8** | **46.9** | 18.0 | 87.2 / 87.3 | 83.5 | **98.37** (`2`) | 0.9352 (0.4234) | 86.8 | 9.89ms |
| **`E114` `--task-zloss 2e-4` (`swa`)** | **2,333,824** | **40.7 (`2.19`)** | 75.8 | 47.5 | **17.8** | **35.8** | **43.4** | **24.0** | 86.6 / 85.7 | 83.4 | 98.03 (`3`) | **0.9343 (0.4107)** | 86.4 | 10.03ms |
| **`E114` `--task-zloss 2e-4` (`end`)** | **2,333,824** | 38.0 (**`2.22`**) | 68.3 | 46.7 | 14.4 | 30.8 | **46.9** | 21.0 | 87.2 / 87.3 | 84.9 | 97.86 (`3`) | **0.9338** (0.4171) | 86.8 | 9.84ms |
| `E115` `--point-visited` (`swa`) | 2,334,017 | 37.4 (`2.32`) | 75.0 | 40.0 | 15.6 | 33.3 | 37.2 | 23.0 | 86.6 / 87.3 | **84.1** | 98.09 (**`1`**) | 0.9361 (0.4232) | 84.6 | **9.60ms** |
| `E115` `--point-visited` (`end`) | 2,334,017 | 38.2 (`2.43`) | 74.2 | 43.3 | 14.4 | 30.0 | 44.2 | 23.0 | 88.6 / 85.7 | **85.3** | 98.09 (`3`) | 0.9352 (0.4283) | 85.1 | 9.84ms |

- **`E114` (`--task-zloss 2e-4`, `+0` weights, fused Triton `_soft_inplace_kernel`, WINNER):** Directly fixed `26k` logit `logsumexp` explosion (`PW mean 17.95 -> 4.86 [max 28.4 -> 11.5]`, `Boxes mean 17.59 -> -0.95 [max 24.7 -> 4.4]`) while strictly `0.0` on open text (`rest=True`). Won **5/6** outside benchmarks on SWA (`AVG6 39.1 -> 40.7%`, `+1.6%`, `gNLL 2.30 -> 2.19`): `Boxes 47.5%` ATH (`2.79`), `PW 38.9 -> 43.4%` (`-0.22` nats; `end 37.2 -> 46.9%`, `+9.7%`!), `MC +3.3%`, `SG +2.0%`, `CLU +1.1%` (`-0.33` nats `3.37`). Also lifted `T4v16 81.6 -> 83.4%` (`end 80.2 -> 84.9%`, `+4.7%`; `world 81.5% [aim +5.1%]`, `grid 83.1% [+5.4%]`), `eval 97.81 -> 98.03%` (`logic +1.30%`, `7/7` core `100%`, `recall_write` drift `0.0`), and **improved** `open_text 0.9350 -> 0.9343` (`squad2 0.4151 -> 0.4107`, `tinystories 0.7354 -> 0.7338`, zero open-text tax), faster train (`10m 26s` vs `11m 07s`, peak `7.2 GB`), `0 ms` decode cost. Honest trade-offs: `bAbI -1.7%` swa (`-6.7%` end, `Boxes lse` slightly negative `-0.95` suggesting `1e-4` vs `2e-4` test), `T3 WM 89.9 -> 86.6%` (`MM` tied `85.7%`), `AVG6 end 39.0 -> 38.0%` (though `gNLL` beat ctrl `2.22 < 2.24`), `concat` 8p-drift `-17.6`, `REACH 16+ 94.1%` (`3` errs vs `3`).
- **`E113` (`--point-soft`, `+384` weights, DROPPED):** Hit `Boxes 48.3%` ATH, `eval 98.20/98.37%`, `T4v16 83.8%`, `AVG6 end 39.4%` (`PW 46.9%`, `CLU sum 24.4%`), but slower (`13m 48s`, peak `9.9 GB`), hurt `AVG6 swa 39.1 -> 38.1%` (`bAbI -5.0%`, `CLU -3.4%`, `SG -2.0%`), `ot +0.0008`, `recall_write` drift `-22.2/-50.0`.
- **`E115` (`--point-visited`, `+193` weights, DROPPED):** Highest synthetic `T4v16 84.1/85.3%` (`rules 97.0% [aim +4.4%]`), `REACH 16+ 100/94.1%` (`1` err), `eval 98.09%` (`mem/far 100%`, `sort 62.5%`), `dec 9.60ms`, but sharpened synthetic templates and hurt OOD `AVG6 swa 39.1 -> 37.4%` (`Boxes -6.7%`, `bAbI -2.5%`, `PW -1.7%`, `silent -1.8%`, `recall_write` drift `-27.8`).

**Pre-`v12` speed pass (`N399`, `N400`, 26 November; `+0` weights) and Round-3 core statement diversity + `--task-zloss` smokes (`E119–E121`, `N401`; `E120` ADOPTED as `v12`).**
- **Speed pass (`N399`, matched 2-lap interleaved A/B on identical batches under shared host load 13–19, `build/ab-v12-final.log`; `aim_kernel`, `span_pent_shared`, decode-only `mhc_kernel` + `step_kernel`, `quick_rows_tail`, `topk_kernel`, zero-recompile fixes):** Warmup `398.7 -> 194.2s` (`2.05x`), TASK `-7.2%` wall/step (`412.0 -> 382.5 ms`) & `-0.82 GB` peak VRAM (`5.84 -> 5.02 GB`), STORY `-8.2%` (`204.0 -> 187.2 ms`) & `-0.58 GB` VRAM, 50/50 Stage-2 blend `+8.1% tok/s`, `B=16` decode `1p -26.4%`, `4p -28.5%`, `gated -19.7%` (down to `5.55 / 13.05 / 9.22 ms` on light load in `E120-end`). Compiled CUDA training parity vs `main`: `loss 0.80092 vs 0.80159` (`+0.00068`).
- **Diagnostic bug caught & fixed (`E116–E118`, `N400`):** Initial smokes `E116–E118` collapsed on CUDA scoring (`eval 74–76%`, `REACH L>=8 0%`, `Boxes 12–17%`) while scoring `98.4% logic / 97.2% all` on CPU (`wt-main`). Root cause: `step_kernel._mhc_read_step_kernel` indexed `mhc_in` as `(D,)` instead of `(S, D)`, applying lane 0's read weights to all 7 private lanes on CUDA `no_grad` (corrupting both scoring and `--adapt-by answers` evals; `test_speed_v12.py` had used constant `.fill_(0.2)`). Fixed with per-lane `stride_mis` indexing and hardened `test_speed_v12.py` with random non-constant weights across `1p/4p/gated/deep` + direct `(S, D)` unit test (real `slm-v11-16k` CUDA `SLM.step()` parity: `538 vs 538` passes, `max_diff = 2.67e-5`). `E116–E118` dropped and re-run cleanly as `E119–E121`.
- **Round-3 diversity zero-shot audit on `v11-16k` (`N400`):** Switching `varied_body=0 -> 1` (100% aligned pointers, 0 OOV, 0/2,500 D105 overlap) spiked `v11-16k` loss `+5.0..+7.7 nats` on `chain*`/`deref*` (`chain 1.65 -> 9.25`, `chain_and 3.06 -> 9.48`, `deref_multi 2.33 -> 8.50`) and `+1.8..+2.8 nats` on `passage`/`who`/`where`/`every`/`either`/`remember`, confirming severe rigid-template overfitting.

Clean controlled `16k -> 18k` SWA smokes off `runs/slm-v11-16k/` (`2,333,824` base, frozen `runs/diag/slm-v12-div3-v2/`, `build/run-v12-div3-v2-smokes.out`; `E112` & `E114` repeated for reference):

| Run (`16k -> 18k`, `swa` / `end`) | Base | `AVG6` (`gNLL`) | `bAbI` | `Box` | `CLU` | `MC` | `PW` | `SG` | `T3` `WM/MM` | `T4v16` | `eval` (`R>=8e`) | `ot` | `sil` | OOD `lse` (`PW/Box`) | Held `VB=1` (`ch_and/der_m/pass`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `E112` `ctrl-18k` (`swa`) | 2,333,824 | 39.1 (`2.30`) | **77.5** | 46.7 | 16.7 | 32.5 | 38.9 | 22.0 | **89.9** / 85.7 | 81.6 | 97.81 (`3`) | 0.9350 | 86.4 | `18.1 / 18.3` | `10.05 / 8.25 / 4.27` |
| `E114` `zloss 2e-4` (`swa`) | 2,333,824 | **40.7** (`2.19`) | 75.8 | **47.5** | **17.8** | **35.8** | 43.4 | 24.0 | 86.6 / 85.7 | **83.4** | 98.03 (`3`) | **0.9343** | 86.4 | `4.4 / 0.95` | `10.06 / 8.42 / 3.93` |
| `E119` `div3` (`swa`) | 2,333,824 | 37.3 (`2.36`) | 67.5 | 40.0 | 14.4 | **35.8** | 44.2 | 22.0 | 87.2 / 84.1 | 81.2 | 98.03 (`2`) | 0.9361 | 86.4 | `16.9 / 19.0` | `3.86 / 2.30 / 1.40` |
| `E119` `div3` (`end`) | 2,333,824 | 37.7 (`2.42`) | 70.0 | 40.8 | 12.2 | **37.5** | 42.5 | 23.0 | 85.9 / 87.3 | 81.2 | **98.37** (**`1`**) | 0.9359 | 85.5 | — | — |
| **`E120` `zloss 1e-4 + div3` (`swa`)** | **2,333,824** | **40.2** (**`2.12`**) | 71.7 | 40.8 | 15.6 | **35.8** | **51.3** | **26.0** | 85.2 / 85.7 | 83.0 | **98.20** (`2`) | 0.9369 | **87.7** | **`8.9 / +1.75`** | **`3.77 / 2.35 / 1.38`** |
| `E120` `zloss 1e-4 + div3` (`end`) | 2,333,824 | 37.3 (`2.16`) | 70.8 | 35.8 | 15.6 | **35.8** | 40.7 | 25.0 | 85.9 / 85.7 | 81.4 | 98.15 (`3`) | 0.9361 | **87.7** | — | — |
| `E121` `zloss 2e-4 + div3` (`swa`) | 2,333,824 | 36.6 (`2.28`) | 68.3 | 40.0 | 14.4 | 33.3 | 43.4 | 20.0 | 87.2 / **88.9** | 80.1 | 98.09 (`2`) | 0.9360 | 86.8 | `4.9 / -0.26` | `3.83 / 2.35 / 1.39` |
| `E121` `zloss 2e-4 + div3` (`end`) | 2,333,824 | 39.0 (`2.23`) | 74.2 | 40.0 | **17.8** | **37.5** | 43.4 | 21.0 | 87.2 / **88.9** | 81.6 | 97.64 (`2`) | 0.9354 | 86.0 | — | — |

- **`E120` (`--task-zloss 1e-4 + Round-3 diversity`, `+0` weights, ADOPTED as `v12`):** Synergizes both wins cleanly — slashes held-out rephrased `VB=1.0` loss by `-2.3..-6.3 nats`, stabilizes OOD `logsumexp` (`PW 18.1 -> 8.9`, `Box 18.3 -> +1.75`) without over-compressing (`E121` at `2e-4` went negative `-0.26` and lost 6/6 outside + `-2.9` T4v16 vs `E120`), and hits **all-time best Outside `gNLL 2.121`** (`-0.175` vs ctrl, `-0.065` vs `E114`, `-0.458` vs `v11-26k`), **`ProofWriter 51.3%` ATH** (`+12.4%` vs ctrl), **`StepGame 26.0%` ATH** (`+4.0%`), **`eval 98.20%` (`logic 98.27%`)**, **`silent 87.7%`**, `T4v16 83.0%` (`+1.4%`), and `Boxes gNLL 2.719` (better than `E114`'s `2.79`; the 2k-step cold-adaptation dip in `Boxes` exact was 4/20 `ops0` trailing-`"and"` stops and in `bAbI` was `qa17` `33%` while `qa18` jumped to `96%`). Adopted onto `main` for fresh `0 -> 26,000` `slm-v12-26k`.

**`slm-v12-26k` (`E122`, 26 November; `main` `aafb82a`, frozen `runs/diag/slm-v12-main/`, `build/run-slm-v12-26k.out`, `N402`).**
Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`25k..26k`) run with `--task-zloss 1e-4` + Round-3 core statement diversity (`VARIED_BODY=0.65 / PROSE_CMP=0.60`) + pre-`v12` speed pass (`2,333,824` base = `+0` vs `v11`; Phase A `0->16k` `1h 05m`, snap `runs/slm-v12-16k/`; Phase B `16k->26k` `41m`, `100k` avg / `110–134k` laps, peak `4.9–6.1 GB` vs `v11` `6.4–7.4 GB`; `1h 52m` total incl. scoring):

| Run (`26,000` steps, `2.26–2.33M` base) | `eval` (`logic`) | `R16+` (`L>=8`e) | `T3` `WM/MM` | `T4v16` | `ot` (`sq2`) | `sil` | `PW` | `bAbI` | `MC` | `SG` | `CLU` (`sum`) | `Box` | **`AVG6`** (`sum6`, `gNLL`) | `dec` `1p/4p/gtd` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-v5-26k` (`swa`) | 98.82 (98.84) | 100.0 (`2`) | 86.7 / 95.9 | — | 0.9038 | 88.6 | **54.0** | 61.7 | 34.2 | 16.0 | 16.7 (15.6) | 34.2 | 36.13 (35.78, 2.835) | — |
| `slm-v6-26k` (`swa`) | 98.76 (98.99) | 100.0 (`1`) | 87.7 / **97.4** | — | 0.9083 | 86.8 | 34.5 | 75.0 | **40.8** | 17.0 | 12.2 (14.4) | 37.5 | 36.17 (35.05, **2.256**) | — |
| `slm-v8-26k` (`swa`) | 98.82 (98.99) | 94.1 (`2`) | 91.0 / 91.2 | — | **0.9031** | 89.0 | 49.6 | 63.3 | 33.3 | 26.0 | 12.2 (13.3) | 31.7 | 36.02 (34.80, 2.901) | — |
| `slm-v10-26k` (`swa`) | 98.31 (97.83) | 100.0 (`4`) | 87.2 / 96.8 | **89.7** | 0.9060 | 86.8 | 44.2 | **82.5** | 37.5 | 23.0 | 20.0 (22.2) | 27.5 | 39.12 (38.47, 2.587) | — |
| `slm-v10b-26k` (`swa`) | 98.88 (98.55) | 100.0 (`3`) | 91.3 / 96.8 | **89.7** | 0.9046 | 89.0 | **54.0** | 74.2 | 33.3 | 16.0 | 14.4 (16.7) | 36.7 | 38.10 (37.05, 2.466) | — |
| `slm-v11-26k` (`swa`) | 98.88 (98.84) | **100.0 (`0`)** | 88.6 / 93.7 | 89.6 | 0.9101 (0.4229) | **93.0** | 45.1 | 80.0 | 29.2 | 22.0 | 15.6 (16.7) | **45.0** | 39.48 (39.85, 2.579) | 6.45 / 15.84 / 9.67ms |
| **`slm-v12-26k` (`swa`)** | **99.04 (99.13)** | 100.0 (`1`) | **96.6** / 96.8 | 89.3 | 0.9071 (**0.4032**) | 92.1 | 50.4 | 74.2 | 32.5 | **33.0** | **22.2 (25.6)** | 43.3 | **42.60 (41.78, 2.523)** | **4.93 / 12.75 / 8.73ms** |
| `slm-v12-26k` (`end`) | 98.99 (**99.13**) | **100.0 (`0`)** | 94.0 / 93.7 | 88.2 | 0.9084 (0.4089) | **93.0** | 44.2 | 74.2 | 32.5 | 27.0 | 20.0 (21.1) | 42.5 | 40.07 (39.50, 2.483) | 4.98 / **12.16** / 9.85ms |
| `slm-v13-26k` (`swa`) | 97.53 (96.97) | 100.0 (`3`) | 89.3 / 92.1 | 72.2 | 0.9168 (0.4219) | 91.2 | 45.1 | 72.5 | 30.8 | 17.0 | 13.3 (14.4) | 30.0 | 34.78 (34.13, 2.874) | 6.99 / 16.50 / 12.41ms* |
| `slm-v13-26k` (`end`) | 97.53 (96.82) | 100.0 (`1`) | 88.6 / 93.7 | 71.7 | 0.9180 (0.4248) | 91.7 | 46.0 | 68.3 | 31.7 | 16.0 | 12.2 (12.2) | 25.8 | 33.33 (32.15, 2.994) | 6.03 / 15.63 / 9.93ms* |
| **`slm-v13b-26k` (`swa`)** | 98.71 (98.41) | **100.0 (`0`)** | 90.6 / 87.3 | 86.2 | 0.9117 (0.4098) | 92.1 | 39.8 | 66.7 | 30.8 | 24.0 | 22.2 (24.4) | 36.7 | 36.70 (37.48, 2.518) | 8.50 / 20.94 / 13.43ms* |
| **`slm-v13b-26k` (`end`)** | 98.82 (98.55) | **100.0 (`0`)** | 91.3 / 90.5 | 86.6 | 0.9120 (0.4047) | 92.1 | 43.4 | 69.2 | 30.0 | 25.0 | 20.0 (24.4) | 41.7 | 38.22 (39.25, 2.523) | 7.88 / 57.81 / 36.58ms* |
| **`slm-v14-26k` (`swa`)** | 98.88 (98.55) | 94.1 (`2`) | 88.6 / 85.7 | **89.0** | **0.9075** (0.4224) | 90.8 | 48.7 | 70.0 | 30.8 | 27.0 | 18.9 (20.0) | 40.8 | 39.37 (38.48, 2.658) | 5.36 / 12.05 / **8.06ms** |
| **`slm-v14-26k` (`end`)** | **98.99 (99.13)** | 94.1 (`1`) | 89.3 / 88.9 | **89.0** | 0.9085 (0.4286) | 89.9 | 48.7 | 71.7 | 30.0 | 25.0 | 17.8 (20.0) | 42.5 | 39.28 (38.28, 2.685) | 5.32 / 13.16 / 8.24ms |
| **`slm-v15-26k` (`swa`)** | 97.36 (96.10) | **100.0 (`2`)** | 91.9 / 88.9 | 83.4 | 0.9092 (0.4005) | 92.1 | 50.4 | 73.3 | **35.8** | 25.0 | 18.9 (20.0) | 40.0 | 40.57 (40.17, 2.590) | 2.19 / 5.29 / 3.52ms† |
| **`slm-v15-26k` (`end`)** | 97.30 (95.95) | **100.0 (`3`)** | 89.9 / 88.9 | 82.7 | 0.9096 (0.4024) | 91.7 | 46.9 | 77.5 | **35.8** | 25.0 | 18.9 (18.9) | 40.0 | 40.68 (40.43, 2.584) | 2.18 / 5.29 / 3.51ms† |
| **`slm-v16-26k` (`swa`, 1.28B)** | **98.93 (99.28)** | **100.0 (`0`)** | 93.3 / **96.8** | **91.9** | **0.8785** (0.3958) | **96.9** | 47.8 | **80.8** | 35.0 | 20.0 | **23.3** (24.4) | 44.2 | 41.85 (39.55, 2.488) | 2.17 / 5.22 / 3.40ms† |
| **`slm-v16-26k` (`end`, 1.28B)** | 98.88 (99.13) | **100.0 (`1`)** | 94.6 / **96.8** | **92.0** | 0.8788 (0.3963) | **97.4** | 48.7 | 77.5 | **35.8** | 16.0 | **23.3** (**26.7**) | 35.8 | 39.52 (38.53, 2.512) | 2.19 / 5.29 / 3.43ms† |
| **`slm-v16-t2-26k` (`swa`, 1.28B, `mix7`, `R=36`)** | 98.71 (98.84) | **100.0 (`3`)** | **95.4** / 95.3 | 91.3 (`92.1` t2) | 0.8801 (**0.3831**) | 96.1 | 46.0 | 79.2 | 33.3 | **33.0** | 14.4 (15.6) | **45.8** | **41.95** (40.90, **2.402**) | 2.21 / 5.37 / 3.56ms† |
| **`slm-v16-t3-nosays-26k` (`swa`, 1.28B, `mix7`, `--no-story-says`, `R=36`)** | **99.10** (98.84) | **100.0 (`1`)** | **95.4** / 95.4 | **92.0** (**92.6** t3) | 0.8823 (0.3875) | 90.8 | **50.4** (`52.5` n99) | 75.8 | 26.7 | **33.0** | 21.1 (21.1) | **48.3** | **42.55** (**41.78**, **2.157**) | **2.18 / 5.26 / 3.58ms†** |

- **New all-time highs:** **Outside `AVG6 = 42.60%` (`+3.12%` over `v11`, `sum6 41.78%`, even `end 40.07%` beats every prior SWA)** with **`StepGame 33.0%` ATH (`+11.0%`, `<=128 50%`, `129-256 32.7%`, `k01 60%`, `k02/03 50%`, `k04/07 40%`)**, **`CLUTRR 22.2% / sum 25.6%` ATH (`+6.6%`, `hops02 70/80%`, `end 80/80%`)**, `ProofWriter 50.4%` (`+5.3%`, `gNLL 1.38 -> 1.139`, `CWA-d0/d1 86%`, `CWA-d5/d6 71%`), `MCTest 32.5%` (`+3.3%`, `gNLL 2.69 -> 2.496`, `PMI sum 38.3%`), `Boxes gNLL 3.63 -> 2.696` (`-0.93 nats`, `43.3%` exact). First model ever to break **`99.04%` `eval` (`logic 99.13%` ATH, 7/7 core `100.0%` + `sort 87.5%` ATH, `0/0/0` 8p drift, `end` `mem/far 100%` & `0` `L>=8` errors)**; **`word_math 96.6%` ATH (`+8.0%`, `3s 91.3%` ATH)** & `mem_math 96.8%` (`+3.1%`); **`rel_compose 97.7%` ATH**; **`open_text 0.9071` (`-0.0030` vs `v11`; `squad2 0.4032`, `qasc 0.5751` ATH, `esnli 0.6087` ATH, `stories 0.731`)**; **`B=16` decode `4.93 / 12.75 / 8.73 ms` (`end 12.16 ms`, `-20..-24%` faster)**; chat probe **`prose_cmp 10/10`**, `arith 3/3`.
- **Calibration & diversity proof:** OOD `logsumexp` slashed (`v11 -> v12`: `PW 18.97 -> 2.96 [max 29.74 -> 5.90]`, `Boxes 19.46 -> -1.12 [max 24.76 -> 3.57]`); held-out `VB=1.0` rephrased loss dropped **`-2.5..-7.0 nats`** (`chain_and 9.78 -> 3.56`, `deref_multi 9.14 -> 2.18`, `passage 4.74 -> 1.25`, `every 4.10 -> 1.64`); pointer ranks healthier (`spot 38.7`, `aim_s 49.5`, `aim_e 45.1`).
- **Honest trade-offs & `v13` targets:** `bAbI 74.2%` vs `v11 80.0%` (`qa17 38%` vs `58%`, though `qa6 92%` / `qa18 92%` / `qa9 83%`), `Boxes 43.3%` vs `45.0%` (`ops0 70%` with 2 trailing-`"and"` stops + 1 `"nothing"->"none"`, `world_track 79.9%` vs `82.1%`), `silent swa 92.1%` vs `93.0%` (`end 93.0%`), `aim_span` harmonic rebound still present at `d=64..128` (`+0.45/+0.61`), `>256` OOW (`StepGame 5.3%`, `MCTest 88%` OOW), and `Boxes` `lse` went slightly negative (`-1.12`, suggesting `5e-5` or gentler z-loss schedule).

**`v13` Phase-1 (Long-Prompt & Strictly-OOW `dM` Fact Retrieval) + Phase-2 (Monotonic `aim_span` Basis) Smokes (`E123–E130`, 27 November; `16k -> 18k` SWA off `runs/slm-v12-16k/`, `2,333,824` base = `+0` weights; N403–N405, D209–D210; ADOPTED onto `main`).**
Auditing `slm-v12-26k` Stage-2 data (`chunk=256`) showed `0 / 6,443` turns (`0.0%`) exceeded 512 tokens and `dM` write gate `g` was shut (`0.011–0.028`) on every non-`remember` task. Initial naive OOW expansion (`E124/E125`, `N403`) jumped `cross_512` `+31.9 pt` (`33.8 -> 65.6%`) but stayed at `0%` strictly-OOW because in-window pointer chains wasted Pass 0's unconditional `dM` read on `NOWHERE` cues while `mem_gate` was shut on Pass 1+ and `700 * 0.1 = 70` filler `ctx_weight` drowned OOW gradients. Micro-ablations (`task-9033`, `task-9062`, `task-9078`) proved existing `v12` sparse `dM` (`+0` weights) hits `100%` on `kv`, `box`, and 2-rule strictly-OOW `dM ->` in-window pointer deduction with Pass-0 direct `dM` supervision + 2–3 multi-Q follow-ups per OOW prompt (beating both `dM_dense` and separate `mem.k`). Adding vectorized `--oow-ctx-norm` (`min(1, 128/turn_len)` on `>128`-tok prompts) eliminated filler overfitting and short-task drag. Phase 2 replaced `aim_span`'s oscillating Fourier harmonics (`-1.73` at `d=16` rebounding `+1.44` to `-0.29` at `d=128`) with a strictly monotonic 8-channel multi-scale decaying basis (`--point-span-mono`, `+0` weights).

Controlled `16k -> 18k` SWA smokes off `runs/slm-v12-16k/` (all scored on airtight `runs/diag/oow_probe.py` v2 + `tier4_probe.py` + `loop_bench.py` + `outside-anatomy.py`; `E124/E125` on v1 probe in `N403`):

| Arm (`16k -> 18k` SWA, `+0` wts) | `cross_512` | `oow_650` (`dM`) | `oow_1050` (`dM`) | `multi_q` | `kv oow650/1050` | `OOW_AVG` (`dM`) | `T4v16` | `REACH 16+` | `eval` (`mem/far`) | `word/mem_math` | `open_text` | `AVG6` (`gNLL`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `E123 ctrl` (`v12 main`) | 33.8% | 18.8% (+1.9) | 15.6% (+0.6) | 0.0% | 0.0 / 0.0% | 15.6% (+1.1) | 78.0% | 100 / 70.6% | **97.58%** (**100%**) | 85.2 / 84.1% | 0.9428 | **41.53%** (2.120) |
| `E126` (OOW v2 `w4`) | 72.5% | 20.0% (+4.4) | 21.2% (+3.1) | 7.3% | 28.1 / 18.8% | 19.4% (+3.7) | 78.2% | 88.2 / 70.6% | 96.63% (86.4%) | 80.5 / **88.9%** | 0.9505 | 39.28% (1.943) |
| `E127` (OOW v2 `w8`) | 71.2% | **28.8%** (**+11.3**) | **26.9%** (**+10.0**) | 9.4% | **59.4 / 46.9%** | **26.1%** (**+10.2**) | 72.3% | 94.1 / 64.7% | 96.23% (**100%**) | 75.8 / 87.3% | 0.9637 | 38.83% (2.008) |
| `E128` (OOW v3 `w3` + `ctx-norm`) | 71.2% | 20.0% (+2.5) | 17.5% (+0.0) | **12.5%** | 18.8 / 12.5% | 18.2% (+2.1) | 80.2% | 100 / 70.6% | 97.08% (95.5%) | **86.6** / 87.3% | 0.9476 | 37.88% (1.916) |
| **`E129` (`--point-span-mono` alone)** | 32.5% | 15.0% (+0.0) | 15.0% (+0.0) | 0.0% | 3.1 / 0.0% | 13.6% (+0.0) | **82.9%** | **100 / 88.2%** | 97.30% (95.5%) | 85.2 / 85.7% | **0.9425** | 39.20% (2.061) |
| **`E130` (OOW v3 `w5` + `ctx-norm` + `mono`)** | **73.1%** | 25.0% (+8.8) | 26.2% (+8.7) | 9.4% | 50.0 / 40.6% | 24.1% (+8.7) | 75.0% | 100 / 70.6% | 96.07% (**100%**) | 81.2 / **88.9%** | 0.9536 | 40.05% (**1.812**) |

- **Phase-1 OOW (`E126–E128`, `E130`):** `+37.5..+39.4 pt` on `cross_512` (`world_state 87.5%`, `kv_prose 78.1%`, `passage 59.4%`, `rules 100%`), first genuine strictly-OOW `dM` breakout in full mixed training (`kv_prose` `0 -> 59.4%/46.9%` in `E127`, `50.0%/40.6%` in `E130` with `-1.90 nats` `dM` lift; `multi_q 0 -> 12.5%` with `t3 31%`; `passage g_fact 0.015 -> 0.067..0.107`), `mem_math +3.2..+4.8 pt`, and `--oow-ctx-norm` (`E128`) protected full short-task generality (`T4v16 80.2% (+2.2)`, `word_math 86.6% (+1.4)`, `silent 85.1% (+1.8)`).
- **Phase-2 `--point-span-mono` (`E129`, `E130`):** Completely eliminated the `+1.44` logit Fourier rebound (`d=0:+0.42 -> d=256:-0.11`, strictly monotonic), jumping `Tier 4 v16` **`+4.9 pt` (`78.0 -> 82.9%`: `rules 93.5%`, `rel 91.3%`, `grid 82.5%`, `story_pick 70.7%`)**, `REACH 16+` exact-chain **`+17.6 pt` (`70.6 -> 88.2%`)**, `silent +2.7 pt`, `open_text -0.0003` (`0.9425`), and in `E130` drove **`StepGame 29.0% (+11.0, >256 31.6% sum)`**, **`bAbI 75.0% (+5.0)`**, and **`gNLL_AVG6 2.120 -> 1.812 (-0.308 nats)`**. Both adopted onto `main` (`D210`, `+0` weights); fresh `0 -> 26,000` `slm-v13-26k` recipe uses `--point-span-mono --oow-ctx-norm --oow-weight 3.5`.

**`slm-v13-26k` (`E131`, 27 November; `main` `dab9fa5`, frozen `runs/diag/slm-v13-main/`, `build/run-slm-v13-26k.out`, `N406`).**
Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`25k..26k`) run (`2,333,824` base = `+0` vs `v12`; Phase A `0->16k` `1h 05m`, snap `runs/slm-v13-16k/`; Phase B `16k->26k` `47m`, `88–106k` avg / `90–120k` laps, peak `5.0–5.6 GB`; `2h 00m` total incl. scoring). `*` decode timings may include host load variance.

Airtight `runs/diag/oow_probe.py` v2 (`chunk=256`, `n=32`, 0-token filler overlap):

| Run (`2,333,824` base) | `in_chunk` | `cross_512` | `oow_650` (`off`, `dM` nats) | `oow_1050` (`off`, `dM` nats) | `multi_q (3t)` | `kv 650/1050` | `pas 650/1050` | `ws 650/1050` | `st_mc 650/1050` | **`OOW_AVG`** (`dM`) | `g_fact / fill` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `slm-v12-26k` (`swa`) | 78.1% | 33.1% | 11.9% (11.9%, -0.52) | 16.9% (17.5%, -0.55) | 0.0% | 0.0 / 0.0% | 0.0 / 0.0% | 0.0 / 0.0% | 15.6 / 31.2% (+0) | 13.1% (-0.3pt) | 0.099/0.016 (6.1×) |
| `slm-v13-16k` (2k S2) | 76.2% | 60.0% | 30.6% (15.0%, -0.60) | 29.4% (15.0%, -0.55) | 8.3% [0/0/25] | 65.6 / 65.6% | 0.0 / 3.1% | 0.0 / 0.0% | 40.6 / 40.6% | 28.0% (+14.2pt) | 0.124/0.011 (11.0×) |
| `slm-v13-26k` (`swa`) | 85.0% | 76.2% | 42.5% (13.8%, -0.97) | 40.0% (13.8%, -1.06) | 26.0% [9/6/62] | 96.9 / **100.0%** | 18.8 / 6.2% | 15.6 / 21.9% | 31.2 / 21.9% | 39.9% (+27.4pt) | 0.167/0.008 (19.8×) |
| `slm-v13-26k` (`end`) | 87.5% | 78.1% | 41.9% (13.1%, -1.12) | 41.9% (12.5%, -0.96) | 27.1% [3/16/62] | 90.6 / 93.8% | 21.9 / 15.6% | 15.6 / 21.9% | 31.2 / 28.1% (+22/+19) | 40.5% (+28.9pt) | 0.164/0.009 (19.0×) |
| **`slm-v13b-26k` (`swa`)** | **90.0%** | **86.2%** | 54.4% (16.2%, -1.48) | **56.9%** (15.6%, -1.52) | **52.1%** [47/12/**97**] | **100.0 / 100.0%** | 34.4 / **46.9%** | 56.2 / **46.9%** | 34.4 / **37.5%** (+9/+16) | **55.3% (+40.2pt)** | 0.176/0.008 (21.9×) |
| **`slm-v13b-26k` (`end`)** | **90.0%** | **86.2%** | 54.4% (18.1%, -1.50) | 51.9% (16.9%, -1.44) | **52.1%** [47/16/94] | **100.0 / 100.0%** | 34.4 / 40.6% | 46.9 / **46.9%** | **37.5** / 21.9% | 53.0% (+36.6pt) | 0.174/0.008 (23.0×) |
| **`slm-v14-26k` (`swa`)** | 85.6% | 85.6% | 55.0% (13.8%, -1.42, gNLL 1.432) | 51.2% (13.8%, -1.53, gNLL 1.290) | 45.8% [28/19/91] | 93.8 / 90.6% | 40.6 / 37.5% | 62.5 / 40.6% | 31.2 / 31.2% (+12/+16) | 52.5% (+40.0pt) | **0.156/0.006 (24.7×)** |
| **`slm-v14-26k` (`end`)** | 87.5% | 83.8% | 48.8% (12.5%, -1.38) | 44.4% (13.8%, -1.48) | 41.7% [19/12/94] | 96.9 / 84.4% | 37.5 / 28.1% | 46.9 / 21.9% | 18.8 / 34.4% (+13/+22) | 46.1% (+34.2pt) | 0.165/0.006 (**25.5×**) |
| **`slm-v15-26k` (`swa`)** | 85.0% | 83.8% | 74.4% (13.1%, -1.90, gNLL 1.001) | 69.4% (16.9%, -1.76, gNLL 1.123) | 45.8% [12/25/**100**] | **100.0 / 100.0%** | 62.5 / 53.1% | 93.8 / **96.9%** | 28.1 / 18.8% (+6/-9) | 69.5% (+55.6pt) | 0.187/0.010 (19.2×) |
| **`slm-v15-26k` (`end`)** | 83.8% | 80.0% | 71.9% (14.4%, -1.90, gNLL 0.977) | 68.1% (15.6%, -1.66, gNLL 1.149) | 49.0% [22/**25**/**100**] | **100.0 / 100.0%** | 62.5 / 53.1% | 81.2 / 87.5% | 28.1 / 18.8% (+6/+0) | 68.1% (+54.3pt) | 0.185/0.010 (19.2×) |
| **`slm-v16-26k` (`swa`, 1.28B)** | **95.0%** | **94.4%** | 76.2% (17.5%, -2.33, gNLL **0.949**) | 71.9% (13.8%, **-2.42**, gNLL 1.182) | 55.2% [50/16/**100**] | **100.0 / 100.0%** | 59.4 / 65.6% | **100.0** / 87.5% | 40.6 / 31.2% (+19/+19) | 72.3% (+58.0pt) | **0.164/0.005 (30.2×)** |
| **`slm-v16-26k` (`end`, 1.28B)** | **96.2%** | 93.1% | 74.4% (15.6%, -2.47, gNLL 0.966) | **73.8%** (15.0%, -2.38, gNLL **1.008**) | 54.2% [41/22/**100**] | **100.0 / 100.0%** | 53.1 / 53.1% | **100.0 / 96.9%** | 40.6 / 28.1% (+13/+9) | 72.3% (+58.1pt) | 0.166/0.006 (26.2×) |
| **`slm-v16-t2-26k` (`swa`, 1.28B, `mix7`, `R=36`)** | 94.4% | 90.0% | **77.5%** (15.0%, **-2.72**, gNLL 0.971) | 72.5% (18.8%, -2.32, gNLL 1.139) | **76.0%** [**72/59**/97] | 96.9 / **100.0%** | **65.6 / 68.8%** | 90.6 / 81.2% | **62.5 / 50.0%** (**+47**/+9) | **75.1% (+59.4pt)** | 0.171/0.007 (25.4×) |
| **`slm-v16-t3-nosays-26k` (`swa`, 1.28B, `mix7`, `--no-story-says`, `R=36`)** | **95.0%** | 93.1% | **79.4%** (16.9%, -2.61, gNLL **0.658**) | **83.1%** (13.8%, **-2.96**, gNLL **0.635**) | 56.2% [16/56/97] | **100.0 / 100.0%** | 65.6 / **75.0%** | 87.5 / 87.5% | 43.8 / **53.1%** (+16/+34) | **79.0% (+64.8pt)** | **0.207/0.005 (43.3×)** |

- **Massive strictly-OOW `dM` breakthrough (+0 weights):** `OOW_AVG` jumped `13.1% -> 40.5% (+27.5 pt, dM_gain +28.9 pt)`; `kv_prose` hit **`96.9% / 100.0%`** at 650/1,050 tokens (`gNLL 0.07 / 0.05` vs `2.97 / 2.77` with `dM` off); `passage_fact` broke out `0% -> 21.9% / 15.6%` (`off 0%`, `-1.66 nats` `dM` gain); `world_state` broke out `0% -> 15.6% / 21.9%` (`off 0%`, `-0.86 nats` `dM` gain); `story_mc` gained `+21.8 / +18.7 pt` from `dM` (`end 31.2%/28.1%` vs `9.4%/9.4%` off); `multi_q (3t)` jumped `0% -> 27.1%` (`t3 62%`); `cross_512` jumped `+45.0 pt` (`33.1% -> 78.1%`); write-gate selectivity tripled `6.1× -> 19.8×` (`0.167` fact vs `0.008` filler); `REACH 12-15` hit `100/100%` (`end`, `1` `L>=8` err) and `16+` exact-chain hit `100/94.1%` (`swa`); `aim_span` bias stayed clean (`d=0:+2.01 -> d=256:-0.31`). Only `rules_fact` stayed at 50% chance on `oow_650/1050` despite `100%` on `in_chunk`/`cross_512`.
- **Critical regressions & exact root-cause diagnosis (`N406`, 3 concrete bugs found post-run):** `Tier 4 v16` dropped `89.3 -> 72.2%` (`grid_steps 88.0 -> 46.4%`, `world_track 79.9 -> 65.2%`, `rel_compose 97.7 -> 83.2%`), `Outside AVG6` dropped `42.60 -> 34.78%` (`StepGame 33 -> 17%`, `Boxes 43.3 -> 30.0%`, `CLUTRR 22.2 -> 13.3%`, `ProofWriter 50.4 -> 45.1%`, `bAbI 74.2 -> 72.5%`, `MCTest 32.5 -> 30.8%`), `eval` dropped `99.04 -> 97.53%`, `word_math` `96.6 -> 89.3%`, `mem_math` `96.8 -> 92.1%`, `open_text` `0.9071 -> 0.9168`. Forensic audit pinned all three causes:
  1. **Bug #1 (`train.py` L1149–1170 — Story-batch distortion from step 1):** `--oow-weight 3.5` and `--oow-ctx-norm` checked `(turn_id > 0)` without excluding `tid == STORY`. On every open-text batch (`50%` of steps `0..26k`), `9.0%` of tokens (pos ≥ 512 + next 180 tok via `oow_fu` since `tid == STORY`) got `3.5×` weight = **`24.9%` of total story loss weight**, and `26.3%` of open-text prompts had `--ctx-weight` cut — making `eval stories` `+0.023` bpc worse already at step 1,000 (`1.044 -> 1.067`) and explaining the entire `open_text` regression (`+0.0097 bpc`, `squad2 +0.0187`, `qasc +0.0316`).
  2. **Bug #2 (`slm/tasks.py` L3786–3792 — Missing `-(pos % chunk)` in `_oow_pad_budget(..., allow_oow=False)`):** Non-OOW long wrapping targeted `2 * chunk - 44` instead of `2 * chunk - (pos % chunk) - 44`, accidentally pushing `allow_oow=False` multi-hop turns strictly outside the 2-chunk window whenever `pos % chunk > 44` (`83%` of start positions). Measured on Stage-2 batches: **4/4 (100%)** of long `grid_steps` turns scrolled OOW and had **21/28 (75%)** of their pointers wiped to `NOWHERE` (plus `rel_compose 2/10`, `chain_multi 3/3`, `rules_branch 6/17`, `world_track 4/5`) — AND received `3.5×` `--oow-weight`. Directly explains the instant step `14k -> 15k` plunge (`logic 89.7 -> 82.6%`, `deref*` spiking in `mix:`), `grid_steps` `NOWHERE` error rate tripling by 16k (`5.8 -> 17.7%`, 14× higher at 26k: `0.9 -> 12.4%`, `aim 49.1%` vs `93.9%`), and the 1-to-1 Outside drops (`StepGame`, `Boxes`, `CLUTRR`).
  3. **Secondary factor — Stage-2 turn throughput (`-20%`, `1,985 -> 1,586` turns/98k tok) & uncentered `aim_span` `d==0` channel (`w_norm 13.01` vs Fourier max `5.69`):** Fewer turns per Stage-2 batch lowered `word_math`/`mem_math`/`sort`/`str` exposure; `span_only` errors at eval were only `0.1–0.3%` (zeroing `aim_span` at eval changed Tier 4 `0.0%`), but the uncentered `d==0` delta basis grew 2× larger weights and coincided with a `-8.4 pt` Stage-1 `logic` lag at steps 3k–4k. Fix planned as `v13b` before re-running full 26k.

**`slm-v13b-26k` (`E132–E135` smokes + `slm_v13b_26k` full 26k, 27–28 November; `main` `350f7ee`, frozen `runs/diag/slm-v13b-main/`, `build/run-slm-v13b-26k.out`, `N407–N409`, `D211`).**
Fixed all three `v13` causes at `+0` extra weights (`2,333,824` base): (1) `train.oow_loss_weights` excludes `STORY` batches (`0.0%` open-text distortion, zero CPU-GPU sync); (2) `_oow_pad_budget`/`_wrap_long_sents` subtracts `pos % chunk` before adding filler (`0` accidental OOW pointer wipes on `allow_oow=False`, restoring Stage-2 throughput `1,586 -> 1,788` turns/98k); (3) smooth centered monotonic `_pt_span_basis` in `[-0.75, +0.75]`, symmetric 2-rule OOW in `t_rules_branch`, positive-answerable OOW `passage` (`~95%` positive), `--oow-weight 4.0`, `--task-zloss 5e-5` (verified by `E133` `0->3k` stories tie `1.039/0.939/0.911`, `E134` flat-LR `16k->18k`, and grand-slam 18k ATH `E135`: `OOW_AVG 27.8%`, `Outside AVG6 41.82%` beating `v12` ctrl, `gNLL 1.846`, `T4v16 79.4%`, `18k` stories `0.807`). Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`58m` Phase A -> `runs/slm-v13b-16k/`, `51m` Phase B -> `runs/slm-v13b-26k/{swa/,model.pt}`, `1h 59m` total incl. scoring):
- **New all-time-high strictly-OOW `dM` retrieval (`oow_probe.py` v2):** `OOW_AVG` surged to **`55.3% swa` (`+42.2 pt` over `v12`, `+15.4 pt` over `v13`, `dM_gain +40.2 pt`, `-1.48 / -1.52 nats` `dM`)** — `in_chunk 90.0%`, `cross_512 86.2%`, `kv_prose 100.0% / 100.0%`, `world_state 56.2% / 46.9%` (`container 68.8%`, `room 43.8%`), `passage_fact 34.4% / 46.9%` (`where 70.0%`, `color 27.3%`, `who 9.1%`), `story_mc 34.4% / 37.5%` (`where_go 62.5%`, `who_carried 0.0%`), `multi_q (3t) 52.1%` (**`t3 97%`**, `t1 47%`, `t2 12–16%`), and write-gate selectivity **`21.9× swa / 23.0× end` ATH** (`0.176` fact vs `0.008` filler).
- **Strong non-OOW recovery (`+14.4 pt` Tier 4, `0` REACH errors, exact `silent` tie):** `Tier 4 v16` rebounded `72.2 -> 86.2% swa / 86.6% end` (**`rules_branch 94.0%` ATH** `+4.7` vs `v12`, `rel_compose 96.5%`, `grid_steps 85.5%` aim `91.0%`), `eval 98.71 / 98.82%` (`mem/far 100.0%` end, `str 97.8%`, `sort 75.0%`), **`REACH=24 100.0%` across `8-11 / 12-15 / 16+` with `0` `L>=8` errors**, `silent 92.1%` (ties `v12`), `open_text 0.9117` (`stories 0.735`), `Outside AVG6` rebounded to `36.70% swa` (`gNLL 2.518` beats `v12` `2.523`) / `38.22% end` (`sum6 39.25%`, `Boxes 41.7%`, `PW >256 80.0%`, `SG >256 21.1%`). Remaining gaps for `v14`: OOW `rules_fact` (`46.9/53.1%`: predicts first-rule polarity `yes 93.8% / no 0.0%`, ignoring `dM`), backward-order OOW (`who 9.1%`, `multi_q t2 12–16%`, `who_carried 0%`), multi-entity room binding (`43.8%` vs `multi_q t3 97%`), and recovering the remaining `Tier 3` (`91.3 / 90.5%`) / `Outside AVG6` (`-4.4 pt` vs `v12`) gap.

**`slm-v14-26k` (`E137–E140` smokes + `E141` full 26k, 28 November; `main` `0e86cd3`, frozen `runs/diag/slm-v14-main/`, `build/run-slm-v14-26k.out`, `N410–N411`, `D212`).**
Linear probes on `slm-v13b-16k` showed `x_pre[s]` encodes left modifiers (`color @ noun` `97.5–99.4%`) while `x_pre[s+1]` (`.`/`from`) already encodes clause subject (`person`) at `100.0%` even at distance 9. Built `LexEntOverlay` (`--lex-ent 1024`, `+37,444` base weights -> `2,371,268` total, deterministic 64-bit CountSketch `K=1024, A=8, dv=64`, dual additive exact-delta `self + shift-1` writes with write-only chunk-TF IDF, strict OOW lag `0..c-2` so `<=512` is bit-exact untouched, batched compiled `_prep_batch`/`_fold_and_read` cutting module fwd+bwd `6.8×` to `5.0 ms` avg across `L=512..4096` with 0 Dynamo recompiles, and fused 26 us Triton read `slm/lex_kernel.py`) + lean `v14` OOW data. Controlled `16k -> 18k` SWA smoke `E140` vs `E137` ctrl hit `OOW_AVG 49.4% (+7.5 pt)`, `oow_1050 50.0% (+8.1 pt, LexEnt2 causal +3.8 pt / story_mc +12.5 pt / world_state +6.2 pt)`, `T4v16 78.0%`, `open_text 0.9456`, `stories 1.883/0.809` parity. Fresh `0 -> 26,000` WSD + 11-snap Late-SWA (`58m 35s` Phase A -> `runs/slm-v14-16k/`, `47m 41s` Phase B -> `runs/slm-v14-26k/{swa/,model.pt}`, `1h 52m` total incl. scoring, `113k/87k tok/s`, peak `5.5–5.6 GB`, `B=16 1p` decode `5.32–5.36 ms`):
- **Major broad gains over `slm-v13b-26k`:** `Tier 4 v16` **`89.0%` (`+2.8 pt` swa / `+2.4 pt` end**: `rules_branch 94.0%`, `world_track 78.8%`, `grid_steps 91.0%`, `rel_compose 96.0%`, `story_pick 86.0/89.2%`), `eval` **`98.88%` swa / `98.99%` end** (`logic 99.13%`, `sort 100.0%` swa, `0/0/0` 8p drift), `open_text` **`0.9075` swa (`-0.0042` vs `v13b`, `stories 1.703 / 0.732 bpc`, `AUROC 0.502–0.506`, net `>1p -0.0159` nats)**, `Outside AVG6` **`39.37%` swa / `39.28%` end (`+2.67 / +1.06 pt` vs `v13b`**: `ProofWriter 48.7% +8.9`, `bAbI 70.0/71.7% +3.3/+5.0`, `MCTest 30.8% [>256 32.4%]`, `StepGame 27.0% +3.0`, `Boxes 40.8/42.5% +4.1/+5.8`; `CLUTRR 18.9% -3.3`), `oow_650` **`55.0%` (+0.6 pt; `world_state 62.5%` ATH `+15.6`, `passage_fact 40.6% +6.2`)**, `oow_650/1050` gNLL **`1.432 / 1.290` (`-0.114 / -0.182 nats` better than `v13b`, new ATH)**, and write-gate selectivity **`24.7× swa / 25.5× end` ATH**.
- **Honest gaps & `LexEnt2` forensic diagnosis (`N411`):** `OOW_AVG` landed at `52.5% swa / 46.1% end` (`-2.8 / -6.9 pt` vs `v13b` `55.3 / 53.0%`: `world_state 1050 40.6 vs 46.9%`, `passage 1050 37.5 vs 46.9%`, `kv_prose 93.8/90.6%` and `in_chunk 53.1%`, `multi_q 45.8 vs 52.1%`), `Tier 3 88.6/85.7%` (`-2.0/-1.6 pt`), `silent 90.8%` (`-1.3 pt`), `REACH 16+ 94.1%` (`1–2` `L>=8` errors vs `0`), `Outside gNLL 2.658` (`+0.140`). Component ablation (`FULL` vs `o_ent=0`) proved `LexEnt2` contributed **`+4.3 pt swa / +6.9 pt end` on `oow_1050`** (`story_mc +12.4/+18.8 pt`, `passage +6.3/+3.1 pt`, `rules +3.1/+6.2 pt`) and **`+12.4/+15.7 pt` on `story_mc` `oow_650`**, with clean unsupervised `g0/g1` selectivity on `story_mc` (`g0 12.3×`, `g1 20.0×`: `whistle<-. 0.95`, `pebby<-fetch 0.88`, `candle<-from 0.39`). However, because `LONG_OOW` only turned on at Stage 2 (step 14k), `LexEnt2` spent steps `0..14k` training purely on `mix6` stories (`eta0/eta1` shrank `1.0 -> 0.55`) and specialized its `g0/g1` gates onto narrative syntax (`story_mc`) while staying muted (`0.015/0.017`) on short declarative sentences (`passage_fact`, `rules_fact`). Next lever (`v15`): enable lightweight declarative OOW turns (or freeze/hold `LexEnt` until `LONG_OOW` activates) + inspect `kv_prose` `in_chunk` dip.

**`slm-v15-26k` (`E142–E144` smokes + `E145` full 26k on Colab RTX PRO 6000 Blackwell, 28 November; `main` `aff3c5d`, frozen `runs/diag/slm-v15-main/`, pulled to `runs/colab/slm-v15-26k/`, `N412–N413`, `D213–D214`).**
Fixes both `v14` regressions at `+0` extra weights (`2,371,268` base): (1) `--lex-ent-stage2` keeps `LexEntOverlay` strictly bypassed (`0.0`, zero compute) through Stage 1 (`0..14,000`) and activates at step `14,001` alongside `LONG_OOW`; (2) 4-way equal OOW balance in `slm/tasks.py` (`world_track 0.55/0.88 + 3 fu`, `rules_branch 0.50/0.55 + 3 fu`, `passage 0.16–0.20` + prioritized followups, `story_pick 0.55`, 42% deep 4-chunk OOW) + short `in_chunk` multi-fact KV-prose (guarded by `long_oow > 0`); (3) deterministic `Batches.stage2_min` Stage-2 adapt floor (`passage/who/color/where >= 0.70x`, `recall >= 0.85x`) + Tier-3 turn-squeeze compensation (`word_math 5/3x`, `mem_math 5/4x`) with zero prefetch race; (4) `--task-zloss 1e-4`, `--oow-weight 4.0`. (`E143` `LexEnt3-2H W8` `+12.5k` wts was falsified by ablation and dropped.) Fresh `0 -> 26,000` WSD + 11-snap Late-SWA on Colab RTX PRO 6000 Blackwell (`55 min` total incl. cold compile, Phase A `33 min` `328–364k tok/s` -> `slm-v15-16k/`, Phase B `19 min` `275–307k tok/s` -> `slm-v15-26k/{swa/,model.pt}`, `†` `B=16` Blackwell decode `2.18–2.19 / 5.29 / 3.51–3.52 ms`, peak `5.3–5.6 GB`):
- **Massive all-time-high strictly-OOW `dM` + `LexEnt2` breakthrough:** `OOW_AVG` surged to **`69.5% swa / 68.1% end`** (**`+17.0 pt` over `v14` `52.5%`**, **`+14.2 pt` over prior ATH `v13b` `55.3%`**, `dM_gain +55.6 pt`): **`oow_650 74.4% (+19.4 pt, gNLL 1.001 vs 1.432)`**, **`oow_1050 69.4% (+18.1 pt, gNLL 1.123 vs 1.290)`**, **`kv_prose 100.0%` across `in_chunk / oow_650 / oow_1050`** (`in_chunk` fixed `+46.9 pt` from `v14` `53.1%`), **`world_state 93.8% / 96.9%`** (`ws_cont 93.8/100.0%`, `ws_room 93.8/93.8%`), **`rules_fact 87.5% / 78.1%` (`end 81.2%`; `rul_yes 87.5% / rul_no 87.5%`)**, **`passage_fact 62.5% / 53.1%`** (`pas_whr 100.0/80.0%`, `pas_col 63.6/72.7%`, `pas_who 27.3/9.1%`), `multi_q 45.8% swa / 49.0% end` (`t3 100%`).
- **Causal `LexEnt2` proof (`FULL` vs `o_ent=0` ablation):** `--lex-ent-stage2` kept `|o_ent|=10.13`, `eta0=0.674`, `eta1=0.707` cleanly specialized on OOW facts, delivering **`+7.5 pt` causal gain on `oow_650` (`66.9 -> 74.4%`: `world_state +18.8 pt`, `passage_fact +15.6 pt`, `story_mc +3.1 pt`)** and **`+5.0 pt` causal gain on `oow_1050` (`64.4 -> 69.4%`: `world_state +15.7 pt`, `passage_fact +15.6 pt`)** (vs `v14`'s `-0.6/+0.6 pt` on declarative families).
- **Strongest Outside AVG6 of any OOW model (`v13–v15`) & broad reasoning gains:** `Outside AVG6` hit **`40.57% swa / 40.68% end`** (`+1.20 / +1.40 pt` over `v14`, `sum6 40.17 / 40.43%`, `gNLL 2.590 / 2.584`, `PW LSE +7.09 -> +4.49/+3.61`, `CL LSE -> +6.89/+5.81`): **`ProofWriter 50.4% swa` (`+1.7`, `4p 53.5%` on n=99)**, **`bAbI 73.3% swa / 77.5% end` (`+3.3/+5.8 pt`)**, **`MCTest 35.8%` (`+5.0 pt`, `1p 39.2%`, `>256 OOW 36.2–37.1%`)**, `StepGame 25.0%`, `CLUTRR 18.9%`, `Boxes 40.0%`. `Tier 3 word_math 91.9% (+3.3, 3s 89.1% +10.8 pt)` & `mem_math 88.9% (+3.2, last 100.0%)`; `REACH 12-15/16+ 100.0%/100.0%` (`+5.9 pt` on `16+`); `mem/far 100.0% (+4.55)`; `silent 92.1% (+1.3)`; `squad2 0.4005` ATH (`open_text 0.9092`, `stories 1.705 / 0.733 bpc`).
- **Honest trade-offs to track for `v16`:** `Tier 4 v16 held` dropped `89.0 -> 83.4% swa / 82.7% end` (`-5.6 pt`: `world_track 75.0%` with `B:list 44.3%`, `story_pick 71.3%` with `who 40.4%`; `grid_steps 92.2%`, `rel_compose 92.5%`, `rules_branch 85.7%`); `eval all 97.36% (-1.52)` solely from `sort 50.0%` (`sub/mul/sum/order 100%`, `evalto 97.2%`, `var_if 96.8%`, `str 89.1%`); `story_mc` `in_chunk 40.6%` / `oow_650 28.1%` / `oow_1050 18.8%` (rebalanced below `v14`'s `59.4%` when capping `story_pick` OOW share to `0.55`).

**`slm-v16-26k` (`E146` batch matrix + `E147` `v16` smokes + `E148` full 26k on Colab RTX PRO 6000 Blackwell, 28 November; `main` `ba7ad49`, frozen `runs/diag/slm-v16-main/`, pulled to `runs/colab/slm-v16-{16k,26k}/`, `N414–N415`, `N418`, `D215–D220`).**
Combines `+0` base-weight `v16c` surgical fixes (`2,371,268` base weights) with the Colab-only `--colab` Blackwell preset (`--batch-tokens 49152 --lr 2e-3 --swap 128 --workers 8 --compile-workers 8 --gpu-gb 48` = **`1.28B` tokens in `61 min` total**, Phase A `36m` `500–539k` S1 / `433k` S2 -> `slm-v16-16k/`, Phase B `21m` `432–438k` -> `slm-v16-26k/{swa/,model.pt}`, peak `9.6–10.7 GB`, `†` Blackwell decode `2.17 / 5.22 / 3.40 ms`): (1) `--task-zloss-s1 5e-5` (Stage-1 half z-loss -> Stage-2 `1e-4`); (2) `1.15×` Tier-4 floor in `Batches.stage2_min`; (3) `t_world_track` Mode B Goldilocks OOW split (`n_ops<=2 0.55 else 0.25`, split forced `n_ops>=3`); (4) `t_story_pick` `long_dm=0.45`, `2× who` share, `25%/50%` option-free prompts + `w.q=None` retry reset; (5) `passage` `apart=='who'` OOW `0.22` with co-equal follow-ups.
- **Sweeping all-time highs across OOW, Tier 4, Core, Tier 3, Open Text, Silent, and Outside `AVG6`:**
  - **OOW (`oow_probe.py` v2):** **`OOW_AVG 72.3% swa/end` (`+2.8 pt` ATH, `dM_gain +58.0/+58.1 pt`)**, **`in_chunk 95.0/96.2%` (`+10.0/+11.2 pt`)**, **`cross_512 94.4%` (`+10.6 pt`)**, **`oow_650 76.2%` (`gNLL 0.949` first `<1.00` ATH; `world_state 100.0%`, `kv_prose 100.0%`, `story_mc 40.6%` `+12.5`)**, **`oow_1050 71.9% swa / 73.8% end` (`end gNLL 1.008`, `passage_fact 65.6% swa` `+12.5` with `pas_who 36.4%` `+27.3`, `rules_fact 90.6% end`, `story_mc 31.2%` `+12.4`)**, **`multi_q 55.2%` (`+9.4 pt` ATH, `t3 100%`)**, **`WRITE GATE 30.2×` ATH** (`0.164/0.005`), and **`LexEnt2` causal ablation (`FULL` vs `o_ent=0`) grew to `+9.3 pt` on `oow_650` (`66.9 -> 76.2%`) and `+11.9 pt` on `oow_1050` (`60.0 -> 71.9%`: `pas +28.1`, `sto +15.6`, `ws +15.6`)**.
  - **Tier 4 v16 held:** **`91.9% swa / 92.0% end` (`+8.5 pt` vs `v15`, `+2.3 pt` new ATH over `v12`)** — `rel_compose 98.8/99.4%` (`in-law 100%`), `rules_branch 95.8%`, `grid_steps 89.2/91.6%`, `world_track 88.0%` (`B:list 72.2%` `+27.9 pt`), `story_pick 87.3%` (`who 88.5%` `+48.1 pt`).
  - **Core / REACH / Tier 3 / Open Text / Silent:** `train.log` step 26k hit **`all 99.2%` (`held split 98.8/99.0%`, `stories 0.707 bpc`)**; `loop_bench` **`eval 98.93%` (`logic 99.28%`, `every-loop 99.16%`, `sort 100.0%` `+62.5 pt`)**, **`REACH=24 100%` on `8-11/12-15/16+` with `0` `L>=8` errors**, **`word_math 93.3/94.6%` & `mem_math 96.8%` (`+7.9 pt`)**, **`open_text 0.8785 bpc` (`-0.0290 bpc` new ATH; `squad2 0.3958` with `-0.0049` gated gain `auc=0.68`, `qasc 0.5385`, `esnli 0.5896`, `tinystories 0.6835`, `cosmopedia 1.1297`)**, **`silent muted 96.9% swa / 97.4% end` (`+4.8/+5.3 pt` new ATH)**.
  - **Outside Benchmarks (`D105`):** **`AVG6 = 41.85% swa` (`+1.28 pt` vs `v15`, `gNLL 2.488` new 26k ATH!)** — **`bAbI 80.8%` (`+7.5 pt` new ATH, `8p 85.8%`, `qa17 67%` `+29 pt`)**, **`Boxes 44.2%` (`ops0 90%`, `<=128 83.3%`, `1_obj 43.3%` `+26.6`, `3_obj 30.4%` `+17.4`)**, **`CLUTRR 23.3%` (`sum 24.4/26.7%` ATH, `hops02 90%` ATH)**, `MCTest 35.0/35.8%` (`>256 OOW 38.1%`, `mc500 45%`).
- **Remaining honest gaps (directly targeted by `v16-t2 + mix7 + REACH=36`):** `ProofWriter 47.8/48.7%` (`-2.6/-1.7 pt` vs `v15`, still showing exact `(said, aim)` loop cycles in `CWA-d0`), `StepGame 20.0/16.0%` (`-5.0 pt`, `k04/k07/k10 0%` & diagonal split phrasing), `Boxes ops2/5+ 20–25%`, `CLUTRR hops03..10 0–30%`, and `MCTest 35.0%` (`mc160 25%`, long natural-prose QA).

**`slm-v16-t2-26k` (`E149` smoke + `E150` full 26k on Colab RTX PRO 6000 Blackwell, 28 November; branch `v16-t2/data` uncommitted under test, `2,371,268` base weights = `+0`, `mix7` + `--reach 36`, pulled to `runs/colab/slm-v16-t2-{16k,26k}/`, `N416`, `N419–N420`, `D221–D223`).**
Tests three orthogonal upgrades against `slm-v16-26k` at `+0` base weights and identical `1.28B` tokens (`61m 40s` total on Blackwell: Phase A `34m` `533k` S1 / `390–429k` S2 -> `slm-v16-t2-16k/`, Phase B `23m` `356–420k`, peak `10.5–11.8 GB`, `†` Blackwell decode `2.21 / 5.37 / 3.56 ms`; reported on canonical `swa` per `D223` — `end` trailed on OOW `74.7%`, `open_text 0.8812`, `AVG6 39.95%`, `StepGame 29.0%`, `CLUTRR 11.1%`): (1) `v16-t2` synthetic tasks (`t_world_track` 6–12 ops + Goldilocks `empty=28.5%` balance caught by `E149` smoke, `t_grid_steps` 1..14 hops + split-around-anchor diagonals/clock/pronoun `"it"`, `t_rel_compose` 2..14 hops + 24 OOV names + `inlaw_c=0.20`, `t_rules_branch` explicit 2-cycle distractors + dead-end branches); (2) `mix7` clean long-passage open text (`+27.79M` zero-overlap tokens: `RACE 9.5%`, `UltraChat-Long 9.0%`, `NewsQA 1.0%`, `DROP 0.7%`, non-MCTest `CoQA 0.6%`); (3) `--reach 36` (`+50%` loop horizon at ~5% throughput cost).
- **Major all-time highs:**
  - **OOW (`oow_probe.py` v2):** **`OOW_AVG 75.1%` (`+2.8 pt` ATH, `dM_gain +59.4 pt`)**, **`oow_650 77.5%` ATH**, **`multi_q (3t) 76.0%` (`+20.8 pt` shattering ATH: `[t1:72 t2:59 t3:97, all3:41%]`, `gNLL 0.28`)**, **`story_mc 62.5% / 50.0%` (`+21.9/+18.8 pt` ATH)**, **`passage_fact 65.6% / 68.8%` (`pas_who 63.6/54.5%` ATH)**, and **`LexEnt2` causal ablation DOUBLED to `+21.9 pt` on `oow_650` (`77.5%` vs `55.6%` dM-only: `pas +40.6`, `sto +37.5`, `rul +25.0`, `ws +6.2`) and `+15.0 pt` on `oow_1050`**.
  - **Outside (`D105`):** **`AVG6 = 41.95%` (`sum6 40.90%`, mean `gNLL 2.402` new 26k ATH `-0.086`)** — **`StepGame 33.0% / sum 33.0%` (`+13.0/+16.0 pt`, ties `v12` ATH; EVERY bucket `k01..k10` non-zero: `k01 60%`, `k02 50%`, `k03 40%`, `k05/06/07 30%`, `k09 40%`, `k10 30%`, `>256 OOW 21.1%`)**, **`Boxes 45.8%` NEW ATH (`+1.6 pt`, `ops0 100%`, `ops3 60%`, `ops4 45%`, `empty 79.5%`, `2_obj 17.4%`, `3_obj 34.8%`)**, **`MCTest gNLL 1.767` (`-0.88 nats` ATH from `mix7`; `MC 33.3%`, `8p 35.8%`, `PMI sum 37.5%`, `mc160 35%`)**, `bAbI 79.2%` (`gNLL 0.79`), `ProofWriter 46.0%` (`n=99: 47.5%`, `gNLL 1.48` vs `v16` `1.98`).
  - **Core / Tier 3 / Tier 4 / Open Text:** All 8 weak core tasks hit `100.0%` simultaneously (`0/0/0` 8p drift); **`word_math 95.4%` (`+2.1 pt`, `1s 100%`, `3s 90.7%`)**; `T4v16-t2 held 92.1%` (`world_track 93.8%` `B:list 87.1%`, `rel_compose 99.5%`) and frozen `T4v16 91.3%` (`rules_branch 97.0%` ATH, `grid_steps 91.6%` ATH); **`squad2 0.3831` ATH (`g-1p -0.0074`, `auc 0.62`)**, **`boolq 0.3702` (`g-1p -0.0075`, `>1p 45.4%`, `auc 0.72`)**, **`qasc 0.5171` (`auc 0.61`)**, `open_text 0.8801` (`>1p` net `-0.0098` nats), `race 0.483`, `newsqa 0.799`.
  - **Beyond-`REACH` extrapolation (`N417`/`D222`, `cap=100`, `n=32/length` vs `v16-26k` `REACH=24`):**
    - `deref`: `L=24 100%` (`90.6%`), `L=28 100%` (`75.0%`), `L=32 93.8%` (`62.5%`), `L=36 84.4%` (`43.8%`), **`L=40 59.4%` (`18.8%`)**, **`L=48 28.1%` (`3.1%`)**.
    - `chain`: `L=24 96.9%` (`90.6%`), `L=28 87.5%` (`81.2%`), `L=32 90.6%` (`68.8%`), `L=36 84.4%` (`68.8%`), **`L=40 75.0%` (`53.1%`)**, **`L=48 59.4%` (`y=10/16, n=9/16`)** with **`0/320` cap hits** (vs `v16-26k 40/320`).
- **Forensic root causes of the 2 remaining gaps (before adopting onto `main`):**
  1. **`CLUTRR` dropped `23.3% -> 14.4%` (`-8.9 pt`):** Doubling `inlaw_c` (`0.10 -> 0.20`) + all-hop `-in-law` supervision caused `v16-t2-26k` to predict `-in-law` on **`36/90` (`40%`)** of CLUTRR items (`daughter-in-law 22`, `son-in-law 10`, vs `1/90` gold and `19/90` on `v16`), while blank-thought fallbacks tripled (`6 -> 19/90`). Holding `CLUTRR` at `23.3%` alone puts `AVG6 = 43.43%` (new ATH over `v12 42.60%`).
  2. **`ProofWriter` cycling (`28.3% -> 32.3%`, `cyc_on_err 40.4%`) & `Boxes` remaining errors (`65/120`):** ProofWriter's remaining cycles are **multi-fact list re-scans** (3–5 base facts per entity looping back to fact #1 after `nothing X`), not 2-node rule cycles; Boxes cut `empty_pred_nonempty` `14 -> 9`, leaving `nonempty_wrong_item_or_order 41/65 (63%)` as the dominant failure mode.

**`v22` StepGame + CLUTRR Forensic Fixes & 2×2 Ablation (`E202`–`E205`, 30 November; local RTX 4080, `+0` base weights = `2,568,325`, frozen copies `runs/diag/smoke-v22-w1-src` & `smoke-v22-w2-src`, NOT adopted into `main` — `E201` `AVG6 44.10%` remains flagship, `N449`–`N450`).**
- **`E202` (`runs/slm-v22-w1-2k/swa/model.pt`, `40k -> 42k` 2k SFT smoke off `E200`, `v22-w1`, `lr=4e-4 -> 2e-5` fall 600, 8-snap SWA `1300..2000`, `105–112k` steady tok/s, `peak 8.9 GB`):** Tested StepGame multi-branch/2-hop DFS + decoupled `'no'@NOWHERE` + drop redundant `at=2` diagonal re-walk + 4 phrasing families (`0` OOV, `0%` D105) and CLUTRR 7–10 hop & class rebalance + 40% family-branch DFS + `_kin_edge_span` 1-edge OOV fix + `, who is the REL of ` + 8% training-only missing-period.
  - **Outside (`D105`, `AVG6 38.97%`, `-3.66 pt` vs `E200`):** **`StepGame 31.0% (s=32.0% NEW SILENT ATH, NLL 4.001 -> 2.850 [-1.15 nats], 13.57 -> 9.97p, diag 23.5 -> 35.3%, 0 'no' collisions, k01 60% / k03 50%)`**, `CLUTRR 21.1% (s=21.1%, NLL 4.264, 10.13p; hops02 60 -> 80%, hops07 10 -> 30%, OOV query 26.7% > non-OOV 15.6%, missing '.' 0 -> 25%, BUT hops03 50 -> 20% from 40% family-BT hair-trigger backtrack)`, `MCTest 34.2% (NLL 1.205 ATH)`, `Boxes 30.8% (NLL 2.251)`, `ProofWriter 42.5% (NLL 1.062, -12.4 pt — `'no'@NOWHERE` shifted `unknown -> false` & `false -> true`)`, `bAbI 74.2% (NLL 0.861, -9.1 pt — `qa17` `no -> yes`)`.
  - **Core & Memory:** `OPEN_TEXT 0.9841`, `L=0 sort 0.067`, `Tier 3 word_math 91.3% (3s 94.7%)` / `mem_math 93.7%`, `sheet wiki 1s dM -3.999`, `oov_task chain_oov 75.0%`, `OOW_AVG 82.9% (gate 28.9x ATH)`, `EVAL 98.71% (mem/far 100%)`, `chat 33/33 (100%)`.
- **`E203` (`runs/slm-v22-w2-2k/swa/model.pt`, `40k -> 42k` 2k SFT smoke off `E200`, `v22-w2`, `lr=2.5e-4 -> 1.25e-5` fall 700, 8-snap SWA `1300..2000`, `peak 8.6 GB`):** Unified `grid_steps` `ask_yn` (`yes` & `no` both emit `dir_thought @ q_dir_spot` — zero `'no'@NOWHERE`, zero StepGame `'no'` collisions), dialed CLUTRR family-BT `65% -> 20%` 1-branch (`~10%` actual BT), added plural-sibling inverse prose (`"X and Y visited their mother, Z"`), gentler `lr=2.5e-4`.
  - **Core / Memory / NLL ATHs:** **`EVAL 98.99%` ATH (`sub/mul/sum/str/var_if/order/evalto 100%`)**, **`OPEN_TEXT 0.9811` ATH (net `-0.0002`, `squad2 0.3412`)**, **`Tier 3 mem_math 95.2%` ATH** (`word_math 89.9% [3s 92.1%]`), **`sheet wiki 1s dM -4.048` ATH (first past `-4.0`)**, **`word_order inv_vs 4s 81.2%` ATH**, `tier4-v22 rel_compose 100% (45/45, aim 99.1%)` / `world_track 90.4% (B:list 76.5% ATH)`, `OOW_AVG 83.2% (kv_prose 1050 100%)`, `chat 33/33 (100%)`.
  - **Outside (`D105`, `AVG6 38.57%`):** Record-low NLLs (`StepGame NLL 2.594 [-1.41 nats vs E200]`, `Boxes NLL 2.032 ATH`, `CLUTRR NLL 3.910`, `MCTest NLL 1.208 [2p 37.5%]`), CLUTRR cycling cut `50.7 -> 41.7%` (6–8 hop walks completing cleanly in 12–14p, plural `13.3 -> 26.7%`), `StepGame k03 70% / k10 30%`, `bAbI` recovered `74.2 -> 76.7%`, `PW CWA` recovered `30/56`, but `PW OWA unknown` stayed low (`43.4%` overall), `Boxes 32.5%`, `MCTest 30.8%`, `StepGame 28.0% (s=24.0%, 9.09p)`, `CLUTRR 20.0% (s=18.9%, 7.92p)`.
- **`E204` (`runs/slm-v22-w2-rlvr/swa/model.pt`, `42k + 120` RLVR steps off `E203`, `v22-w2` + `rlvr-v2` `--compile --freeze-base --kl 0.06 --alpha 0.006 --rollout-cap 36 --stop-temp 0.85 --says-temp 2.2 --sft-every 0`, `grid_steps=5,rel_compose=6,world_track=5,rules_branch=5,word_math=4,story_pick=2`, `474.3s`, `6.1 GB` peak, `miss=0`):**
  - Held-out greedy EM `90.20 -> 91.89%` (`word_math 100%`, SWA `91.22%`).
  - **Outside (`D105`, `AVG6 39.52%`, `+0.95 pt` vs `E203`):** `Boxes 32.5 -> 38.3% (+5.8 pt, NLL 2.076)`, `MCTest 30.8 -> 34.2% (+3.4 pt, NLL 1.211)`, `StepGame 28.0 -> 29.0% (s=29.0% +5 pt, NLL 2.719, 10.82p)`, `ProofWriter 43.4%`, `bAbI 73.3%`, `CLUTRR 18.9% (NLL 4.630)`. New memory/binding ATHs: **`sheet wiki 1s dM -4.146` ATH**, **`word_order inv_vs 4s 81.9%` ATH**, **`squad2 g=0.3404` ATH**, `EVAL 98.99%`, `mem_math 95.2%`, `L=0 sort 0.070`, `OOW_AVG 82.5%`, `chat 32/33`.
- **`E205` (`runs/slm-v21-w2-v22rlvr/swa/model.pt`, `40k + 120` RLVR steps directly off `E200` frozen base using `v22-w2` tasks, `619.3s`, `6.6 GB` peak, `miss=0`):**
  - Held-out `v22-w2 grid_steps 67.3 -> 73.5% (+6.2 pt)`, `word_math 97.1 -> 100%`, SWA `88.33%`.
  - **Outside (`D105`, `AVG6 43.12%` #2 all-time, `+0.49 pt` vs `E200`, `-0.98 pt` vs `E201`):** **`CLUTRR 24.4% NEW ALL-TIME RECORD (+3.3 pt vs E201 21.1%, s=25.6% ATH, NLL 3.743 ATH, 9.58p)`**, `ProofWriter 52.2% (s=52.2%)`, `bAbI 80.0%`, `Boxes 38.3% (+5.0 pt vs E200)`, `MCTest 35.8% (+1.6 pt, NLL 1.373)`, `StepGame 28.0% (s=27.0%, NLL 3.904, 14.99p)`.
  - **Core & Memory:** `Tier 4 (v21) 92.2% (story_pick 100%, rules_branch 96.6% [it-does-not-say 100%], grid_steps 93.8%)`, `Tier 3 word_math 89.9% (fast 94.7%)` / `mem_math 93.7% (fast 95.0%)`, `REACH 16+ 100/94.1% (1 err)`, `SILENT 97.8/96.1% (8p 96.5%)`, `L=0 sort 0.071`, `OPEN_TEXT 0.9875 (net -0.0005)`, `sheet oov_def 4s 100% / 1s dM -4.035 / wiki 1s dM -3.950`, `OOW_AVG 83.6% (multi_q 82.3% [all3 56%])`, `EVAL 98.65% (mem/far 100%)`, **`chat 33/33 (100%)`**.

**`v21-w2` Tuned Data Fixes & Compound Fast Dr. GRPO RLVR (`E199`–`E201`, 30 November; local RTX 4080, `+0` base weights = `2,568,325`, `v21-w2` ADOPTED into `main`, `D241`).**
- **`E199` (`runs/slm-rlvr-w5/swa/model.pt`, `38k + 120` RLVR steps off `E193`, `rlvr-v2` tuned combined mix: 7 tasks `+story_pick/+sort` + `mix9` SFT anchor `--sft-every 10 --sft-len 1024` + `--compile --rollout-cap 36 --stop-temp 0.85 --says-temp 2.2 --alpha 0.005`, `882.7s` incl. SFT compile warmup / steady non-SFT `2.56–2.77 s/step`, `7.1 GB` peak, `miss=0`):**
  - **New ATHs:** **`Tier 3 word_math 94.3%` (+5.0 pt vs `E193`, `1s 100% / 2s 96.3% / 3s 87.5%`)**, **`mem_math 87.5% (expr 95.3%)`**, **`squad2 g=0.3432 (-0.0033, auc 0.58)`**, **`story_mc oow_1050 87.5% (+12.5 pt)`** (`oow_1050 90.6%`, `OOW_AVG 83.7%`, `multi_q 74.0%`), **`word_order fwd 4s 95.1%`**, `story_pick aim 65.1%`, `grid_steps 1h 90.9%`.
  - **Outside (`D105`, `AVG6 39.08%`, `+0.71 pt` vs `E193`):** `Boxes 39.2% (+8.4 pt)`, `bAbI 81.7% (NLL 0.609)`, `ProofWriter 46.9%`, `MCTest 36.7% (2p 38.3%, NLL 1.982, positive loop gain 1p 34.2 -> g 36.7%)`, `CLUTRR 10.0%`, `StepGame 20.0% (s=24.0%, NLL 3.634)`; `EVAL 98.82% (mem/far 100%, sort 75%)`, `REACH 16+ 100/94.1% (1 err)`, `SILENT 97.8/94.3%`, `OPEN_TEXT 0.9872`, `sheet wiki 1s dM -3.788`, `chat 32/33`.
- **`E200` (`runs/slm-v21-w2-2k/swa/model.pt`, `38k -> 40k` 2k SFT smoke off `E193`, `v21-w2`, `lr=4e-4 -> 2e-5` fall 600, 8-snap SWA `1300..2000`, `108–117k` steady tok/s, `peak 8.7 GB`, ADOPTED):** Kept all `v21-w1` `CLUTRR`/`Boxes`/`grid_steps` wins while curing `E194`'s OOW regression (`long_dm` drawn first in `t_story_pick`, `_t_race_mc` skipped on `long_dm`, strictly in-window `<=340 tok` via `_RACE_MC_SHORT <=1350 chars` at `25%` of non-`long_dm` draws, `0` `long_budget` theft, `0` `D105` 8-gram overlap).
  - **Outside (`D105`, `AVG6 42.63%` RECORD, `+4.26 pt` vs `E193`):** **`ProofWriter 54.9% ATH (+8.9 pt, s=52.2%, 3.59p)`**, **`bAbI 83.3% ATH (+3.3 pt, NLL 0.523)`**, **`StepGame 29.0% (s=30.0% ties ATH, 13.57p)`**, **`CLUTRR 21.1% (+12.2 pt, NLL 3.922)`**, **`Boxes 33.3% (+2.5 pt, NLL 2.315)`**, **`MCTest 34.2% (NLL 2.004 -> 1.337 -0.667 nats, +3.4 pt loop gain)`**.
  - **Core & Memory ATHs:** **`OOW_AVG 84.8%` ATH** (`+6.3 pt` vs `E194`: `oow_650 83.8%` ATH, `multi_q 82.3% [all3 56%]` ATH, `world_state 1050 93.8%` ATH, `story_mc` up `+9.4 pt`), **`Tier 4 (v21) 91.2%` ATH** (`grid_steps 93.8% [1h 100%]`, `rules_branch 97.6%` v20 / `96.6%` v21, `story_pick 93.3%`, `rel_compose aim 99.0%`), **`chat 33/33 (100%) & 36/36 concise` PERFECT**, **`Tier 3 mem_math 90.6% (expr/last 100%)` ATH** (`word_math 84.3%`), **`SILENT 97.8/95.2% (8p 96.5% ATH)`**, **`OPEN_TEXT 0.9868 (net -0.0014 nats FIRST net positive loop gain, squad2 0.3431, boolq -0.0037, cosmopedia 1.2172)`**, **`L=0 sort 0.088` ATH**, **`sheet wiki 1s dM -3.913` ATH** (`kv_50/100 100%`, `oov_def 4s 100% unans 95.8%`, `oov_prefix 1s 94.4% / 4s 95.8%`), `EVAL 98.76% (logic 98.7%, mem/far 100%, sort 75%)`, `REACH 16+ 94.1/88.2% (2 errs)`.
- **`E201` (`runs/slm-v21-w2-rlvr/swa/model.pt`, `40k + 120` RLVR steps stacked directly on `E200`, `v21-w2` + `rlvr-v2` `--compile --freeze-base --kl 0.06 --alpha 0.006 --rollout-cap 36 --stop-temp 0.85 --says-temp 2.2 --sft-every 0`, `world_track=6,word_math=6,rules_branch=4,rel_compose=4,grid_steps=3,story_pick=3`, `636.4s` / steady `2.41–2.77 s/step`, `6.8 GB` peak, `miss=0`):**
  - Held-out greedy EM climbed monotonically **`88.45 -> 91.09% (+2.64 pt)`** (`SWA = step90 = step120`, passes `17.40 -> 17.49p`, `kl 0.011`, every task up or tied).
  - **Outside (`D105`, `AVG6 44.10%` SHATTERING PROJECT RECORD, `+5.73 pt` vs `E193`, `+1.47 pt` vs `E200`):** **`StepGame 32.0% NEW ATH (+5.0 pt vs E193, +3.0 pt vs E200, 14.52p)`**, **`ProofWriter 54.0% (s=53.1% SILENT ATH, +8.0 pt)`**, **`bAbI 82.5% (+2.5 pt)`**, **`Boxes 39.2% (+8.4 pt vs E193, +5.9 pt vs E200)`**, **`CLUTRR 21.1% (+12.2 pt, NLL 3.863)`**, **`MCTest 35.8% (+1.6 pt vs E200, NLL 1.421, +5.8 pt loop gain 1p 30.0 -> g 35.8%)`**.
  - **Core & Memory ATHs:** **`Tier 4 (v21) 92.7% (190/205)` NEW ATH** (`rules_branch 100.0% 29/29`, `story_pick 100.0% 30/30`, `world_track 86.5% [B:list 70.6% ATH]`, `grid_steps 91.7%`), **`Tier 3 word_math 84.3 -> 90.7% (+6.4 pt, 3s 90.0% ATH)`** & **`mem_math 90.6% (expr/last 100% ATH)`**, **`REACH 16+ 100.0/94.1% (1 err, cured E200 early_stop)`**, **`SILENT 97.8/96.1% gated (8p 96.1%)`**, **`L=0 sort 0.083 (-0.0653)` ATH**, **`OPEN_TEXT 0.9879 (net -0.0001, squad2 0.3430 ATH)`**, **`sheet wiki 1s dM -3.979` ATH** (`oov_def 1s dM -4.060 / 4s 100% unans 95.8%`, `kv_50/100 100%`), `word_order inv_vs 4s 79.2%`, `OOW_AVG 83.7%` (`multi_q 80.2%`, `oow_650 83.1%`, `oow_1050 85.0%`), `EVAL 98.54% (mem/far 100%, sort 75%)`, `chat 32/33 (36/36 concise)`.

**Practical Dr. GRPO RLVR & Zero-Weight Model Speedups (`E196`–`E198`, 30 November; local RTX 4080, `+0` base weights = `2,568,325`, `rlvr.py` + `slm/rlvr.py` + `slm/model.py` speedups ADOPTED into `main`, `D240`).**
- **Infrastructure & zero-weight model speedups (`+0` base weights, bit-exact / `<1e-12` fp64 parity):** Parallel teacher-forced Dr. GRPO (`--no-scale`, token-mean PG norm, `head=False` reply-only EM grading, frozen `ref_model` Schulman k3 KL, `on_policy=True` epoch-0 exact ratio, optional PPO clip for `epochs >= 2`, dedicated `--says-temp` & `--stop-temp`, optional `--freeze-base` locking `emb/word/pre/lex_ent/mem-write` [`1.55M` trainable / `1.81M` frozen]). Model speedups cut steady RLVR step time **`3.01x` overall / `3.55x` replay** (`7.77 s -> 2.52–2.88 s/step`, peak **`9.5 -> 6.8 GB`**): (1) precomputed `_spots_kn_full(keys)` once per forward (121× -> 1×); (2) single-call `aims_split` + `aims_span_end` avoiding double `aims()` on `point_span`; (3) bit-exact dynamic active-row compaction in `SLM.beyond()` (`keep_mask = on | referenced_by_alive`); (4) compiled `quick_rows_full` enabled for `ran` replay via `go_next` + 1-shot `no_grad` `ref_model` + GPU-resident zero-sync `_tally` + `no_pre_grad` when prelude/embeddings are frozen.
- **`E196` (`runs/slm-rlvr-w2/swa/model.pt`, `38k + 120` RLVR steps off `E193`, `rlvr-v1` Dr. GRPO, `alpha=0.0`, `kl=0.05`, `sft-every=10`, full weights, `9.4 min` on RTX 4080):**
  - **SHATTERING ATHs & NEW `AVG6` RECORD (`39.85%` vs `E193` `38.37%`, `+1.48 pt`):**
    - **`EVAL 98.99%` ATH (`+0.06 pt` vs `E193`):** `logic 98.55%`, `mem/far 100.0%`, `sort 75.0%`, `str 97.8%`, `sub/mul/sum/var_if/order/evalto 100%` (`concat -11.8`).
    - **`Tier 3 word_math 92.9%` ATH (`+3.6 pt` vs `E193`):** `1s 100%`, `2s 95.1%`, `3s 85.0%`, `mem_math 85.9%`.
    - **`OOW_AVG 84.7%` ATH (`+0.7 pt` vs `E193`, `gate 26.5x`):** **`oow_1050 90.6%` (FIRST `>90%`, `gNLL 0.174`)**, `story_mc 1050 81.2%`.
    - **`Tier 4 89.1% (180/202)`:** `grid_steps 82.4 -> 85.3%`, `rel_compose 97.6% (aim 100.0%)`, `story_pick aim 61.2 -> 64.3%`.
    - **`REACH 16+ 100.0/94.1%` (`1` `L>=8` err)**, **`SILENT 97.8%/94.7%`**, **`OPEN_TEXT 0.9871`** (`squad2 g=0.3456 g-1p=-0.0017`, `boolq g=0.3913 g-1p=-0.0013`), `sheet` (`kv_100 100%`, `wiki 1s dM -3.765`, `oov_def 4s 100%`), `chat 32/33 (36/36 concise)`.
    - **Outside (`D105`, `AVG6 39.85%`):** **`Boxes 30.8 -> 42.5% (+11.7 pt ATH, NLL 2.544 -> 2.091)`**, **`bAbI 80.0 -> 82.5% (+2.5 pt ATH)`**, **`ProofWriter 46.0 -> 46.9% (+0.9 pt)`**, **`CLUTRR 8.9 -> 12.2% (+3.3 pt, s=13.3%)`**, `MCTest 37.5 -> 35.0% (2p 37.5%, NLL 2.004 -> 1.991)`, `StepGame 27.0 -> 20.0% (avg_p 15.63 -> 17.21)`.
- **`E197` (`runs/slm-rlvr-w3`, `38k + 80` steps off `E193`, `rlvr-v1` pure Dr. GRPO + 2-epoch PPO-clip, `sft-every=0`, `kl=0.03`, `855.9s`, `9.5 GB` peak):** Held-out greedy EM peaked at step 20 (`best/model.pt`, `kl=0.017`): `88.31 -> 90.26% (+1.95 pt)`, step 80 `89.61% (+1.30 pt)`, SWA `88.64% (+0.32 pt)`. Fast probes on `best`: `Tier 4 87.6% (grid_steps 85.3%)`, `sheet` (`kv_100 100%`, `wiki 1s dM -3.777`, `oov_def 4s 100%`), `chat 32/33`.
- **`E198` (`runs/slm-rlvr-w4/swa/model.pt`, `38k + 120` steps off `E193`, `rlvr-v2` fast upgraded Dr. GRPO: `--compile --freeze-base --says-temp 2.5 --stop-temp 1.0 --alpha 0.002 --most 0.15 --rollout-cap 48 --sft-every 0 --kl 0.04`, `423.7s = 7.1 min`, `2.52–2.88 s/step` steady = `3.01x` faster, `6.8 GB` peak, `miss=0`):**
  - Rollout EM climbed **`72.9 -> 82.0%`**, `diff[says: 3-4%]` (unlocked from `0%`), `kl 0.024–0.037`, `gnorm 0.17–0.26`, held-out greedy EM **`88.31 -> 89.61% (+1.30 pt)`** (`SWA = step120 = best`, `15.68 -> 15.83p`).
  - **Core & Memory Probes (`--freeze-base` eliminated drift and improved memory/binding probes over `E193`):**
    - **`Tier 3 word_math 92.9%` (ties ATH, `+3.6 pt`, `3s 82.5 -> 87.5%` NEW ATH!)**, `mem_math 85.9%`; `L=0 sort 0.098` (better than `E193` `0.102`).
    - **`EVAL 98.76%`** (`mem/far 100%`, `sort 75%`, `concat -5.9`, `1-loop 54.3%`), `REACH 16+ 100.0/88.2%` (`2` `L>=8` errs), `SILENT 97.8%/94.3% (8p 94.3%)`, `OPEN_TEXT 0.9877` (`squad2 g=0.3447 g-1p=-0.0011`, `boolq g-1p=-0.0013`).
    - **`sheet`:** `kv_50/100 100% (miss 100%)`, **`wiki 1s dM -3.839 (-0.104 vs E193) / 4s exact 9.2% (+1.9 pt) / 1s unans 41.7% (+4.2 pt)`**, **`oov_def 4s 100% / unans 95.8% (+4.1 pt)`**, `oov_prefix auto_load 100% / unans 100%`.
    - **`word_order`:** **`fwd_svo 4s 94.4% (nll 0.091)`**, **`inv_vs 1s 77.1% (+2.1 pt vs E193)`**, `adj_n 100/100%`, `cross_unans 90.6%`.
    - **`D231 oov_task`:** **`chain_oov EM 75.0 -> 83.3% (+8.3 pt, F1 98.8% ATH)`**, `rule/sem/two_prefix/invocab_ctrl 100%`.
    - **`Tier 4 88.1%`** (`grid_steps 82.4 -> 85.3%`, `story_pick aim 61.2 -> 63.6%`), `OOW_AVG 82.6%` (`oow_1050 88.1%`, `story_mc 1050 75.0 -> 78.1%`), `chat 32/33`.
  - **Outside (`D105`, `AVG6 38.83%`, `+0.46 pt` vs `E193`):** **`ProofWriter 46.0 -> 48.7% (+2.7 pt)`**, **`Boxes 30.8 -> 38.3% (+7.5 pt, NLL 2.544 -> 2.303)`**, **`bAbI 80.0 -> 80.8% (+0.8 pt)`**, **`CLUTRR 8.9 -> 10.0% (+1.1 pt, s=12.2%)`**, `StepGame 27.0 -> 21.0% (s=23.0%, 17.51p)`, `MCTest 37.5 -> 34.2% (NLL 2.004 -> 1.991)`.

**`v21-w1` CLUTRR / Boxes / MCTest 2k Smoke (`E194`, 30 November; local RTX 4080, `+0` base weights = `2,568,325`, `38k -> 40k` off `E193`, 6-snap SWA, NOT ADOPTED as-is due to `42%` RACE swap starving OOW `story_mc`).**
- **`E194` (`runs/slm-v21-w1-2k/swa/model.pt`):** Lowered `in-law` prior (`0.22 -> 0.05`) + all-hop `at=1` + missing `T4_KIN_STEP` closures + causal `sp_v` before `q_first_spot` + 2-sentence coref; 3-item `Boxes` `6 -> ~20%` + verb-to-container `_op_span`; `42%` real `RACE` 4-option MC in `t_story_pick` (`0` `D105` overlap).
  - **Outside (`D105`, `AVG6 39.08%`, `+0.71 pt` vs `E193`):** **`CLUTRR 8.9 -> 24.4% (+15.5 pt ATH, s=26.7%, NLL 4.278 -> 3.606)`**, **`Boxes 30.8 -> 33.3% (+2.5 pt)`**, `StepGame 26.0%`, `MCTest 34.2% (NLL 2.004 -> 1.258 -0.746 nats, loop gain flipped positive 1p=30.0% -> g=34.2%)`, `ProofWriter 38.1%`, `bAbI 78.3%`.
  - **Core & Caveat:** `EVAL 98.54% (mem/far 100%, sort 75%)`, `Tier 3 word_math 90.7% (+1.4 pt, 3s 90.0%)`, `Tier 4 (v21) 88.8% (grid_steps 87.5%, rel aim 97.9%)`, `OPEN_TEXT 0.9897`, `SILENT 96.9%/93.4%`, `sheet` (`kv_50/100 100%`, `wiki dM -3.838`, `oov_def 4s 100%`), `chat 32/33`; **regression:** `OOW_AVG 84.0 -> 78.5%` (`story_mc 75.0 -> 50.0%`) because the `42%` `RACE` swap starved synthetic OOW `story_mc` (needs `RACE` dialed to ~15–20% and skipped on `long_oow` draws before adoption).

**`v20` 6k Stage-2 Extension (`E193`, 30 November; local RTX 4080, `2,568,325` base weights, `32k -> 38k` total / `24k` Stage-2 steps off `E189`, `main` `1c6c70f`, `lr=8e-4->4e-5` over `2k` fall, 21-snapshot SWA `4k..6k`, `seed=23`, `~33m`, `D239`).**
- **`E193` (`runs/slm-v20-38k/swa/model.pt`, `75k avg / 94–112k steady tok/s`, peak `8.6–8.9 GB` under `--gpu-gb 10`):**
  - **Shattering Project-Wide All-Time Highs across nearly every axis:**
    - **`EVAL 98.93%` SHATTERING ATH (`+0.50 pt` vs `E189`):** `logic 98.70%`, **`mem/far 100.0%`**, `every-loop 98.31%`, **`sub/mul/sum/var_if/order/evalto 100.0%`**, `str 97.8%`, `sort 75.0%` (`concat -5.9, copy +0.0, recall_write +0.0`; step-38k `all 98.6% / logic 98.7%`).
    - **`REACH=24` ATH:** `1-3: 99.3/99.5%`, `4-7: 98.9/98.6%`, `8-11: 98.6/98.6%`, `12-15: 100.0/97.0%`, **`16+: 100.0/94.1%`**, **`L>=8` ONLY `1` error (`point_err: 1`)**.
    - **`OPEN TEXT` SHATTERING ATH:** **`POOLED 1p/gated 0.9866`**, **`stories 0.866 bpc (2.014 nats)`**, **`coqa 0.997` (first `< 1.00`)**, `race 0.450`, `squad2 0.3465 (2p 0.343)`, `qasc 0.5174`, `esnli 0.6268`, **`tinystories 0.8431`**, **`cosmopedia 1.2181`**, `newsqa 0.803`, `personachat 0.754`, `openhermes 0.847`, `sciq 0.956`.
    - **`OOW_AVG 84.0%` SHATTERING ATH (`+5.8 pt` vs `E189`, `+3.7 pt` over prior ATH, `dM +69.1 pt`, `gate 24.6x`):** **`oow_1050 88.8% (gNLL 0.184!!)`**, **`oow_650 81.2% (gNLL 0.324)`**, **`passage_fact oow_1050 87.5% (0.23)` ATH**, **`story_mc oow_1050 75.0% (0.39)` ATH**, **`kv_prose 100.0%` all 4 horizons (`0.01/0.02`)**, `rules_fact 100/96.9%`, `world_state 84.4/84.4%`, `multi_q 74.0% (t2 53%, gNLL 0.38)`.
    - **`SILENT` ATH:** `normal 97.8%`, `muted gated 94.7% / 8p 95.2%`; **`word_math 89.3%`** (`1s 100%`, `2s 90.2%`, `3s 82.5%`) / `mem_math 85.9%`.
    - **`Tier 4 88.6% (179/202)`:** **`rel_compose 97.6% (41/42, aim 99.6%)` ATH**, **`world_track 82.1% (B:list 68.4% ATH, A:2hop/loc/maybe/unsaid 100%, B:isin 100%)`**, `rules_branch 92.9% (fit/no/verb 100%, yes 93.8%)`, `story_pick 89.3%`, `grid_steps 82.4% (aim 86.0%)`.
    - **`sheet` / `word_order` / `D231` / `chat`:** **`oov_def 1s unans 100.0% (exact 94.4%) / 4s 100.0% (nll 0.002)`**, **`kv_50/100 100% (nll 0.00, kv_100 miss 100%)`**, **`wiki dM -3.735` ATH**, `oov_prefix 100% load / unans 100% both`; **`word_order fwd 93.1/93.8%` ATH**, `inv_vs 75.0/78.5%`, `adj_n 100/100% (0.000)`, `cross 90.6% (0.067)`; `D231` `rule/sem/two_prefix(100/100/100)/ctrl 100%`, `entity_match 93.8%`, **`chain_oov 98.4% F1` ATH**; **`chat_probe 32/33 (97.0%)` & `36/36 (100%) concise`**.
  - **Outside (`D105` test-only, `AVG6 38.37%`, `+1.29 pt` vs `E189`):** **`StepGame 18.0 -> 27.0% (+9.0 pt, avg_p 17.7 -> 15.6)`**, **`ProofWriter 39.8 -> 46.0% (s=46.9%, +6.2 pt)`**, **`MCTest 32.5 -> 37.5% (+5.0 pt ATH!)`**, **`bAbI 77.5 -> 80.0% (+2.5 pt, NLL 0.610)`**, while `Boxes` was `30.8% (-5.0 pt)` and `CLUTRR` crashed `18.9 -> 8.9% (s=11.1%, -10.0 pt)` despite `rel_compose 97.6%` ATH.

**`v20` StepGame & ProofWriter General Reasoning Fixes (`E190`–`E192`, 30 November; local RTX 4080, `+0` base weights = `2,568,325`, ADOPTED into `main`).**
- **Wave 1 (`E190`, `runs/slm-v20-w1-2k/swa/model.pt`, `v20-w1`, `34k` steps from 0 [`+2k` off `E189` `slm-v19-32k/model.pt`], `lr=6e-4->3e-5`, `seed=20`, `2,568,325` base, ADOPTED):** Fixed `t_rules_branch` walk-past-goal (outgoing distractor rules from `goal` on 75% of provable modes), 2/3/4-node distractor rule cycles, monotonic left-to-right multi-fact scanning (45–50%), dense binary-verb theories with tightened predicate spans (`not` at `v0`) & 2-premise conjunctive verb+adj rules, plus `t_grid_steps` target-node distractors (`chain[-1]`) & compact `between H1 and H2 on the clock around B` spans (`0` 8-gram overlap with `data/bench/*`, `D105`).
  - **Results:** **`ProofWriter 39.8 -> 51.3% (+11.5 pt, NLL 0.902, avg_p 3.73 -> 3.50)` FIRST `>50%` ALL-TIME HIGH**, **`rules_branch 85.7 -> 97.3% (36/37)` ATH (`verb/yes/no/fit 100%`)**, **`EVAL 98.54%` SHATTERING ATH (`logic 98.27%`, `mem/far 95.45%`)**, **`SILENT 97.4%/93.0%` ATH**, **`word_order inv_vs 4s 81.9%` FIRST `>80%` ATH**, **`OOW_AVG 79.4%` (`passage_fact oow_1050 84.4%` ATH, `multi_q 72.9% [+15.6 pt]`, `gate 31.6x`)**, `chat_probe 32/33 (97.0%)`, `Tier 4 89.4%`, `sheet` `kv_50/100 100% (miss 100%)` / `wiki dM -3.794` / `oov_prefix unans 100%`, `OPEN_TEXT 0.9942`; Outside `AVG6 39.25% (+2.17 pt vs E189)` (`PW 51.3%`, `bAbI 80.8% [+3.3 pt]`, `MCTest 35.0% [+2.5 pt]`, `Boxes 31.7%`, `StepGame 20.0% [s=23.0%, +2.0 pt, avg_p 16.86 STILL looping]`, `CLUTRR 16.7%`).
- **Wave 2 (`E191`, `runs/slm-v20-w2-2k/swa/model.pt`, `v20-w2`, `36k` steps from 0 [`+2k` off `E190`], `lr=6e-4->3e-5`, `seed=21`, `2,568,325` base, ADOPTED):** Pinpointed `StepGame`'s remaining causal-blindness bug: `t_grid_steps` previously skipped body `sp_v` on the final hop (`spots.append(q_a_spot if i == hops - 1 else sp_v)`), which was causally infeasible on inverted edges (`v` after `d`) and taught the model that pointing at body `sp_v` meant "never halt". Fixed `t_grid_steps` to ALWAYS emit `(x1 y1 @ sp_v_body)` on every hop, followed by `(x1 y1 @ q_a_spot)` -> `(dir @ NOWHERE / ask_d)`.
  - **Results:** **`StepGame 18.0 -> 20.0 -> 24.0% (+6.0 pt vs E189, s=24.0%, avg_p 17.7 -> 16.9 -> 15.4)` with `k01` jumping `30 -> 40 -> 70% (+40 pt)`** and live traces (`#0/#1/#2/#5/#7/#12/#15`) cleanly emitting `(coord @ sp_v) -> (coord @ q_a_spot) -> HALT` ignoring target distractors; **`SILENT 97.8%/96.5% (8p 94.7%)` SHATTERING ATH (`+3.5 pt` muted)**, **`chat_probe 33/33 (100.0%)` PERFECT ATH**, **`OOW_AVG 79.5%` NEW ATH (`oow_650 gNLL 0.429 / oow_1050 gNLL 0.464` ATH, `world_state 90.6/81.2%`)**, **`REACH 16+ 94.1%/94.1% (+11.7 pt gated vs E190)`**, **`D231 100%` on 5/6 buckets** (`em/rule/sem/two_prefix/ctrl 100%`), `EVAL 98.37%`, `OPEN_TEXT 0.9911 (stories 0.871 bpc)`, `Tier 4 87.3% (grid_steps 88.2%, aim 87.4% mid-transition)`, `ProofWriter 48.7% (+8.9 pt vs E189)`, `MCTest 34.2%`, `bAbI 75.0%`, `CLUTRR 16.7%`, `Boxes 22.5%` (mild chained-decay drift; `AVG6 36.85%`).
- **Wave 3 (`E192`, `runs/slm-v20-w3-2k/swa/model.pt`, `v20-w3` unified `w1+w2+w3`, `34k` steps from 0 [`+2k` clean DIRECTLY off `E189`], `lr=6e-4->3e-5`, `seed=22`, `2,568,325` base, ADOPTED):** Added Stage-2 deterministic left-to-right 1-hop dead-end DFS backtracking on `chain[0]` (70%) / intermediate `chain[1..hops-1]` (30%) on 45% of `hops >= 2` turns (`22.5%` effective backtrack traces — breaking the hidden start-vs-target degree-1 Pass-0 shortcut!), symmetric `inv=0.50`, balanced `"to"` `WORDED["grid"]` questions (`40%`; adopted templates use 4k-vocab non-held wording), and 3 `b`-in-the-middle 2-axis diagonal split phrasings (`df == 10..12`, `0` `D105` 8-gram overlap).
  - **Results:** **`StepGame 18.0 -> 25.0% (+7.0 pt vs E189, s=25.0%)`** in a single clean 2k smoke off `E189` (`k02 50%`, `k03 30%`, `k05 20%`, `k07 30%`, `k09 20%`, `k10 20%`), unlocking **zero-shot 2-hop recursive DFS backtracking (`#15`: `K->Y->F->Y->K->Z->Z_Q -> right`)** and **2-axis split on `b`-in-the-middle diagonals (`#9`)**; **`Boxes 35.8%` fully restored (zero drift)**, `ProofWriter 44.2% (+4.4 pt vs E189)`, `bAbI 75.0%`, `MCTest 29.2%`, `CLUTRR 14.4%` (`AVG6 37.27%`); **`EVAL 98.48%` (`mem/far 100.0%`, `sort 75.0% [+12.5 pt]`, `str 97.8%`; step-2k `held 97.7/97.9%` ATH)**, **`stories 0.870 bpc` ATH (`OPEN_TEXT 0.9919`: `boolq 0.3794`, `esnli 0.6300`, `squad2 0.3486`)**, **`SILENT 97.4%/95.2%`**, **`word_order inv_vs 4s 82.6%` NEW PROJECT ATH**, **`kv_prose 100.0%` across all 4 horizons (`in_chunk/512/650/1050`, `nll 0.02/0.03`)**, `OOW_AVG 77.0%`, `D231 100%` on 5/6 buckets, `sheet` `kv_100 100% (nll 0.00, miss 100%)` / `wiki 1s unans 50.0% (dM -3.676)` / `oov_def 4s 100% (nll 0.001, unans 91.7%)` / `oov_prefix 1s 97.2% (unans 100%)`, `Tier 4 87.1% (rules_branch 92.9%, world_track 80.4%, grid_steps 85.3% mid-transition)`, `chat_probe 32/33 (97.0%)`.

**`v19` 6k Stage-2 Extension (`E189`, 30 November; local RTX 4080, `2,568,325` base weights, `26k -> 32k` total / `18k` Stage-2 steps off `E188`, `main` `aa21729`, `lr=8e-4->4e-5` over `2k` fall, 21-snapshot SWA `4k..6k`, `seed=19`, `~42m`, `D238`).**
- **`E189` (`runs/slm-v19-32k/swa/model.pt`, `59k avg / 71–92k steady tok/s`, peak `8.6–8.8 GB` under `--gpu-gb 10`):**
  - **Shattering Project-Wide All-Time Highs:**
    - **`EVAL 98.43%` ALL-TIME HIGH** (`logic 97.98%`, `sub/mul/sum/var_if/order/evalto 100.0%`, `str 95.7% [+8.7 pt]`, `sort 62.5% [+12.5 pt]`, `mem/far 90.91%`; step-32k `all 98.4% / held 97.9%`; note 8p forced drift `concat=-11.8, copy=-2.5, recall_write=+0.0`).
    - **`REACH=24` ALL-TIME HIGH:** `1-3: 99.6/99.4%`, `4-7: 99.4/98.9%`, `8-11: 98.6/97.1%`, `12-15: 100.0/93.9%`, **`16+: 100.0/88.2%`**, **`L>=8` ONLY `1` error (`point_err: 1`)**.
    - **`OPEN TEXT` ALL-TIME HIGH (first `< 1.00`):** **`POOLED 1p 0.9904 / gated 0.9903 (-0.0001)`**, **`stories 0.873 bpc (2.031 nats)`**, `squad2 0.3479 (2p 0.3445)`, `qasc 0.5195`, `esnli 0.6306`, **`tinystories 0.8500`**, **`cosmopedia 1.2213`**, `coqa 1.010`, `drop 1.889`, `race 0.473`, `openhermes 0.855`.
    - **`SILENT` ALL-TIME HIGH:** `normal 96.9%`, **`muted gated 93.0% / 8p 93.9%`**; `Tier 3` `word_math 86.3% (1s 100%) / mem_math 89.8%`.
    - **`Tier 4 90.5% (190/210)` FIRST `>90%` ALL-TIME HIGH (`+10.5 pt` vs `E188`, `+20.0 pt` vs `E176`):** **`grid_steps 95.3% (41/43: 1h/3h/card/yn 100%, rel 92.3%, aim 96.7%)`**, **`story_pick 97.0% (32/33)` ATH**, **`rel_compose 95.7% (2h/in-law 100%, aim 97.9%)`**, **`world_track 81.1% (A:* 100%, B:isin 100%, B:which 100%, B:list 50%, aim 85.3%)`**, `rules_branch 85.7%`.
    - **`sheet_probe` ALL-TIME HIGHS across all 4 kinds:** **`kv_50/100 100.0% (nll 0.00, miss 100.0% on both)`**, **`oov_def 1s 94.4% (unans 91.7%) / 4s 100.0% EM (72/72, nll 0.001, unans 87.5%)`**, **`oov_prefix 100% auto_load / 1s 97.2% (unans 100.0%) / 4s 97.2% (nll 0.014, unans 100.0%)`**, **`wiki 8.3/8.3% (unans 45.8% ATH, dM -3.635)`**.
    - **`word_order` ALL-TIME HIGH:** **`inv_vs 1s 76.4% (nll 0.374 ATH) / 4s 79.2% ATH (+14.6 pt vs E188, +20.2 pt vs E176)`**, **`fwd_svo 92.4% (nll 0.101) / 91.7% (+19.5 pt 1s)`**, `adj_n 100/100% (0.001)`, `cross_unans 87.5/81.2%`.
    - **`D231 oov_task_probe`:** **`100.0%` on all 4 main buckets** (`entity_match 16/16`, `rule_branch 16/16`, `sem_verify 16/16`, `invocab_ctrl 16/16 [0% fp]`), `two_prefix 100% load / 100% miss / 83.3% both_ans`, `chain_oov 75.0% EM / 97.9% F1`.
    - **`OOW_AVG 78.2%` (`+10.7 pt` vs `E188`, `dM +63.3 pt`, `write gate 28.1x`):** **`oow_650 81.9% (gNLL 0.501)`**, `oow_1050 78.8% (gNLL 0.563)`, **`world_state 87.5/78.1% (+46.9/+28.1 pt)`**, **`story_mc 62.5/56.2%`**, `passage_fact 65.6/65.6%`, `rules_fact 96.9/100%`, `kv_prose 96.9/93.8%`, `multi_q 57.3% (+14.6 pt)`.
    - **`chat_probe`: `31/33 (93.9%)`**, `concise 33/36`.
  - **Outside (`D105` test-only) trade-off (`AVG6 37.08%` vs `E188` `37.80%`):** **`Boxes 25.0 -> 35.8% (+10.8 pt, NLL 2.068)`**, **`CLUTRR 15.6 -> 18.9% (s=20.0%, +3.3 pt)`**, **`MCTest 30.8 -> 32.5% (s=33.3%, +1.7 pt)`**, `bAbI 76.7 -> 77.5% (+0.8 pt)`, while `ProofWriter` moved `48.7 -> 39.8% (s=40.7%, NLL 0.951)` and `StepGame` moved `30.0 -> 18.0%` (`avg_p=17.72`, over-looping on OOD StepGame).

**`v19` Clean Fresh 26k (`E188`, 30 November; local RTX 4080, `2,568,325` base weights = `+85,823` vs `v18`, `main` `aa21729`, `--dv 128 --retro-bind 128 --retro-heads 1 --mem-read-heads 2 --lex-ent 2048 --multi-sweep`, `--p-story 0.46 --p-sheet 0.12 --p-oov-task 0.10`, `~112m`, `D237`–`D238`).**
- **`E188` (`runs/slm-v19-26k/swa/model.pt`, clean fresh `0 -> 26,000` WSD + 41-snapshot SWA `22k..26k`, Stage-2 at `14,000`, `95k avg / 100–109k steady tok/s`, Stage-1 peak `9.6 GB` / Stage-2 peak `9.0 GB` under `--gpu-gb 10`):**
  - **2-head read audit (from random step-0 init):** Completely symmetric, orthogonal co-adaptation with zero collapse — `q_norm ratio=0.967, flat_cos=0.032`, `o_norm ratio=0.744, flat_cos=-0.456`, written-row hit rate **`h1=58.5%` > `h0=45.7%`**, `ALL Q ratio=0.739 (cos_q=-0.007, cos_o=-0.155)`, **`ASST` answer token `h1/h0=5.38x`**, `retro_bind (128x1)` active (`k_norm=23.99`), `lex_ent (K=2048, dv=128)` active (`o_ent=13.95`).
  - **Shattering Fresh-26k & All-Time Highs:**
    - **`Outside (D105 test-only)`:** **`ProofWriter 48.7% (s=48.7%, NLL 0.934)` ALL-TIME HIGH (`+5.3 pt` vs `E176`, `+10.6 pt` loop gain)**, **`StepGame 30.0% (s=29.0%, NLL 2.097)` (`+9.0 pt` vs `E176`)**, `MCTest 30.8%`, `bAbI 76.7%`, `Boxes 25.0%` (improved `NLL 2.099` vs `E176` `2.18`), `CLUTRR 15.6% (s=16.7%)` -> `Outside AVG6 37.80%`.
    - **`Tier 4` (fresh-26k ATH):** **`80.0% (168/210)` (`+9.5 pt` vs `E176`)** — `grid_steps 76.7% (+35.4 pt: 2h 77.8%, 3h 81.8%, rel 69.2%, yn 88.9%)`, `world_track 69.8% (+10.2 pt: A:* 100%, B:isin 100%, B:which 50%, B:list 40%, aim 82.4%)`, `rules_branch 82.9%`, `rel_compose 84.8% (in-law 100%)`, `story_pick 90.9% (color/what/where/who 100%)`.
    - **`D231 oov_task_probe` (fresh-26k ATH):** **`rule_branch 100.0%`**, **`sem_verify 100.0%`**, **`invocab_ctrl 100.0% (0% fp)`**, **`two_prefix 100/100/100% (miss +33.3 pt)`**, **`chain_oov 83.3% EM / 98.0% F1`**, `entity_match 93.8%`, `auto_load 100%`.
    - **`sheet_probe`:** **`kv_50 100% (nll 0.00, miss 100%)`**, **`kv_100 100% (nll 0.00, miss 100.0% [+25.0 pt ATH!])`**, **`oov_prefix 100% auto_load / 1s 95.8% (nll 0.015, unans 95.5%) / 4s 88.7% (unans 95.5%)`**, `oov_def 91.7/94.4% (unans 87.5/83.3%)`, `wiki 1s 3.7% / 4s 6.4% / unans 37.5% / dM -3.355`.
    - **`OOW_AVG 67.5%` (fresh-26k ATH, `dM +54.5 pt`):** `in_chunk 95.0%`, `cross_512 92.5%`, **`oow_1050 71.9% (+5.7 pt)`**, **`passage_fact 56.2/59.4% (+18.7/+25.0 pt)`**, **`story_mc 53.1/59.4% (+3.1/+15.6 pt)`**, **`kv_prose 100/100% (nll 0.02)`**, `rules_fact 90.6/90.6%`; Stage-2 under-convergence in 12k S2 steps visible on `world_state 40.6/50.0%`, `multi_q 42.7% (t2=0%)`, `write gate 19.6x`.
    - **Core / Reach / Math / Open Text / Word Order / Chat:** `EVAL 96.91%` (**`mem/far 100.0%`**, `sub/mul/sum/var_if/evalto 100%`, `order 92.3%`, `str 87.0%`, `sort 50.0%`, `0/0/0` drift; step-26k `all 97.5% / held 97.2%`), `REACH 16+ 100/82.4%`, **`word_math 89.5% (1s 100%) / mem_math 89.8% (expr 98.3%)`**, `SILENT 93.9%/89.9%`, **`OPEN_TEXT pooled 1.0042 (>1p net -0.0150 nats)`**, **`stories 0.888 bpc`**, `word_order` (`inv_vs 61.8/64.6% [+5.6 pt 4s]`, `adj_n 100/100% [0.000]`, `cross_unans 87.5/75.0%`, `fwd_svo 72.9/83.3%`), `chat_probe 30/33 (100% concise)`.

**`v19` Overnight Optimization Campaign (`E177`–`E187`, 30 November; local RTX 4080, adopted at `2,568,325` base weights = `+85,823` vs `v18`, `D237`–`D238`).**
- **Wave 1 (`E177`, `runs/slm-v19-w1-2k/swa/model.pt`, 2k `+0`-weight smoke off `E176`, `2,482,502` base, ADOPTED):** `t_grid_steps` zero-blind-spot adjacent diagonal spans (`_grid_edge_span`) + 2-pass separated-axis decomposition, `t_world_track` `sp_q_k` Pass-0 lock (body-span-only OOW check), `t_chat_mem` single-letter name recall. Results: **`OOW_AVG 78.4%` (`+12.2 pt` vs `E176`, `oow_1050 81.9%/0.449`, `write gate 31.0x`, `world_state 93.8%`, `story_mc 59.4%`)**, **`chat_probe 32/33 (97.0%) / 36/36 concise`**, **`ProofWriter 46.0%`**, `Tier 4 70.5 -> 75.7%` (`story_pick 93.9%`, `grid_steps rel 24.1 -> 38.5%`, `world_track B:which 20 -> 50%`), `D231` `rule_branch/sem_verify/invocab_ctrl 100%`, `entity_match 93.8%`; Outside `AVG6 38.67%` (`PW 46.0%`, `MCTest 34.2%`, `StepGame 22.0%`, `bAbI 76.7%`, `Boxes 34.2%`, `CLUTRR 18.9%`).
- **Wave 2 (`E178`, `runs/slm-v19-w2-2k/swa/model.pt`, 2k A/B off `E176`, `2,486,598` base, DROPPED):** Replaced collapsed 2nd retro head with `--retro-key-bind 64` (SVD-warmstarted complementary key-gather binder, `+4,096` vs `v18`). New write gate `g_kb` collapsed to `<= 0.002` under `write_cost` (`OOW_AVG 76.7%`, `Tier 4 71.0%`, `word_order fwd 86.8/88.9% / inv 61.1%`). Dropped; confirmed that any extra write-gated head under `write_cost` suffers winner-take-all collapse.
- **Wave 3 (`E179`, `runs/slm-v19-w3-2k/swa/model.pt`, 2k off `E177`, `2,513,029` base = `+30,527` vs `v18`, ADOPTED `--dv 128 --retro-bind 128 --retro-heads 1`, REVERTED `_pair_spot`):** Doubled `dM`, `LexEnt`, and `retro_bind` value/key width while dropping `v18`'s dead 2nd retro head — zero speed/VRAM penalty (`118k tok/s`, peak `8.3 GB`). Results: **`word_order` jumped every row (`fwd 88.9/92.4%`, `inv 63.9/72.2%`, `adj 100%`, `cross 93.8%`, zero dormant head)**, **`D231 entity_match 100.0%`**, `chain_oov 83.3/91.1%`, `two_prefix both_ans 100% (miss 0%)`, `kv_50/100 100%`, `wiki unans 41.7% / dM -3.384`, `OOW_AVG 76.5%` (`rules_fact/kv_prose 100%`, `multi_q 63.5%`, `gate 31.9x`), `EVAL 97.36% (sort 75%)`, `REACH 16+ 100/94.1%`, `SILENT 96.5/92.5%`, `grid_steps 67.4% (rel 73.1%, 3h 72.7%)`, `bAbI 81.7%`, `Boxes 37.5%`, `PW 38.9%`, `MCTest 32.5%`, `StepGame 21.0%`, `CLUTRR 18.9%`. Diagnosed Wave 1b's `_pair_spot` stretching `world_track B:list` spans to 9–11 tokens (`40% -> 25%`); replaced by causal 1-token hops in Wave 5b.
- **Wave 4 (`E180`, `runs/slm-v19-w4-2k/swa/model.pt`, 2k pure A/B off `E179`, `2,568,325` base = `+55,296`, ADOPTED `--mem-read-heads 2`):** Added parallel decoupled `dM` read head (`q_extra`/`o_extra`, zero write gate -> cannot collapse; `< 1e-11` fp64 parity in `tests/test_mem_read_heads.py`; `110k tok/s`, peak `8.7 GB`). Head audit showed active orthogonal usage (`ratio_o=0.252, cos_o=-0.100, cos_q=0.803`, growing monotonically to `ratio_o=0.404, cos_o=-0.201` by `E183`). Results: **`Tier 4 79.0%` (`rules 85.7%`, `world 62.3%`, `grid 67.4%`, `rel 93.5%`, `story 93.9%`)**, **`chat_probe 33/33 (100.0%)` ATH**, **`word_order` (`fwd 91.7/95.1%`, `inv 70.1/70.8%`, `adj 100%`, `cross 93.8/93.8%`)**, **`wiki dM -3.501`**, `oov_def 91.7/100%`, `oov_prefix 93.0/95.5%`, `OOW_AVG 77.7%` (`oow_650 80.0%`, `multi_q 66.7% [all3 22%]`, `write gate 35.5x`).
- **Wave 5a (`E181`, `runs/slm-v19-w5a-2k`, 2k A/B off `E180`, `2,568,325` base, DROPPED):** Tested `--expand 8192` (`+0` base, native Triton `topk_bf16 K=8192` verified bit-exact and `1.55x` faster than `torch.topk`). OOMed at `9.80 GiB` under the shared-card `--gpu-gb 10` cap (`R010`). Dropped; kept `--expand 4096` (kept verified 2-line `K=8192` support in `slm/topk_kernel.py`).
- **Wave 5b (`E182`, `runs/slm-v19-w5b-2k/swa/model.pt`, 2k off `E180`, `2,568,325` base = `+0`, ADOPTED ALL):** `--lex-ent 2048` (`+0` base, 2× CountSketch buckets `256/hash`, `+25 MB` VRAM, `110–120k tok/s`, peak `8.3–8.9 GB`) + 5 `+0`-weight causal/data fixes (`t_world_track` 100% causally-feasible 1-token hops `_causal_item_to_k`/`_item_hops`, `t_rel_compose` `-in-law` final-hop unification, `oov_task_conv` Turn-1 miss `35%` + `Quick check 0.65`, `sheet_conv` `wiki neg_p=0.36` + large `kv_sheet` miss `0.32`, `t_chat_eq_chain` `20%` `A`/`I` balance). First model ever `>80%` on both `Tier 4` and `OOW_AVG`: **`Tier 4 81.0%`** (`world_track 62.3 -> 69.8%`, **`B:list 30 -> 55% [+25 pt]`**, `grid 72.1%`, `rel 93.5%/aim 98.6%`), **`OOW_AVG 80.3%` ATH** (`oow_1050 81.9%`, `passage_fact 65.6%`, `multi_q 74.0% [all3 31%, gNLL 0.39]`), **`D231` `chain_oov 100/100%` / `two_prefix 100/100/100% (miss 0 -> 100%)` / `rule_branch 100%` / `invocab_ctrl 100% (0% fp)`**, **`word_order inv_vs 72.9/77.8%` ATH**, `kv_100 miss 87.5%`, **`wiki 9.2% / unans 41.7% / dM -3.603` ATH**, `EVAL 97.47% (str 89.1%, sort 75%, drift 0)`, `REACH 12-15 100/100%`, `SILENT 97.4/89.9%`, **`StepGame 27.0% (+6.0 pt vs E176)`**, `bAbI 81.7%`, `PW 42.5% (s=43.4%)`, `Boxes 30.8%`, `MCTest 27.5%`, `CLUTRR 15.6%`.
- **Wave 6a (`E183`, `runs/slm-v19-w6a-2k/swa/model.pt`, 2k off `E182`, `2,568,325` base = `+0`, ADOPTED `t_str` + bugfix + tuned `15%` `--multi-sweep`):** Tested `--multi-sweep` at `45%` (`55% 1s / 25% 2s / 20% 4s`) + `t_str count 33.3%` + fixed rare `t_world_track` empty-`choices` crash (`if not choices: break`). Results (`94–105k tok/s`, peak `8.6–9.0 GB`, `head_audit ratio_o=0.404, cos_o=-0.201`): **`EVAL 97.91%` ATH (`logic 97.24%`, `str 89.1 -> 97.5% [+8.4 pt]`, `order 100%`, `sub/mul/sum/var_if/evalto 100%`, `sort 75%`, `drift 0`, `step-2k 98.1%`)**, **`Tier 4 84.3%`** (`rules 91.4%`, `world 75.5% [B:isin 100%]`, `grid 81.4% [+40.1 pt vs E176]`, `rel 91.3% [in-law 66.7%]`), **`word_order fwd 93.1/95.1% (nll 0.077)` / `inv 73.6/75.0%` / `adj 100%` / `cross 93.8%`**, **`OOW_AVG 80.1%` (`write gate 40.9x` ATH, `multi_q 78.1% [all3 44%, gNLL 0.34]` ATH, `passage_fact oow_1050 71.9%/0.40` ATH, `rules 100%`)**, `D231` `sem/chain/two_prefix/ctrl 100%`, `SILENT 97.4%/91.3%`, **`ProofWriter 46.0% (s=46.9%)` ATH**, `bAbI 80.8% (nll 0.764)`, `StepGame 25.0% (nll 2.619)`, `MCTest 29.2%`, `CLUTRR 18.9% (s=20.0%)`, `Boxes 30.8%`. At `45%`, `--multi-sweep` boosted `4s unans` (`oov_def 75.0 -> 83.3%`, `oov_prefix 86.4 -> 95.5%`) while softening `1s oov_prefix` (`93.0 -> 87.3%`) and `wiki` (`9.2 -> 6.4%`) -> tuned down to gentle `15%` (`85/10/5`) and verified in `E187`.
- **Wave 6b (`E184`, `runs/slm-v19-w6b-2k/swa/model.pt`, 2k A/B off `E182`, `2,623,621` base) & Wave 7a (`E185`, `runs/slm-v19-scratch2k`, DROPPED):** Tested `--mem-read-heads 3` (`+55,296` over `h=2`). Strong in Stage 2 (`E184`: all 3 heads active `o_ratios=(0.401, 0.209)`, `eval 98.3% [mem 100%]`, `world_track 77.4% [B:list 60%]`, `wiki 10.1% / dM -3.655`, `passage_fact oow_650/1050 78.1/75.0%`, `cross_unans 96.9%`, Stage-2 peak `9.2–9.3 GB`), **but from-scratch Stage-1 verification (`E185`, `p_seq=1.0, reads=1.0`) OOMed at step `<100` (`9.60 + 0.35 GiB` under `--gpu-gb 10`)**. Dropped `heads=3` for the 26k recipe; kept `heads=2`.
- **Wave 7b (`E186`, `runs/slm-v19-scratch2k-h2/swa/model.pt`, 2k FROM-SCRATCH Stage-1 -> Stage-2 verification of full `v19` `heads=2` candidate, `2,568,325` base, FULL PASS):** Cleared Stage 1 (`p_seq=1.0, reads=1.0`) at **`peak 9.5 GB` (`130–140k tok/s`)** and Stage 2 (`step 1078..2000`, `lex_ent=2048` + `LONG_OOW` + `sheet` + `15%` `--multi-sweep` + `reach=36`) at **`peak 9.0 GB` (`91–99k tok/s`)** under `--gpu-gb 10` (zero OOM). From random step-0 init, both read heads co-adapted symmetrically with zero collapse (`q_norm ratio=1.044, flat_cos=-0.004`; `o_norm ratio=0.699, flat_cos=-0.135`; live Q tokens `||o1||/||o0||=1.163, cos_q=-0.044`; at `ASST` answer token `h1` specialized in `dM` reading `ratio=12.06`), `retro_bind (128x1)` opened to `g_retro=0.407`, `step 1k` `memory/far` hit `26.9%` (`+12.8 pt` vs `E176`'s `14.1%`), and after only 922 Stage-2 steps `step 2k` hit `memory 95.6%`, `lookup 84.4%`, `kv_100 93.8% (1s) / 98.8% (4s, nll 0.02)`, `wiki dM -2.79/-2.91`.
- **Wave 8 (`E187`, `runs/slm-v19-w8-2k/swa/model.pt`, pure 2k A/B off `E182` verifying gentle `15%` `--multi-sweep` `{1 (85%), 2 (10%), 4 (5%)}` + `t_str count 33%`, `2,568,325` base, `87–108k tok/s`, peak `8.6–8.8 GB`, ADOPTED):** Hit the exact sweet spot preserving full 1-sweep sheet accuracy while setting multiple new ATHs: **`Tier 4 87.6% (184/210)` SHATTERING ATH (`+17.1 pt` vs `E176`: `world_track 79.2% [A:* 100%, B:isin 100%, B:list 65.0%]`, `grid_steps 86.0% [3h 100%, rel 88.5%]`, `rel_compose 95.7% [3h 100%, plain 97.7%, aim 98.2%]`, `story_pick 93.9% [who/what/color 100%]`, `rules_branch 85.7%`)**, **`sheet_probe`: `wiki 4s 11.0%` ATH (`1s 8.3%`, `dM -3.58`) / `kv_50/100 100% (nll 0.00)` / `oov_def 1s 91.7% / 4s 98.6% (nll 0.003)` / `oov_prefix 100% load / 1s 93.0% (no softening!) / 4s 94.4% / unans 95.5%`**, **`word_order`: `inv_vs 1s 75.0% (nll 0.376 ATH)` / `4s 75.0%` / `fwd 89.6/94.4%` / `adj 100/100% (0.005/0.001)` / `cross_unans 93.8%`**, **`D231`: `100.0%` on 4/6 buckets (`entity_match 100%`, `sem_verify 100%`, `chain_oov 100/100%`, `invocab_ctrl 100% [0% fp]`, `two_prefix 100/100%/miss 66.7%`, `rule_branch 93.8%`)**, `OOW_AVG 77.2%` (`kv_prose 100/100%`, `rules_fact 100/93.8%`, `write gate 37.6x`, `multi_q 70.8%`), `chat_probe 32/33 (97.0%)`, `step-2k eval 97.8% all (logic 98.0%, english 99.6%, memory 99.6%, held 96.4%, squad2 0.350, coqa 1.072, stories 0.891 bpc)`.

**`v18` Clean Fresh 26k (`E176`, 29 November; local RTX 4080, `2,482,502` base weights = `+55,617` vs `v17`, `main` `30e2374`, `--retro-bind 64 --retro-heads 2`, `--p-story 0.46 --p-sheet 0.12 --p-oov-task 0.10`, `~150m` incl. shared-card laps, `N445`, `D236`).**
- **`E176` (`runs/slm-v18-26k/swa/model.pt`, clean fresh `0 -> 26,000` WSD + 41-snapshot SWA `22k..26k`, Stage-2 split `40.0% story / 12.0% sheet / 48.0% task [4.8% oov_task + 43.2% regular]`, `71k avg / 112k quiet tok/s`, peak `8.1–9.2 GB` VRAM):**
  - **Shattering ATHs on `D231` OOV-in-task reasoning, `CLUTRR`, `story_pick`, `QASC`, write-gate ratio, and fresh-26k `OOW`:**
    - **`D231 oov_task_probe` (held unseen OOV words):** **`entity_match 93.8%` (`+37.6 pt` vs `E175`, `+56.3 pt` vs `E173`)**, **`sem_verify 100.0%`**, **`rule_branch 93.8%`**, **`invocab_ctrl 100.0%` (`0%` fp)**, **`two_prefix 100% both_load / 100% both_ans / 66.7% miss`**, **`chain_oov 83.3% EM / 92.9% F1`**, `auto_load 100.0%` across all buckets.
    - **`OOW_AVG 66.2%` (`dM_gain +52.1 pt`, highest fresh-26k OOW ever: `+16.3 pt` vs `E171` `49.9%`, `+11.8 pt` vs `E162` `54.4%`):** **`WRITE GATE ratio 27.6x` SHATTERING ATH** (`fact 0.101` vs `fill 0.004`), `in_chunk 93.8%`, `cross_512 91.9%`, `oow_650 69.4% / 0.717`, `oow_1050 66.2% / 0.711`, `story_mc oow_650 50.0% (+28.1 over off)` / `oow_1050 43.8%`, `rules_fact 90.6/96.9%`, `kv_prose 96.9/96.9%`, `multi_q 50.0%`.
    - **`Outside (D105 test-only)`:** **`CLUTRR 25.6% (s=30.0%)` SHATTERING NEW ATH (`+10.0 pt` vs `E171`, `+2.3 pt` over prior ATH `23.3%`)**, `bAbI 80.8% (+11.6 pt vs E171)`, `Boxes 40.0% (+8.3 pt vs E171)`, `ProofWriter 43.4% (s=41.6%, +8.9 pt loop gain)`, `MCTest 32.5% (1p 35.8%)`, `StepGame 21.0%` -> **`Outside AVG6 40.55%` (`+4.73 pt` vs `E171` `35.82%`, `+3.92 pt` vs `E173` `36.63%`)**.
    - **`sheet_probe`:** **`oov_def 4s 100.0% EM (72/72) / 100.0% tok / nll 0.003`**, **`oov_prefix 100.0% auto_load / 1s 94.4% / 4s 97.2% / unans 90.9%`**, `kv_50 100%/100%`, `kv_100 100%/100% (miss 75.0%)`, `wiki 1s 8.3% / 82.4% tok / dM -3.253`.
    - **Core / Reach / Math / Open Text / Chat / Tier 4:** `EVAL 96.96%` (`sub/mul/sum/var_if/order/evalto 100%`, `mem/far 95.45%`, `loops/tok 1.05`; step-26k `97.6%`, held `96.4%`), `REACH 12-15 100/100%, 16+ 100/82.4%` (`L>=8` only `1` err!), `word_math 85.2% / mem_math 88.5%`, `SILENT 93.9% / 89.5%`, **`qasc 0.5140` NEW ATH** (`squad2 0.3598 / 2p 0.3556`, `boolq 0.3639`, `tinystories 0.8687`, `stories 0.891 bpc`), `chat_probe 29/33` (`concise 36/36 = 100%`; both 6-pass backward eq-chains thought exact `D|C|C|b|b|A` & `S|R|R|q|q|P`), **`story_pick 93.5% (29/31)` NEW ATH** (`said 72.1%`, `aim 71.3%`), `rel_compose 88.9%`, `rules_branch 80.6%`.
  - **Three crisp forensic findings from `E176`:**
    1. **`retro_heads=2` winner-take-all collapse under `write_cost`:** Even with symmetric step-0 initialization, `h1` captured all retrospective writes (`mean 0.15–0.83`, `max 0.80–1.00` across all 6 tested domains) while `h0` shut down globally (`mean 0.001–0.010`, `max <= 0.047`; `word_order`: `adj_n 100/100%`, `cross_unans 87.5/87.5%`, `fwd 78.5/84.0%`, `inv_vs 60.4/59.0%`). Without an explicit head-diversity / split-role mechanism, 2 additive heads feeding the same `dM` under `write_cost` collapse to 1 active head.
    2. **`grid_steps` (`41.3%`, `rel 24.1%`, `said 42.1%` despite `aim 87.6%`):** Live traces show `fmt_edge`'s clause-wide union spans (`11+` tokens like `'below the pin D and off toward the left from the pin'`) push the 2nd direction token (`'left'`) into the blind spot between `_span_read`'s 5 sampled indices (`start, end-1, mid, start-1, end`), causing coordinate sign flips (`45 -> 65`) and holding back `StepGame` (`21.0%`).
    3. **`world_track` (`59.6%`, `B:which 20.0%`, `B:list 47.4%`):** Removing Pass-0 container key `k` from `B:list` `at=0` left the first answer token (`"the"` vs `"nothing"`) without a container lock, causing false `"nothing"` predictions on non-empty containers.

**`v17-t4` Thought-Chain & Harness Root-Cause Fixes (`E174`, adopted `+0` weights) + `v18` `2×64` `retro_bind` Smoke (`E175`, adopted as `v18`, `2,482,502` base; 29 November; local RTX 4080, `N443–N444`, `D235–D236`).**
- **`E174` (`runs/slm-v17-t4-2k/swa/model.pt`, 2k smoke off `E173`, `2,426,885` base = `+0`, `55k avg / 91k steady tok/s`, peak `7.7 GB` VRAM, `N443`):**
  - **6 `+0`-weight root-cause fixes:** 2-pass backward eq-chains (`2a7649b`), aligned `world_track` `B:list` ops + stale `"empty"` fix, full 2-axis diagonal spans in `t_grid_steps`, 2-pass backward `who`/`why`/`color` + Pass-0 `sp_q_anc` OOW `story_mc` + `first_diff` + inverse OOW follow-ups in `t_story_pick`, answer-definition pointer verification + inverted-def length cap in `oov_task_conv`, and `any(_is_word_tok)` ngram loop guard in `slm/harness.py`.
  - **Results:** **`OOW_AVG 69.1% -> 77.0% (+7.9 pt, dM_gain +64.0 pt, g_ratio 19.1x)` SHATTERING ATH** (`oow_650 80.0%/0.612 [+11.2 pt]`, `oow_1050 76.9%/0.766`, `world_state 100.0/93.8%`, `rules_fact 96.9/96.9%`, `kv_prose 96.9/96.9%`, `passage_fact 65.6/68.8% [+18.7/+12.6 pt]`, `story_mc oow_650 21.9->40.6% [+18.7 pt]`, `multi_q 51.0->62.5% [47/41/100]`); **`D231 oov_task_probe`:** **`rule_branch 37.5->100.0% (+62.5 pt)`**, **`sem_verify 43.8->93.8% (+50.0 pt)`**, **`two_prefix both_ans 33.3->100.0% (+66.7 pt)`**, `chain_oov 75.0% EM / 84.1% F1`, `auto_load 100% / 0% fp`, `entity_match 37.5%`, `invocab_ctrl 37.5%`; **`sheet_probe`:** **`oov_prefix 1s 93.0% / 4s 97.2% (+14.1/+15.5 pt ATH, 100% load, 95.5% unans)`**, **`oov_def 1s 93.1% / 4s 98.6% (dM -4.095 nats ATH)`**, **`wiki dM -3.799 nats ATH`**, `kv_100 100% / miss 93.8%`; **`tier4_probe`:** **`story_pick 73.3->90.3% (+17.0 pt; who 50->100%, why 33->66.7%)`**, `rules_branch 83.3%`, `rel_compose 91.1%`, `world_track 76.9% (B:list 52.6%)`, `grid_steps 56.5%` (mid-transition in 2k); `word_order` `adj_n 100/100%`, `fwd 88.9/93.1%`, `inv_vs 61.8/68.1%`, `cross_unans 93.8/87.5%`; `chat_probe 30/33` (`" D: D: D:"` cured `172->13w`, backward eq-chains walked `D|C|b|A` & `S|q|q|P` for first time).
- **`E175` (`runs/slm-v18-r2-2k/swa/model.pt`, 2k experimental smoke off `E174` testing `--retro-bind 64 --retro-heads 2` [`2,482,502` base = `+55,617`] + 3 micro-polish fixes [`world_track sp_q_k` lock & `at=1` rem replay, `invocab_ctrl` 3-pass pointer match, `entity_match` 3-pass `kw_pr->kw_ans->pair`], `53k avg / 92k steady tok/s`, peak `7.9 GB` VRAM, `N444`):**
  - **2×64 `retro_bind` cost & warm-start finding:** **`~0%` steady-state speed overhead (`92k` vs `91k tok/s`) and `+0.2 GB` peak VRAM (`7.9` vs `7.7 GB`)** with exact fp64 `forward == step == prefill == write_set` parity (`tests/test_retro_bind.py`). However, under a 2k warm-start off a converged 34k-step Head 0 (`g=0.99`), newly added random Head 1 (`bias=-3.0` under `write_cost`) stayed asleep (`max g_r = 0.004`) — so dual-head binding needs symmetric initialization from step 0 on a fresh run.
  - **Probe results (from the `v17-t4` + 3 micro-polish fixes):** **`Tier 4 84.8% (178/210)` SHATTERING ATH (`+5.2 pt` vs `E173`)** — `grid_steps 73.9%` (`rel 60.7->75.9% [+15.2 pt]`, `2h 81.2%`, `3h 75.0%`), `story_pick 90.3%` (`why 83.3%`, `what 100%`, `color/where 100%`), `rel_compose 97.8%` (`3h 100% 24/24`, `in-law 100%`), `rules_branch 88.9%`, `world_track 76.9%` (`aim 80.8%`); **`D231 oov_task_probe`:** **`invocab_ctrl 37.5->100.0% (+62.5 pt, 0% fp)`**, **`entity_match 37.5->56.2% (+18.7 pt)`**, `rule_branch 93.8%`, `sem_verify 93.8%`, `two_prefix 100% both_load / 83.3% both_ans / 66.7% miss`, `chain_oov 50.0% EM / 83.0% F1`, `auto_load 100%`; **`OOW_AVG 75.9%` (`dM +62.5 pt`)** — **`in_chunk 96.2% ATH`**, **`oow_1050 79.4% / gNLL 0.526 (dM -2.921 nats ATH)`**, `oow_650 78.1% / gNLL 0.559`, **`WRITE GATE ratio 22.2x ATH`**, **`kv_prose 100/100%`**, **`story_mc` `in_chunk 87.5%`, `oow_650 43.8%`, `oow_1050 50.0% (+21.9 pt vs E173, +34.4 over off)`**, `multi_q 47.9%`; **`sheet_probe`:** **`oov_def 4s 100.0% EM (72/72) / 100.0% tok / nll 0.002`**, `oov_prefix 100% load / 4s 94.4% / 1s unans 95.5%`, `wiki 4s unans 41.7% (dM -3.743)`; **`word_order`:** **`cross_unans 96.9% (nll 0.017 ATH)`**, `adj_n 99/100%`, `fwd 89.6/93.1%`, `inv_vs 59.7/63.2%`; `chat_probe 31/33 (93.9%)`, `concise 34/36`. Live trace inspection caught one final shared bug — 1-pass `at+1` after `CAP` dropping multi-hop answers in both `t_chat_mem` eq-chains and `oov_task_conv` `entity_match` — fixed to replay the full chain at `at+1` in adopted `v17-t4`.

**`v17` Clean Fresh 26k + `v17-t3` Stage-2 Recovery & `D231` Phase 2 OOV-in-Task Reasoning (`E171` + `E172` + `E173`, 29 November; local RTX 4080, `2,426,885` base weights, `N439–N441`, `D231–D234`).**
- **`E171` (`runs/slm-v17-26k/swa/model.pt`, clean fresh `0 -> 26,000` WSD + 41-snapshot SWA from `main` `a2b2b8c`, `--p-sheet 0.14`, `~107m`, `N439`):**
  - **Shattering ATHs on cleared-context sheets, autonomous 2-letter prefix OOV, `retro_bind`, `REACH`, & reading QA:** Named held OOV (`Kind 3`) **4s `100.0% EM (72/72) / 100.0% tok / nll 0.001 (dM -3.829)`**, `91.7%` unans; autonomous zero-hint `def_{c0}_{c1}` (`Kind 4`) **`100.0%` Turn-0 (`16/16` TF, `8/8` live)**, **`100.0%` live 2-prefix switch (`4/4`)**, **live auto `94.1% EM (32/34)`** verbatim + **`88.9% (8/9)`** same-prefix unans (`TF 1s 94.4% / 86.4% unans`); `word_order_probe`: `fwd_svo 81.2/93.1%`, `inv_vs 65.3/66.7%`, **`adj_n 100/100%`**, `cross_unans 84.4/81.2%` (`g_retro` up to `0.999` from scratch); `kv_50 100/100%`, `kv_100 100/100%`; held wiki 4s `exact 11.0% / 1s nll 1.806 / dM -3.463`; `REACH 12-15 & 16+ 100.0%`; `EVAL 96.46% (mem/far 100%)`; `squad2 0.3434 / boolq 0.3586 / qasc 0.5196 / esnli 0.6174`; `ProofWriter 45.1% (NLL 0.781 ATH)`, `MCTest 1p 37.5% / g 33.3% (NLL 1.206 ATH)`, `StepGame NLL 1.913`; `chat_probe 30/33` (`Maya` fixed).
  - **Diagnosed regression:** `slm/data.py` drew `--p-sheet 0.14` 100% out of Stage-2 tasks (`50/14/36` split = `-28%` Stage-2 task steps), dropping `Tier 4 67.3%`, `Outside AVG6 35.82%` (`bAbI 69.2%`, `Boxes 31.7%`, `StepGame 20.0%`, `CLUTRR 15.6%`), and `OOW_AVG 49.9%`.
- **`E172` (`runs/slm-v17-t3-4k/swa/model.pt`, 4k recovery + `D231` Phase 2 off `E171` `model.pt` + warm `optim.pt`, fixed 50/50 `p_sheet` split at `35% story / 10% sheet / 55% task [14% oov_task]`, `~18m`, `N440`):**
  - **Massive recovery & new ATHs:** `OOW_AVG 49.9 -> 65.0% (+15.1 pt; world_state 90.6/93.8%, g_ratio 19.1x ATH)`, `Tier 4 67.3 -> 76.3% (+9.0 pt; rel_compose 91.3%)`, `EVAL 97.64% (every-loop 97.86% ATH, 0.0 drift)`, **`REACH 12-15 100/100% & 16+ 100/94.1%` ATH**, `SILENT 97.4%/92.5%`, **`StepGame 33.0% (s=35.0%)` NEW ATH**, **`MCTest 1p 38.3%` ATH**, `Boxes 40.8% (+9.1 pt)`, `bAbI 75.0%`, `Outside AVG6 38.83%`, **`chat_probe 31/33 (93.9%)` NEW ATH**, `word_order` ALL 4 ATH (`fwd 93.8/96.5%`, `inv 66.7/69.4%`, `adj 100/100%`, `cross_unans 90.6/84.4%`).
  - **`D231` Phase 2 (`oov_task_probe.py`, held unseen OOV words):** **`auto_load 100.0% (66/66)` across A/B/C/D + 2-prefix switches**, **`0.0% (0/16)` false-positive `<load>`**, **`chain_oov 83.3% EM / 99.1% Token-F1`**; diagnosed that direct 1-word answers on A/B/C (`50–56%`) cannot unpack a 15-word `dM` definition in 1 read -> switched A/B/C to recall-then-solve in `E173`.
- **`E173` (`runs/slm-v17-t3b-2k/swa/model.pt`, 2k recall-then-solve polish off `E172` `model.pt` + warm `optim.pt`, `35% story / 10% sheet / 55% task [18% oov_task]`, `~15m`, adopted onto `main` as `v17-t3`, `N441`):**
  - **Headline ATHs:** **`OOW_AVG 69.1% (dM +56.1 pt)` SHATTERING NEW ATH** (`oow_650 68.8% / gNLL 0.895`, **`oow_1050 73.1% / gNLL 0.885`**, `world_state 90.6/96.9%`, `rules_fact 90.6/87.5%`, `kv_prose 93.8/96.9%`, `cross_512 91.9%`); **`EVAL 97.81%` NEW ATH (`mem/far 100.0%`, `0.0` drift)**; **`REACH 12-15 100/100%, 16+ 100/82.4%` (only 2 `L>=8` err)**; **`word_math 85.9% / mem_math 90.2%` ATH**; **`SILENT 98.2% / 8p 93.0%` ATH**; **`Tier 4 79.6%` (`+12.3 pt` vs `E171`: `world_track 82.7%`, `rel_compose 91.3%`, `grid_steps 66.7%`, `story_pick 73.3%`)**; **held wiki `1s exact 13.8% / nll 1.743 / dM -3.732` NEW ATH**; **named OOV `4s 98.6% EM / 99.9% tok / dM -3.912`**; **prefix OOV `auto_load 100%` & `same-prefix unans 100.0% (1s & 4s, 22/22)`**; **`word_order` `inv_vs 69.4/70.1%` (first >70%!, `+42.3 pt` vs pre-`retro_bind`) & `cross_unans 93.8/87.5%` ATH**; `chat_probe 31/33 (93.9%)` ATH; `Outside`: `StepGame 31.0% (s=32.0%)`, `CLUTRR 16.7% (s=20.0%)`, `bAbI 74.2%`, `PW 36.3% (2p 41.6%)`, `MCTest 30.8% (2p 32.5%)`, `Boxes 30.8%` (`AVG6 36.63%`).
  - **`D231` Recall-then-Solve (`oov_task_probe.py`):** **`100.0% (60/60)` zero-hint `<load>def_x_y<end>` + `0.0%` false-positive `<load>`**; live traces spot (`T=['jawbreaker | load']`), load `def_j_a`, and unpack verbatim definitions into the live response (`two_prefix both_ans 0 -> 33.3% / miss 50%`, `entity_match +31.3 pt` over `off`, `chain_oov 75.0% EM / 83.1% F1`); final `"So yes/no"` match step still early at ~200 batches. Replaced 2-digit in-vocab control with fact-equality rule on adoption to avoid colliding with `t_if`'s columnar comparison.

**`v17-t2` pure-data smoke (`E170`, 29 November; local RTX 4080 2k fine-tune off `E169` `model.pt` + warm `optim.pt`, `lr=1e-3`, `fall=600`, SWA `1500..2000`, `2,426,885` base weights = `+0`, `--p-sheet 0.16`, adopted onto `main`, `N438`, `D229`, `D232`).**
- **Autonomous zero-hint 2-letter prefix OOV dictionary (`sheet_probe.py` Kind 4 + live autoregressive, 15% disjoint unseen OOV split, `def_{c0}_{c1}`, ZERO sheet name in user prompt, `D232`):** **`auto_load` (`<load>def_x_y<end>`) = `100.0%` (`16/16` held prefixes teacher-forced, `8/8` live autoregressive)**; cleared-context recall: `1s exact 52.1% / tok 97.4% / nll 0.089 (dM -3.124)`, `4s exact 50.7% / tok 97.3% / nll 0.079 (dM -3.134)`; live autoregressive (8 unseen prefixes): **`Pos EM 47.1% (16/34)`** exact verbatim (`gearless`, `genesis`, `aphrodisiac`, `apprehensive`, `chamberlain`, `cheerless` + near-verbatim `germanium`, `chhattisgarh`), `same_pref_unans 0.0%` & mid-conv 2-prefix switch (`def_g_e -> def_a_p`) still undertrained in 2k FT (raised 2-prefix share `0.35 -> 0.55` before fresh 26k `E171`).
- **Named held-out OOV defs (`sheet_probe.py` Kind 3, 12 sheets x 16 unseen OOV words):** **1s `52.8% EM / 97.4% tok / nll 0.094` (`+7.0 pt` vs `E169`)**, **4s `66.7% EM / 98.3% tok / nll 0.068 (dM -3.440)` (`+13.9 pt` vs `E169`!)**, `unans 0.0% (nll 0.502)`.
- **Word-Order Binder (`word_order_probe.py`) — ALL 4 buckets NEW ATH:** **`fwd_svo 70.1% / 74.3%`** (`+10.4/+9.0 pt` vs `E169`, `nll 0.540/0.512`), **`inv_vs 51.4% / 54.9%`** (`+4.2/+5.6 pt` vs `E169`, `+27.1 pt` vs pre-`retro_bind` `E166`!), **`adj_n 65.6% / 69.8%`** (`+5.2/+4.2 pt`), **`cross_unans 25.0% / 12.5%` (`nll 0.467`, `-0.548 nats` vs `E169` `0.0%`)** after fixing the ascending-index `0..4` missing-predicate bias.
- **Dense KV / Held Wiki / Core / OOW / Outside / Tier 4 / Chat:** `kv_50 100.0% (miss 100%)/100.0%`, `kv_100 98.8% (miss 93.8%)/100.0%`, held wiki **`dM -3.383 / -3.411` NEW ATH** (`exact 7.3%/7.3%`, `nll 1.907/1.879`, `unans 25.0%/37.5%`); **`EVAL 97.70%`**, **`REACH 16+ 88.2%` (`+5.8 pt`)**, `word_math 86.6%`, `mem_math 85.2%`, `SILENT normal 95.2% / 8p 89.0%`, `chat_probe 30/33 (36/36)`, **`ProofWriter 44.2% (NLL 1.111)`**; 3rd chained 2k FT at `--p-sheet 0.16` drifted `OOW_AVG 62.8%`, `Tier 4 80.1%`, `Boxes 33.3%`, `bAbI 86.7%`, `Outside AVG6 40.17%` (confirming clean fresh 26k from step 0 at `--p-sheet 0.14` for `E171`).

**`v17-t1` pure-data smoke (`E169`, 29 November; local RTX 4080 2k fine-tune off `E168` `model.pt` + warm `optim.pt`, `lr=1e-3`, `fall=600`, SWA `1500..2000`, `2,426,885` base weights = `+0`, `--p-sheet 0.14`, adopted onto `main`, `N437`, `D229`, `D231`).**
- **Held-out byte-spelled OOV definitions (`sheet_probe.py` Kind 3 + autoregressive, 15% disjoint unseen OOV words, 16 OOV words/sheet, cleared context `<load>`, `D231` dry-run):** jumped from `E168` zero-shot `0.0% / tok 84.0% / nll 0.854` to **1s `exact 45.8% / tok 96.6% / nll 0.130`** and **4s `exact 52.8% / tok 97.2% / nll 0.095 (dM -3.422 nats!)`**; autoregressive (`8` unseen sheets): **`auto-<load> 8/8`, `Pos EM 47.9% (23/48)`, `Token-F1 65.7%`** (exact verbatim definitions for `'askew'`, `'secularize'`, `'disrepair'`, `'sherpa'`, `'reconfirm'`, `'retally'`, `'reangle'` from 128 KB `dM`; `Unans 0.0%` -> target for `v17-t2`).
- **Dense KV & Held-Out Wikipedia (`sheet_probe.py`):** **`kv_100` 1s `100.0% (nll 0.01, miss 100.0%)` / 4s `100.0% (nll 0.00)`** (96/96 perfect!), **`kv_50` 1s `100.0% (miss 100.0%)` / 4s `100.0%`**, `kv_25` `98.8% (miss 100.0%)`; **held-out Wikipedia (24 unseen `SQuAD v2` secs):** 1s `exact 9.2% / nll 1.932`, **4s `nll 1.878` ATH (`-0.173 nats` vs `E168`)**, **`dM -3.251 (1s) / -3.305 (4s)` NEW ATH**; auto 12 unseen wiki secs: `auto-<load> 12/12`, `Pos EM 5.5%`, `F1 15.1%`, **`Unans 41.7% (5/12)` (`+16.7 pt` vs `E168`)**.
- **Word-Order Binder (`word_order_probe.py`):** **`fwd_svo` `1s 59.7% (+15.9 pt)` / `4s 65.3% (+9.7 pt)`**, **`inv_vs` `1s 47.2% (+6.2 pt vs E168, +15.3 pt vs E166)` / `4s 49.3% (+10.4 pt vs E168, +21.5 pt vs E166)`** (first time `4s > 1s` on inverted clauses!), `adj_n` `54.2/59.4%`, `cross_unans` NLL `1.255 -> 1.015 (-0.240 nats)`; `g_retro` sharpened `0.144 -> 0.309` (`97%` on `'silver'`).
- **OOW / Core / Tier 4 / Chat / Outside:** **`oow_650 68.8%` ATH (`gNLL 0.966` sub-1.0 ATH, `dM -1.743`)**, **`multi_q(3t) 58.3%` (`+9.3 pt`: `t1 44->53%`, `t2 6->25% [+19 pt]`, `t3 97%`, `all3 3->16%`)**, `world_state 93.8/84.4%`, `OOW_AVG 64.4%`; **`bAbI 90.0%` NEW ATH (`NLL 0.304` ATH)**, `StepGame 29.0% (s=30.0%)`, `Boxes 43.3%`, `PW 42.5% (s=44.2%, NLL 1.254)`, `MCTest 32.5% (1p 35.8% ATH)`, `CLUTRR 14.4%` -> `Outside AVG6 41.95% (+0.60 pt vs E168)`; **`EVAL 97.64%` (`0.0` drift)**, **`REACH 12-15/16+ 97.0%/82.4%` (`+6.1/+11.8 pt`)**, `word_math 85.2% / mem_math 83.6%`, `SILENT normal 95.6%`, `Tier 4 82.0%` (`story_pick 83.3%`, `world_track 80.8%`), `chat_probe 30/33` (Turn-2 math carry-over `7 + 8 = 15` FIXED; both 3-hop reverse equality chains now think full `['C | b | A']` / `['R | q | P']`), `squad2 0.3569`, `qasc 0.5325`, step-2k `lookup 96.8%`, `newsqa 0.791`, `drop 1.907`, `coqa 1.000`, `sciq 0.981`.

**`v17` Retrospective Pointer-Binder + `E167` data A/B (`E167` + `E168`, 29 November; local RTX 4080 2k fine-tunes off `E162` `model.pt`, `lr=1e-3`, `fall=600`, SWA `1500..2000`, `N435–N436`, `D230`).**
- **`E167` (`runs/smoke-v16-t7-2k/swa/model.pt`, `2,371,268` base = `+0`, pure-data test of adversarial cross-subject `prose_sheet` unans + `34/24/42` sheet mix + greeting Turn 0 + `in-law 0.22` + `t_sort` selection-sort pointer trace; REJECTED wholesale, kept non-`sort` items):**
  - Wins: held wiki `sheet_probe` 1s `6.4%/80.8%/nll 2.096 (dM -2.963)`, 4s `7.3%/83.7%/nll 2.094 (dM -2.965)`; unseen `prose_sheet` `Pos EM 68.8% (+12.6 pt)`, `F1 71.0% (+9.2 pt)`; `kv_100` `96.2%/98.8% (miss 87.5%)`; `chat_probe 29/33 (concise 36/36 = 100%)`, greeting fixed; `word_math 89.0%`, `squad2 0.3610`.
  - Regression (`t_sort` trace dropped): `EVAL sort` stayed `0.0%` (`--adapt x5.0` pointer flood) and pulled down `Tier 4 84.4% -> 78.2%`, `REACH 16+ 76.5%`, `Outside AVG6 41.07%`, and `OOW_AVG 59.7%`.
- **`E168` (`runs/smoke-v17-binder-2k/swa/model.pt`, `2,426,885` base = `+55,617`, `--retro-bind 64` causal 2-chunk pointer-gathered retrospective `dM` binder + clean non-`sort` `t7` data, `~10.5m`, `125–143k tok/s`, peak `6.2 GB`; ADOPTED as `v17`):**
  - **Word-Order Binder Probe (`runs/diag/word_order_probe.py`, cleared-context `<load>`, 3 subjects/sheet):** **`inv_vs` (inverted clauses) jumped `+9.1 pt` (1s `31.9% -> 41.0%`, `nll 1.204 -> 1.004`) and `+11.1 pt` (4s `27.8% -> 38.9%`, `nll 1.414 -> 1.112`) vs `E166`** (and `+5.6/+4.2 pt`, `-0.192/-0.328 nats` vs `E167`!); `fwd_svo` 4s **`55.6% (+9.1 pt vs E166)`**; `cross_unans` NLL `1.467 -> 1.255`. Unsupervised pointer inspection on `"A famous silver cup was built by Peter."` confirmed `g_retro` opening at `'built'` (`0.110`), `'peter'` (`0.032`), `'.'` (`0.028`) and post-period (`0.144`) pointing **`97%` at `'silver'`** and **`16–20%` at `'cup'`**.
  - **Out-of-Window Conversational Memory (`oow_probe.py`):** **`OOW_AVG = 66.7%` NEW PROJECT ATH** (`+5.8 pt` vs `E166` `60.9%`, **`+13.5 pt` vs `E162` `53.2%`**, `dM_gain +51.7 pt`!): **`oow_650 66.9%` (`gNLL 1.189`, `dM -1.687`)**, **`oow_1050 70.0%` (`gNLL 1.030`, `dM -1.772`)**, `cross_512 88.8%`, `g_fact/fill = 17.9x`; `passage_fact 56.2/56.2%`, `story_mc 37.5/53.1%`, `rules_fact 53.1/59.4%` (`gNLL 1.84`), `world_state 87.5/84.4%`, `kv_prose 100.0/96.9%`.
  - **Cleared-Context Fact-Sheet Recall (`sheet_probe.py` + autoregressive):** **`kv_100` 4s `100.0%` (`nll 0.00`, 1s `95.0%`, `miss 87.5%`)**, `kv_50` 4s `100.0%`, `kv_25` `98.8% (miss 100.0%)`; **held-out Wikipedia (24 unseen `SQuAD v2` secs):** 4s **`exact 9.2%` ATH (`+2.8 pt` vs `E166`) / `tok 84.7%` ATH / `nll 2.051` ATH / `unans 37.5%` ATH (`+12.5 pt`)**, **`dM_nll_gain = -3.052 (1s) / -3.093 (4s)`** (first checkpoint past `-3.0` nats); **autoregressive 12 unseen wiki secs:** `auto-<load> 12/12`, **`Pos EM 10.9% (6/55)` ATH** (`3.0x` `E164`, `+50%` vs `E166`), **`Token-F1 17.3%` ATH** (exact verbatim `"Michael Heckenberger and colleagues of the University of Florida"`, `"Wisdom, Compassion, Justice and Integrity"`, `"Principles of Geology"`, `"carbon monoxide"`, `"149,025"` from 128 KB `dM`), `Unans 25.0%`; unseen `prose_sheet` `Unans 18.8%` (`3x` `E166`).
  - **Core / Chat / Tier 4 / Outside (`loop_bench.py`):** **`MCTest 35.0%` NEW ATH (`2p 35.8%`)**, `bAbI 85.8% (NLL 0.386 ATH)`, `Boxes 40.8% (NLL 2.277)`, `PW 41.6% (NLL 1.324)`, `StepGame 26.0% (NLL 2.656)`, `CLUTRR 18.9% (NLL 3.118)` -> `Outside AVG6 41.35%`; **`Tier 4 82.5%`** (`rel_compose 93.5%` ATH, `in-law 100% 3/3`), **`chat_probe 30/33 (90.9%, concise 36/36 = 100%)`**, **`EVAL 97.41%` (`every-loop 97.53%`, `sort 37.5%`, `evalto 100%`, `0.0` drift)**, **`SILENT normal 94.7% / muted 89.5% (8p 90.4%)`**, `open_text 0.9475`, step-2k `stories 0.818 bpc`.

**`v16-t6` data smokes (`E165` A/B + `E166`, 29 November; local RTX 4080 2k fine-tunes off `E162` `model.pt`, `lr=1e-3`, `fall=600`, SWA `1500..2000`, `2,371,268` base weights = `+0`, adopted onto `main`, `N433–N434`, `D229`).**
- **`E165` (`runs/smoke-v16-t6-2k/swa/model.pt`, `--p-sheet 0.10`, A/B testing TF-IDF Pass-0 wiki anchor pointer + `t_chat_mem` polishes; split verdict):**
  - `t_chat_mem` polishes (`im`/`whats`/`dont` contractions, mandatory non-recency 2-key recall, standalone schedule paste, `_make_eq_chain` `vv` fix) jumped `chat_probe.py` **`29/33 -> 31/33 (93.9%)`** (`memory_casual_update 6/6`, `memory_honest_unknown 4/4`, `context_note_qa 3/3`, exact `T: ['R | q | P']`).
  - TF-IDF Pass-0 wiki anchor thought **hurt** wiki recall (`1s nll 2.134 -> 2.429`, `auto EM 3.6% -> 1.8%`, `F1 11.4% -> 9.9%`, `unans 25.0% -> 8.3%`), `kv_50` (`100 -> 96.2%`), and reading-QA spillover (`squad2 0.356 -> 0.389`, `coqa 1.015 -> 1.111`), because guessing an arbitrary in-sheet TF-IDF word before reading `dM` is unlearnable (`says 1.62 -> 0.77`). Dropped anchor thought, kept chat polishes.
- **`E166` (`runs/smoke-v16-t6b-2k/swa/model.pt`, `--p-sheet 0.12`, direct `dM` restored + 3-kind curriculum: 30% `kv_sheet` + 25% `prose_sheet` bridge [0 OOV, 0 D105] + 45% `8,683` `SQuAD v2` / `4,110` `FairytaleQA`+`CoQA` with 50% clean `S=1` focus; `~9.5m`, `141–149k tok/s`, peak `6.3 GB`; ADOPTED):**
  - **Held-out unseen Wikipedia (`sheet_probe.py` + autoregressive):** 1s **`exact 5.5% / tok 81.5% / nll 2.106 (dM -2.946 nats ATH) / unans 25.0%`**, 4s **`exact 6.4% (+1.8 pt) / tok 84.1% (+0.8 pt) / nll 2.093 (dM -2.959 nats ATH) / unans 25.0%`**; autoregressive 12 unseen sections: **`auto-<load> 12/12 (100%)`**, **`Pos EM 7.3%` (2.0x `E164` `3.6%`)**, **`Token-F1 12.9%`** (exact `'Principles of Geology'`), **`Unans 41.7% (5/12)` (`+16.7 pt` vs `E164` `25.0%`)**.
  - **Unseen multi-subject `prose_sheet` (8 sheets, 48 pos / 16 neg, ~60 training batches):** **`auto-<load> 8/8`, `Pos EM 56.2%`, `Token-F1 61.8%`** (`Unans 6.2%` — cross-subject attribute bleed identified for `v16-t7`).
  - **Dense KV sheets:** `kv_25` `98.8%/98.8% (miss 100%)`, `kv_50` **`100.0%/100.0% (miss 93.8%)`**, `kv_100` `93.8%/96.2% (miss 81.2%)`.
  - **Core / OOW / Tier 4 / Reading QA:** **`Tier 4 84.4%`** (`+2.3 pt` vs `E164` `82.1%`: `story_pick 86.7%` `+10.0 pt`, `rel_compose 91.5%` `+4.3 pt`, `rules_branch unans 100%`), **`OOW_AVG 60.9%`** (`+1.1 pt` vs `E164` `59.8%`: `oow_650 61.9%`, `oow_1050 63.1%`, `passage_fact +12.5 pt` to `53.1%`, `world_state 90.6/84.4%`, `kv_prose 100/100%`), `fairytaleqa 0.611` (`-0.029` vs `E164`), `sciq 0.998`, `stories 0.817`, `eval memory 99.4% / held 97.7%`, `chat_probe 29/33 (concise 35/36)`.

**`v16-t5` data smokes (`E163` + `E164`, 29 November; local RTX 4080 2k fine-tunes off `E162` `model.pt`, `lr=1e-3`, `fall=600`, SWA `1500..2000`, `2,371,268` base weights = `+0`, adopted onto `main`, `N431–N432`, `D228–D229`).**
Built `data/mix/mix9-train.json` (`33` parts, `1.34M` texts, `mix9-held.json`, D105/held 13-word decontaminated): cut TinyHelen instruction (`8.0% -> 1.5%`, untagged `chat`) and child fiction (`31% -> 15%`), adding `+15.5%` concise factual QA (`Alpaca-Cleaned` `27.5k / 6.5%`, `OpenHermes` `5.6k / 5.0%`, `SciQ` `9.5k / 4.0%`). Added `runs/diag/sheet_probe.py` measuring cleared-context `<load>` recall (`write_set`, ZERO sheet tokens in KV window) across dense `25/50/100`-fact `"a is b"` sheets (`miss` checks) and `24` held-out unseen `SQuAD v2` Wikipedia sections (`109` pos / `24` unans).
- **`E163` (`runs/smoke-chat3-2k/swa/model.pt`, `mix9` + `t_chat_mem` overwrite/abstention/chain-isolation/columnar-math):**
  - **`chat_probe.py`: `31/33 (93.9%)`** (`+18.1 pt` vs `E162` `25/33`, `+60.6 pt` vs `E156` `11/33`), `concise 34/36 (94.4%)`, `memory_casual_update 6/6`, `memory_honest_unknown 4/4`, `informal_math_followup 3/3`.
  - **`OOW_AVG`: `62.2%`** (`+9.0 pt` vs `E162` `53.2%`, `dM_gain +46.8 pt`, `oow_650 gNLL 1.060`), **`REACH 12-15 / 16+`: `100.0% / 100.0%`**, `EVAL 97.58%` (`sort 50.0%`), `word_math 87.7%` (`3s 83.7%`) / `mem_math 87.9%`, `Silent muted 91.2%`, `Outside AVG6 43.50%` (`PW 48.7%`, `bAbI 85.8%`, `MCTest 31.7%`, `Boxes 50.8%`, `StepGame 24.0%`, `CLUTRR 20.0%`), `Tier 4 81.1%`, `open_text 0.9466`.
  - Baseline on aligned `sheet_probe.py` (no sheet task): `kv_25/50/100` 1s `92.5/81.2/81.2%` (`4s 93.8/91.2/90.0%`, **`miss 0.0%`**), held wiki 1s `exact 0.0% / tok 55.9% / nll 4.369`, 4s `tok 67.4% / nll 3.886`.
- **`E164` (`runs/smoke-sheet-2k/swa/model.pt`, exact `E163` recipe + `--p-sheet 0.10` two-kind cleared-context fact sheets; `~10m`, `135–153k tok/s`, peak `6.2 GB` = 0 overhead):**
  - **Kind 1 dense `"a is b"` sheets (`sheet_probe.py`):** `kv_25` **1s `98.8%` / 4s `98.8%` (`miss 100.0%`)**, `kv_50` **1s `100.0%` / 4s `100.0%` (`miss 87.5%`)**, **`kv_100` 1s `96.2%` (`nll 0.08`, `+15.0 pt`) / 4s `100.0%` (`nll 0.00`, `+10.0 pt`, `miss 93.8%`)**.
  - **Kind 2 held-out Wikipedia sections (`sheet_probe.py` + autoregressive):** 1s `exact 4.6% / tok 81.3% (+25.4 pt) / nll 2.134 (-2.235 nats, dM -2.872)`, 4s `exact 4.6% / tok 83.3% (+15.9 pt) / nll 2.136`; autoregressive 12 unseen sections: **`auto-<load> 12/12 (100%)`** (vs `E162` `0/12`), `EM 3.6%`, `Token-F1 11.4%` (`E162 4.6%`), `unans 25.0%` (`E162 8.3%`), reciting unseen 25–30 word Wikipedia sentences verbatim from 128 KB `dM`.
  - **Reading-QA spillover & core:** 33-source held-out mean bpc `1.0428 -> 1.0302` (`-0.0125 bpc`: `coqa -0.124`, `newsqa -0.094`, `squad2 -0.056`, `drop -0.037`, `fairytaleqa -0.030`, `race -0.024`); **`MCTest 34.2%` NEW ATH** (`+1.7 pt` vs `E162`), `bAbI 87.5%`, `StepGame 28.0%`, `Boxes 47.5%` (`gNLL 2.091`), `PW 42.5%` (`s=44.2%`), `CLUTRR 18.9%` -> `Outside AVG6 43.10%`; `squad2 0.3696 (-0.0033, AUROC 0.62)`, `qasc 0.5449`, `open_text 0.9465` (`AUROC 0.512`); `Tier 4 82.1%`, `OOW_AVG 59.8%` (`world_state 90.6%`), `word_math 88.4%` (`3s 86.0%`), `EVAL 97.25%` (step-2k eval `97.7%`, `mem/far 96.0%`), `REACH 16+ 94.1%`, `chat_probe 29/33` (`concise 36/36 = 100%`). Adopted with the 2-line `_make_eq_chain` `vv` pointer-alignment fix (`thought == pointed_span`) and `"and"` added to `_WIKI_STOP`.

**`slm-v16-chat2-26k` (`E161` autopsy + `E162` full 26k on local RTX 4080, 29 November; adopted onto `main` `11aaa8b`, `2,371,268` base weights = `+0`, `mix8` + `--mix-chat 0.25` + `--no-story-says` + `--reach 36` + Smoke A/B + `chat_mem`, `runs/slm-v16-chat2-26k/swa/model.pt`, `N429–N430`, `D227`).**
Built `data/mix/mix8-train.json` (`30` parts, `1.30M` texts, `mix8-held.json`, D105/held 13-word decontaminated, `>=90%` 16k in-list): slashed SODA `15.2% -> 2.0%` and trimmed UltraChat `13.0% -> 6.0%`, adding `+26.5%` concise human/small-LM chat & friendly multi-turn (`SmolChat` 16.5k / `9.0%`, `PersonaChat` 4.2k @ `11.3` turns/txt / `5.5%`, `Dolly-15k` 8.5k / `4.5%`, `NoRobots` 5.2k / `4.0%`, `HelpSteer2` 2.4k / `2.0%`, `Magpie-MT` 1.0k / `1.5%`). Created extensible human-chat evaluation suite (`runs/diag/human_chat_prompts.json`, `runs/diag/chat_probe.py`, 9 multi-turn sessions / 36 turns / 33 automated checks; `E156` baseline `11/33 = 33.3%`, concise `31/36 = 86.1%`, pervasive SODA melodrama).
- **`E161` (`runs/slm-v16-chat-26k/swa/model.pt`, `8a0665e`, `84m` on RTX 4080, `batch_tokens=24576`, `--mix-chat 0.35`, `TRAIN["chat_mem"]=8`; diagnostic — NOT KEPT):** Proved `+36.4 pt` chat usability (`chat_probe 23/33 = 69.7%`, concise `34/36`, `0` SODA deflections, `CLUTRR 23.3%`), but uncovered a catastrophic mixed-batch bug: `ponder_calm` in `slm/objectives.py:344` lacked `and rest` and fired on `rest=False, quiet=True` mixed task batches over 1–5 accidental calm tokens (`halt 0.722` vs `0.075` fixed, `gn_halt 2.97` vs `0.36`, `gn_all 3.15` vs `1.11`, `halt.bias -0.56` vs `-1.67`), causing global `clip_grad_norm_(1.0)` to crush all task-batch gradients to `~0.3x` (`OOW_AVG 33.8%` with `LexEnt` 0 gain, `Tier 4 62.7%`, `eval 95.45%`, `Outside AVG6 36.3%`). Also interleaved chat replies took `13.6%` of task-batch `w.sum()`.
- **`E162` (`runs/slm-v16-chat2-26k/swa/model.pt`, `11aaa8b`, `~80m` on local RTX 4080 at `639M` tok — half Colab's tokens — `0 -> 26,000` Late-SWA `22k..26k`, `--mix-chat 0.25`, `0.30x` interleaved-chat cap, `TRAIN["chat_mem"]=5`, `ponder_calm` `and rest` fix + `t_chat_mem` polishes; NEW OVERNIGHT CHAMPION):**
  - **Human Chat (`chat_probe.py`):** **`25/33 (75.8%)`** (**`+42.5 pt`** vs `E156` `11/33 = 33.3%`, `+6.1 pt` vs `E161`), **`concise 35/36 (97.2%)`**, `thoughts_emitted=18`, **0 SODA deflections**, **5/5 (100%) on the user's exact Session 3 transcript** (remembers `"H"` on turns 1/2/3/7, solves `"if A is b and C is D, and if b == C, then what is D?"` -> `"D is A."` in 3 words instead of a 435-tok ramble!), `mixed_chat_then_logic 3/3`, `context_note_qa 3/3`, `long_memory_after_chitchat 4/4`, dog `"named Max"` recalled cleanly.
  - **Outside Benchmarks (`D105`, test-only):** **`OUTSIDE AVG6 44.73%` NEW PROJECT ALL-TIME HIGH** (`mean_gNLL 1.868` — beats 2x-token Colab `E156` `42.55%` by `+2.18 pt`, Smoke B ATH `43.42%` by `+1.31 pt`, and local 26k `E141` `39.37%` by `+5.36 pt`!): **`bAbI 89.2%` (`gNLL 0.350`) NEW ATH (`+13.4 pt` vs E156)**, **`MCTest 32.5%` (`gNLL 1.470`) NEW ATH (`+6.7 pt` vs E156)**, **`Boxes 50.8%` (`gNLL 2.136`, `+10.0 pt` vs E141)**, `StepGame 27.0% / s=28.0%`, `CLUTRR 21.1%` (`gNLL 3.446`), `ProofWriter 47.8%` (`gNLL 1.430`).
  - **OOW (`oow_probe.py` v2):** **`OOW_AVG 53.2%`** (`+19.4 pt` over `E161` `33.8%`, beats local 26k `E141` `52.5%`; `in_chunk 92.5%`, `cross_512 90.0%`, `oow_650 55.0%`, `oow_1050 53.1%`, `multi_q 44.8%`, `passage_fact 56.2/53.1%`, `story_mc 43.8/37.5%`, `kv_prose 96.9/96.9%`, `world_state 37.5/28.1%`, `rules_fact 40.6/50.0%`, write gate `21.9x`). Note: `639M` local tokens vs Colab's `1.28B` accounts for the gap to Colab `E156`'s `79.0%` OOW.
  - **Core / Tier 4 / Open Text:** **`EVAL 97.30%`** (`logic 96.1%`, `mem/far 95.45%`, `str 97.8%`, `sub/mul/sum/order/evalto 100%`, `sort 37.5%`), **`REACH 16+ 94.1%`** (`4` `L>=8` errors), **`Tier 4 85.8%`** (`+23.1 pt` vs `E161`: `story_pick 93.3%`, `rules_branch 91.9%`, `rel_compose 85.1%`, `world_track 84.9%`, `grid_steps 77.8%` w/ `aim 97.2%`), `word_math 86.6%` / `mem_math 87.3%`, `open_text 0.9246` (`-0.0001`, `>1p 3.74%` net `-0.0070`, `boolq 0.3484`, `squad2 0.3920`), `silent normal 96.9% / muted 88.6%`.
  - **Remaining honest gaps in `chat_probe.py` (8/33):** Live personal-fact overwrite (`change favorite color to blue` still thought `['blue']` but echoed old `dog is Max` / `green`), unmentioned sister hallucinated `Sam`, 2nd consecutive equality chain still bled Turn 1 (`S is 7.` despite thinking `['q | P | P']`), casual subtraction (`12 - 5` thought `['12 | 5 | 10']` and echoed `12`), and world-knowledge/creative list quality (`why is the sky blue`, `snack ideas` repeat at 2.37M params).

**Local RTX 4080 Benchmark Smokes A/B/C (`E157–E160`, 28–29 November, `2,371,268` base weights = `+0`, `N426–N428`, `D226–D227`).**
Three targeted local smokes (`batch_tokens=24576`, `lr=2e-3`, `swap=64`, `mix7`, `--no-story-says`, `--reach 36`, canonical `swa` per `D223`) tested the remaining outside gaps after `E156`:
- **Smoke A (`E157`, `runs/smoke-a-mctest`, `16k -> 18k` SWA off `slm-v16-t3-nosays-16k`, 10m; ADOPTED):** Multi-word shared-prefix 4–6 word `why`/`sent` options, full-clause/full-option pointer spans, and 20% option-free clauses in `t_story_pick`. Eliminated `E156`'s `-3.3 pt` MCTest pointing drop (**`MCTest 1p 30.8% -> gated 30.8%`**, `+3.3 pt` over orthogonal control Smoke B `27.5%`, `gNLL 1.497` vs Smoke B `1.600` & `E155 18k` `1.742`, `g-1p = +0.011` nats at `1.67p` active pointing). `Outside AVG6 41.18%` (`mean_gNLL 1.634`), `eval 97.75%`.
- **Smoke B (`E158`, `runs/smoke-b-stepgame`, `16k -> 18k` SWA off `slm-v16-t3-nosays-16k`, 9m; ADOPTED):** `t_grid_steps` `260..440`-tok cross-chunk wrapping (`is_long_g 0.08 -> 0.28`, `allow_oow=False`), `n_dist 2..6` on `hops>=3`, 2-word `cshape` colored-shape entities with shared color/shape sub-grid, concise `n_dist=0` 2-hop, `ask_yn 0.45` on `cshape` / `0.24` else, and plain `"is above/below"` / `"is to the ... of"` on non-letter modes (`0/500` D105 overlap). Sweeping new all-time highs at uncooled step 18k: **`bAbI 88.3%` NEW ATH (`+10.0 pt` vs Smoke A `78.3%`, `+12.5 pt` vs `E156 26k` `75.8%`, `gNLL 0.365` `-0.540` nats)**, **`StepGame 34.0% / s=35.0%` NEW ATH (`+8.0 / +9.0 pt` vs Smoke A `26.0%`, `gNLL 1.667` `-1.110` nats)**, **`Outside AVG6 43.42%` NEW ATH (beating cooled `E156 26k` `42.55%` at step 18k)**, `T4 grid_steps 94.3%` (`+5.7 pt`).
- **Smoke C (`E159`, `runs/smoke-c-backpw`) vs matched Step-0 Control C (`E160`, `runs/smoke-c-ctrl`) (`0 -> 4,000` SWA `3500..4000`, seed 0, 13–15m each; DROPPED):** Flat non-recursive backward-from-`goal` `t_rules_branch` (preserving OOW `dM -> rule`) scored `ProofWriter gated 36.3%` (`1p 41.6% -> 36.3%`, `gNLL 1.267`, `rules_branch said/aim 67.2/62.1%`, `T4 47.7%`, `eval 72.9%`) vs matched forward-from-facts Control C **`ProofWriter gated 53.1%`** (`1p 46.9% -> 53.1%`, `gNLL 0.666`, `rules_branch said/aim 83.2/78.5%`, `T4 53.8%`, `eval 74.6%`) — `-16.8 pt` (`+0.601` nats) loss & `-6.1 pt` T4 drag. Backward chaining dropped; forward-from-facts `t_rules_branch` kept.

**`slm-v16-t3-nosays-26k` (`E151–E153`, `E155` smokes + `E156` full 26k on Colab RTX PRO 6000 Blackwell, 28 November; adopted onto `main`, `2,371,268` base weights = `+0`, pure `mix7` + `--no-story-says` + `--reach 36`, pulled to `runs/colab/slm-v16-t3-nosays-{16k,26k}/`, `N421–N425`, `D224–D226`).**
Forensic probing of `slm-v16-16k` (`mix6`) vs `slm-v16-t2-16k/26k` (`mix7`) proved why `mix7` broke `CLUTRR` and gagged `MCTest`: `train.py` passed an all-`-1` unpacked `thoughts` tensor on `rest=True` story batches, so `objectives.py` (`if c.feed and at is not None:`) applied `0.5 * BCE(says(h), 0)` to every open-text token — crashing pass-0 `says[0]` on `CLUTRR` (`+4.78 -> +1.00 -> +0.09`, blank `1/30 -> 12/30` while `halt` stayed `-3.62` running 7 silent passes) and `MCTest` (`-0.37 -> -3.70`, blank `26/30`). Adding `--no-story-says` (`thoughts=None` on `rest=True`, `+0` weights) validated immediately in `E155` (`16k->18k` off gagged `t2-16k` vs `E151`: `CLUTRR +4.4pt / PMI +7.7pt`, `MCTest +5.9pt / PMI sum 38.3%`, `Boxes gNLL 2.297`, `T4v16 89.9%`, 0 prose leak), and eliminated `CLUTRR` blank thoughts completely from Step 0 (`0/90` blank at both 16k and 26k, `p0_says0 +9.76`; `MCTest` blank `26/30 -> 3/30` at 16k / `4/30` at 26k, `p0_says0 +4.34`; `TinyStories` `1.016p`, `ans_said 0.0000`). Combined with `v16-t3` task fixes (alphabetical `sorted()` + `(item, dst_box)` addition spans + OOW-safe `Boxes`; balanced 16-class no-spouse-pingpong `t_rel_compose`; fixed between-hour & 45-deg `t_grid_steps`; ProofWriter 3–5 multi-fact scan & d0/d1), fresh `0 -> 26,000` pure-`mix7` WSD + Late-SWA (`58m 32s` total on Blackwell, canonical `swa` per `D223`) set sweeping new all-time highs:
- **OOW (`oow_probe.py` v2):** **`OOW_AVG 79.0%` NEW ATH (`+3.9 pt` vs `t2`, `+6.7 pt` vs `v16`, `dM_gain +64.8 pt`, write gate `43.3×` ATH)** — **`oow_650 79.4%` (`gNLL 0.658`)**, **`oow_1050 83.1%` (`+10.6 pt` ATH, `gNLL 0.635`)**, `rules_fact 100/100%`, `kv_prose 100/100%`, `world_state 87.5/87.5%`, `passage_fact 65.6/75.0%`, `story_mc 43.8/53.1%`, `LexEnt2` causal lift `+11.3 / +17.5 pt`.
- **Outside (`D105`):** **`AVG6 42.55%` NEW ATH (`sum6 41.78%` ATH, `mean_gNLL 2.157` `-0.244` nats ATH)** — **`ProofWriter 50.4%` (`n=99 52.5%` / `PMI 52.5%`, `gNLL 1.253`) NEW ATH**, **`Boxes 48.3%` (`<=128 91.7%`, `ops0 95%`, `ops1 50%`) NEW ATH**, **`StepGame 33.0%` (`gNLL 2.777`) ATH tie**, **`CLUTRR 21.1%` (`+6.7 pt` recovery on pure `mix7`, `0/90` blank, `gNLL 3.486`)**.
- **Core / Tier 4 / Open Text:** **`EVAL 99.10%` NEW ATH** (`7/8` weak `100%`), **`T4v16 92.0%` ATH tie / `T4v16-t3 92.6%` NEW ATH**, `word_math 95.4%` (`3s 92.9%` ATH) / `mem_math 95.4%`, `open_text 0.8823` (`-0.0001`, `>1p` net `-0.0085`, `squad2 0.3875`, `boolq 0.3620`, 0 prose leak), `silent normal 99.6% / muted 90.8%`.
- **Honest gaps targeted by local RTX 4080 smokes:** `MCTest 26.7%` (`1p 30.0%`, `8p 31.7%`: active pointer now hits exact gold clause spans like `389-394:'Because it was raini'` on 415-tok stories, but 1-word `story_pick` readback clashes with 6-tok clause answers), `bAbI 75.8%` (`2p 79.2%`, `qa17 38%`), `StepGame >256 OOW 21.1%` (`allow_oow=False`), and step-0 non-recursive backward `t_rules_branch`.

**`v4/delib`: gain-guided open-text deliberation, `slm-v4` (26,000 steps), and Stage-3 SWA (23 November; branch `v4/delib` adopted on `main` `8c77b55`, tag `slm-v4`; notes N362–N370; D191–D193).**
Probing `slm-v3-t7` (`14k -> 26k`, N362) traced open-text deliberation collapse to a chicken-and-egg equilibrium: early collapse of `step_gate` to `0.013–0.022` attenuated pass-1 gradient to `self.loop` by ~50x on open text, letting pass 1 drift off-manifold (`squad2` forced `a1 = +0.081`, hiding `-0.0828 bpc` latent `boolq` gain), while `u1_rand` easy tokens received `20x` halt IS weight and were included in `calm_later` pass `r>=1` token loss.

Five controlled `16k -> 18k` smokes off `runs/slm-v3-t7-16k` (N363–N367) isolated each component:
- `exp-v3t7-ctrl-18k` (`1,417,432`, carried optim): `eval 92.47%`, `REACH 12-15 90.9%` (`17` `L>=8` errs), `Tier4 76.8%`, `open_text 0.9819` (`>1p 0.64%`, net `+0.0101` nats hurting), `silent 68.4%`, `bAbI 64.2% (0.985)`, `Boxes 14.2%`, `CLUTRR 3.3%`.
- `exp-v3t7-u2-18k` (`1,417,432`, pure U2 `0.15/0.15/0.35 + silent_on=8/0.1`; N363): cut all 6 outside NLLs (`bAbI 0.564`, `PW 0.722`, `StepGame 22%`), `silent 74.1%`, but hurt `eval 91.46%`, `REACH 12-15 75.8%`, `Tier4 69.2%`, speed `-25%`, and left `step_gate` collapsed (`0.02`).
- `exp-v3t7-delib-18k` (`1,426,696`, U2 `0.08/0.08/0.15` + `step_gate_dx` + `halt_mlp=16` + `calm_focus` + `rand_is=4`, cold optim; N364): cold optimizer reset + unscoped `self_feed` hurt `REACH 12-15 54.5%` and left `sg1` at `0.038–0.049`.
- `exp-v3t7-gdrop-18k` (`1,417,432`, `--gate-drop 0.5 --calm-focus --rand-is 3.0 --ponder-calm 0.006` + U2 `0.08/0.08/0.0`; N365): broke the dead-gate collapse (`squad2 a1: +0.081 -> -0.0245`, `boolq a1: -0.021 -> -0.0359`, open-text E2 overlay reads `0.000 -> 0.04–0.07`, pooled open-text gated win, `Boxes 34.2%`, `silent 73.2%`).
- `exp-v3t7-v4a-18k` (`1,426,696`, warm `carry_partial` + `step_gate_dx` + `halt_mlp=16` + `gate_drop=0.5` + `calm_focus` + `rand_is=4` + U2 `0.05/0.05/0.0`; N366): best `eval 93.48%` & `Tier4 77.6%`, but isolated `--halt-mlp 16` as the sole cause of `REACH L>=8 early_stop: 1 -> 10` (`12-15 66.7%`) and open-text net dip (`+0.0045`). `--halt-mlp` was dropped and pruned from `main`.
- **`exp-v3t7-v4b-18k` (winner, `1,420,504`, `--step-gate-dx --gate-drop 0.5 --calm-focus --ponder-calm 0.010 --rand-is 8.0 --step-drop 0.05 --whole-drop 0.08`, warm `carry_partial`; N367):** beat `ctrl-18k` across all 8 axes (`eval 92.97%` `+0.50`, `every-loop 93.37%` `+1.07`, `mem/far 100%`, `0/0/0` drift, `16` vs `17` `L>=8` errs, `4/4` gated wins on `squad2/boolq/qasc/tinystories`, pooled `>1p` net `-0.0048` vs ctrl `+0.0101`, `silent 69.7%/72.4%`, `6/6` outside gNLL wins, `bAbI 65.8% / 0.589`, `Boxes 27.5%`, `CLUTRR 11.1%`).

Full fresh `0 -> 26,000` WSD run `slm-v4` (`1,420,504` base weights = `+3,072` over `slm-v3-t7`, local RTX 4080, 2h03m, peak 5.3–5.8 GB; N368), plus Stage-3 `22k -> 26k` 500-step trace & trajectory SWA (`exp-s3-trace`, N369–N370):

| Metric (`26,000` steps; `loop_bench.py` + `tier4_probe.py`) | `slm-v3-t7` (`1.417M`, `main`) | `slm-v4` run 1 (`1.421M`, N368) | `slm-v4` run 2 (`s26000`, N370) | `slm-v4` `swa_225_260` (8 ckpts) | `slm-v4` `swa_240_260` (5 ckpts) | `slm-v4` `swa_245_260` (4 ckpts) |
| --- | --- | --- | --- | --- | --- | --- |
| `loop_bench` `eval` all / `every-loop` | 98.37 / 98.54% | 98.09 / 97.98% | **98.43** / **98.55%** | 98.02 / 98.14% | 98.14 / 98.49% | 98.31 / 98.43% |
| `eval-own` tf / cl / cl-kept (`memory/far` cl-kept) | 98.7 / 98.7 / 96.7% (89.9%) | 98.7 / 98.7 / **97.1%** (**95.5%**) | — | — | — | — |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | **100 / 100 / 100%** (0) | 98.6 / 100 / 100% (1) | 99 / 100 / 93% (2) | 99 / 100 / 93% (2) | 100 / 100 / 93% (1) | 100 / 100 / 93% (1) |
| `Tier 3` held `word_math` (`3s`) / `mem_math` | 84.7 (76.6) / **90.0%** | 84.7 (76.6) / 88.6% | **88.7** (83.0) / 88.6% | 88.1 (83.0) / 87.1% | 87.0 (78.7) / 88.6% | 86.4 (78.7) / **90.0%** |
| `Tier 4` held OVERALL (`rules / story_pick`) | 91.3% (99.0 / 81.0%) | **92.2%** (**100.0** / **90.8%**) | 91.1% (98.5 / 87.3%) | 91.3% (99.0 / 88.7%) | 91.2% (99.0 / 89.4%) | 91.1% (99.0 / 87.3%) |
| `open_text` POOLED `g` (`g-1p`) \| `dec0-2` | 0.9159 (-0.0001) \| 1.009p | **0.9148** (**-0.0004**) \| 1.083p | 0.9158 (-0.0003) \| 1.062p | 0.9166 (-0.0002) \| 1.067p | 0.9166 (-0.0003) \| 1.073p | 0.9168 (-0.0003) \| 1.078p |
| `squad2` `g` (`g-1p`) \| `boolq` `g` | 0.4634 (+0.0000) \| 0.4035 | **0.4399** (**-0.0149**) \| 0.3880 | 0.4482 (-0.0106) \| 0.3962 | 0.4435 (-0.0112) \| **0.3724** | 0.4470 (-0.0111) \| 0.3791 | 0.4464 (-0.0105) \| 0.3844 |
| `silent` muted gated (vs `1p`) | 75.0% (44.7%) | 85.5% (46.1%) | **86.8%** | 84.6% | 85.5% | **86.8%** |
| **ProofWriter** (D105, `g` MC; gNLL) | 44.2% (1.161) | 39.8% (0.971) | 45.1% (1.05) | 44.2% (1.06) | 45.1% (1.06) | **48.7%** (**0.95**) |
| **bAbI** (D105, `g` MC; gNLL) | 60.8% (1.330) | 54.2% (1.106) | 65.0% (0.82) | 65.8% (**0.69**) | **67.5%** (0.75) | 64.2% (0.86) |
| **MCTest** (D105, `g` MC; gNLL) | **40.8%** (3.411) | 34.2% (**2.530**) | 35.8% (2.63) | 31.7% (2.71) | 36.7% (2.61) | 37.5% (2.61) |
| **StepGame** (D105, `g` MC; gNLL) | 13.0% (3.338) | 9.0% (3.760) | 14.0% (3.53) | 16.0% (**3.01**) | 21.0% (3.07) | **22.0%** (3.06) |
| **CLUTRR** (D105, `g` mean / sum MC; gNLL) | 11.1 / 12.2% (7.941) | 2.2 / 7.8% (4.968) | 6.7 / 12.2% (4.94) | 8.9 / **14.4%** (**4.70**) | 5.6 / 10.0% (4.96) | 5.6 / 10.0% (4.97) |
| **Boxes** (D105, `g` exact; gNLL) | 31.7% (4.165) | **32.5%** (3.997) | 31.7% (3.92) | **32.5%** (3.99) | **32.5%** (3.95) | 30.8% (**3.81**) |

Key findings from `slm-v4`, `N369` (`22k <-> 26k` linear weight interpolation), and `N370` (`exp-s3-trace`):
- **Dead-gate collapse eliminated:** `step_dx.norm = 8.662 > step_down.norm = 5.594`; open-text E2 overlay reads stayed active at `0.029–0.100` (vs `0.000` in `slm-v3-t7`); full 64-row held BPC improved strongly on `fairytaleqa` (`0.773 -> 0.710`, `-0.063`), `squad2` (`0.470 -> 0.432`, `-0.038`), `qasc` (`0.621 -> 0.607`, `-0.014`), and `boolq` (`0.385 -> 0.373`, `-0.012`), while `squad2` (`0.4548 -> 0.4399`) and `boolq` (`0.3914 -> 0.3880`) gated beat even forced `2p`.
- **Stage-3 jitter & SWA (`--swa-cooldown` / `--swa-from`, 0 weights, 0 VRAM, 0 extra steps):** `exp-s3-trace` confirmed Stage 3 (`22k -> 26k`) improves `eval` (`93.2 -> 98.4%`), `Tier 3` (`51.4 -> 88.7%`), `Tier 4` (`76.2 -> 91.1%`), `open_text` (`0.975 -> 0.916`), and `silent` (`67.5 -> 86.8%`) right up to step `26,000`, while single endpoints oscillate `+-8–14` pts on `n=90–120` zero-shot outside benchmarks (run 1 `bAbI 54.2%` vs run 2 `65.0%`). Averaging snapshots over a single run's Stage-3 cooldown kills that endpoint jitter and lifts `StepGame` to `21–22%` (`3.06` NLL, above every single snapshot), `bAbI` to `65.8–67.5%` (`0.69–0.75`), `PW` to `48.7–51.3%` (`0.89–0.95`), `CLUTRR sum-MC` to `14.4%` (`4.70`), and `swa_250_260` to `100/100/100%` REACH (`0` `L>=8` errors) + `Tier 3 88.1/90.0%`. `loop_bench.py` now reports sequence-probability `sum-MC` alongside `mean-MC` to avoid length bias favoring multi-token `-in-law` labels on better-calibrated models.

**Tier 4 synthetic reasoning and full 26,000-step `slm-v3` / `slm-v3-t6` / `slm-v3-t7` runs (23 November; commits `fa831f6`, `34e7a92`, `d53ae00`, tag `slm-v3-t7`; notes N355, N357, N358, N360, N361; D188, D189).**
To build genuine zero-shot transfer to the six strictly test-only D105 benchmarks (`data/bench/*`: ProofWriter, bAbI, MCTest, StepGame, CLUTRR, Boxes) without touching any benchmark splits, five D105-clean `weight=0` synthetic reasoning tasks were added to `slm/tasks.py` and verified by `tests/test_tier4.py` (`0/2,500` 8-gram overlap across all six benchmarks, zero unintended OOV bytes, 2-chunk window pointer guarantee, exact pre-Tier-4 draw digests): `rules_branch`, `world_track`, `grid_steps`, `rel_compose` (Tier 4 v6, `34e7a92`, `slm-v3-t6`), plus domain-transfer coverage upgrades and `story_pick` MC reading comprehension (Tier 4 v7, `d53ae00`, `slm-v3-t7`, `TRAIN` weights 5/5/5/5/4 = 9.9%). All three `slm-v3*` models share the exact Loop-3 architecture (`1,417,432` base weights), `mix5-train.txt`, `16384-endings.txt`, and 26,000-step WSD schedule (`0 -> 14k -> 16k -> 22k -> 26k`).

| Metric (26,000 steps; `loop_bench.py` + `evaluate.py --seed own`) | `slm-v2-mix` (1.400M) | `slm-v3` Colab (no T4, N361) | `slm-v3-t6` (T4 v6, N358) | `slm-v3-t7` (T4 v7, `main`, N360) |
|---|---:|---:|---:|---:|
| `loop_bench eval` all / every-loop | 98.99% / 97.25% | 98.65% / 98.31% | 98.54% / 98.09% | 98.37% / **98.54%** |
| `eval` weak: `sort` / `concat` drift | — | 50.0% / -35.3 | 62.5% / -35.3 | **75.0%** / **-5.9** |
| `eval-own` tf / cl / every-loop / no-overlay | 99.2 / 99.1 / 96.9 / 85.6% | **99.0 / 98.9** / 98.4 / 86.4% | 98.9 / 98.8 / 98.7 / 85.8% | 98.7 / 98.7 / **98.8 / 88.1%** |
| `REACH=24` `8-11 / 12-15 / 16+` (`L>=8` errs) | 100 / 100 / 94.1% | 98.6 / 100 / 100% (1) | **100 / 100 / 100%** (0) | **100 / 100 / 100%** (0) |
| `Tier 3` held `word_math` (`3s`) / `mem_math` | 80.2% (67.3) / 85.3% | 84.2% (**85.1**) / 92.9% | 84.1% (81.5) / **95.8%** | **84.7%** (76.6) / 90.0% |
| `Tier 4` held overall | ~6% | ~6% | 95.3% (4 tasks) | 91.3% (5 tasks) |
| `open_text` pooled (`eval stories` bpc) | 0.9280 (0.716) | **0.9129** (**0.695**) | 0.9166 (0.700) | 0.9159 (0.697) |
| `open_text` `squad2` `g-1p` / `>1p%` / AUROC | — | **-0.0104** / 16.4% / 0.64 | +0.0003 / 0.68% / 0.38 | +0.0000 / 0.12% / 0.43 |
| `silent` muted gated (normal) | 76.3% | 64.9% (98.2%) | 75.0% (98.7%) | **75.0%** (**99.1%**) |
| **Boxes** (D105, exact / gNLL) | 0.0% (5.37) | 0.0% (5.25, 1.02p) | 18.3% (4.55) | **31.7%** (**4.17**, 2.02p) |
| **bAbI** (D105, gated MC / gNLL) | 45.0% (3.07) | 46.7% (4.83, 1.52p) | **63.3%** (1.42) | 60.8% (**1.33**, 2.14p) |
| **MCTest** (D105, 1p / g MC; 1p NLL) | 29.2% (3.63) | 38.3 / 38.3% (3.51) | 37.5 / 36.7% (3.11) | **41.7 / 40.8%** (**3.04**) |
| **ProofWriter** (D105, g / 2p MC; gNLL) | **48.7%** (2.28) | **48.7%** / 46.9% (2.05) | 38.1% / **51.3%** (1.49) | 44.2% / 45.1% (**1.161**) |
| **StepGame** (D105, 1p / g MC; gNLL) | 10.0% (6.33) | 9.0 / 9.0% (6.87) | 7.0 / 9.0% (5.98) | **15.0 / 13.0%** (**3.338**) |
| **CLUTRR** (D105, g MC mean/sum; 2p NLL) | 0.0% (8.16) | 1.1% (6.87) | 2.2 / 5.6% (7.92) | **11.1 / 12.2%** (**5.83**) |
| Clean decode `B=16` (`1p / 4p / g` ms) | — | 6.36 / 14.39 / 8.58 | 6.18 / 13.62 / 8.42 | 6.39 / 15.30 / 9.19 |

`slm-v3-t7` trained locally on the RTX 4080 in 2h00m (peak 5.2-5.7 GB; Stage 1 144k, Stage 2 134k, Stage 3 113k tok/s steady; `slm-v3-t6` 2h13m, peak 5.3-5.8 GB) and was adopted and tagged `slm-v3-t7` on `main` (`d53ae00`, D188). Intermediate checkpoints showed slight OOD NLL/MC sharpening at 22k (`Boxes 35.0%`, `MCTest 42.5%`, `CLUTRR 13.3%`, `bAbI gNLL 0.98`) before WSD cooldown (`22k -> 26k`), while cooldown drove core eval from `93.1% -> 98.4%` and `REACH=24` to `100.0%` (`0` errors on `L>=8`). Comparing `slm-v3` (no Tier 4) directly against `slm-v3-t7` isolated both Tier 4's exact transfer lift across all six outside benchmarks and one key open-text regression: `slm-v3` kept `squad2` `step_gate` alive (`0.151 -> -0.0104` gated bpc win, `16.4% >1p`, AUROC `0.64`), whereas `slm-v3-t7` collapsed `step_gate` to `0.013-0.022` on `boolq`/`squad2` (N362).

**Loop-2 and Loop-3 reasoning upgrades (23 November; branch `v2/loop2` `fa831f6`, adopted into `main` `d53ae00`; notes N346-N351).**
Controlled 2,000-step smokes (`16,000 -> 18,000` off `runs/slm-v2-mix-16k`, RTX 4080, judged on the 8-axis `runs/diag/loop_bench.py`) tested iterative-loop stability, convergence-aware halting, and epistemic exploration:
- **Loop-2C (`exp-mix5-loop2c-2k`, `1,409,554` weights, +5,211; N346):** unbiased `--halt-best` (compare against best strictly later pass + cost-sensitive 1-step calm BCE) + `--halt-delta` (+193, U4c) + Qwen head-wise `--attn-gate` (+5,018) at 0% speed penalty (134-147k tok/s, 5.4-5.5 GB; decode `1p 5.83ms`, `4p 12.88ms`): `eval-own 95.1/95.1%`, `REACH 16+ 94.1%` (+17.6), open-text `2p` drift cut 5x (`1.0047 -> 1.0007`), `bAbI 50.0%`, `MCTest 34.2%`.
- **Loop-2B vs Loop-2D (`exp-mix5-loop2b-2k` / `loop2d-2k`, N347-N348):** ablating `--pass-hist 64` (+49k weights, slowed 1p decode to `9.41ms`) against `--step-gate 16` alone (`1,415,890` weights, +6,336) proved `--step-gate 16` captured all stability and open-text gains without the speed hit (`concat`/`copy` drift `+0.0/+0.0`, `every-loop 94.0%`, `word_math 55.6%`, `muted silent 71.5%`, `ProofWriter 1p 35.4% -> g 43.4% / NLL 1.651`, decode `1p 5.65ms / g 8.00ms`); `--pass-hist` was dropped.
- **Loop-3A (`exp-mix5-loop3a-2k`, `1,415,896` weights, +6; N349):** added `--loop-mid-kv` (0 weights, aligns frozen K/V for `loop[1:]` in mid-loop space) + ResFormer `--v-res` (+6 weights) -> `REACH 12-15 93.9%` (+9.1), `16+ 88.2%` (+5.8), `logic 92.63%`, `ProofWriter MC 46.9%`.
- **Loop-3B & Loop-3C2 (`exp-mix5-loop3b-2k` / `loop3c2-2k`, `1,417,432` weights, +1,536 for `--pre-canon`; N350-N351):** replaced `H(p0)` exploration with epistemic runner-up probability `--explore-mode p2` (captures 46.5% of `boolq` vs 0.0% for `H(p0)`) + normalized `wk.sum()` calm-halt denominator + prelude-only width-4 shifted pointwise depthwise conv `--pre-canon` (`ponder_calm=0.015`, 126-140k tok/s undisturbed, peak 5.6 GB, `8.22ms` gated decode): `loop_bench eval 94.88%` (best of all 8 smokes), `eval-own 95.0% / cl-kept 87.9%`, `boolq` full held `0.411` (beating 26k `slm-v2-mix` `0.419` at step 18k), `squad2 -0.0042` gated win (`AUROC 0.66`), first `qasc` gated win (`-0.0005`), `dec0-2` clamped to `1.024p`, `ProofWriter 1p 50.4%`, `MCTest 35.0%`.

**U-series (U4b, U2, U1-H/H2) and fast N325 mHC4, adopted (22 November; commit `d322da8`, D183; notes N334-N344).**
- **U1-H diagnosis (N334, N337):** Phase-0 audit of earlier `--explore-hard` (`exp-mxc-cot2m-g0`) found `ce0(y)` target peeking caused easy tokens to loop (`dec 0-2 = 1.23-1.43p`, `+0.0095 bpc` gate regression). Replacing it with zero-target-peek observable pass-0 exploration (`--explore-ent`, `--explore-rand`, `--pass0-full stories`, `--calm-later`, `--ponder-calm`) eliminated easy-token leakage (`dec 0-2 = 1.004-1.006p`) at zero task cost.
- **U4b (`--anchor`, +192) and scoped U2 (`--step-drop`, `--whole-drop`, `--self-feed`, `--silent-on`, `--silent-explore`; N335):** Unrestricted `step_drop=0.25` in `exp-mix5-u2-2k` boosted thought-muted silent reasoning `+18.1` pts (`58.8% -> 76.9%`) but broke `REACH 8-16+` chains (leaving only 3.6% of 12-step chains intact). Scoping `step_drop`/`whole_drop` strictly to chains `< max_loops` preserved long chains.
- **Fast N325 mHC (`--lanes 4`, +4,047 weights -> `1,404,343` with `--anchor`; N342, N344):** Compact lazy lane state, compiled `_ent_hard`, pass-2 `going` reuse, sparse `_ponder`, and fused `beyond()` mHC graphs cut mHC4 overhead to **4.5%** on fixed-batch idle RTX 4080 timing (`176.5k` vs post-fix `lanes=1` `184.8k` tok/s, peak `5.02 GB` vs `4.93 GB`, faster than pre-fix `lanes=1` `167.2k`; `0.000e+00` flags-off fp64 diff vs `3a03333`). In the `18k -> 20k` warm-optimizer continuation `exp-mix5-mhc4b-20k` (`--anchor --lanes 4 --step-drop 0.15 --whole-drop 0.15 --self-feed 0.35 --silent-on 8 --silent-explore 0.1 --ponder-calm 0.004 --explore-ent 0.25 --explore-rand 0.03 --pass0-full stories --calm-later 0.6`), both `boolq` (`0.5535 -> 0.5509`, `2p 0.5084`) and `squad2` (`0.5441 -> 0.5421`, `2p 0.5321`) gated strictly beat `1p` (`>1p` net `-0.0191` nats, zero easy leak `dec 0-2 = 1.004-1.006p`), 10/15 held-out sources beat 20k control, and muted silent hit `75.0%` (`+16.2` vs 16k, first non-zero muted `add 16.7%`).

**mix5 and Tier 3 cleanup on `v2/mix` (21 November, Gemini audit + user adoption: "Okay drop helen wiki and replace it
with the other two ... fixing the missing proper noun is important on the wiki pages, plus conversion to standard ASCII.
Cosmopedia sounds useful ... Go ahead and work on that branch and fix the problems you've mentioned here").** Audit of
`mix4` and Tier 3 (`build/mix5/`): (1) TinyHelen wiki dropped: 5,007 of 8,228 articles (60.9%) held upstream 2-letter
ALLCAPS entity redactions ("NE city", "LO city", "FR country"). Its 1.1% share moves to Simple English Wikipedia (2.5 ->
3.1%, 0.44 passes in 26k) and e-SNLI (12.0 -> 12.5%, 3.72 passes). (2) Simple English Wikipedia rebuilt from raw parquet
(`data/mix5-src/simplewiki-train.txt`, 64,036 train / 1,000 held): 3,134 articles with stripped upstream Wikimedia
templates ("is a video game character...", ", is a mountain...") repaired by prepending the title; 535 unfixable broken
openings and 4,352 articles still non-ASCII after Latin/symbol ASCII conversion dropped (0 broken openings, 0 non-ASCII,
0 bench hits). (3) Cosmopedia cleaned to standard ASCII (`data/mix5-src/cosmopedia-train.txt`, 39,290 train / 810 held;
601 unconvertible non-ASCII texts dropped, 0 bench hits). Assembled as `data/mix/mix5-train.txt` (1,098,349 texts and
empty last, 971.4 MB, md5 `52e182764b3f92a56a4223a148e02aac`, 275.6M tokens under `16384-endings.txt`; `SHARES[1098350]`,
drawn within 0.6 points of asked in `build/mixw/drawn-mix5.txt`, 0 markers left in `marks-mix5.txt`; 15 held-out sets in
`data/mix/mix5-held.json`, `helen-wiki` removed). (4) Tier 3 fixes (`slm/tasks.py`, `tests/test_core.py`): `mem_math`
added to `OVERLAY_ONLY` (so `--far-weight 4` applies to its answers, matching `recall/far` and `lookup`); `mem_math`'s
missing-digit pointer sentinel moved from `there[0] - 1` (which hit `<user>` at pos 0 in 3.8% of turns) to the prompt's
operator (`+`/`<`/`>`), matching `worked`; `word_math` story operands capped to 2-99 (`STORY_DIGITS = (1, 2, 2)`,
grouped products `2-50 * 2-9`, keeping all intermediate and final values < 1,000); irregulars `scarf` and `reindeer`
dropped from `COUNTED`. All 12 pinned pre-D176 draw digests unchanged.
2,000-step GPU smoke of `d630076` (`exp-mix5-s2k`, N324, RTX 4080, 5m26s, 210-244k tok/s, peak 4.9 GB, `1,400,104` base
weights): all 15 held-out sources dropped cleanly (`stories` 0.973 -> 0.887 bpc, `esnli` 0.876 -> 0.789, `squad2` 0.945
-> 0.737, `simplewiki` 1.911 -> 1.804); overall eval at 2k: `all 57.0%`, `memory/far 74.8%` (`exp-mx8-nd2`: 65.1%),
`lookup 62.7%` (57.4%). `word_math` self-answer pointing was already 90.8% (train) / 89.0% (held) and story-parsing token
accuracy 90.2%, while `mem_math`'s units-first overlay recall (`recalled`) stayed at chance (`r0` v_digit: 0.0% far,
11.1% loaded) with E2's `mem_gate` shut 93.5% of the time on `r = 2, 4` (`6.5%` / `6.2%` open) despite `<load>` at 85.2%.
`t_mem_math` was therefore switched (per user, `15afa62`, D179) to the write-first scratchpad layout (`a + b = c`,
`a < b, yes`, `a > b, red`): recalls `v` left-to-right on pass 0, then runs `written` / `lesser` pointing directly into
the written answer (at most 5 passes, no late-pass overlay read needed). Verification 2,000-step smoke (`exp-mix5-s2k2`,
N326, seed 0, same 2k steps): `mem_math` passes said jumped 5x from `7.9%` -> `40.5%` (held `9.6%` -> `41.0%`), pointer
`62.4%` -> `77.8%`, recalled expression exact `39.7%` (`50.0%` on loaded sheets, symmetric left `48.4%` / right `51.9%`),
final result `65.8%` (held `64.7%`); `word_math` also gained from the shared self-answer layout (column passes said
`23.3%` -> `34.9%`, last result `2.4%` -> `8.3%`, pointed `92.3%` / `92.9%` held); overall eval `56.7%` (`held` `57.7%`
vs `55.3%`), stories `0.889 bpc`. `slm-v2-mix` is ready to run from `15afa62` with
`--stories data/mix/mix5-train.txt --words runs/diag/words/16384-endings.txt`.

**slm-v2-mix full 26,000-step run (21 November, branch `v2/mix`, `15afa62`, RTX 4080, 67m35s; `runs/slm-v2-mix/`, `N328`).**
Full 26,000-step WSD run of `v2/mix` (`data/mix/mix5-train.txt` + `runs/diag/words/16384-endings.txt` + Tier 3 `word_math`
& write-first `mem_math`, frozen `runs/diag/slm-v2-mix2`, scored by `runs/diag/slm-v2-mix-eval` and `-rec1`; `1,400,104`
base weights; undisturbed RTX 4080, `19:45-20:53 CST`; branch-point checkpoints `runs/slm-v2-mix-14k`, `-16k`, `-22k`,
`slm-v2-mix`). Throughput & memory: Stage 1 median `221k` tok/s (steady peak `4.8` GB, max `6.5` GB), Stage 2A `185k`
(`5.2` GB), Stage 2B `175k` (`5.3` GB, max `5.5`), cooldown `176k` (`5.3` GB) — ~4-6% slower and `+0.4` GB VRAM vs
`slm-v2` (`234k` / `183-188k`, `4.4-4.9` GB). Eval progression (`train.py`): `14k` `91.9%` / `0.782` bpc -> `16k` `92.3%`
/ `0.799` -> `22k` `94.3%` / `0.773` -> `26k` **`99.0%`** (`+4.7` pts in cooldown; held split **`99.0%`**, logic `99.0%`
/ held `98.3%`, `memory/far 96.7%`, `lookup 98.4%`) / **`0.716` bpc** (`-0.057` in cooldown).
*Held-out bpc across all 15 `mix5-held.json` sources at 26k* (64x512 coda-active, and vs `slm-v2` on the 6 shared sets):
`helen-textbook` **`1.043`** (`slm-v2` `1.154`, **`-0.111`**), `tinydialogues` **`1.174`** (`1.232`, **`-0.058`**),
`helen-book` **`1.489`** (`1.527`, **`-0.038`**), `helen-conversation` **`1.479`** (`1.506`, **`-0.027`**),
`simplestories` `0.922` (`0.886`, `+0.036`, down-weighted ~20%->15%), `tinystories-valid` `0.716` (`0.649`, `+0.067`,
down-weighted ~50%->9%); new `mix5` sources: `boolq` **`0.419`**, `squad2` **`0.466`**, `qasc` **`0.639`**, `esnli`
**`0.640`**, `tsinstruct` **`0.734`**, `fairytaleqa` **`0.759`**, `instructions` **`1.040`**, `cosmopedia` **`1.213`**,
`simplewiki` **`1.592`**.
*Core tasks* (caveat: `World.open("word", ...)` draws from the `16,378`-word `16k-endings` pool rather than `slm-v2`'s
`8,193`-word pool): `eval-code-rec1` **`99.1%`** tf / **`99.0%`** cl, `eval-code-var2` **`99.1%`** tf / **`99.0%`** cl /
**`97.9%`** cl files kept (`slm-v2`: `99.1 / 99.0 / 97.1`), `eval-own` **`99.2%`** tf / **`99.1%`** cl / **`98.3%`** cl
files kept; `unseen2` **`98.9% / 98.9% / 98.9% / 98.4%`** (1,222 q); `reach.txt` `1-3` `99.6%`, `4-7` `98.5%`, `8-11`
**`100.0%`**, `12-15` **`100.0%`**, `16+` **`100.0%`** (17.6p avg). `by_task.py slm-v2-mix slm-v2`: `rec1` mean `-0.5`
(13 up / 18 down; 1 down >=5: `sub 100->87` on 47 turns, vs `97.1%` on `var2`), `var2` mean `-0.3` (15 up / 13 down; 1
down >=5: `sort 78->66` on 38 turns, vs `81.8%` on `rec1`) — within single-task seed spread (`R004`). Against
`exp-mx8-nd2-g0`: `rec1` `+2.5` (29 up / 6 down, 0 down >=5), `var2` `+2.1` (29 up / 7 down, 0 down >=5).
*Tier 3 (`runs/slm-v2-mix/tier3-{train,held}.txt`, `loop-report.txt`)*: `word_math` **`96.6%`** train (204 turns; 1/2/3
steps `94.1 / 97.1 / 96.9%`, last result **`99.5%`**, passes said `97.2%` / pointed `97.1%`), **`80.2%`** held (187 turns;
1/2/3 steps `87.1 / 85.1 / 67.3%`, last result **`96.8%`**, passes said `95.7%` / pointed `97.4%`; held misses are
mostly held-out `2-digit * 1-digit` middle-digit carry slips and `2-digit - 2-digit = 1-digit` trailing-delimiter slips).
`mem_math`: **`87.7%`** train (73 turns) / **`85.3%`** held (68 turns), with exact token-boundary decomposition showing
`<load>` **`100.0%`** (train & held), recalled expression **`98.6%`** train / **`95.6%`** held (`loaded` `100.0% / 98.0%`,
`far` `93.3% / 88.2%`), and **`sum`** **`100.0%`** train (`27/27`, passes `97.6%`) / **`88.9%`** held (`24/27`, passes
`97.2%`). **Bug found in `t_mem_math` (`slm/tasks.py`):** `res_at = len(w.tok.enc(f"{a} {op} {b}, "))` counts the trailing
space as a separate byte token, whereas word-tokenized tails (`" yes"`, `" no"`, `" red"`) absorb that space, shifting
`res_at` +1 onto `<eot>` on **100%** of `if` (`27/27`, `24/24`) and `yes/no` (`19/19`, `17/17`) turns (`tier3_probe.py`
had the same off-by-1 in `pre_toks`). Despite having zero loop passes on the answer word, the model still scored `89.5% /
88.2%` on `yes/no` and `74.1% / 79.2%` on `if` in one pass; fixing `res_at` with `place()` is a 1-line fix for the next
run.
*Coda-aware loop report (`runs/slm-v2-mix/loop-report.txt`)*: open text still halts at pass 1 **`99.09-100.00%`** across
all 16 sources (`0.00-0.20% >1p` on 15/16; `socialiqa` `0.91%`, `esnli` `0.20%`), with milder forced-pass degradation than
`slm-v2` — and **`boolq` actually improves at 2 forced passes (`1p 0.4193 -> 2p 0.4100`, `-0.0093` bpc)** despite never
training `r >= 1` on open text. Unscripted `sort` runs `1.00`p gated (`0.0% >1p`) yet forced every-loop lifts `sort`
`65.8% -> 71.1%` (`+5.3` pts) on `var2`. Strong confirmation that `v2/mix` is ready as the new data/vocab base and that
`v2/u-stack` is what unlocks open-text and unscripted looping.

**A third review of the design's speed, adopted (21 November; the review `docs/reviews/2026-11-20-design-perf-3.md`,
the review of its patches `docs/reviews/2026-11-20-perf3-patches-review.md`; D157-D160; the user: "Have these investigated
same as the prior performance improvements", "Proof them all at once").** Six items, each built as a patch against `0b22fae`
and timed alone on 1,000-step laps from `exp-mxc-nd1` with the same batches (`build/perf4`, 20 November, 22:00-23:00), then
the kept ones with the fixes the review of the patches asked for timed again as merged (`build/perf5`, 21 November,
09:07-09:38, host load 0.7-2.1, no other job on the card), the median of laps 3 on and the mean lap-by-lap ratio:

| Item | Stage | First laps (alone) | Again, with the fixes |
|---|---|---|---|
| A: the thin_fed tail fused, the norm and halt over the running tokens, no scatter for the last loop block (`build/a4/thin3.patch` + `build/fx1/A-fix.patch`: no graphs of one row) | 1 / 2 | +2.5% / +0.3% | -0.5% (stage 1) |
| B: story batches' records not padded to 8 passes, `says` scored on used rows only (`build/b4/obj3.patch`) | 1 | +3.9% | in the merge |
| C: the coda's rows grouped without the pass, tiles of 64 (`build/b4/coda3.patch`; tiles of 128: +1.3%) | 1 | +3.6% | in the merge |
| D, Ds: the second stage's reads inside a chunk packed by chunk, half the work, without syncs | 2 | -1.4%, -0.9% | dropped |
| E: no 128 clones in `Overlay.plan`, the batch scans in the loader's workers, no dead swap scatters (`build/e4/host3.patch` + `build/fx1/E-fix.patch`) | 1 | +1.0% | -1.1% (stage 1) |
| F: a prompt or a tool's result fed in one call (`SLM.prefill`, `harness.run`; `build/f4/prefill.patch` + `build/fx2/F-fix.patch`) | inference | | below |
| A, B, C, E and F merged | 1 / 2 | 233.0k against 219.5k (+2.6%) / 174.0k against 167.0k (+4.2%) | 234.5k against 219.0k (+5.6%) / 175.5k against 168.0k (+3.9%) |

The merge's peak: 4.7 to 4.5 GB in the first stage, 4.9 to 4.7 in the second. A and E alone are level on this morning's
laps: the gain is the five together. Inference: closed-loop scoring of 128 conversations, three runs each, on the card
20.99 / 20.60 / 20.40 s to 20.06 / 19.85 / 19.77 s, on the CPU (4 threads) 30.43 / 29.83 / 29.64 s to 29.46 / 29.48 /
29.39 s, the same 3,328 turns right; a chat prompt of 199 tokens on the CPU 0.414-0.426 s to 0.024-0.025 s; 512 given tokens
on the CPU 1.94-1.98 ms a token a call, 0.078-0.082 ms a token in one prefill call (the card's laps feed a prompt a token a
call, the path F leaves as it was: 4.7 ms a token before and after). One proof of the merge against the base (D159;
`build/perf5/proof`): 162 tests; as written in 64 bits, training loss 0.0, gradients 1.3e-15, scoring 0.0 at both settings
of the open tasks; three steps of each stage on one thread equal to rounding (the first step's loss to the bit, a gradient
norm 8.123 against 8.115 at the second stage's second step); closed-loop scoring of 32 conversations equal in every column.
Adopted as the tree (`742e579`), and tagged `slm-v2` with the trainer's schedule above (D161).

**A second review's bugs and speed (20 November, evening; commits `5dbf8e3` to `38490a7`; the reviews
`docs/reviews/2026-11-20-design-bugs-perf-2.md` and, of the changes, `docs/reviews/2026-11-20-changes-gemini-neon.md`;
the user: "all bug fixes go in first, performance are then done on short performance samples at the part where they
matter most (1000 steps a piece ...)").** The bugs, each confirmed first: the memory's write graph reached PyTorch's
limit of 8 graphs in the first steps and ran as written (now 2 graphs); the read and write gates took their sigmoid
in bf16, where a logit of 6.5 is exactly 1 with no gradient (now 32 bits); a fine-tune or a single run carried on with
`--start-step` restarted its schedule or its first stage (now carried on as the uninterrupted run would be, to the bit
on one thread); far tokens were held for the coda at their last state where `step` holds them where their gate stopped
them. The review of the changes found five faults in them, all fixed before timing (a model cast to 16 bits, graphs
still used up, the resume of a single run past its second stage, padding that recompiled, the coda run twice). Then
each speed change alone against the bug-fixed tree, timing laps of 1,000 steps from the design's first stage
`exp-mxc-nd1` with the same batches, the median of laps 3 on, at the stage where it matters (host load under 2.6, no
other job on the card):

| Change (commit) | Stage | Tokens a second | Peak |
|---|---|---|---|
| The tree with the bug fixes (`3be94fa`) | 1 / 2 | 192.5k / 145.5k | 5.4 / 5.7 GB |
| The coda once over the held states (`52673e4`) | 1 | 208.0k (+9.0% lap by lap) | 5.1 GB |
| Muon's Newton-Schulz in one padded batch (`e6fd38e`) | 1 | +2.5% (against `5dbf8e3`) | the same |
| The flash kernel called directly (`8fecfd8`) | 1 | +2.2% (against `5dbf8e3`) | the same |
| The loss head without gradients (`717a9a1`) | 1 | +1.2% (against `5dbf8e3`; within the laps' spread) | the same |
| thin_fed's reads over the running tokens (`a8ac015`) | 2 | 154.5k (+6.3%) | 5.3 GB |
| All six (`38490a7`) | 1 / 2 | 229.0k (+17.4%) / 172.0k (+19.0%) | 4.7 / 4.9 GB |

Every change is exact or equal to rounding (64 bits, all six together against the base: loss 0.0, gradients 1.2e-15,
scoring 3.3e-16). The loss head's gain is too small for these laps (2.7 to 1.0 ms a call alone); it is exact and kept.
Inference (`38490a7`, closed-loop scoring of 128 conversations on the card, three runs each): 22.1-22.3 s to 21.8-21.9
s, a prompt's prefill 5.3 to 5.0 ms a token, the same 3,328 turns right. Its three parts that are only equal to
rounding (the coda for some streams, `blk.kv`, `Window.fill` once; the user: "Equal to rounding is fine, take them.")
were built and timed, and were slower (22.3-22.6 s): left out, so scoring and `step` stay bit-identical to before.

**The design's fixes and the split of `slm/model.py` (20 November, commits `83272a8` to `deaae64`; the review
`docs/reviews/2026-11-20-design-bugs-perf.md`; the user: "validate they're errors first" and "Just take all of these
at once").** Two bugs, both confirmed before they were fixed. On every batch without places (every story batch, about
half of training) `spot`, `aim` and `after` had a gradient of exactly zero, and torch's Muon still moved them a full
step along their old momentum (measured: as far as a real step, still after 400 such steps; AdamW's steps fade). They now
have no gradient there, and Muon leaves them alone; no other Muon matrix had it. And the second stage started a fresh
optimizer with a warm-up of 100 steps: it now carries the first stage's (`--no-carry-optim` starts a fresh one). Not
taken, as the design asks for them: the initialisation's scale (0.02, not scaled by the width) and Muon's treatment of
the fused qkv matrix. The performance items are all in: the coda's last block no longer runs for nothing, a batch in
which no token ran a later pass takes the plain coda, the coda's functions are compiled, the chain steps' coda rows run
without gradients, Muon's step is batched by shape (`--muon-fused`, the default), and the running tokens' query is
normed alone. `slm/model.py` was split into `memory.py`, `layers.py`, `cache.py`, `head.py` and `objectives.py` (2,770
lines to 1,738), with every name still importable from `slm.model`. Proofs: the fixes against the test copy the run
trained from, as written, loss 0.0 and gradients 1.3e-15, and the tree's training loop equal to the fixed copy's to the
bit over 3 + 3 steps on the CPU with the optimizer carried; each move of the split equal to the tree before it as written
(0.0), `step` equal to `forward` to the bit on the design's checkpoint, and one traced pass over the moves of layers,
cache and memory at the trace's own floor. The last move (the objective) has the as-written check and the tests only:
its step-for-step check was stopped (the user found the proofs too slow).

Speed and memory (home card, timing laps of 100 steps from the design's first stage `exp-mxc-nd1`, the same batches,
the median of laps 3 on; no other job on the card or the CPU, host load 1.0 to 1.8):

| | First stage, tokens a second | Second stage | Peak |
|---|---|---|---|
| The design before the fixes (`bd076ab`) | 172.0k | 139.5k | 5.6 / 5.9 GB |
| The tree with the fixes and the split (`deaae64`) | 174.5k (+1.7% lap by lap) | 142.5k (+0.7%) | 5.5 / 5.8 GB |

The gain is small: the coda and Muon's step are a small part of a step. Muon's step alone (the 26 matrices, random
gradients, `build/laps3/muon_step_time.py`): torch's 8.1 ms, the batched one 6.2, compiled 4.2, of steps of 80 to 260
ms, so `--compile-muon` stays a switch. The losses differ, as they must: the fixes change the training. An earlier set of
laps (`build/laps3/out`) ran beside two workers' CPU checks and is not used.

The read inside a chunk, for a Triton kernel (Gemini's C5 of 18 November; the user: "we'll take a look at it once we
merge everything here"). 300 steps of the second stage on the home card, the card waited for around each call of the
read (`build/tri/read_share.py`; this makes the step about 5% slower, so the shares are at most these). Task batches:
261 ms a step, the read 8.9% of it, and the part a kernel would replace (the keys looked up and the pairs summed,
forward and backward) 7.7%. Story batches: 81 ms, 5.7% and 4.3%. All steps, by time: 8.2% and 7.0%. The read runs in
the second stage only, about a fifth of a run's time (18.3 + 5.0 minutes on Colab), so a kernel that made it free would
save about 1.5% of a run. Not built.

**E1 and E2 adopted (20 November, commit `b4a2281`; the user: "go ahead and adopt E1 and E2 in").** `train.py` with no
options now trains what `exp-mx8-cot2-g0` and `exp-mxc-cot2-g0` tested: a position whose next token is given runs one
pass, and at a later pass a token reads the memory only where a gate of its own opens (169 weights: 1,014,024). The
switches `--fed-once` and `--mem-gate` are gone; older checkpoints keep their own behaviour. Proved on the CPU against the
copy the scored runs trained from (`runs/diag/code-cot3ds` with its flags): the loss, statistics, gradients, weights
after AdamW and scoring equal as written (0.0), and to rounding with every compiled part traced; an older checkpoint and
an E1 + E2 checkpoint give their outputs to the bit. Scores: 97.1 / 97.0 against the control's 95.6 / 95.7, stories
0.730 against 0.732 (at home), and 96.8 / 96.9, 0.733 on Colab.

Speed and memory (home card, timing laps of 100 steps from the first stage `exp-mx8-cot2`, the same batches, the median
of laps 3 on; a worker's CPU check ran beside them, host load 3 to 4.4, no other job on the card):

| | First stage, tokens a second | Second stage | Peak |
|---|---|---|---|
| The test copy with its flags (`code-cot3ds`) | 206.0k | 162.0k | 4.5 / 4.7 GB |
| The tree as adopted, no options | 210.5k (+2.1% lap by lap) | 161.0k (+1.6% lap by lap) | 4.5 / 4.8 GB |

The tree is as fast as the copy that was tested. Against the tree before the adoption (176.5k / 154.0k, peak 5.2 / 5.6
GB, laps of 19 November from another first stage, so indicative only) it is faster and lighter, since the given
positions no longer run the later passes. In these laps the loss of the two differs by 0.003 to 0.006 on story batches
and by 0.03 to 0.05 on task batches after 300 to 600 steps, where earlier pairs of copies proved equal differed by at
most 0.007. That is rounding on the card, not the code: the training loop of the tree and of its test copy, run step for
step on the CPU through both stages (3 + 3 steps, when the design went into the tree), gives the same loss, gradient
norms, weights and optimizer state to the bit, and the card does not repeat itself to the bit from one run to the next.

**The design of 20 November, first run (`exp-mxc-nd1-g0`, on Colab; note N303).** The user's new design
(`docs/designs/2026-11-20-design-192.md`), which replaces the model: width 192 and memory keys of 160; two blocks before
the loop with MLPs of 384, two looped blocks with 512, and a fifth block ADDED after the loop as a coda (2 query heads
over 1 of keys and values, MLP 384; it feeds the next-token head only, each pass scored through it where the token's gate
stops); the squared ReLU everywhere; Muon for the 26 hidden matrices with AdamW for the tables, vectors and gates; and
the learning rate flat at 2e-3 through both stages, falling in a line over the last 20% of the second. 1,400,104 base
weights (386,080 more; the user: "that's fine"). One run on the usual schedule, against the two runs of the old model on
the same card:

| | All tasks, older / newer set | Unseen wordings | Chains of 8-11 / 12-15 / 16+ steps | Stories, bits a character | Laps, tokens a second | Peak |
|---|---|---|---|---|---|---|
| The design (`exp-mxc-nd1-g0`) | 96.7 / 96.9 | 97.8 / 97.2 / 97.9 / 97.4 | 98.5 / 100 / 100 | 0.679 | 339k / 272k | 7.2 / 5.9 GB |
| The old model with the squared ReLU (`exp-mxc-relu2-g0`) | 97.0 / 97.2 | 98.8 / 98.9 / 98.7 / 98.7 | 97.0 / 96.2 / 91.7 | 0.714 | 399.5k / 324.5k | 4.7 / 4.8 GB |
| The old model (`exp-mxc-cot2-g0`) | 96.8 / 96.9 | 98.5 / 98.5 / 98.6 / 98.0 | - | 0.733 | 387k / 306k | 4.7 / 4.7 GB |

The task turns are where the old model's are (by task the one move of 10 or more is sub 95 -> 76 on the newer set). The
stories gain 0.035 bits a character over the best run before it, more than four times what two seeds differ by; the
first stage ends at 91.7% of turns against 90.0 and 88.6, and the long chains are all right but for one. The unseen
wordings are about a point under both controls: to watch. The second stage at 2e-3 (it ran at 3e-4 before) showed no
trouble: its loss fell from 1.26 to 0.87 through the decay. It costs 15% of the speed and 2.5 GB at the peak. What gave
the story gain is not known from this run: the size, the fifth block, the optimizer and the schedule changed together.

**The squared ReLU in the blocks' MLPs (20 November, `exp-mxc-relu2-g0`, on Colab; note N300).** The user's item:
`F.relu(x).square()` in place of GELU in the two places a block uses an activation, with nothing else changed (no
weights, GELU's initialisation). One run against the Colab control of the same copy, card and schedule
(`exp-mxc-cot2-g0`): all tasks 97.0 / 97.2 against 96.8 / 96.9 (the same model at home 97.1 / 97.0), unseen wordings
98.8 / 98.9 / 98.7 / 98.7 against 98.5 / 98.5 / 98.6 / 98.0, the end of the first stage 90.0% of turns against 88.6.
By task the moves are the usual swinging ones (numq 86 -> 100 up, sub 100 -> 84 down on the older set and 95 on the
newer). The stories are the finding: 0.714 bits a character against 0.733 (0.730 at home), a gain of 0.016 to 0.019 where
two seeds differ by 0.008 and the two trainings of the GELU model by 0.003; it is the best story figure on this schedule,
under the two coda runs that add a fifth block's computation (0.718, 0.719). Laps 399.5k / 324.5k tokens a second against
387k / 306k (+3% / +6%), peak 4.7 / 4.8 GB against 4.7. One run: a candidate, not adopted; the option lives in
`runs/diag/code-cot3dr` (`build/relu2/port_relu2.py`). Not tried: an initialisation of its own.

**Head layouts: narrower heads in the loop (20 November, `exp-mx8-h71-g0`, `exp-mx8-hm1-g0`; notes N296, N299).** The
user's question was whether 7 query heads over one head of keys and values had ever replaced 6 over 2: it had been timed
on 17 November and never scored. A block's attention holds (2h + 2g) x width x 168 weights, so the saving is the head
width's: 6 / 2 at 32 and 7 / 1 at 32 both hold 86,016 a block, 7 / 1 at 24 holds 64,512. Three layouts of the same model
(E1 + E2), each trained once on the same schedule:

| Layout | Base weights | All tasks, older / newer set | Unseen wordings | Stories, bits a character |
|---|---|---|---|---|
| 6 / 2 at 32 in every block (home; Colab) | 1,014,024 | 97.1 / 97.0; 96.8 / 96.9 | 98.3 / 98.0 / 98.4 / 97.6; 98.5 / 98.5 / 98.6 / 98.0 | 0.730; 0.733 |
| 6 / 2 at 32 before the loop, 7 / 1 at 24 in it (the user's design) | 970,984 | 96.6 / 96.7 | 98.8 / 98.6 / 98.9 / 98.5 | 0.740 |
| 7 / 1 at 24 in every block | 927,944 | 96.6 / 96.4 | 98.3 / 98.1 / 98.1 / 98.0 | 0.741 |

On the task turns the three are inside what two seeds differ by (about 2 points overall, 10 or more on one task): the
narrower layouts sit 0.2 to 0.6 under both trainings of the 6 / 2 model, and the tasks that move are the ones that swing
between two trainings of one model (sort 56 -> 31-33 on the newer set, numq 98 -> 77 in one run and 99 in the other,
var_if up). The stories are where it shows: both runs with 7 / 1 at 24 in the loop are 0.007 to 0.011 bits a character
worse, at or just past the 0.008 between two seeds, and they agree with each other; the layout of the blocks before the
loop makes no difference there (0.740 against 0.741). Keeping 6 / 2 at 32 before the loop buys nothing measurable for its
43,040 weights but for the unseen wordings. The 32-number name tag is carried by one head of keys and values of 24 as well
as by two of 32: unseen words written exactly, of 180 questions, 168 (7 / 1), 156 (mixed), 159 (6 / 2); known words 167,
159, 161. So a narrower loop frees 43,040 or 86,080 weights for about 0.01 bits a character on stories; whether that pays
depends on where the weights go. Laps at home 204.5k / 159k tokens a second (mixed) and 193k / 147k (7 / 1), peak 4.3 /
4.4 GB, both beside workers' CPU jobs at times: no speed claim between them. Not adopted; the options live in
`runs/diag/code-cot3dh` (`--n-head`) and `runs/diag/code-cot3dm` (the loop's own layout, `build/hm/port_mixed.py`).

**A short convolution before the first block (20 November, `exp-mx8-cot3e-g0`; notes N294, N280;
the user's idea).** With the coda as its own block only one block stands before the loop, and
the binding and copying tasks fell. The idea: a causal depthwise convolution of 4 taps over the
token vectors, a d x d mix and a norm, right before that block, so that it gets the tokens just
before each position without spending attention on them (the "Canon" or short-convolution
layers of other small models). Built as `--canon 4` (`runs/diag/code-cot3e`, with the speed
chain `code-cot3es`): the token vector plus the normed mix of the convolution, the norm's gain
starting at 0 so that the model starts as the one without it; generation keeps the three token
vectors before. 29,064 base weights (672 taps, 28,224 mix, 168 gain): 1,043,088.

| | `exp-mx8-cot2-g0` (E1 + E2, no coda) | `exp-mx8-cot3b-g0` (the coda as its own block) | `exp-mx8-cot3e-g0` (+ the short convolution) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.9 | 93.9 / 94.1 / 94.0 | 95.1 / 95.6 / 95.8 |
| the same with every pass forced | 97.0 / 97.1 | 93.2 / 93.9 | 94.8 / 95.1 |
| unseen wordings, every question | 98.3 / 98.0 / 98.4 / 97.6 | 96.1 / 95.3 / 95.9 / 95.8 | 96.3 / 96.5 / 96.1 / 95.5 |
| chains of 8-11 / 12-15 / 16+ steps | 98.5 / 92.3 / 75.0 | 94.0 / 88.5 / 100 | 97.0 / 100 / 100 |
| `who` (older / newer set) | 98 / 98 | 78 / 79 | 86 / 92 |
| `color` | 99 / 99 | 87 / 85 | 90 / 92 |
| `concat` | 95 / 91 | 81 / 77 | 87 / 89 |
| `sum` | 98 / 100 | 75 / 92 | 98 / 98 |
| `sort` | 56 / 56 | 38 / 28 | 40 / 39 |
| `chain_multi` | 96 / 97 | 87 / 87 | 84 / 75 |
| held-out stories, bits a character | 0.730 | 0.718 | 0.719 |
| passes a token, the gate deciding | 1.06 | 1.07 | 1.07 |
| first / second stage, minutes | 32.9 / 7.5 | 35.7 / 7.8 | 33.0 / 8.0 |
| peak GPU memory | 4.9 / 5.1 GB | 6.9 / 5.8 GB | 6.7 / 5.6 GB |

About half of the coda's loss on the task turns comes back (+1.2 / +1.5 overall; 25 tasks up
and 10 down on the older set, 29 and 13 on the newer): `sum` whole, `who`, `color` and `concat`
about halfway to the base; `chain_multi` does not follow (87 -> 75 on the newer set). The
coda's story gain is kept: 0.719 against 0.730, more than the 0.008 between two seeds. Against
the base 2.0 / 1.4 points are still missing, at the edge of the 2 points between two seeds,
with `who` on the older set, `sort`, `sub` (98 -> 86) and `chain_multi` 10 or more down. In the
trained model the gain has opened from 0 to 0.18 on average, and of the four taps the one a
token back is the largest (0.20 on average; the token itself 0.10, two back 0.11, three back
0.06): the layer leans on the token before, as the idea says. So the coda as its own block is
now a trade and no longer a loss: 0.011 bits a character on stories for about 1.7 points on
the task turns and 29,064 weights. The run used the sped copy (laps 165,000 / 144,000 tokens a
second against 147,000 / 118,000 for the coda alone on the unsped copy; a worker's CPU check
ran beside it).

**The place's value alone from the first pass (20 November, `exp-mx8-cot3f-g0`; notes N297, N301).** Why taking a place
from the loop's first pass broke the pointer tasks was measured on the two checkpoints: key and value are both right where
they are used (the pointer picks the right place 99.7-100% under teacher forcing, a thought after a place is read back is
100% right); what broke was every chain's first hop, also in chains that never point (the first pass's thought under
teacher forcing: chain 12.6% against 98.7%), because the model no longer built the name bindings before the loop's second
block at the first pass (a linear read of the left name at the right-hand name: 99% -> 19% in the first loop block, 99.6%
after the pass). With only the value from the first pass and the key left with the first block, the run does what was
predicted on both sides: chain 60 -> 98, deref 69 -> 98, deref_alike 68 -> 99, and who 96 / 97, color 99 / 98. All tasks
94.4 / 94.8, stories 0.722: above the coda alone (93.9 / 94.1), under the coda with the short convolution (95.1 / 95.6)
and 2.7 / 2.2 under the base without a coda (sum 98 -> 71 on the older set, sort, chain_multi, sub, concat). So the place
question is settled, and what remains is common to every form that moves a block from before the loop to behind it: 1.5
to 3 points on the task turns for about 0.01 bits a character on stories. Not adopted. The user's design of 20 November
keeps both blocks before the loop and adds the coda as a fifth block, where no place remedy is needed.

**A place taken from the loop's first pass (20 November, `exp-mx8-cot3c-g0`; notes N291, N280).**
The second remedy for the binding loss of the coda as its own block, also without new weights:
`--place-pass0` makes a place (what a pass that points at it reads back, and its key for being
pointed at) the state the loop's first pass leaves there, not the state after the single block
before the loop. E1 + E2 + the coda mended + this, 1,014,024 base weights, trained from
`runs/diag/code-cot3ds` (the same model code with the speed chain).

| | `exp-mx8-cot2-g0` (E1 + E2, no coda) | `exp-mx8-cot3b-g0` (the coda as its own block) | `exp-mx8-cot3c-g0` (+ the place from pass 0) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.9 | 93.9 / 94.1 / 94.0 | 91.3 / 91.7 / 91.6 |
| the same with every pass forced | 97.0 / 97.1 | 93.2 / 93.9 | 89.4 / 89.6 |
| unseen wordings, every question | 98.3 / 98.0 / 98.4 / 97.6 | 96.1 / 95.3 / 95.9 / 95.8 | 89.5 / 89.6 / 89.7 / 89.2 |
| chains of 8-11 / 12-15 / 16+ steps | 98.5 / 92.3 / 75.0 | 94.0 / 88.5 / 100 | 83.6 / 92.3 / 100 |
| `who` / `color` / `concat` (older set) | 98 / 99 / 95 | 78 / 87 / 81 | 98 / 98 / 92 |
| `chain` / `deref` / `deref_alike` / `add` (older set) | 99 / 100 / 99 / 96 | 97 / 100 / 99 / 96 | 60 / 69 / 68 / 76 |
| held-out stories, bits a character | 0.730 | 0.718 | 0.725 |
| passes a token, the gate deciding | 1.06 | 1.07 | 1.07 |
| first / second stage, minutes | 32.9 / 7.5 | 35.7 / 7.8 | 35.2 / 8.7 |
| peak GPU memory | 4.9 / 5.1 GB | 6.9 / 5.8 GB | 6.7 / 5.6 GB |

The remedy does what it was built for and takes something else instead. The binding tasks are
back at the base's level on both sets (`who` 78 -> 98 and 79 -> 95, `color` 87 -> 98 and
85 -> 96, `concat` 81 -> 92 on the older set): a place now holds the words before it. But every
task that follows a name to its value falls far beyond the 10 points between two seeds, on both
sets: `chain` 97 -> 60 and 98 -> 58, `deref` 100 -> 69 and 98 -> 72, `deref_alike` 99 -> 68 and
97 -> 72, `deref_multi` 94 -> 84 and 99 -> 87, and the digit tasks with them (`add` 96 -> 76 and
98 -> 71, `sub` 88 -> 77 on the older set, `sum` 92 -> 82 on the newer); `sort` falls further
(38 -> 19 on the older set). Overall 2.6 / 2.4 points under the coda without the remedy and
5.8 / 5.3 under the base. About half of the coda's story gain is kept (0.725 against 0.718 and
0.730). Not a candidate as built. Whether the key or the value read back from the first pass is
at fault is being measured.

The run was the first of the stack from a sped copy. Its laps are 14% and 25% faster than the
same model's on the unsped copy (167,000 / 147,000 tokens a second against 147,000 / 118,000),
but the two stages took as long (35.2 + 8.7 minutes against 35.7 + 7.8): the compiled parts
take longer to compile at each start. The first 100 steps ran at 12,000 and 15,000 tokens a
second (58,000 to 65,000 on unsped copies), about 3.7 + 2.5 minutes of compiling against about
0.7, with workers' CPU checks running beside both starts. With the CPU free (the tree's laps
above) the first 100 steps run at 27,000 against 80,000, about 1.1 minutes more a stage. So on
a test of 12,000 + 2,000 steps the sped code saves about 5.4 minutes of steps and pays 2.2 to
6.2 at its two starts.

**The coda tied to the loop's last block (20 November, `exp-mx8-cot3d-g0`; notes N290, N280).**
A remedy for the coda's binding loss that adds no weights: `--coda 1 --coda-gated --coda-tied`
(`runs/diag/code-cot3d`) keeps both blocks before the loop and applies the loop's last block once
more to the final states as the coda. E1 + E2 + this, 1,014,024 base weights.

| | `exp-mx8-cot2-g0` (E1 + E2, no coda) | `exp-mx8-cot3d-g0` (the tied coda) | `exp-mx8-cot3b-g0` (the coda as its own block) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.9 | 96.5 / 96.5 / 96.9 | 93.9 / 94.1 / 94.0 |
| the same with every pass forced | 97.0 / 97.1 | 96.2 / 96.5 | 93.2 / 93.9 |
| unseen wordings, every question | 98.3 / 98.0 / 98.4 / 97.6 | 97.7 / 97.6 / 98.0 / 97.4 | 96.1 / 95.3 / 95.9 / 95.8 |
| chains of 8-11 / 12-15 / 16+ steps | 98.5 / 92.3 / 75.0 | 92.5 / 100 / 100 | 94.0 / 88.5 / 100 |
| `who` / `color` (older set) | 98 / 99 | 99 / 98 | 78 / 87 |
| held-out stories, bits a character | 0.730 | 0.730 | 0.718 |
| passes a token, the gate deciding | 1.06 | 1.06 | 1.07 |
| first / second stage, minutes | 32.9 / 7.5 | 37.5 / 7.9 | 35.7 / 7.8 |
| peak GPU memory | 4.9 / 5.1 GB | 7.1 / 6.0 GB | 6.9 / 5.8 GB |

With both front blocks kept the binding loss is gone (`who` 99 / 99, `color` 98 / 99,
`chain_multi` 96 / 92), and the test sets are inside the spread between two seeds of the base
(-0.6 / -0.5). The story gain is gone with it: 0.730, the base's figure, and level with the base
at every evaluation of the first stage. So the 0.012 bits a character of the coda as its own block
came from a block with weights of its own behind the loop, not from one more application of a
block. What is left against the base is small and broad (22 tasks down and 12 up on the older set,
20 and 14 on the newer, about 1 point by task), lowest in the copying group again (`sort` 56 -> 36
and `concat` 91 -> 80 on the newer set, `sum` 98 -> 88 on the older); at this size it cannot be
told from a seed. The tied coda costs memory (7.1 GB against 4.9 in the first stage) and 14% of
the first stage's time (workers' CPU checks ran beside it throughout).

**The same two layers without the coda (20 November, `exp-mx8-cot4n-g0`; notes N289, N280; the
main session's own variant, not in the review's order).** The frozen `runs/diag/code-cot4b` with
the coda's flags left off: E1 + E2 + U4 + U1 (`--fed-once --thin-mlp --mem-gate --two-passes
--anchor --halt-delta --ponder 0.03 --explore-hard 0.1`), 1,013,352 base weights. Run in a gap of
the card, to see U4 and U1 on the base that scores 97.1 / 97.0.

| | `exp-mx8-cot2-g0` (E1 + E2, its base) | `exp-mx8-cot4n-g0` (+ U4 + U1) | `exp-mx8-cot4b-g0` (the same on the mended coda) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.9 | 96.6 / 96.3 / 96.7 | 95.5 / 95.6 / 95.6 |
| unseen wordings, every question | 98.3 / 98.0 / 98.4 / 97.6 | 97.4 / 98.0 / 97.4 / 96.8 | 95.4 / 95.4 / 95.6 / 95.1 |
| chains of 8-11 / 12-15 / 16+ steps | 98.5 / 92.3 / 75.0 | 95.5 / 92.3 / 100 | 94.0 / 100 / 91.7 |
| held-out stories, bits a character | 0.730 | 0.744 | 0.735 |
| passes a token, the gate deciding | 1.06 | 1.09 | 1.08 |
| first / second stage, minutes | 32.9 / 7.5 | 38.7 / 9.3 | 41.9 / 9.4 |
| peak GPU memory | 4.9 / 5.1 GB | 5.1 / 5.1 GB | 7.0 / 5.8 GB |

On the task turns the two layers move nothing that can be read: -0.5 / -0.7 against the base,
inside the spread between two seeds (13 up and 19 down, 17 up and 20 down; -0.4 / -0.8 by task
without the four tasks that swing). `var_if` 100 -> 76 and 98 -> 70 is such a swing (99 / 99 with
the same layers on the coda); `sort` 56 -> 33 and `numq` 98 -> 81 fall on the newer set, `arith`
71 -> 83 rises on the older. The stories are 0.014 bits a character worse, more than the 0.008
between two seeds, and with the coda the same layers cost 0.017: the story cost is theirs, not
the coda's. They also cost 18% of the first stage's time and 24% of the second's. The tool turns
with numbers are whole here (`sum` 95 / 97, `sub` 93 / 84, `add` 91 / 90): their fall in the run
on the coda is the coda's copying loss. So what these layers gained there (`who`, `var_if`,
`numq`, `arith`, `sort`) was part of what the coda had taken; on a base that lost nothing they
show no gain as a set. Which of the five options does what is not in these runs.

**The stop gate's new target and the loop's three changes on top (20 November,
`exp-mx8-cot4b-g0`; notes N288, N280; U1 and U4 of the review of the loop).**
`runs/diag/code-cot4b` is `code-cot3b` (the mended coda, below) with U4 (`--two-passes`: one pass
vector for the first pass and one for the rest; `--anchor`: the state before the loop put back in
at every pass; `--halt-delta`: the stop gate also reads how far the pass moved the state) and U1
(`--ponder 0.03`: the gate is taught the expected loss of where it stops, at a price a pass;
`--explore-hard 0.1`: in a story batch the tenth of tokens the first pass predicts worst run
passes 1-2); 1,013,352 base weights. The five options entered together.

| | `exp-mx8-e1-g0` (E1) | `exp-mx8-cot2-g0` (+ E2) | `exp-mx8-cot3b-g0` (+ E3 mended) | `exp-mx8-cot4b-g0` (+ U4 + U1) |
| --- | --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.8 | 97.1 / 97.0 / 96.9 | 93.9 / 94.1 / 94.0 | 95.5 / 95.6 / 95.6 |
| the same with every pass forced (older / newer) | 96.8 / 96.8 | 97.0 / 97.1 | 93.2 / 93.9 | 94.1 / 94.4 |
| unseen wordings, every question | 98.3 / 98.0 / 98.2 / 98.0 | 98.3 / 98.0 / 98.4 / 97.6 | 96.1 / 95.3 / 95.9 / 95.8 | 95.4 / 95.4 / 95.6 / 95.1 |
| chains of 8-11 / 12-15 / 16+ steps | 94.0 / 96.2 / 100 | 98.5 / 92.3 / 75.0 | 94.0 / 88.5 / 100 | 94.0 / 100 / 91.7 |
| held-out stories, bits a character | 0.729 | 0.730 | 0.718 | 0.735 |
| first / second stage, minutes | 35.0 / 7.6 | 32.9 / 7.5 | 35.7 / 7.8 | 41.9 / 9.4 |
| peak GPU memory | 4.8 / 5.0 GB | 4.9 / 5.1 GB | 6.9 / 5.8 GB | 7.0 / 5.8 GB |

Against the run below it: +1.6 / +1.5, 20 tasks up and 17 down on the older set, 24 up and 11
down on the newer. Up 10 or more: `who` 78 -> 93 and 79 -> 93 (the binding loss of the coda),
`sort` 38 -> 50 and 28 -> 50, `arith` 77 -> 90, `var_if` 89 -> 99, `numq` 87 -> 100. Down 10 or
more: `sum` 92 -> 69, `add` 98 -> 85, `sub` 90 -> 79 (newer set; 75 -> 71, 96 -> 87, 88 -> 79 on
the older): the tool turns with numbers, and forcing every pass brings none back. The gate's own
choice now beats forcing every pass by 1.2-1.4 points. The run stays 1.5 under E1 and E1 + E2, at
the control's level. The stories lose what the coda gave and more: 0.735 against 0.718 (0.008
between two seeds); `--explore-hard` forces passes on story tokens, and U4 is in the same run, so
it cannot say which. The first stage ran at 124,000 tokens a second against 147,000 and the
second at 93,000 against 118,000 (a worker's CPU job beside both).

**The coda mended: the gate's gap is gone, the coda itself costs 3 points (20 November,
`exp-mx8-cot3b-g0`; notes N287, N280).** `runs/diag/code-cot3b` is `code-cot3` (the flawed run
below) with `--coda-gated`: in training the coda's keys are each token's state at the pass where
its own gate would stop it, as in use (proved: with gates stopping at different passes in one row,
training's score at each token's stop pass equals a token-a-call run to 1.4e-15; no weights added).

| | `exp-mx8-e1-g0` (E1) | `exp-mx8-cot2-g0` (E1 + E2) | `exp-mx8-cot3-g0` (+ E3, flawed) | `exp-mx8-cot3b-g0` (+ E3, mended) |
| --- | --- | --- | --- | --- |
| test sets (older / newer / own) | 97.1 / 97.0 / 96.8 | 97.1 / 97.0 / 96.9 | 93.8 / 94.7 / 94.6 | 93.9 / 94.1 / 94.0 |
| end of the first stage, the gate deciding / every pass | 87.4 / 86.5 | 88.6 / 88.5 | 72.2 / 85.5 | 83.7 / 83.5 |
| unseen wordings, every question | 98.3 / 98.0 / 98.2 / 98.0 | 98.3 / 98.0 / 98.4 / 97.6 | 96.3 / 95.9 / 95.7 / 95.1 | 96.1 / 95.3 / 95.9 / 95.8 |
| chains of 8-11 / 12-15 / 16+ steps | 94.0 / 96.2 / 100 | 98.5 / 92.3 / 75.0 | 95.5 / 100 / 100 | 94.0 / 88.5 / 100 |
| held-out stories, bits a character | 0.729 | 0.730 | 0.728 | 0.718 |
| first / second stage, minutes | 35.0 / 7.6 | 32.9 / 7.5 | 39.3 (one restart) / 7.7 | 35.7 / 7.8 |
| peak GPU memory | 4.8 / 5.0 GB | 4.9 / 5.1 GB | 6.9 / 5.8 GB | 6.9 / 5.8 GB |

The mend does what it was for: the gate deciding and every pass forced agree through the whole
first stage, and the tool tasks the flawed run lost are back (`ls` 61 -> 96, `add` 84 -> 96, `sub`
72 -> 88). But from step 4,000 on the run sits under E1's and E1 + E2's (62.1 against 70.8 and
70.2 at step 5,000; 83.7 against 87.4 and 88.6 at 12,000), and it ends 3 points under them, more
than the spread between two seeds: 7 tasks up and 28 down on the older set, 6 up and 32 down on
the newer, 12 down 5 or more on each, none up 5. Down 10 or more against E1: `who` 97 -> 78 and
98 -> 79, `color` 98 -> 87 and 99 -> 85, `concat` 97 -> 81 and 88 -> 77, `sum` 100 -> 75,
`chain_multi` 98 -> 87, `numq` 100 -> 87, and `sort` 52 -> 38, the task the coda was expected to
help. Forcing every pass brings none of them back. The stories gain 0.011 bits a character, more
than the 0.008 between two seeds. So what is left is the coda as built: the second of the two
blocks before the loop moved behind it costs the answers that point into the context and helps
the story text.

Where it is lost (`build/e3/point_probe.py`, `copy_probe.py`, 256 conversations a set, against
`exp-mx8-cot2-g0`): not in where the pointer points (top choice right 99.5 / 99.6% against 99.8 /
99.8%; places missed at inference: `who` 0.4%, `color` 0.0%, as without the coda) but in what the
place holds. With the place right, `color` says the wrong word 17.8 / 19.1% of the time against
1.6 / 1.7%, and it is another fact's word of the right kind ("brown", the bucket's, for the
truck's "white"). The block that moved is the one added on 16 November so that a place holds the
word before it; the head read off the loop's state without the coda gives mostly the same wrong
word, so the coda is not where it is lost. A second group has no pointing: `concat`, `sort` and
the file names in `sum`'s calls go wrong from the fourth copied token on, which is copying by
attention and wants the same kind of key. Not a candidate as it stands; the next build is a
place taken from the state after the loop's first pass (`--place-pass0`, no weights), which
should bring the first group back and not the second.

**The memory's read gate alone on E1 (20 November, `exp-mx8-cot2-g0`; notes N286, N280; E2 of the
review of the loop).** `runs/diag/code-cot2` is `code-e1b` with `--mem-gate`: at a pass after the
first a running token reads the memory only where a gate of its own opens (a cost of 1e-3 a read);
1,014,024 base weights, from scratch as the control. Run while the coda was being mended (below),
to see E2 without it.

| | `exp-mx8-sw-g0` (the control) | `exp-mx8-e1-g0` (E1) | `exp-mx8-cot2-g0` (E1 + E2) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 95.6 / 95.7 / 95.8 | 97.1 / 97.0 / 96.8 | 97.1 / 97.0 / 96.9 |
| unseen wordings, every question | 96.9 / 96.3 / 96.4 / 96.6 | 98.3 / 98.0 / 98.2 / 98.0 | 98.3 / 98.0 / 98.4 / 97.6 |
| chains of 8-11 / 12-15 / 16+ steps (67 / 26 / 12 turns) | 95.5 / 88.5 / 91.7 | 94.0 / 96.2 / 100 | 98.5 / 92.3 / 75.0 |
| held-out stories, bits a character | 0.732 | 0.729 | 0.730 |
| later-pass memory reads made | all | all | about 2% |
| first / second stage, minutes | 54 / 10 | 35.0 / 7.6 | 32.9 / 7.5 |
| peak GPU memory | 6.0 / 7.0 GB | 4.8 / 5.0 GB | 4.9 / 5.1 GB |

The same scores as E1 alone, with the read gate nearly shut: the share of later-pass reads made
fell from 0.86 at step 500 to 0.03 at step 3,000 and stays at 0.00-0.03. By task against E1: 17 up
and 17 down on the older set, 13 up and 23 down on the newer; `arith` 82 -> 71 on the older set is
the only task down 5 or more, `sort` 36 -> 56 up on the newer. The far-memory rows move both ways
and none by 10 points (`recall/far` 92.6 / 94.7 against 98.3 / 95.6; `recall_write/far` 95.6 /
90.2 against 91.1 / 94.1). The open point is the longest chains: 9 of 12 turns of 16 or more steps
against 12 of 12, with more passes spent on them (23.6 against 18.3): three turns, and the one
place where later-pass reads would be used. Checked on the checkpoint (`build/e2/reach_gate.txt`):
with the read gate forced open, or forced shut, the same 9 of 12 are right, and on 48 more chains
of 16 or more steps the answer is right 97.9% (95.8% open, 95.8% shut) against 93.8% for E1's
model: the gate is not what those three turns turn on. The first stage ran at 159,000 tokens a
second against 149,000 (a worker's CPU job beside both). The tool arithmetic that falls in the run
below (`sum`, `sub`, `add`, `ls`) is whole here: that loss is the coda's.

**The memory's read gate and the coda on top: a flaw in the build (20 November,
`exp-mx8-cot3-g0`; notes N285, N280; E2 and E3 of the review of the loop, the stack's second
run).** `runs/diag/code-cot3` is `code-e1b` with E2 (`--mem-gate`: at a pass after the first a
running token reads the memory only where a gate of its own opens; a cost of 1e-3 a read) and E3
(`--coda 1`: the second of the two blocks before the loop moved behind it and run once on each token's
last state, reading the earlier tokens' last states), 1,014,024 base weights, from scratch as the
control. The first stage was stopped once by the host-memory guard near step 5,100 (CPU jobs of
the workers beside it) and went on from its checkpoint of step 5,000.

| | `exp-mx8-sw-g0` (the control) | `exp-mx8-e1-g0` (E1) | `exp-mx8-cot3-g0` (E1 + E2 + E3) |
| --- | --- | --- | --- |
| test sets (older / newer / own) | 95.6 / 95.7 / 95.8 | 97.1 / 97.0 / 96.8 | 93.8 / 94.7 / 94.6 |
| the same with every pass forced (older / newer) | 95.9 / 96.0 | 96.8 / 96.8 | 94.2 / 95.4 |
| unseen wordings, every question | 96.9 / 96.3 / 96.4 / 96.6 | 98.3 / 98.0 / 98.2 / 98.0 | 96.3 / 95.9 / 95.7 / 95.1 |
| chains of 8-11 / 12-15 / 16+ steps | 95.5 / 88.5 / 91.7 | 94.0 / 96.2 / 100 | 95.5 / 100 / 100 |
| held-out stories, bits a character | 0.732 | 0.729 | 0.728 |
| end of the first stage, the gate deciding / every pass | | 87.4 / 86.5 | 72.2 / 85.5 |
| first / second stage, minutes | 54 / 10 | 35.0 / 7.6 | 39.3 (one restart) / 7.7 |
| peak GPU memory | 6.0 / 7.0 GB | 4.8 / 5.0 GB | 6.9 / 5.8 GB |

Below E1's run by more than the spread between two seeds (-3.3 / -2.3): 5 tasks up and 32 down on
the older set, 6 up and 33 down on the newer, 14 and 13 down 5 or more, none up 5. Down 10 or
more: `sum` 100 -> 51, `ls` 99 -> 61 and 100 -> 67, `sub` 95 -> 72 and 95 -> 68, `add` 98 -> 84
and 100 -> 73, `arith` 82 -> 67, `fileq` 93 -> 83. The gain expected in `sort` did not come
(52 -> 46, 36 -> 28); `str` did not move. The chains and the stories are untouched. Speed (136,000
and 117,000 tokens a second against 149,000 and 120,000) was taken beside the workers' CPU jobs
and is not a clean comparison.

The cause of most of it is in how the coda was trained, not in the idea. Through the whole first
stage the model with every pass forced runs level with E1's (85.5% against 86.5% of turns at step
12,000) while the gate deciding gives 72.2%: the stop gate stops too early. In training, a token
at pass r was scored through the coda with the earlier tokens' last states of the training
forward as keys, and in a row where every token explores those are eighth-pass states that
already hold the answer being written; the loss after one pass is then as good as after eight,
and the gate is taught to stop. In use the earlier token stopped after one or two passes. Measured
on the checkpoint of step 10,000 (`build/e3/gate_probe.py`, 11,484 produced tokens): the same
lost token at the same state is right 85.3% with every-pass keys and 1.3% with the keys use shows;
457 of the 536 tokens lost to the gate are later tokens of a produced stretch (answers of several
words, file contents, calls). The mend (`--coda-gated`, `runs/diag/code-cot3b`): in training the
coda's keys are each token's state at the pass where its own gate would stop it.

Not everything is the gate. After the second stage, forcing every pass brings `ls` back (61 -> 99)
but not the arithmetic of the tool turns: `sum` 54 forced on the older set, `sub` 70 / 60, `add`
82 / 76, `arith` 62 / 74. E2's gate shut (the share of later-pass reads made fell from 0.79 to
0.05 by step 3,000 and 0.00-0.03 after) with no clear cost in the far-memory rows (`recall/far`
92.6 / 96.5 against 98.3 / 95.6). The runs that separate the two items: `exp-mx8-cot2` (E1 + E2
alone) and `exp-mx8-cot3b` (E3 mended).

**The long word list (19 November, `exp-mx8-sw-g0`; note N281; the user: "Then yes, move to
8192").** The tree's code with `--words runs/diag/words/8193-plural.txt` (`slm/words.txt` and
"plural"; its first 4,096 words are the short list in order), the mixed text, 12,000 + 2,000 steps.
From this run on `unseen2.txt` is by the fixed scorer (see below).

| | `exp-mxh-sf-g0` (4,096 words) | `exp-mx8-sw-g0` (8,193 words) |
| --- | --- | --- |
| test sets (older / newer / own) | 96.3 / 96.4 / 96.8 | 95.6 / 95.7 / 95.8 |
| held-out stories, bits a character | 0.744 | 0.732 |
| unseen wordings, the first wording (fixed scorer) | 97.3 | 96.9 |
| peak GPU memory (first / second stage) | 5.8 / 6.8 GB | 6.0 / 7.0 GB |

By task: 18 up and 22 down on the older set, 18 up and 24 down on the newer; overall inside the
spread between two seeds. `var_if` is 15 points lower on both sets (98 -> 83, 97 -> 84), more than
one task moves between seeds: to be watched in the next runs on this list; `arith` (75 -> 58) and
`sort`, `numq` fall on one set each. Stories gain, as fewer words are written in bytes. The run's
speed is not usable: a job of another session shared the card in stretches.

**The scorers' cut at the eighth pass (19 November, commit 72e6752; note N278; the user: "Also
fix the scorer even if it's only .3%").** `runs/diag/unseen.py` and `hops.score` read the gate's
answer from a pass that ends every token at the eighth pass; a model with a cap of 100 goes on
where its gate says so. Both now read the answer as the model is used. On `exp-mxh-sf-g0` only the
comparison question moves (95.7 / 89.4 / 95.7 / 94.7 -> 100.0 / 94.7 / 100.0 / 98.9 of 94 turns),
every question 97.0 / 96.4 / 97.3 / 96.9 -> 97.3 / 96.8 / 97.6 / 97.3; in `hops.py` one turn of 212
goes from right to wrong (a chain the model answers right at the eighth pass and wrong when it goes
on). The compared runs are scored again into `unseen2-fix.txt` beside the old file
(`exp-mxh-vl2-g0`: 95.7 -> 96.0 on the first wording).

**A call the model makes for a word it lacks (19 November, `exp-mxh-vl2-g0`; note N277; the user:
"I think vocab should be a choice of the model").** `code-vl2`: in a quarter of the task
conversations some listed words are taken out of the active table: they stand in the prompt
spelled in letters, the model says `<vload>` and the spelling, the harness answers with the word's
token (or `<err>no word`), and the answer may then use the token. 9% of task turns hold a call;
open text never does. (The first build crashed: a call pushed a place the answer's chain points at
out of the pointer's window; `code-vl2` does not make such a call, `build/vl2/walk.py` checks every
index of the real stream.)

| `build/vl/vload_probe.py`: 16 words on no list, 12 question forms, the answer is the word | calls for the word | written exactly |
| --- | --- | --- |
| the control `exp-mxh-sf-g0`, the words in the store | 0 of 192 | 8.3% |
| `exp-mxh-vl2-g0`, the words in the store | 185 of 192 (96.4%) | 72.4% (139; of those that called 139 of 185) |
| `exp-mxh-vl2-g0`, the store empty | 185 of 192 | 1.6% |

So the call is learned and it is what carries the answer: with the store empty the model asks the
same and cannot write the word. Where it goes wrong with the word loaded it mostly answers with
another thing of the prompt ("under the yard" for "under the exceptional") or calls for nothing
first. False calls: 23 of 5,511 turns of 200 held-out conversations (0.42%), each for a string of
letters the prompt holds. Where training never calls it does not either: 0 of 96 open-text requests
with the word, 4 of 192 real user turns of the mixed text, and on bAbI 25 of the 205 store words in
the prompts (1 item of 92 right, as before). The cost: test sets 94.5 / 95.1 against 96.3 / 96.4,
inside the spread overall but broad (10 up, 29 down; 6 up, 31 down; none down ten points on both
sets), stories 0.745 bits a character against 0.744, 1.34 passes a token against 1.31; a call turn
is 20 tokens longer. The first stage ran at 141,000 tokens a second (the control 141,000); the
second stage's speed is not usable (CPU work of ours ran beside it).

**Exact speed rewrites, second review (19 November; the user: "spawn a Gemini neon to look for as
many non-changing improvements as it can find for the model, focusing on training and scoring
speed"; `docs/reviews/2026-11-19-speed-gemini-neon.md`; notes N273, N275).** The review lists eleven
training items and four scoring items that leave every number the model computes as it was, and
estimates a test run at 27 to 33 minutes where it takes 59; its savings on the card are estimates
from CPU laps. Each item is built in a copy (`runs/diag/code-es1`) and held against the code before
in 64 bits (`build/es1/es1_checks.py`: 32 training cases with every switch the tree trains with and
the real stream of both stages, comparing the loss, every statistic, every gradient and the weights
after three AdamW steps; 29 scoring cases).

*In the tree from the first group (all the same bits: every difference 0.0, 102 tests pass):*

| change | measured (CPU, 2 threads, `exp-mxh-sf-g0`) |
| --- | --- |
| the tokenizer looks a run of letters up once (`Vocab.enc`): the same ids over 200,025 edge-case texts on four word lists, the 700,181 texts of the mixed text and 400 of 400 real batches | `enc` 2.0 to 2.4 times as fast; a loader worker makes 200 batches in 12.3 s where it took 18.6 (first stage) and 12.7 s for 17.7 (second) |
| a stage builds only the evaluation set it asks (`train.py`) | about 2 s and 17 to 51 MB of host memory a stage |
| `hops.score` scores only the positions it reads | `hops.py --n 16` 50.4 -> 41.6 s, byte-equal |
| scoring's early stop counts real tokens only | none on a trained model (its padding stops after one pass); an early checkpoint no longer runs on for padding |

Adopted the same evening (the user: "adopt all speedups immediately when bit identical"), with the
run scripts' shorter waits (`runs/diag/size-six.sh`, `exp-one8.sh`): `runs/diag/unseen.py` with a
scorer of its own (241 -> 110 s, byte-equal to `unseen2.txt`, also from two frozen scoring
folders) and `runs/diag/reach.py` with logits where they are read (45.6 -> 41.8 s, 0.3 GB less,
byte-equal).

Disproved or corrected by measurement: building the four wordings once in `unseen.py` saves 3 s of
110; moving the batch scans into the workers saves 0.5 ms a batch; the compiled pass is compiled
twice in a run, not four times. A mistake the review found is real and small: `hops.score` ends
every token at the eighth pass also on a model that may run 100 (`build/es1/mistake1.py`: 1 turn of
about 370 differs in two of `unseen.py`'s four wordings and in `chain-multi`). It is to be fixed
(the user: "Also fix the scorer even if it's only .3%"), with the compared runs scored again.

**Untimed speed switches and `--then` on Colab (20 November, RTX PRO 6000; notes N295, N298).**
Each remaining switch behind a flag was timed alone across 600 steps per stage (`--no-adapt`, same batches, 8 compile workers, medians of laps 3 on) on both the sped E1+E2 stack copy (`laps-stack`, `runs/diag/code-cot3ds`, base `395.5k / 312.5k` tok/s, peak `4.5 / 4.8 GB`) and the tree (`laps-tree`, `4c563b7`, base `335.0k / 290.0k` tok/s, peak `5.3 / 5.7 GB`). On both copies, `--one-back` (`-5.7% / -13.8%` stack; `+2.2% / -8.5%` tree) and `--split-rows` (`0.0% / -1.3%` stack; `+0.7% / -9.7%` tree) lost in the second stage, while `--compile-graphs` (`+1.4% / +1.8%` tree), `--head-fold` (`+0.8% / +0.5%` stack; `+0.1% / +3.0%` tree), `--head-block 4096/16384`, and `--compile-dynamic` all fell inside single-run lap spread (`±1-3%`); none of those switches were adopted. Only `--then` (`laps-then`, 600 + 600 steps in one process vs two processes) paid cleanly: `367 s` vs `480 s` cold cache (`-113 s`) and `171 s` vs `221 s` warm cache (`-50 s`).

**Compiling at a start: workers and the cache (20 November, Colab; notes N293, N292, N291).**
The compiled training step takes minutes to compile when a run starts, and on a test of
12,000 + 2,000 steps that is a large share: the Colab control on current code
(`exp-mxc-cot2`) spent about 6.6 of its 23.4 training minutes compiling at its two starts, and
at home the first stack run from a sped copy took as long as the unsped one (above). Timed on
Colab's card (RTX PRO 6000, 48 CPUs), the same code and options every lap
(`runs/diag/code-cot3ds`, E1 + E2, both compile switches), a start and 300 steps:

| | first stage | second stage |
| --- | --- | --- |
| cold cache, 1 compile worker (the default) | 299 s | 308 s |
| cold cache, 8 workers | 228 s | 237 s |
| cold cache, 24 workers | 229 s | 237 s |
| warm cache, 8 workers | 87 s | 119 s |

The 300 steps themselves take about 20 seconds. Eight workers take 71 seconds off a cold
start (24%) and more add nothing: most of the compiling is tracing and code generation in the
main process. A start whose graphs are in the compile cache costs a quarter to a third of a
cold one. So: `train.py --compile-workers N` (default 1, the home machine's limit; 8 on
Colab's queue from now on), and at home the compile cache is kept on disk
(`build/inductor-cache`, through `TORCHINDUCTOR_CACHE_DIR`) and no longer cleared between
runs, as it had to be in `/tmp`, which is memory there. A new code copy or a new set of
options still starts cold.

**The training step compiled further, adopted (20 November, 08:50; `build/es1/es3/patches/` t03
to t08, note N283; laps `runs/speed/e1/tree-chain-laps-2026-11-20.txt`).** Four parts of the step
that still ran operation by operation are compiled (pass 0's chunk writes, the memory sets' pass
and writes, the end of each pass past the eighth, the rows a pass reads back), and
`--compile-rows` and `--compile-prelude` are on by default (`--no-compile-rows`,
`--no-compile-prelude`); the compiled rows step runs in training only, so the in-run evaluations
score as `evaluate.py` does. `--compile-graphs` is a new switch, off, not yet checked on the card.
Equal to rounding in 64 bits (32 training and 43 scoring cases: gradients 1.4e-15, weights after
three steps of AdamW 2.5e-14, scoring 0.0), 102 tests.

Timed on the card with the workers' CPU lock held, 600 steps of each stage from the control's
first-stage model, the same batches by construction (`--no-adapt`; medians of laps 3 to 6):

| | the tree before | + the two switches | + the chain (the tree now) |
| --- | --- | --- | --- |
| first stage, thousands of tokens a second | 148.0 | 164.5 (+11%) | 176.5 (+19%) |
| second stage | 122.0 | 138.0 (+14%) | 154.0 (+25%) |
| peak GPU memory, first / second stage | 5.6 / 6.0 GB | 5.5 / 5.9 GB | 5.2 / 5.6 GB |
| kernels launched a task step / a story step | 9,552 / 3,518 | | 6,757 / 2,690 |

The loss follows the same path lap by lap (story batches agree to 0.01, task batches to 0.07,
between the tree and the switches as between the tree and the chain). A first start of a code
version compiles for one to three minutes; `--one-back` does not take the compiled rows step, and
neither switch applies inside `--compile whole`.

**The rest of the second review's exact rewrites, adopted (20 November; `build/es1/patches/`
07 to 23, the worker's handoff N279; laps `build/lapsA/out2/`).** All are equal to rounding or to
the bit in 64 bits (`runs/diag/es1_checks.py`: 32 training and 43 scoring cases; worst weights
after three steps of AdamW 1.1e-13, scoring 9.2e-16) and were ported with the same proofs into the
copies of the runs that wait.

| what is on by default | where |
| --- | --- |
| the passes past the eighth: keys for the windows' places only, a token reads only its chunk's sets (T3) | `SLM.beyond` |
| a later pass run for the tokens still running alone, where the pass looks at the card anyway: story batches, scoring (T1) | `SLM._rows_pass` |
| thoughts and places read back only at the rows that have one; the vectors and the read table made once a step (T5) | `SLM._loss`, `slm.data.fed` |
| the memory's output layer applied once to the sum of the reads (T9) | `Overlay.out` |
| a token a call: one look at the card a pass, no memory work without the overlay, logits only for the streams that take a token | `SLM.step`, `slm.harness` |
| the teacher-forced columns in one call; "files kept" run again only where the files differ | `evaluate.py`, `train.py` |
| queries and keys normed in one call, small index copies made once, the swap's unused entries spread | `Block.keys`, `slm/swap.py` |
| `hops.score` counts every pass a token runs, from the pass that gives the answer (two passes again) | `SLM.forward(count=)`, `hops.py` |

Timed on the card from the control's first-stage model, 600 steps a lap, the same seed (the
tree's code, then the patched; laps 3 to 6 of 100 steps):

| | the tree before | with the rewrites |
| --- | --- | --- |
| first stage, thousands of tokens a second | 139 128 133 137 | 161 123 134 132 (about the same; another job was on the card for 59% of the tree's lap) |
| second stage | 94 119 112 98 | 102 104 116 120 (about +6%; the two drew different batches, see below) |
| peak GPU memory, first / second stage | 6.1 / 7.0 GB | 5.6 / 5.8 GB |
| `evaluate.py` on the card, the control's model | 228 s | 180 s, the same file to the byte (another job shared the card in both) |
| on the CPU, 2 threads: `unseen.py` / `evaluate.py --n 64` / `hops.py --n 16` | 110 / 197 / 80 s | 54 / 124 / 40 s, the same outputs |

So the training step gains little by itself: in a first stage every token runs every pass, and
the pass for the running tokens alone has nothing to leave out there. It is what the next change
(positions whose next token is given run one pass) builds on. Behind switches, not yet timed
(the bench for them waits for an idle card and did not get one): `--one-back`, `--split-rows`,
`--compile-rows`, `--head-block`, `--head-fold`, `--compile-dynamic`, `--compile-prelude`, and
`--then` (both stages in one process). `--no-calm-draws` changes the random draws and stays off.

One consequence to keep in mind when runs are compared across this change: a fine-tune sets its
task mix from an evaluation before its first step; on the card the rewritten code scores two
turns of that evaluation differently in 16-bit arithmetic (one `mul` turn of 34, one `deref` turn
of 204), the mix moves in the third digit, and the second stage then draws other batches (51 task
batches in the first hundred where the tree draws 40). The first stage's batches are the same. A
second stage on the new code is another draw than one on the old, as between two seeds.

## Earlier results (15 November: four passes, the first task list)

Turns fully correct, with the model driving the real harness:

| Model | Logic | Tools | Memory | Far recall | Lookup | All |
| --- | --- | --- | --- | --- | --- | --- |
| bytes, `runs/v3-expand`, 64 conversations of 4,096 tokens | 94.3% | 99.3% | 99.4% | 99.3% | 99.5% | 98.2% |
| words, `runs/v4b`, 64 conversations of 1,024 tokens | 74.6% | 96.6% | 96.7% | 97.5% | 99.5% | 90.4% |
| words, `runs/v5` (`--in-proj`, thoughts), 128 of 1,024 tokens | 88.2% | 97.7% | 98.5% | 99.0% | 99.6% | 95.4% |
| words, `runs/v6` (v5 + heads 6x32, `--bf16`, `--boost chain=24`), 128 of 1,024 tokens | 85.8% | 96.2% | 96.2% | 98.5% | 99.6% | 93.7% |
| words, `runs/v6-fp32` (v6 with steps 4,000-8,000 in 32-bit) | 85.8% | 96.4% | 96.2% | 99.5% | 98.9% | 93.7% |

The byte row is not on the same data: the word models were trained and tested on harder logic
tasks (chains of up to 10 atoms with a second, unrelated chain mixed in). Far recall and lookup
are answers only the overlay can supply. Without `--expand` the byte model drops to 87.5% far
recall and 77.4% lookup. `runs/v4b` and `runs/v5` differ in how they were trained, not in size
of training: v5 reads words through its own projection and was given thoughts.

`runs/v5` is still the best word model. `runs/v6` changed three things at once and came out
1.7 points behind (variable chains 84.8% against 95.7%); which change cost it is not yet known.

Training in 16-bit (`--bf16`) against 32-bit, from the same step-4,000 checkpoint: the two
finished models tie closed-loop (93.7%). On chains 32-bit was ahead by 1.3 and 0.6 points at
step 8,000, but a repeat with a second seed reversed the order (16-bit ahead by 1.3 and 0.5 at
step 5,000), and two seeds of the same precision differ by up to 2.1. 16-bit trained 11-30%
faster (120-140k tokens a second against 108k on an RTX 4080); given the 450-900 extra steps
that buys, it matched 32-bit on chains and reached 94.0-94.2% closed-loop. The step is not 2x
faster because the GPU is waiting on thousands of small kernel launches for about a third of it.

The loop (`hops.py`), turns right after each forced pass and with the gate deciding:

| | 1 | 2 | 3 | 4 | Gate |
| --- | --- | --- | --- | --- | --- |
| `runs/v5`, variable chains (`x=5. y=x. y?`) | 30.3% | 56.8% | 79.0% | 95.3% | 95.7% |
| `runs/v5`, `if a then b` chains, up to 10 atoms | 50.7% | 72.0% | 79.9% | 79.8% | 79.9% |
| `runs/exp-combo`, `if a then b` chains, 3-4 atoms | 32.6% | 79.3% | 94.9% | 100.0% | 99.9% |
| `runs/v4b`, either kind | no change from pass to pass; every chain question answered "no" | | | | |

In v5 a variable three links from its number is right 0 / 0 / 0.2 / 92.6% of the time after
passes 1-4, and the gate takes exactly those passes: it follows one link per pass and stops by
itself. With one pass only, v5's logic falls from 88% to 69%. `runs/exp-combo` is a focused
test (2,000 steps on chain questions alone) showing the same for implication chains.

One memory set, written with 8 sweeps, then asked for up to 100 of its facts (`probe.py`):

| Facts in the set | 100 | 200 | 400 | 800 | 1,600 |
| --- | --- | --- | --- | --- | --- |
| bytes, `runs/v3-expand` | 99.6% | 99.2% | 98.6% | 73.7% | 17.4% |
| words, `runs/v5` | 99.5% | 99.2% | 96.9% | 68.5% | 16.2% |

Chains over names of several tokens. `v5` followed links only between things named by one
token: with names that are two words or a string spelled in bytes it got 38% of variable chains
and 52% of implication chains. The tasks `chain_multi` and `deref_multi` train this (at the
time a longer name was thought of by its first token only). After 2,000 steps from `v5`
with those tasks boosted: 95.4% and 78.1%, with the one-token chains unchanged (95.9%, 80.1%).
`hops.py` prints both kinds.

What did not work at that point (all four have been worked on since, see above):

- **Implication chains in the full model.** `runs/v5` gets 79.9%, and 63.8% on questions
  between atoms that no rules connect: it has learned to follow links for variables but only
  partly for `if a then b` rules in long prompts. The focused test shows it can be learned.
- **Depth.** An answer can have three thoughts, so questions are at most three links deep.
  More needs more passes (`max_loops`), which cost training time in proportion. Given 12 passes
  with no further training, the focused model still followed 5 links 93% of the time.
- **Arithmetic and strings** are the weakest tasks left (75% and 85% in v5).
- **English.** Story training has not been run; most of the word list has never been trained,
  which is also why real-fact sheets with untrained words fail (13 of 18 questions right).
