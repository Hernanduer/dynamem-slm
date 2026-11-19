# Vocabulary as swappable sets: Gemini Neon (XHigh), 19 November 2026

Asked for by the user on 19 November ("Call up Gemini to get its ideas on how to organize this information and have a
model that can use words like "exceptional" and "incorporate" without specifically learning them", D106) and run by the
main session with `agy --model gemini-4-neon-xhigh --mode plan --sandbox` on the brief
`2026-11-19-vocabulary-sets-brief.md`, read-only, from 11:29 to 11:43 local. The text below is Gemini's, unchanged but for
links made relative. Its measurements are its own until reproduced here; its design is a list of ideas to weigh, build
and test, not a plan. What was checked, built and measured from each item is in the project records (the notes tagged
`vocab`) and in `docs/RESULTS.md`.

---

# Vocabulary as Swappable Sets — Review & Design

## 1. Recommended Design, End to End

### What "the idea of a word" is
CPU probes on `runs/exp-mxh-dn-g0/vocab.pt` and `runs/exp-mxh-dh-g0/vocab.pt` expose a sharp structural conflict in the current single unfactored 64-D word vector (`SLM.vocab`):

- **Semantics already live in a low-rank manifold**: the 4,096 × 64 table has effective rank `54.4/64`, top-48 PCA retains `89.1%` of variance with clean semantic neighborhoods (`amazing -> incredible, wonderful, exciting`; `add -> append, attach, put`; `kitchen -> bathroom, bedroom, oven`), and linear morphological offsets already work (`-ing` 11/12 top-1, `-s(n)` 10/12, `-s(v)` 7/10, `-ed` 7/12).
- **But meaning and lexical identity fight each other in one dot product**: when pairs of unseen words (`exceptional`/`marvelous`, `sandra`/`felicia`, `gazebo`/`pergola`) are injected into `exp-mxh-dn-g0` with norm-matched mixes $\alpha \cdot s_{\text{synonym}} + \sqrt{1-\alpha^2} \cdot u_{\text{orth}}$, semantic comprehension rises monotonically with $\alpha$ (sentiment log-prob gap `exceptional` vs `abysmal`: `-0.79` at $\alpha=0$, `+0.25` at $\alpha=0.5$, `+2.06` at $\alpha=1.0$; native transitive verb syntax for `incorporate` only near $\alpha=1.0$), while exact writing collapses at high $\alpha$ (`11/14` at $\alpha=0.5$ -> `5/14` at $\alpha=0.95$: `Sandra -> Mary`, `marvelous -> amazing`, `vermilion -> blue`).
- **Missing output bias causes anisotropy and rare-word suppression**: with no output bias, the table spends a strong shared direction on frequency (`|mu_rare| = 1.075`, rare pairwise cosine `0.563`, held-out words in `dh` pushed further along it: `1.159` vs `0.865`), causing rare/unseen words to lose to trained task words (N253).

**Therefore, every word's representation is factored into three clean pieces (`dw = 80 = 48 + 32`):**

1. **Concept vector $s_w \in S^{47}$ ("the idea of the word")**: a unit-normed 48-D vector encoding pure meaning, part of speech, and usage — stripped of frequency bias and lexical identity. For the ~4,096 permanent **core** words, $s_w$ is learned in `vocab.pt`. For **swappable set** words, $s_w$ is composed once by the model itself from a short core-word definition (`SLM.encode_defs`), or synthesized via `s_lemma + delta_affix` for regular inflections, and stored on disk.
2. **Identity vector $u_w \in S^{31}$ ("this exact word, not a near word")**: a **frozen, deterministic** unit vector derived from `blake2b(word.encode())`. It takes **0 bytes on disk**, is **invariant across sets, sessions, and slot IDs** (so `dM` overlays and `<load>` memory sets remain valid after swap-out and reload at a different slot), and makes morphological siblings (`bounce` vs `bounced`) and near-synonyms (`exceptional` vs `marvelous`) strictly orthogonal in identity space (max spurious cosine over 4,096 words: `0.591`; within a 200-word semantic class: `0.461`).
3. **Scalar output prior $b_w \in \mathbb{R}$**: per-word learned log-prior for core words (stored as memory in `vocab.pt`, not base weights); swapped-in set words receive a single learned `set_bias` scalar (keeping 500 loaded domain words from randomly polluting fairy tales).

### Storage, indexing, and live swapping
- **On disk (`vsets/`, tied to a checkpoint via `model_sig`)**: `index.sqlite` (spelling B-tree, lemma index, many-to-many set membership), `vectors.bin` (mmap'd `float16` array `(N_words, 48)`: **9.6 MB for 100,000 words**), `centroids.bin` (`float32` `(N_sets, 48)`: ~76 KB for 400 sets in RAM), and optional editable `sets/<name>.txt` definition sheets. Sets are small, cohesive packs of **128–512 words** (domain sets from Wiktionary/WordNet topics + spherical k-means clusters for the rest + user `/vingest` sets).
- **Live conversation (`ActiveVocab`)**: IDs `0..271` are bytes/protocol (ID `271`, currently spare in [slm/tok.py](../../slm/tok.py#L9-L10), becomes `<vload>`). IDs `272..4367` are permanent core words. IDs `4368..6415` (`N_cap = 2,048` dynamic slots) hold active set words.
- **When a prompt or `<read>` file holds an inactive word**: **before** encoding, the harness scans `[A-Za-z]+` runs against `index.sqlite` (~20 µs). On a hit, it activates that word (and its 2–5 word lemma family) into free/evicted dynamic slots so `"exceptional"` and `"incorporate"` arrive as **single tokens**, never byte-spelled. Unknown non-dictionary strings (`a.txt`, `ehgz`) fall back to regular-affix synthesis if a known stem matches, else stay bytes (preserving all file/string tasks).
- **Swapping in and out safely**:
  - **In**: (1) automatic word activation on prompt/`<res>` tokenization; (2) automatic co-loading of non-core words listed in a memory set's `.pt` header on `<load>NAME`; (3) explicit model call `<vload>NAME<end>` (or user `/vload`) for sets whose words were *not* in the prompt; (4) optional coarse-to-fine `[z_sem | z_id]` disk search (<0.5 ms) when `dM` recalls an evicted word.
  - **Out**: LRU eviction of sets/words with one hard invariant — **any slot whose `last_seen_pos >= state["pos"] - 2 * chunk` (inside the 256-token KV/copy window) is pinned**. Because a 256-token window holds at most 256 distinct words (`<< 2,048`), eviction can never corrupt the KV cache or copy head, and because `dM` stores vectors `[s_w | u_w]` rather than slot IDs, evicted words survive in `dM` and work identically when reloaded at a new slot.

### Reading, reasoning, writing, and what base weights must learn
- **Reading**: `active_vecs[tok] @ word_in.T` passes uncorrupted 48-D meaning $s_w$ plus 32-D identity $u_w$ into the prelude.
- **Writing (three complementary paths)**:
  1. **In-window exact writing (prompt, file, thought)**: a **Pointer-Copy Head** reusing existing `spots` keys computes a pointer-generator mixture $P(v) = \alpha_{\text{null}} P_{\text{vocab}}(v) + \sum_{j: x_j=v} \alpha_j$. Any word in the 256-token window — even a brand-new word whose synonym sits in core — is copied verbatim without fighting `set_bias` or core synonyms.
  2. **Far-memory / overlay writing (`recall/far`, `<load>`)**: `dM` (`dv = 64`) carries `[s_w | u_w]`; the output factor `z_id · u_w` matches the exact word's orthogonal hash, beating near-synonyms outside the 256-token window.
  3. **Open / semantic writing**: `z_sem · s_w + b_w` lets loaded set words compete naturally when their concept fits.
- **What base weights learn**: (a) exact window copying via the copy head, (b) a linear pass-through for arbitrary $u_w$ across attention and `dM`, (c) semantic reasoning directly over unit-sphere $s_w$, and (d) `encode_defs` mapping short core-word definitions onto $S^{47}$ — taught by **virtual word swapping** every training batch (fresh random $u_w$ + live composed $s_w$, while core near-synonyms remain active as distractors).

---

## 2. Where the Vector of a New Word Comes From

| Source | External model? | Base weights / Runtime cost | Requirements | Expected quality | How to measure here |
| --- | --- | --- | --- | --- | --- |
| **1. Model-composed from human dictionary definition (`SLM.encode_defs`)** *(Recommended primary)* | **No** (human-made Open English WordNet 2024 + Simple/English Wiktionary) | `+8,064` weights (`def_proj: 168->48`). ~5–8% training slowdown; ~0.3 ms/word on CPU (~30 s for 100k words once). | Offline script flattening OEWN/Wiktionary glosses into ≤24 core words + POS tag (1-hop recursive expansion; headword masked). | **Best**: handles word order, negation (`"not big"`), degree (`"very good"`), and nuances (`"exceptional"` = rare + unusually good, not identical to `"amazing"`). Lives natively in the model's 48-D geometry. | (a) Top-10 retrieval of held-out core words' true `s_core` from their definitions; (b) `word_sense` zero-shot accuracy on 500 unseen words; (c) bpc delta on held-out sentences vs Source 2. |
| **2. Synonym / hypernym + POS centroid** *(Recommended baseline & zero-shot fallback)* | **No** (OEWN / Wiktionary) | `0` base weights. <2 s CPU for 100k words. | POS prototypes $\mu_{\text{POS}}$ from core words + core synonyms/hypernyms from OEWN. | **Solid floor** for nouns/names/simple adjectives (`sandra -> name`, `gazebo -> house/garden`); fails negation, degree, and compositional verbs (`incorporate` vs `remove`). | Exact same `word_sense` and unseen-sentence bpc probe as Source 1 — Source 1 must beat this baseline by ≥5 pts / ≥0.02 bpc to earn its 8,064 weights. |
| **3. Morphological affix offset (`s_lemma + delta_affix`)** *(Recommended for inflections)* | **No** (derived from `vocab.pt` itself) | `0` base weights. Microseconds per word. | Mean offset $\delta_a = \text{mean}(s_{\text{inflected}} - s_{\text{stem}})$ over core pairs for `-s`, `-ed`, `-ing`, `-er`, `-est`, `-ly`, `un-`; plus fresh `hash_id(surface_form)`. | **High for regular inflections**: already measured on `exp-mxh-dn-g0/vocab.pt` at top-1 / top-5: `-ing` **11/12 / 12/12**, `-s(n)` **10/12 / 10/12**, `-s(v)` **7/10 / 9/10**, `-ed` **7/12 / 10/12**, `-ly` **3/10 / 7/10**. Cuts dictionary definitions needed by 3–4× and fixes N259 (`journeyed`, `travelled`, `visits`, `contains`). | Leave-one-out cosine + top-5 retrieval on core inflected pairs, plus unseen-sentence bpc on 200 inflected OOVs. |
| **4. In-context cloze / example sentences** *(Recommended fallback for undefined words)* | **No** (the model itself) | `0` base weights. 1 forward pass per 1–3 example sentences. | 1–3 sentences containing the unknown word (or inline `"X means ..."` -> Source 1). Take mean `F.normalize(h @ W_sem)` right before the word (after `<cap>` for proper names). | **Coarse POS + domain** (probe on `exp-mxh-dn-g0`: `"It was a very"` -> `special, important, happy, good`; `"She wanted to"` -> `find, explore, make, build`). Good enough for unknown names/nouns when paired with Copy Head + `hash_id`; too vague for exact nuanced semantics from 1 sentence. | Measure `word_sense` and bpc when initializing the 500 unseen words from 1 vs 3 real corpus sentences instead of definitions. |
| **5. Pretrained embeddings (FastText/GloVe) or LLM-written definitions** *(Not recommended)* | **YES — requires user's explicit decision** (uses vectors or text made by another model, outside "trained from scratch"). | `0` base weights (Procrustes map `300->48` offline). | External 300-D vectors + alignment matrix on core words, or LLM-generated glosses. | FastText captures broad distributional similarity, but a linear map blurs `SLM`'s task-specific geometry (names/colors/things/verbs) and introduces an external-model dependency we do not need given OEWN + `encode_defs`. | If ever approved, compare Procrustes-aligned FastText directly against Source 1 on the same 500-word `word_sense` and bpc probe. |

**Recommendation**: Use **Source 1 (`encode_defs` on OEWN/Wiktionary) + Source 3 (morphological offsets for inflections)** as the primary pipeline, **Source 2 (POS/synonym centroid)** as the zero-weight control to beat in Experiment 2 (and for proper-name lists with no gloss), and **Source 4** only for undefined user neologisms. Do **not** use Source 5.

---

## 3. The Harness Work

### Design choice: who loads vocabulary sets?
**Both — cleanly split by direction:**
- **Automatic harness loading (input side & memory-set coupling)**: whenever a prompt or `<res>` tool output contains a word not in core/active, the harness activates it from `index.sqlite` *before* tokenization (zero model turns, zero byte-spelling derailment). Whenever `<load>NAME` loads a memory set, the harness co-loads any non-core words recorded in that `.pt` file's header.
- **Model-initiated `<vload>NAME<end>` (output/expressive side)**: uses the spare protocol ID `271` (`+0` base weights) so the model can pull in a domain/register set (e.g. `formal`, `science`, `cooking`) whose words did *not* appear in the prompt. Automatic prompt-centroid prefetch is optional (tested and kill-gated in Experiment 3 because extra unrequested words in softmax can nudge story bpc).

### On-disk format (`vsets/`, paired with a checkpoint)
```
vsets/
  manifest.json    # {"version":1, "sem_dim":48, "id_dim":32, "model_sig":"<sha256[:16]>", "n_words":..., "n_sets":...}
  index.sqlite     # WAL read-only at runtime
  vectors.bin      # mmap float16 (N_words, 48): 9.6 MB per 100k words
  centroids.bin    # float32 (N_sets, 48): L2-normed set means (~76 KB for 400 sets, kept in RAM)
  morph.pt         # {"-s": (48,), "-ed": (48,), "-ing": (48,), "-er": (48,), "-est": (48,), "-ly": (48,)}
  sets/<name>.txt  # optional human-readable source: `word\tpos\tdefinition`
```
SQLite schema (exact spelling O(log N) ~20 µs, lemma expansion, many-to-many set lookup):
```sql
CREATE TABLE words (
  word TEXT PRIMARY KEY, vec_row INTEGER NOT NULL, lemma TEXT NOT NULL,
  pos TEXT NOT NULL, prior REAL NOT NULL DEFAULT 0.0, def_text TEXT NOT NULL
);
CREATE INDEX idx_lemma ON words(lemma);
CREATE TABLE sets (set_id INTEGER PRIMARY KEY, name TEXT UNIQUE NOT NULL, description TEXT NOT NULL, n_words INTEGER NOT NULL);
CREATE TABLE set_words (set_id INTEGER NOT NULL, word TEXT NOT NULL, PRIMARY KEY (set_id, word));
CREATE INDEX idx_word_sets ON set_words(word);
```
Vector indexing needs **zero external libraries**: Level 1 scans `centroids.bin` (`(400, 48) @ q`, ~0.01 ms CPU); Level 2 scans `vectors.bin` rows of the top-8 sets (~2,000 × 48, ~0.05 ms CPU; even all 100,000 × 48 brute-force is ~1.5 ms on 2 CPU threads). For `dM` recall of an evicted word ("tip-of-the-tongue" fallback), coarse Level-1/2 search on `z_sem` returns top-128 candidates (~0.2 ms), recomputes `hash_id(w)` only for those 128 (~0.3 ms), and re-ranks by `z_sem · s_w + z_id · u_w`.

### Concrete file-by-file changes
- **`slm/vocab_store.py` (new)**:
  - `hash_id(word: str, dim: int = 32) -> torch.Tensor`: deterministic unit vector from `hashlib.blake2b(b"slm-id-v1:" + word.encode("ascii"), digest_size=64)` unpacked to `int16` -> float32 -> L2-normalized.
  - `VocabStore(root)`: opens `index.sqlite`, mmaps `vectors.bin` via `np.memmap`, loads `centroids.bin` and `morph.pt`, verifies `model_sig`. Methods: `lookup_word(w)`, `lookup_lemma(lemma)` (returns up to 6 inflections), `get_set(name)`, `search_sets(q_sem, k=4)`, `search_words(q_sem, k=32, set_ids=None)`, `recall_by_vec(z_sem, z_id, k=128)`, `ingest_set(model, name, entries)` (runs `model.encode_defs`, appends rows to `vectors.bin`, writes centroid + SQLite rows), `synth_morph(word, core_vocab, core_sem)` (checks regular suffix rules against core + store).
- **[slm/tok.py](../../slm/tok.py)**:
  - Lines 9–17: add `VLOAD = 271` (using the spare ID before `VOCAB = 272`), `SPECIAL[VLOAD] = "<vload>"`, `OPS = (READ, WRITE, APPEND, LS, LOAD, VLOAD)`.
  - Add `ActiveVocab(Vocab)`: wraps permanent core (`0..N_core-1`) + fixed-capacity dynamic ring (`N_cap = 2048` slots, IDs `VOCAB + N_core .. VOCAB + N_core + N_cap - 1`). Maintains `slot_word`, `slot_set`, `slot_last_pos`, preallocated `vecs (VOCAB + N_core + N_cap, dw)`, `bias (VOCAB + N_core + N_cap,)`, and `live (bool,)`. Methods: `prepare(text, store, pos)` (scans `[A-Za-z]+`, activates missing disk/morph words + small lemma families before `enc()`), `activate_word(w, s_w, prior, set_name, pos)`, `activate_set(name, store, pos)`, `evict_unpinned(need, min_pos)` (never evicts `slot_last_pos >= pos - 2 * chunk`; evicts LRU sets first, then LRU single words), `touch(tok_ids, pos)`, `snapshot()` / `restore()`.
- **[slm/harness.py](../../slm/harness.py)**:
  - `pack_set(dM, words=())` / `unpack_set(packed)` (L133–L148): add optional `"words": list(words)` to the saved dict (backward-compatible with existing `.pt` sets).
  - `ingest(model, text, sweeps=8, store=None)` (L176–L186): if `store` given, `ActiveVocab.prepare(text)` before encoding and return `(dM, non_core_words)`.
  - `load_vset(vstore, active, args, pos)` (new, beside `load_set` L121): validates `is_text`, decodes `name`, loads set into `active`, returns `(ok, "ok"|"no set"|"bad args")`.
  - `Stream` (L189–L238): accept optional `vstore=None`, `active=None`; call `active.prepare(prompt, vstore, pos)` inside `user()` and `active.prepare(text, vstore, pos)` before queuing `<res>TEXT<end>`; dispatch `op == VLOAD` to `load_vset`; on `op == LOAD`, co-activate the memory set's `"words"` header before appending `dM` to `pending`.
  - `run()` (L241–L286): update `ban` mask to allow `VLOAD` (`t > VLOAD`) and mask inactive dynamic slots (`~live_mask`); call `active.touch(toks, state["pos"])` each step; pass `active` table into `model.step()`; for batched multi-stream `evaluate.closed_loop`, build the union dynamic slice `(V_union, dw)` and per-stream `-inf` mask.
- **[chat.py](../../chat.py)**: add `--vsets` flag, `/vsets`, `/vload NAME`, `/vingest NAME FILE`, `/define WORD DEF` (composes immediately via `model.encode_defs` and activates), and include `active.snapshot()` in `/save` and `/load`.

### Fast scoring and decoding over a changing vocabulary
Replace `SLM.step`'s cached `(V, 168)` full-width table ([slm/model.py](../../slm/model.py#L858-L881), [L1781](../../slm/model.py#L1781)) with **factorized evaluation**:
- **Input (1 token/stream)**: `F.linear(active.vecs[tok], self.word_in.weight)` — `(B, 80) @ (80, 168)` = 13K FLOPs for `B=1` (~5 µs CPU). **Zero projection cache to invalidate on swap!**
- **Output (1 token/stream)**: `z = F.linear(self.norm(x), self.word.weight.T)` (`(B, 80)`), then `logits = F.linear(z, active.vecs[:V_live]) + active.bias[:V_live]`. At `V_live = 6,416`, that is `80 × 6,416 = 513K` FLOPs — **2.1× fewer FLOPs than today's `168 × 6,416 = 1.08M` FLOPs**, and swapping a word in or out is a single 80-float row copy (<2 µs).

---

## 4. The Model and Training Work

### Concrete changes in [slm/model.py](../../slm/model.py) (and exact base-weight costs)
Starting from `train.BASE` (**1,004,127** base weights):

1. **M1 — Split-Subspace Word Table & Output Prior (`+9,729` base weights)**:
   - Add `Config.id_dim: int = 0` (new recipe sets `dw = 80, id_dim = 32`, so `sem_dim = 48`). Old checkpoints default `id_dim = 0` and load unchanged.
   - `self.emb`: `(272, 80)` (`+4,352`); `self.word`, `self.word_in`: `(168, 80)` (`+2,688` each).
   - `self.vocab`: `(N_core, 48)` (memory, excluded from `n_params()`); `self.register_buffer("word_ids", ...)` `(N_core, 32)` populated from `hash_id(w)` on init/load; `self.core_bias = nn.Parameter(torch.zeros(c.words))` (memory, saved in `vocab.pt`, excluded from `n_params()`); `self.set_bias = nn.Parameter(torch.tensor(-3.5))` (`+1` base weight).
   - `SLM.vectors(extra=None)`: returns `cat([self.emb.weight, cat([F.normalize(self.vocab, dim=-1, eps=1e-6), self.word_ids], -1), extra])`, and `SLM.biases(extra_bias=None)` returns `cat([zeros(272), self.core_bias, extra_bias])`.
   - `_Head`: add `bias` `(V,)` to `logits` in [L369](../../slm/model.py#L369) and accumulate `gb += wide(g * cb).sum(0)` inside the block loop.

2. **M2 — Pointer-Copy Head (`+5,441` base weights)**:
   - Add `Config.copy_head: bool = False`. Reuses existing `keys = self.spots(place)` (already computed and cached in `st["spot"]` with `ahead=True` — **0 extra KV/key weights, 0 extra cache**).
   - New params: `self.copy_q = nn.Linear(c.d, c.point, bias=False)` (`5,376`), `self.copy_none = nn.Parameter(...)` (`32`), `self.copy_gain = nn.Parameter(torch.ones(c.point))` (`32`), `self.copy_scale = nn.Parameter(torch.tensor(math.log(4.0)))` (`1`).
   - Window token IDs: in `SLM.step`, keep `st["win_ids"]` `(B, 2C)` int32 via `kept("win_ids", tok[:, None, None])` and slide it with `st["spot"]` at [L1774](../../slm/model.py#L1774) (`forward == step` stays exact). Mask positions whose token ID is in `HARNESS_ONLY` (or `> t`) to `-inf` before softmax.
   - `copy_dist(h, keys, win_ids, b, t)`: scores `sharp_copy(h)` against `keyed_norm(mine)` + `keyed_norm(copy_none)` -> softmax `alpha` `(K, 2C + 1)` split into `alpha_pos` `(K, 2C)` and `alpha_null` `(K, 1)`.
   - **Exact closed-form loss inside `_Head` with ZERO `(block, V)` scatter**:
     For each row in a block with target `tb`:
     - `p_y = (l.gather(1, tb) - lse).exp()`, `c_y = (alpha_pos * (win_ids == tb)).sum(-1, keepdim=True)`
     - `p_tot = alpha_null * p_y + c_y`, `nll = -torch.log(p_tot.clamp(min=1e-12))`
     - Logit gradient: `g_l = (alpha_null * p_y / p_tot) * (softmax(l) - onehot(tb))`
     - Copy-score gradient: `g_s_pos = alpha_pos * (1 - (win_ids == tb) / p_tot)`, `g_s_null = alpha_null * (1 - p_y / p_tot)` (verified sum-to-zero; compiles cleanly in `_soft_copy`; `ce` against `yb` uses exact `nll` so halt targets remain exact).
   - At inference (`SLM.step` & `reread` slot 0): `probs = alpha_null * softmax(logits)` then `probs.scatter_add_(1, win_ids, alpha_pos)` over the `(B, V_live)` step logits, returning `probs.clamp(min=1e-12).log()`.

3. **M3 — Self-Ingestion Definition Encoder (`+8,064` base weights)**:
   - Add `Config.def_enc: bool = False`, `self.def_proj = nn.Linear(c.d, c.sem_dim, bias=False)` (`8,064`).
   - `SLM.encode_defs(def_idx, def_end)`: runs `self._open(def_idx)` (2 prelude blocks) + 1 pass of `self.loop` with `self.passes[0]` (4 blocks total, same depth as `SLM.write_set`), gathers `self.norm(y)[arange(M), def_end]`, returns `F.normalize(self.def_proj(h), dim=-1, eps=1e-6)`.

4. **M4 — Dynamic Active Table Interface (`+0` base weights)**:
   - Pass optional `extra_vecs`, `extra_bias` into `SLM.forward`, `SLM.step`, `SLM.loss`; switch `SLM.step` input/output to the factorized 80-D path above.

**Total base weights**: `1,004,127 + 9,729 + 5,441 + 8,064` = **1,027,361** (+2.3%; trimming `--mlp` from `408` to `392` brings it to **1,005,857** if preferred).

### Training data that teaches the PROCEDURE (the vocabulary analogue of random libraries)
1. **Per-batch Virtual Word Swapping (`slm/data.py`, `train.py`)**: in every batch (tasks AND stories), pick `M = 32..64` non-STOP content words present in the batch that have definitions in `data/dict/oewn_defs.tsv`. Assign them ephemeral active IDs `VOCAB + N_core .. VOCAB + N_core + M - 1` and rewrite their occurrences in `idx`, `thoughts`, and `sheets` to those ephemeral IDs. Compute each ephemeral word's vector live **with gradients**:
   - 50% `encode_defs(def(w))` (headword stripped from definition),
   - 25% `norm(s_lemma + delta_affix)` (when inflected, else `encode_defs`),
   - 25% hypernym/POS prototype + spherical jitter (`cos ≈ 0.85`),
   - **and always attach a FRESH random unit $u_w \in S^{31}$ drawn anew for this batch**, while **leaving the original core word and its near-synonyms active in `0..N_core-1` as hard distractors!**
   - Add auxiliary anchor loss `0.1 * (1 - cos(encode_defs(def(w)), s_core[w].detach())).mean()` on 32 sampled core words/step so `encode_defs` locks onto $S^{47}$ quickly in 12k steps without distorting `s_core`.
2. **Two new tasks in [slm/tasks.py](../../slm/tasks.py)**:
   - `t_word_sense` (weight `4`): prompts use a virtual word whose definition is *not* in the prompt (only in its composed `s_w`) and ask a semantic property/antonym/category question that requires reading `s_w`, or choosing the matching virtual word by meaning.
   - `t_vload` (weight `6`): `World` builds 2–4 random named vocabulary sets (`set_name -> {word: def}`); turns ask for a word from a named set, triggering `<vload>NAME<end>`, with `vload`, `vload/again`, and `vload/miss` exactly mirroring `t_lookup`. Also let 25% of `t_lookup` fact sheets store a virtual word as value so `dM` + `<load>` co-loading is exercised end to end.

### Example training conversations (wire format of `python -m slm.tasks --n 3 --words slm/words.txt`, with chains of thought)
*(Below, `@w0`, `@w1`, ... denote ephemeral active slots whose `[s_w | u_w]` are composed live from their `(vdef)` lines; core near-synonyms remain active as distractors.)*

```text
=== conversation 0 (virtual word reading, reasoning, copy-writing, and overlay recall)
(vdef @w0=exceptional) 'adj : unusually good , very rare and special'
(vdef @w1=marvelous)   'adj : very good and wonderful'
(vdef @w2=gazebo)      'noun : small open house in a garden or park'
(vdef @w3=sandra)      'name : female person name'
(entry @w3)            '@w3 job is @w0\n@w3 place is @w2'

[word_sense] '<user>Tom got an @w0 gift. Is the gift good or bad?<asst>good<eot>'
  # thought before 'good': pass 0 says '@w0' | points at '@w0' in prompt -> reads s_@w0 -> 'good'

[if] '<user>if 64 > 29 say @w0 else say @w1<asst>@w0<eot>'
  # thought before '@w0': pass 0..1 digit diff ('>', 'yes') | pass 2 copies '@w0' via Copy Head (beats @w1 and 'amazing')

[where] '<user>The lamp is under the @w2. The cat is on the bed. where is the lamp?<asst>under the @w2<eot>'
  # thought before 'under': pass 0 says 'lamp' | points at 'lamp' -> 'under', 'the', then Copy Head copies '@w2' verbatim

[lookup] '<user>what is @w3 job?<asst><load>@w3<end><res>ok<end>@w0<eot>'
  # <load>@w3 adds dM AND activates @w0/@w2 from header; answer '@w0' recalled >256 tokens from dM via z_id . u_@w0
```

```text
=== conversation 1 (explicit vocabulary set loading: vload, vload/again, vload/miss)
(vset craft)   '@w0=incorporate: verb : add or include as part of a whole'
               '@w1=discard:     verb : throw away or remove something'
(vset weather) '@w2=tempest:     noun : a very strong and wild storm'

[vload] '<user>using set craft, which word means to add as part of a whole?<asst><vload>craft<end><res>ok<end>@w0<eot>'
  # <vload>craft activates @w0, @w1; model matches meaning via s_@w0 and emits @w0 via z_sem . s_@w0

[vload/again] '<user>from craft, which word means to throw away?<asst>@w1<eot>'
  # craft is already active; no second <vload> call

[vload/miss] '<user>using set music, which word means a loud sound?<asst><vload>music<end><err>no set<end>unknown<eot>'
```

```text
=== conversation 2 (semantic choice + multi-hop chain with swapped words and near-synonyms in prompt)
(vdef @w0=abysmal)     'adj : very bad and terrible'
(vdef @w1=incorporate) 'verb : add or join together as one part'
(vdef @w2=pergola)     'noun : wooden frame over a garden path'

[chain_and] '<user>if @w0 and @w1 then @w2. @w0 is true. @w1 is true. is @w2 true?<asst>yes<eot>'
  # thought before 'yes': pass 0 says '@w1' | points at '@w1' in rule; pass 1 says '@w2' | points at '@w2' -> 'yes'

[word_sense] '<user>Which word fits "very bad": @w0 or great?<asst>@w0<eot>'
  # thought before '@w0': pass 0 reads s_@w0 vs s_great, points at '@w0' -> Copy Head writes '@w0' (not 'bad' or 'terrible')

[remember] '<user>remember ben favorite is @w1<asst>ok<eot>'
... (300 tokens of other turns; @w1 leaves the 256-token window) ...
[recall/far] '<user>what is ben favorite again?<asst>@w1<eot>'
  # @w1 recalled from dM alone via u_@w1; never collapses to core 'add' or 'join'
```

---

## 5. The First Three Experiments (12,000 + 2,000 Steps Each)

### Experiment 1: Split-Subspace (`48 sem + 32 id` + bias) + Pointer-Copy Head + Virtual Identity Swap
- **Change**: M1 (`dw=80, id_dim=32`, L2-normed `s_w`, `core_bias` + `set_bias`) + M2 (Pointer-Copy Head in `SLM` and `_Head`) + Virtual Identity Swap on 15% of batch content words (jittered `s_w` `cos ≈ 0.85` + fresh random `u_w`, core word kept as distractor). **1,019,297** base weights. Zero external dictionary needed.
- **Probe (`runs/diag/vocab_swap_probe.py`)**: 256 unseen English words organized as **128 synonym pairs sharing the exact same core `s_w`** (e.g. `s_exceptional = s_marvelous = s_amazing`, `s_sandra = s_felicia = s_mary`), differing *only* in `hash_id(w)`, injected with zero gradient steps. Measure over 128 conversations of 1,024 tokens:
  1. **In-window exact writing** (`who`, `where`, `if`, `var_if`, `gives`, `order`, `either`, `cond`), each turn containing *both* siblings of a pair: exact match on the target unseen word (sibling or core synonym = wrong).
  2. **Far-memory / overlay exact writing** (`recall/far`, `lookup` >256 tokens back, value is one of the 256 unseen words): exact match on the unseen word.
  3. **Zero-shot semantic transfer**: sentiment log-prob gap on 64 unseen pos/neg adjective pairs (`exceptional`/`abysmal`) and verb syntax (`incorporate` + object) vs core anchors.
- **Drop criterion**: drop Split-Subspace `u_w` if `recall/far` + `lookup` exact match on paired unseen words `< 75%`; drop Copy Head if in-window paired exact match `< 90%`, or if `code-t1` test sets drop `> 2.0` points below `exp-mxh-dn-g0` (`96.4%`), or if training throughput drops `> 15%`.
- **Could cost elsewhere**: `+15,170` base weights; ~5–10% slower first-stage training from wider `_Head` (`64->80`) and copy attention; risk of Copy Head short-circuiting multi-hop chains (`chain_and`, `either`) or `48`-D normed `s_w` nudging story bpc above `0.736`.

### Experiment 2: Self-Ingestion `encode_defs` (OEWN/Wiktionary) + Morphological Offsets + `t_word_sense`
- **Change**: on top of Experiment 1, add M3 (`def_proj: 168->48`, `SLM.encode_defs`, **1,027,361** base weights), build `data/dict/oewn_defs.tsv` from human-made Open English WordNet + Wiktionary (holding out 500 real unseen words including `exceptional`, `incorporate`, `abysmal`, `gazebo`, `sandra`), switch Virtual Word Swapping to live `encode_defs` + `0.1` cosine anchor + 25% morphological offset synthesis, and add `t_word_sense` (weight 4).
- **Probe (`runs/diag/def_compose_probe.py`)**: compose the 500 held-out unseen words via `encode_defs` (plus 200 unseen inflected forms via `morph.pt` offsets) on CPU, and measure:
  1. **Zero-shot `word_sense` accuracy** on 256 turns using the 500 unseen words (including negated/degree definitions like `"not big"`, `"unusually good"`): exact match.
  2. **Unseen-word text bpc**: 200 held-out sentences from `mix1-valid.txt` / MCTest containing those 500 words — compare byte-spelled vs Source 2 (bag-of-core-words gloss average) vs Source 1 (`encode_defs`).
  3. **Re-check Experiment 1's exact-writing probe** using `encode_defs` vectors (not synonym copies).
- **Drop criterion**: drop `encode_defs` (and revert to zero-weight Source 2 synonym/hypernym centroid + Source 3 morphological offsets) if `encode_defs` does not beat Source 2 by **≥5 points** on `word_sense` OR **≥0.02 bits/char** on unseen-word sentences.
- **Could cost elsewhere**: `+8,064` base weights; ~5–8% slower training (2,048 definition tokens/batch); `t_word_sense` takes ~2% of task turns (watch `code-t1` and `sort`/`arith`).

### Experiment 3: Harness `VocabStore` + `ActiveVocab` (Forced Eviction) + Explicit `<vload>`
- **Change**: implement `slm/vocab_store.py`, `ActiveVocab`, `VLOAD = 271`, memory-set header co-loading, and `t_vload` (weight 6; **+0** base weights). Build a ~30k-lemma / ~90k-surface-form `vsets/` store on CPU (~15 MB) from OEWN/Wiktionary using the Experiment 2 checkpoint.
- **Probe (`runs/diag/vset_e2e_probe.py`)**, closed-loop on CPU with `ActiveVocab` capped at `N_cap = 128` to force real evictions:
  1. **`<vload>` procedure** (128 conversations, fresh random unseen sets): exact match on `vload`, `vload/again`, `vload/miss` (target `≥ 90%`).
  2. **Eviction-and-reload overlay test** (64 multi-turn conversations): remember a fact with an unseen word (`exceptional`), load >128 words from other sets to force eviction past the 256-token window, then recall it both (a) after reloading its set at a *new* slot ID and (b) via the 0.5-ms `[z_sem | z_id]` disk recall fallback (target `≥ 80%` exact match).
  3. **Outside-benchmark zero-shot OOV diagnostic** (no training on benchmarks): re-run `runs/diag/bench` tokenization/scoring with `vsets/` active; verify OOV byte-spelling drops from 3–19% to `< 0.5%` and check whether story-voice derailment vanishes.
- **Drop criterion**: drop `<vload>` (keeping automatic harness activation + header co-loading only) if `vload` `< 80%` or if existing `lookup` (`<load>`) drops `> 3` points; drop automatic prompt-centroid set prefetch if it worsens `code-t1` or story bpc by `> 0.02`.
- **Could cost elsewhere**: `<load>`/`<vload>` confusion on `lookup`/`recall`; ~0.2–0.5 ms/turn CPU harness overhead.

---

## 6. What Was Checked and Found Sound — and What Needs a Training Run

### Looked at and found sound
- **Separated `vocab.pt` & dual projections** ([slm/model.py](../../slm/model.py#L800-L881)): `SLM.vocab` is already excluded from `n_params()`, saved apart in `vocab.pt`, and already has a rich semantic 64-D manifold (`eff_rank = 54.4/64`, top-48 PCA `89.1%` variance) plus strong linear morphology (`-ing` 11/12 top-1, `-s(n)` 10/12).
- **Exact root cause of N253 verified on `exp-mxh-dh-g0` & `exp-mxh-dn-g0`**: held-out words in `dh` are pushed further along the shared rare-word suppression direction (`1.159` vs `0.865`), and injecting paired unseen synonyms into `dn` reproduces the exact semantic-vs-identity tradeoff (`+2.06` nats sentiment transfer at $\alpha=1.0$ vs `5/14` exact writing; `11/14` exact writing at $\alpha=0.5$ vs `+0.25` nats sentiment transfer).
- **Pointer infrastructure (`spots` + `ahead` + `nowhere`)** ([slm/model.py](../../slm/model.py#L997-L1101)): already computes and caches window keys aware of +1/+2 following tokens, making the Pointer-Copy Head cheap (`+5,441` weights, 0 extra KV cache) and compatible with `forward == step`.
- **Factorized `_Head`** ([slm/model.py](../../slm/model.py#L346-L388)): already projects `h` into `dw` before the `(block, V)` matmul, so adding output bias and the closed-form copy gradient requires no `(block, V)` scatter and keeps peak memory flat.
- **Spare protocol slot `271`** ([slm/tok.py](../../slm/tok.py#L9-L10)) and **dict-based `pack_set`** ([slm/harness.py](../../slm/harness.py#L133-L148)): `<vload>` costs 0 base weights, and memory-set `.pt` headers trivially carry required non-core word lists without breaking old sets.
- **Exact byte round-tripping in `Vocab.enc`/`dec`** ([slm/tok.py](../../slm/tok.py#L49-L85)): unknown filenames (`a.txt`) and random task codes (`ehgz`) stay bytes cleanly as long as `ActiveVocab.prepare` only activates verified dictionary/inflected words.

### Could not judge without a training run (and the first measurement for each)
- **Whether 32-D `u_w` survives `dM` (`dv = 64`) cleanly alongside 48-D `s_w` on a 12k+2k schedule**: `dv = 64` has to compress both `s_w` and `u_w` through the overlay without losing memory capacity. *First measurement*: run `probe.py` (facts per overlay) plus Experiment 1's `recall/far` paired-synonym probe at steps 6,000, 12,000, and 14,000.
- **Whether the Pointer-Copy Head interferes with the halt gate, `calm_cost`, or multi-hop reasoning**: copying is a strong local shortcut that could tempt the gate to halt early on `either`/`var_if`/`chain_and`. *First measurement*: compare `evaluate.py` `teacher_forced(chains=True)` and passes/token on `code-t1` against `exp-mxh-dn-g0` (`1.28` passes/token, `96.4%`).
- **Whether `encode_defs` at 1M base weights meaningfully beats a zero-weight bag-of-core-words gloss average on nuanced/negated definitions**: 4 blocks (`2 pre + 2 loop`) may struggle on complex Wiktionary syntax unless glosses are short and clean. *First measurement*: Experiment 2's side-by-side `word_sense` accuracy split by plain vs negated/degree definitions, plus held-out core cosine top-10 recall.
- **How much active non-core words hurt story bpc when loaded in bulk (256–2,048 words) via `set_bias`**: even with a learned `set_bias`, hundreds of semantically plausible active words dilute softmax slightly. *First measurement*: measure `fixed_stories` bits/char on Experiment 1 & 2 checkpoints with `0`, `256`, `1,024`, and `2,048` extra unseen words active simultaneously.
- **Whether `<load>` and `<vload>` confuse each other**: both take a short name and return `ok`/`no set`. *First measurement*: per-task confusion matrix on `lookup`, `recall`, and `vload` in Experiment 3's closed-loop evaluation.
