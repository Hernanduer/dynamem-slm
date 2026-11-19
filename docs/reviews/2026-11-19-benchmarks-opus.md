# Open-source benchmarks for stories and logic (19 November 2026)

Research by an Opus agent (`o-bench`) for the user's request of 19 November ("Research some useful
open source benchmarks on story and logic that we could work with", decision D103), from web
searches and the datasets' own pages. Nothing was downloaded and nothing was checked against the
4,096-word list: fit is the agent's judgment. Fit: (a) usable as it is, (b) usable after filtering
to the vocabulary or a mechanical rewrite, (c) too hard or the wrong kind. The last section says
which statements were read on a page and which are from memory.

## Use first

1. **bAbI 20 QA tasks, English 1k and 10k** (Weston et al. 2015). The stories are simulated and use
   a tiny vocabulary (an aggregator says about 150 words; not confirmed). The authors made the
   train/test splits. Licence CC BY 3.0. Answers are scored by exact match on one word or a short
   list. Small networks have published results. It is the closest outside test of the who / where /
   what-color skills the model already trains on.
2. **ProofWriter, the successor to RuleTaker** (AI2). Deduction over facts and rules, with negation,
   at depths 0 to 5. The open-world version has three answers: true, false, unknown. The vocabulary
   is under about 100 words (from memory). Licence CC BY. Proofs are included, which fits a model
   that learns well when the steps are spelled out. The useful measure is the authors'
   generalisation split: train on depth ≤3, test on depth 5 and on the paraphrased and
   out-of-domain sets.
3. **StepGame** (Shi et al. 2022). Spatial chains of k hops. Training uses clean items with k ≤ 5;
   the test covers k = 1 to 10 with distractor sentences. Licence MIT, labels from a fixed set of 9,
   50k train and 100k test items. It measures length and noise generalisation, and the authors made
   the split.
4. **Entity tracking "boxes"** (Kim & Schuster 2023). The state of 7 boxes after put / move / remove
   operations, with 100 nouns, scored by exact match. The authors' splits cover longer operation
   sequences (NumOps), unseen nouns (Vocab) and unseen phrasings (AltForms): an outside version of
   the home-made hold-outs being dropped. The catch: the repository states no licence, so ask the
   authors or use the copy in the BabyLM 2025 evaluation pipeline.
5. **CLUTRR** (Sinha et al. 2019). Family-relation reasoning over short stories, with the authors'
   length split (train on 2–3 hops, test on 2–10). Scored as one of 21 labels. Licence CC BY-NC 4.0:
   fine for research, not for commercial redistribution. Names and family words need a mechanical
   mapping.

Two gaps:
- **Reading human-written children's stories:** no benchmark fits well. MCTest, used for testing
  only, is the closest.
- **Story-writing quality:** no open benchmark was found that is scored automatically (note 7).

## Story / reading (best fit first)

| benchmark | tests | licence | train / test size | scoring | simple enough? | fit | source |
|---|---|---|---|---|---|---|---|
| bAbI 20 QA | where, who has, counting, lists, yes/no, negation, coreference, time, deduction, induction, size, path | CC BY 3.0 | 1k: 200/200 per task (qa4, 16, 19: 1000/1000); 10k: 10× train, same test | exact match | yes (~150 words, unverified) | a | https://huggingface.co/datasets/facebook/babi_qa |
| Entity tracking (boxes) | contents of boxes after operations | none stated; password-protected zip | Base 90,090 / 20,020 dev / 90,090; 6 splits | exact set of objects | yes (100 nouns) | a (ask licence) | https://github.com/sebschu/entity-tracking-lms |
| ToMi | false belief (1st and 2nd order), reality and memory controls | CC BY-NC 4.0 | generator writes train/val/test; sizes not stated | exact match (a place) | mostly; names and objects need mapping | b | https://github.com/facebookresearch/ToMi |
| MCTest | reading crowd-written stories for 7-year-olds | custom (license.pdf, not seen) | 660 stories, MC160 + MC500, 4 questions × 4 options | multiple choice | close; filter | b (test only) | https://mattr1.github.io/mctest/README.txt |
| BIG-bench tracking_shuffled_objects | who holds what after swaps | Apache-2.0 (second-hand) + canary | 3,750, no train | most likely option | mostly | b (test only) | https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/tracking_shuffled_objects |
| Story Cloze Test | right ending of a 4-sentence story | none stated; request form | 98,159 ROCStories (no wrong endings); 3,744 test items | 2-way choice | everyday adult words; filter | b/c | https://cs.rochester.edu/nlp/rocstories/ |
| TinyStories eval / TinyStories-Instruct | story writing; following constraints | CDLA-Sharing-1.0 (main card); Instruct card has none | 2.12M / 22k stories; Instruct 21.8M / 218k | GPT-4 grading (not automatic); word-inclusion check is automatic | yes | b | https://huggingface.co/datasets/roneneldan/TinyStories |
| Zorro | grammar pairs in child-directed vocabulary | MIT | 2,000 pairs per paradigm, 13 phenomena; no train | higher sentence probability wins | yes | a/b | https://github.com/phueb/Zorro |
| BLiMP | grammar incl. negative-polarity items, quantifiers | CC BY 4.0 | 67 × 1,000 pairs; no train | higher sentence probability wins | 3,300+ words; filter | b | https://github.com/alexwarstadt/blimp |
| EWoK | basic world knowledge (space, physics, agents, quantity) | CC BY 4.0 + terms of use | 4,374 items, 11 domains; no train | which context makes the target more likely | check | b (test only) | https://github.com/ewok-core/ewok |
| Children's Book Test | cloze after 20 sentences of 19th-century children's books | GFDL | 669,343 / 8,000 / 10,000 questions | 10-way cloze | no: 53,628 words, ~465-word contexts | c | https://huggingface.co/datasets/cam-cst/cbt |
| FairytaleQA | narrative questions (character, cause, outcome) | Apache-2.0 | 8,548 / 1,025 / 1,007 QA pairs, 278 stories | free text (ROUGE-L, from memory) | no: Gutenberg prose | c | https://github.com/uci-soe/FairytaleQAData |

## Logic / reasoning (best fit first)

| benchmark | tests | licence | train / test size | scoring | simple enough? | fit | source |
|---|---|---|---|---|---|---|---|
| ProofWriter / RuleTaker | rule deduction, depth 0–5, negation, closed-world and open-world, proofs | CC BY (AI2 page; version not shown) | ~500k questions; HF copy 586k / 85.5k / 174k | exact label (+ proof) | yes | a | https://allenai.org/data/proofwriter |
| StepGame | k-hop spatial reasoning with distractors | MIT | 50k (k 1–5) / 5k / 100k (k 1–10) | one of 9 labels | mostly; a few template words | a/b | https://huggingface.co/datasets/michaelszx/StepGame |
| CLUTRR | family-relation chains, length generalisation | CC BY-NC 4.0 (README); HF says "unknown" | e.g. gen_train23_test2to10: 9,074 / 2,020 / 1,146 | one of 21 labels | after name and kin-word mapping | b | https://github.com/facebookresearch/clutrr |
| SimpleLogic | propositional deduction, depth 0–6, shortcut test (two samplers, RP and LP) | MIT | 80k per depth, 560k per sampler | true / false | after swapping the 150 adjectives | b | https://github.com/joshuacnf/paradox-learning2reason |
| bAbI tasks 15–19 | deduction, induction, positions, size, path finding | see bAbI | see bAbI | exact match | yes | a | (story table) |
| SCAN | compositional commands → action sequences | BSD-3 | 20k+ commands; simple, add-jump, length splits | exact sequence | yes (~13 words) | a (not story) | https://github.com/brendenlake/SCAN |
| PrOntoQA (and its OOD variant) | multi-hop deduction, chosen deduction rules | Apache-2.0 | generator only | true / false (+ proof) | invented words get spelled out | b | https://github.com/asaparov/prontoqa |
| LogicNLI | first-order logic as entailment | none in repo; a survey says CC BY 4.0 | ~30k (second-hand) | label | names + adjectives | b | https://github.com/omnilabNLP/LogicNLI |
| BIG-bench navigate / logical_deduction | position tracking; ordering puzzles | Apache-2.0 (second-hand) + canary | 250 each in BBH; no train | multiple choice | mostly | b (test only) | https://github.com/google/BIG-bench |
| SICK | entailment with negation and quantifiers on simple sentences | CC BY-NC-SA 3.0 (HF tag) | 4,439 / 495 / 4,906 | 3-way label | partly; filter | b | https://huggingface.co/datasets/sick |
| COGS | compositional parsing of simple sentences | MIT | ~24k train, 21k generalisation (memory) | exact logical form | input yes; output format foreign | b (low priority) | https://github.com/najoungkim/COGS |

## Notes on the (a) and (b) entries

**For every entry: training on a train split and scoring its own test split will saturate**, as the
95% on the in-house tasks already does. The informative numbers are the authors' generalisation
splits: bAbI 1k (low data); ProofWriter depth 5; StepGame k = 6 to 10 with noise; CLUTRR 4 to 10
hops; boxes NumOps, Vocab and AltForms; SimpleLogic trained on RP, tested on LP; SCAN add-jump and
length.

The mechanical work is the same for all of them: lower-case the text; map names to in-vocabulary
names consistently within each item; check the 1,000-token limit; ask multiple-choice questions as
"which one: a, b, c or d?" or score each option by its likelihood.

**1. bAbI.** Example (qa1): "mary moved to the bathroom. john went to the hallway. where is mary?"
→ "bathroom". (The first line was seen in the dataset; the rest is the standard format.)
- Pitfalls: the templates are tiny. The 10k version is solved: EntNet was the first to solve all 20
  tasks, mean error 0.5% (paper abstract via search). Task 19 (path finding) and task 17
  (positions) are the hard ones. Some task 3 stories run past 200 sentences, which exceeds 1,000
  tokens; memory networks scored only the most recent sentences (about 50, from memory).
- Tiny models: end-to-end memory networks, well under 1M weights (from memory), fail several tasks
  at 1k.
- To use: rename rare names such as Gertrude, Winona and Bernhard. Answers in tasks 8 and 19 are
  comma lists ("n,w").

**2. Entity tracking (boxes).** Example: "Box 0 contains the painting, Box 1 contains the bell, …
Move the glass from Box 6 to Box 4. Put the gift into Box 5. … Box 6" → "contains the guitar and
the knife."
- Setup: 12 operations per scenario, each box probed after each operation.
- Results: fine-tuned T5-base is near-perfect on Base and degrades on AltForms (unseen phrasings).
  A randomly initialised T5 does much worse and mostly predicts empty boxes. So a model trained
  from scratch is the hard case, which makes it an informative test.
- Pitfall: the data zip is password-protected to keep it out of training corpora, and the
  repository states no licence.
- To use: get the authors' permission or the BabyLM 2025 copy (that version scores by likelihood,
  zero-shot). The vocabulary is small enough to use as it is.

**3. ToMi.** Example question: "where does chloe think that jackson searches for the boots?"
(Sally-Anne style; first and second order, plus reality and memory controls).
- Pitfalls: the original labels have errors and ambiguous container locations. Use the "fixed and
  disambiguated" version in the SymbolicToM repository (its licence is not checked). Biases let
  some items be solved without theory of mind.
- Tiny models: the original paper tested memory networks; the numbers could not be read.
- To use: non-commercial licence; map the object and container names into the vocabulary.

**4. MCTest.** Crowd-written fiction "a 7 year old is expected to understand", 4 multiple-choice
questions per story, each marked as needing one sentence or several (README).
- Size: MC500 has about 300 training stories (memory), too few to train on. Use it as a test set.
- Pitfall: lexical-matching baselines do well (second-hand).
- Tiny models: no published results trained from scratch.
- Licence: the text was not seen (license.pdf inside the archive). Read it before redistributing
  anything derived.

**5. BIG-bench tracking_shuffled_objects, navigate and logical_deduction.** Example: "alice, bob,
claire, dave, and eve are holding a white elephant gift exchange … at the end alice has the" → one
of 5 presents.
- Pitfalls: questions were generated from 5 hand-written contexts. A canary string asks that the
  data be kept out of training: test only, never train. Small; a few words need rewriting ("white
  elephant", "square dance").

**6. Story Cloze Test.** Example: "karen was assigned a roommate her first year of college. …"
Right ending: "karen became good friends with her roommate." Wrong ending: "karen hated her
roommate."
- Pitfall: the endings carry a style signal. Ending-only style features alone reach 72.4% (LSDSem
  2017 system paper).
- Training data: the 98k ROCStories have no wrong endings.
- Licence: none is stated, access is by request form, and redistribution is unclear.
- To use: test only, by comparing the likelihood of the two endings, on items filtered to the
  vocabulary.

**7. Story writing.**
- TinyStories: the paper's evaluation has GPT-4 grade grammar, creativity and consistency. That is
  not automatic, and it would send outputs off this machine, which needs the user's authorisation.
  The prompts are in Evaluation_prompts.yaml on the dataset card.
- Automatic options: the authors' own validation splits of TinyStories and SimpleStories (loss),
  and TinyStories-Instruct items with a pass/fail check that the three required words appear.
  Instruct example: words "quit, oak, gloomy".
- Licence: TinyStories is CDLA-Sharing-1.0. The Instruct card states no licence (presumably the
  same, unverified).

**8. Zorro, BLiMP and EWoK.** Grammar and world-knowledge measures, not story measures. All three
need sentence log-probabilities.
- Zorro: built from child-directed vocabulary. BabyBERTa scores 80.3% overall against 82.6% for
  RoBERTa-base (BabyBERTa model card, second-hand). Best match to the vocabulary.
- BLiMP: needs filtering, since its vocabulary is 3,300+ words.
- EWoK: its terms forbid publishing the materials in plain text and require training use to be
  acknowledged. Test only.

**9. ProofWriter.** Example (open-world, depth 0): "gary is furry. gary is nice. … gary is not
smart. gary is white. gary is young." Question: "gary is white." → true.
- Vocabulary (from memory): 8 names, about 14 attributes (big, blue, cold, furry, green, kind,
  nice, quiet, red, rough, round, smart, white, young), 10 animals and 6 relations (chases, eats,
  likes, needs, sees, visits).
- Pitfall: SimpleLogic shows that models trained on such data learn statistical shortcuts. Keep
  the authors' split by theory.
- Tiny models: published results are RoBERTa-large and T5. Nothing found under 10M weights.
- To use: lower-case it. ParaRules (crowd paraphrases) brings more words.

**10. StepGame.** Example: "s is above j and to the left of j. j is diagonally above b to the right
at a 45 degree. …" Question: "what is the relation of the agent b to the agent j?" → "lower-left".
- Pitfalls: early releases had template errors; use the regenerated HF version. Agents are single
  letters.
- Small models: TP-MANN averages 53% on k ≤ 5 and falls to about 21–29% on k = 6 to 10 (leaderboard
  via search, not checked against the paper).
- To use: rewrite or accept the spelled-out "diagonally", "degree", "clock".

**11. CLUTRR.** Example: "[lillian] and her daughter [april] went to visit [lillian]'s mother
[ashley] last sunday." Query (april, ashley) → grandmother.
- Pitfalls: the 2–3 hop stories are crowd paraphrases; longer ones are stitched templates. Gender
  is partly carried by names (world knowledge). Answers include words like "son-in-law".
- Small models: a graph network over the gold graph generalises well; text models degrade with
  hops (from memory).

**12. SimpleLogic.** Example: facts "alice tense. alice disgusted." Query "alice is hurt?" → false
(depth 6).
- Result: BERT gets 99.9% at depth 0 and 95.5% at depth 6 on its own sampler, but 57.3% at depth 6
  on the other one.
- To use: substitute 150 in-vocabulary adjectives. They carry no meaning, so the substitution
  preserves the benchmark.

**13. SCAN.** Example: "jump thrice" → "JUMP JUMP JUMP".
- Small models: LSTMs get about 99.8% on the simple split, about 1% on add-jump and about 14% on
  length (Lake & Baroni 2018, from memory).
- To use: map the 6 output actions to lower-case words.

**14. PrOntoQA, LogicNLI, SICK and COGS.**
- PrOntoQA: only a generator, and its invented words ("wumpus") get spelled letter by letter,
  which is costly.
- LogicNLI: licence unconfirmed.
- SICK: non-commercial; caption vocabulary needs filtering; good for negation.
- COGS: its output is a logical form ("researcher ( x _ 1 ) ; …"), a new output language to learn.
  Low priority.

## Rejected

- **CoQA:** adult text from several sources, free-text F1 scoring, mixed licences per source (memory).
- **QuAIL:** CC BY-NC-SA 4.0 (HF mirror); adult texts of about 300 words.
- **RACE:** exam English, non-commercial, long passages (memory).
- **MCScript 1 and 2:** half the questions need script knowledge that is not in the text (search);
  licence not found.
- **LAMBADA, HellaSwag, PIQA, ARC, COPA, WinoGrande:** need world knowledge and a broad vocabulary;
  COPA has only 1,000 items.
- **BabyLM's GLUE subset (BoolQ, MNLI, MRPC, MultiRC, QQP, RTE, WSC):** adult text.
- **FOLIO:** 1.4k expert-written problems on real-world topics. The HF card says MIT and is gated
  (memory said CC BY-SA). Too hard.
- **LogicBench, Multi-LogiEval:** LLM-generated test sets on everyday scenarios with no real
  training split (memory).
- **RuleBERT:** soft rules with probability targets over knowledge-base relations.
- **BoardgameQA:** CC BY; long theories with conflicting rules and exotic animal names. Maybe later.
- **SpartQA / SpaRTUN:** long descriptions of block scenes; mirrors disagree on the licence;
  StepGame covers the same skill more simply.
- **Hi-ToM, ExploreToM (CC BY-NC 4.0), OpenToM, BigToM, FANToM:** theory-of-mind sets built for
  LLMs, with long or LLM-written stories. ToMi is the bAbI-level one.
- **PCFG SET, ListOps, gSCAN, CFQ:** string functions, nested min/max, grid input or SPARQL output,
  not language. ListOps only if a pure nesting probe is wanted.
- **CondaQA:** negation questions over Wikipedia passages.
- **A QA or reading benchmark built on TinyStories or SimpleStories:** searched for and not found.
  Regional-TinyStories and SimpleStories evaluate generation only.

## What could not be verified, and where each statement comes from

**Licences:**
- *Read on the source page:* bAbI CC BY 3.0 (HF card); CBT GFDL (HF tag); CLUTRR CC BY-NC 4.0
  (repository README; its HF card says "unknown"); StepGame MIT; SCAN BSD (LICENSE file); ToMi
  CC BY-NC 4.0 (README sentence); PrOntoQA Apache-2.0; Zorro MIT; BLiMP CC BY; EWoK CC BY 4.0 plus
  terms of use; FairytaleQA Apache-2.0; TinyStories CDLA-Sharing-1.0; SimpleLogic repository MIT;
  COGS MIT (sidebar); FOLIO MIT, gated (HF card); ExploreToM CC BY-NC 4.0; BabyLM 2025 pipeline
  code Apache-2.0.
- *Read that no licence is stated:* entity-tracking repository; LogicNLI repository; MCTest README
  (points to license.pdf); ROCStories page; TinyStories-Instruct card; the BIG-bench task page.
- *Only from search snippets:* ProofWriter "CC BY" (the AI2 page as summarised by search; fetching
  it went straight to the zip, so the text was not seen); LogicNLI CC BY 4.0 (a survey); SICK
  CC BY-NC-SA 3.0; QuAIL CC BY-NC-SA 4.0; BoardgameQA CC BY; BIG-bench Apache-2.0.
- *From memory:* CoQA and RACE licences.

**Read on a page (other facts):**
- bAbI split sizes: https://huggingface.co/datasets/facebook/babi_qa
- CBT table: https://ar5iv.labs.arxiv.org/html/1511.02301
- CLUTRR sizes and example: https://huggingface.co/datasets/CLUTRR/v1
- StepGame sizes and example: https://github.com/ZhengxiangShi/StepGame and https://huggingface.co/datasets/michaelszx/StepGame
- Boxes task, splits and T5 results: https://arxiv.org/html/2305.02363v2
- SimpleLogic vocabulary, sizes and BERT numbers: https://ar5iv.labs.arxiv.org/html/2205.11502
- ProofWriter example and HF counts: https://huggingface.co/datasets/tasksource/proofwriter
- ROCStories sizes and example: https://cs.rochester.edu/nlp/rocstories/
- EWoK size and terms: https://github.com/ewok-core/ewok
- BabyLM 2025 task list: https://github.com/babylm/evaluation-pipeline-2025
- BIG-bench sizes and scoring: the task README linked in the story table
- FairytaleQA sizes: https://github.com/uci-soe/FairytaleQAData
- TinyStories files: https://huggingface.co/datasets/roneneldan/TinyStories and https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct

**Second-hand (search snippets only):** bAbI ~150-word vocabulary; EntNet result; TP-MANN numbers;
MCTest "7 year old" claim; BLiMP 3,300-word vocabulary; Zorro BabyBERTa scores; Story Cloze 72.4%;
ToMi label flaws; LogicNLI ~30k; SICK sizes.

**From memory, not checked:** the RuleTaker word list; ProofWriter per-depth sizes; MCTest split
counts; SCAN LSTM numbers and its 13-word vocabulary; CLUTRR model results; COGS sizes; FairytaleQA
scored by ROUGE-L; the EWoK item format; memory networks truncating bAbI stories to about 50
sentences.

**Not checked against the 4,096-word list:** none of these were filtered against the actual list.
The fraction of items that survive filtering is an estimate until someone runs it.
