"""Tests for D274 Grounded Offer-Then-Load Wikipedia Lookup and D275 (zero negative meta-guarding)."""
import random

import torch

import slm.tasks as T
import slm.wiki as W
from slm.data import as_tensor
from slm.harness import MAX_RESULT, MemFS, SetDir, Stream, WikiSetStore, load_set, pack_set
from slm.model import Config, SLM, fed_next
from slm.tok import ASST, BOS, END, EOT, ERR, LOAD, PAD, RES, THINK, Vocab


def _tiny_model():
    c = Config(d=32, n_head=2, kv_heads=1, head=16, mlp=64, n_pre=1, n_loop=1, max_loops=3,
               chunk=16, dk=16, dv=8, words=0, fed_once=True, feed=True, point=16, nowhere=True)
    return SLM(c).eval()


def test_wiki_sentence_splitter_and_lead_extraction():
    assert MAX_RESULT == 280
    assert W.slugify("The Magnifying Glass!") == "magnifying_glass"
    assert W.slugify("Outer space") == "outer_space"
    text = (
        "Australia (officially called the Commonwealth of Australia) is a country in Oceania. "
        "It formed 4.5 billion years ago, e.g. via tectonics in the U.S. and Aug. records. "
        "Its capital city is Canberra, and its largest city is Sydney. "
        "Australia is the sixth biggest country in the world."
    )
    sents = W.split_sentences(W.clean_ascii(text))
    assert len(sents) == 4
    assert "4.5 billion" in sents[1] and "e.g." in sents[1] and "Aug." in sents[1]
    brief, lead = W.extract_brief_and_lead(text, brief_max=150, lead_max=260)
    assert brief.startswith("Australia") and len(brief) <= 150
    assert "Canberra" in lead and len(lead) <= 260
    assert len(f"ok: {lead}") <= MAX_RESULT


def test_local_wiki_index_and_wikisetstore_roundtrip(tmp_path, monkeypatch):
    simple_txt = tmp_path / "simple.txt"
    simple_txt.write_text(
        "Tell me about Mars.\n<|reply|>\n"
        "Mars is the fourth planet from the Sun in the Solar System. "
        "It is a rocky planet with polar ice caps and the largest volcano in the Solar System. "
        "Space probes such as Viking have studied its surface for decades.\n"
        "<|endoftext|>\n"
        "Tell me about Mars.\n<|reply|>\n"
        '"Mars" is a song released in 2010 by a pop band. It reached chart number 40 in Europe.\n'
        "<|endoftext|>\n"
        "Tell me about space.\n<|reply|>\n"
        "Space (physics), one concept. Space (music), another concept. Space (art), a third concept.\n"
        "<|endoftext|>\n",
        encoding="utf-8",
    )
    dict_tsv = tmp_path / "defs.tsv"
    dict_tsv.write_text(
        "divide\tverb\tWhen you divide a thing you separate it into two or more parts.\n"
        "divide\tverb\tTo find how many times one number fits inside another number.\n"
        "dinosaur\tnoun\tDinosaurs are reptiles that lived millions of years ago.\n"
        "cats\tnoun\tplural of cat\n",
        encoding="utf-8",
    )
    db_path = tmp_path / "wiki.sqlite"
    n = W.build_index(out_db=db_path, simple_path=simple_txt, full_path=None, dict_path=dict_tsv)
    assert n == 1  # disambiguation page skipped; physics Mars beats song stub

    idx = W.LocalWikiIndex(db_path)
    hit = idx.lookup("Mars")
    assert hit is not None and hit["slug"] == "mars" and "fourth planet" in hit["brief"]
    assert idx.lookup("unknown_xyz_entity") is None
    # SimpleWiktionary exact (`dict_` + legacy `def_`) + inflection stem fallback + fallback to articles
    dhit = idx.lookup("dict_divide")
    assert dhit is not None and dhit["slug"] == "dict_divide" and "separate" in dhit["lead"]
    assert idx.lookup("def_divide")["slug"] == "dict_divide"
    dhit_ing = idx.lookup("dict_dividing")
    assert dhit_ing is not None and dhit_ing["slug"] == "dict_divide"
    dhit_pl = idx.lookup("dict_dinosaurs")
    assert dhit_pl is not None and dhit_pl["slug"] == "dict_dinosaur"
    assert idx.lookup("dict_cats") is None  # 'plural of cat' filtered out
    assert idx.lookup("dict_mars") is not None and idx.lookup("dict_mars")["slug"] == "mars"
    dpool = idx.sample_dict_pool(max_items=10)
    assert len(dpool) == 2 and any(x[0] == "dict_divide" for x in dpool)

    # Backward-compatible SetDir (bare ok vs ok: lead)
    m = _tiny_model()
    sdir = SetDir(tmp_path / "sets")
    old_dm = torch.randn(m.c.dk, m.c.dv)
    sdir["legacy"] = old_dm
    assert sdir.get_lead("legacy") is None
    ok, txt, new = load_set(sdir, set(), m.tok.enc("legacy"), m.tok)
    assert ok and txt == "ok" and new == "legacy"

    # WikiSetStore offline hit -> ingests into dM, caches sets/mars.pt with lead, returns ok: <lead>
    store = WikiSetStore(m, sdir, wiki_index=idx, live=False, sweeps=1)
    loaded = set()
    ok, txt, new = load_set(store, loaded, m.tok.enc("mars"), m.tok)
    assert ok and new == "mars" and txt.startswith("ok: ") and "fourth planet" in txt and len(txt) <= MAX_RESULT
    assert "mars" in sdir and sdir.get_lead("mars") is not None
    # Offline miss returns no set
    ok2, txt2, new2 = load_set(store, loaded, m.tok.enc("jupiter"), m.tok)
    assert (not ok2) and txt2 == "no set" and new2 is None

    # Opt-in live fallback when live=True (mocked HTTP)
    monkeypatch.setattr(W, "fetch_live_wikipedia", lambda q: {
        "slug": "jupiter", "title": "Jupiter", "source": "wiki-live",
        "brief": "Jupiter is the fifth planet from the Sun.",
        "lead": "It is the largest planet in the Solar System.",
        "res_lead": "Jupiter is the fifth planet from the Sun. It is the largest planet in the Solar System.",
        "body": "Jupiter is the fifth planet from the Sun. It is the largest planet in the Solar System. It is a gas giant.",
    } if q == "jupiter" else None)
    store.live = True
    ok3, txt3, new3 = load_set(store, loaded, m.tok.enc("jupiter"), m.tok)
    assert ok3 and new3 == "jupiter" and "fifth planet" in txt3 and "jupiter" in sdir

    # Stream end-to-end queues <res>ok: <lead><end> and appends full dM tensor to pending
    st = Stream(MemFS(), sets=store, tok=m.tok)
    st.user("tell me more")
    while st.forced:
        st.next_token(PAD)
    for g in [LOAD] + m.tok.enc("mars") + [END]:
        st.next_token(g)
    assert len(st.pending) == 1 and st.pending[0].shape == (m.c.dk, m.c.dv)
    queued = []
    while st.forced:
        queued.append(st.next_token(PAD))
    assert queued[0] == RES and queued[-1] == END and "fourth planet" in m.tok.dec(queued[1:-1])
    idx.close()


def test_t_think_d274_offer_load_parity_and_d275_no_negative_guarding():
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    cum = T.boosted({name: (1 if name == "think" else 0) for name, _, _ in T.TASKS})
    wiki_loads = 0
    dict_loads = 0
    wiki_err_recover = 0
    div_turns = 0
    anything_else = 0
    isol_turns = 0
    think_total = 0
    think_inquisitive = 0
    banned_phrases = (
        "without calling load", "without apologizing", "instead of guessing", "not a memory set request",
        "user is making a friendly remark", "use corrected value:", "summarize real local capabilities:",
        "explain how loading sets works:",
    )
    for seed in range(200):
        conv = T.conversation(random.Random(f"d274-{seed}"), 1024, 512, tok, cum, narrow=0.0, near=0.0)
        batch, _, load_at = as_tensor([conv], 1024, 512, 2)
        idx, mask = batch[:, 0].long(), batch[:, 1]
        fed = fed_next(idx)
        next_mask = torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0)
        real = idx != PAD
        assert torch.equal(fed[real], (next_mask == 0)[real]), f"fed_next mismatch on seed {seed}"
        for head in conv.loads:
            assert head in conv.sheets, f"loaded sheet {head} missing from conv.sheets"
        for turn in conv.turns:
            plow = turn.prompt.lower()
            if "divided by" in plow or " / " in plow or "divide " in plow:
                div_turns += 1
            if "anything else" in plow or "what else" in plow:
                anything_else += 1
            if "what color" in plow or "made of" in plow or "what material" in plow:
                isol_turns += 1
            if THINK in turn.toks:
                think_total += 1
                th_i = turn.toks.index(THINK)
                end_i = turn.toks.index(END, th_i + 1)
                th_txt = tok.dec(turn.toks[th_i + 1:end_i]).lower()
                if "?" in th_txt:
                    think_inquisitive += 1
                for bp in banned_phrases:
                    assert bp not in th_txt, f"D275/D276 banned phrase leaked: {bp!r} in {th_txt!r}"
                for dsl in ("->", "=>", "; q:", "init[", "dx=", "dy=", "=="):
                    assert dsl not in th_txt, f"D290 DSL marker leaked: {dsl!r} in {th_txt!r}"
            if LOAD in turn.toks and RES in turn.toks and "ok: " in tok.dec(turn.toks):
                dec_t = tok.dec(turn.toks)
                if "dict_" in dec_t:
                    dict_loads += 1
                else:
                    wiki_loads += 1
            if LOAD in turn.toks and ERR in turn.toks and THINK in turn.toks:
                wiki_err_recover += 1
            for at, sps in turn.spots.items():
                pred_pos = turn.start + at - 1
                assert 0 <= pred_pos < len(turn.toks)
                for si, sj in sps:
                    if si >= 0:
                        assert 0 <= si <= sj <= pred_pos, (turn.prompt, at, (si, sj), pred_pos)
    assert wiki_loads >= 8, f"expected >=8 D274 wiki <load> ok: lead turns, got {wiki_loads}"
    assert dict_loads >= 5, f"expected >=5 D274/D276 Wiktionary <load>def_ turns, got {dict_loads}"
    assert wiki_err_recover >= 3, f"expected >=3 <load><err><think> turns, got {wiki_err_recover}"
    assert div_turns >= 10, f"expected >=10 division turns, got {div_turns}"
    assert anything_else >= 5, f"expected >=5 'anything else?' turns, got {anything_else}"
    assert isol_turns >= 5, f"expected >=5 2-entity attribute-isolation turns, got {isol_turns}"
    # D290: migrated t_think from D276 '?' shorthand to natural plain English (0 DSL markers verified above).
    assert think_total >= 500, f"expected >=500 plain-English <think> blocks (D290), got {think_total}"


def test_cap_invariant_remember_recall_and_multiperson_chat_mem():
    tok = Vocab(open("runs/diag/words/16384-endings.txt").read().split())
    cum_rr = T.boosted({name: (6 if name == "remember" else 4 if name == "recall" else 0) for name, _, _ in T.TASKS})
    cap_rem = low_rem = cap_rec = color_rec = 0
    for seed in range(60):
        conv = T.conversation(random.Random(f"cap-rr-{seed}"), 1024, 512, tok, cum_rr, narrow=0.0, near=0.3, varied_body=T.VARIED_BODY)
        batch, _, _ = as_tensor([conv], 1024, 512, 2)
        idx, mask = batch[:, 0].long(), batch[:, 1]
        real = idx != PAD
        assert torch.equal(fed_next(idx)[real], (torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0) == 0)[real])
        for t in conv.turns:
            if "'s " in t.prompt:
                head_tok = t.prompt.split("'s ")[0].split()[-1]
                if T.task_name(t.tid) == "remember":
                    if head_tok[:1].isupper():
                        cap_rem += 1
                    else:
                        low_rem += 1
                else:
                    if head_tok[:1].isupper():
                        cap_rec += 1
                    if "what color is" in t.prompt.lower():
                        color_rec += 1
    assert cap_rem >= 10 and low_rem >= 10 and cap_rec >= 5, (cap_rem, low_rem, cap_rec, color_rec)

    cum_cm = T.boosted({name: (1 if name == "chat_mem" else 0) for name, _, _ in T.TASKS})
    multi_p_color = 0
    for seed in range(80):
        conv = T.conversation(random.Random(f"mp-cm-{seed}"), 1024, 512, tok, cum_cm, narrow=0.0, near=0.3, varied_body=T.VARIED_BODY)
        batch, _, _ = as_tensor([conv], 1024, 512, 2)
        idx, mask = batch[:, 0].long(), batch[:, 1]
        real = idx != PAD
        assert torch.equal(fed_next(idx)[real], (torch.nn.functional.pad(mask[:, 1:], (0, 1), value=0) == 0)[real])
        for t in conv.turns:
            if "what color is" in t.prompt.lower() and "'s " in t.prompt:
                multi_p_color += 1
            for at, sps in t.spots.items():
                pred_pos = t.start + at - 1
                assert 0 <= pred_pos < len(t.toks)
                for si, sj in sps:
                    if si >= 0:
                        assert 0 <= si <= sj <= pred_pos
    assert multi_p_color >= 10, f"expected >=10 multi-person color recall turns, got {multi_p_color}"
