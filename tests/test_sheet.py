"""Unit tests for two-kind cleared-context fact-sheet memory (`sheet_conv`, `WikiSheets`, `--p-sheet`)
and equality-chain `at=0` alignment."""
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from slm.data import Batches, Scan, as_tensor
from slm.model import SLM, Config
from slm.stories import Corpus, WikiSheets, marked
from slm.swap import draw, standing
from slm.tasks import KINDS, World, sheet_conv, t_chat_mem
from slm.tok import END, LOAD, PAD, RES, Vocab

ROOT = Path("/home/lucas/agents/slm")
WORDS_16K = ROOT / "runs/diag/words/16384-endings.txt"
MIX9_TRAIN = ROOT / "data/mix/mix9-train.json"
HELD_SQUAD2 = ROOT / "data/mix4-src/held/squad2.txt"


def _tok():
    return Vocab(WORDS_16K.read_text().split()) if WORDS_16K.exists() else Vocab()


def test_sheet_conv_kv_and_wiki_structure():
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok) if MIX9_TRAIN.exists() else None
    rng = random.Random(2026)
    convs = [sheet_conv(rng, 512, 256, tok, ws) for _ in range(32)]
    saw_kv = saw_wiki = saw_s2 = saw_miss = 0
    for c in convs:
        assert 1 <= len(c.loads) <= 2
        assert len(c.turns) >= 1
        if len(c.loads) == 2:
            saw_s2 += 1
        packed, sheets, load_at = as_tensor([c], 512, 256, 2)
        ids = packed[0, 0].tolist()
        for h, pos in c.loads.items():
            assert h in c.sheets
            assert ids[pos] == END and ids[pos + 1] == RES
            assert len(tok.enc(c.sheets[h])) + 1 <= 4 * 256
        if any(t.answer == "unknown" for t in c.turns) or any(len(s.splitlines()) >= 10 for s in c.sheets.values()):
            saw_kv += 1
        else:
            saw_wiki += 1
        if any(KINDS[t.tid] == "lookup/miss" for t in c.turns):
            saw_miss += 1
    assert saw_kv >= 8
    assert saw_s2 >= 4
    assert saw_miss >= 8
    if ws is not None and len(ws) >= 2:
        assert saw_wiki >= 8


def test_wiki_sheets_zero_overlap_with_held_squad2():
    if not (MIX9_TRAIN.exists() and HELD_SQUAD2.exists()):
        return
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok)
    assert ws is not None and len(ws) > 5000
    train_paras = {p for p, _, _, _ in ws.items}
    hc = Corpus(str(HELD_SQUAD2))
    held_paras = set()
    for i in range(len(hc)):
        ts = marked(hc[i])
        if ts and "\n" in ts[0][0]:
            held_paras.add(ts[0][0].rsplit("\n", 1)[0].strip())
    assert len(train_paras & held_paras) == 0


def test_sheet_batch_scan_swap_and_loss_backward():
    tok = _tok()
    ws = WikiSheets.from_corpus(Corpus(str(MIX9_TRAIN)), tok) if MIX9_TRAIN.exists() else None
    rng = random.Random(77)
    convs = [sheet_conv(rng, 512, 256, tok, ws) for _ in range(4)]
    batch = as_tensor(convs, 512, 256, 2)
    calmable = torch.zeros(len(KINDS), dtype=torch.bool)
    calmable[KINDS.index("story")] = True
    got = Scan(256, 8, True, KINDS.index("story"), calmable)(*batch)
    assert got["sheet"] is True
    assert got["rest"] is False
    assert got["quiet"] is False
    assert got["thinks"] is False

    cfg = Config(
        d=64, mlp=128, dk=32, dv=32, expand=128, chunk=256,
        words=len(tok), dw=32, id_dim=16, small_emb=bool(len(tok)),
        max_loops=4, cap=12, slots=3, feed=True, point=16, ahead=True, nowhere=True,
    )
    m = SLM(cfg)
    m.tok = tok
    conv, sheets, load_at = batch
    idx, mask = conv[:, 0].long(), conv[:, 1].float()
    weight = (mask + 0.1 * (1 - mask)) * (idx != PAD)
    think = F.pad(mask[:, 1:], (0, 1)) > 0
    if len(tok):
        gen = torch.Generator().manual_seed(9)
        plan = draw(idx, mask > 0, None, sheets.long(), load_at.long(), len(tok), 8, 1.0, 1.0, gen, cfg.dw - cfg.id_dim, True, cfg.id_dim)
        idx, sheets = plan.remap(idx), plan.remap(sheets.long())
        weight = weight * (~plan.blind)
        ctx = standing(m, plan.rows(m.vocab, m.id_scale if cfg.id_dim else None))
    else:
        from contextlib import nullcontext
        ctx = nullcontext()
    with ctx:
        loss, st = m.loss(idx, weight, think, sheets.long(), load_at.long(), 0.5, 0.25,
                          thoughts=None, sheets_used=got["used"], loads=got["held"], rest=False)
    loss.backward()
    assert torch.isfinite(loss)
    assert float(st["says"]) == 0.0


def test_chat_mem_eq_chain_always_at_zero():
    tok = _tok()
    w = World(random.Random(101), 0, tok)
    w.left = 512
    w.training = True
    checked = 0
    for _ in range(300):
        w.trace, w.spots, w.long_followups = {}, {}, []
        out = t_chat_mem(w)
        if out and any(op in out[0] for op in (" == ", " = ", " equals ", " means ")):
            p_toks = tok.enc(out[0])
            for at_k, chain in w.trace.items():
                assert at_k == 0
                sps = w.spots[at_k]
                assert len(sps) == len(chain)
                for step_ids, (i, j) in zip(chain, sps):
                    assert i >= 0 and j >= i
                    # Universal pointer invariant: each pass says the word its pointer points at!
                    pointed = tok.dec(p_toks[i:j + 1], specials=False).strip()
                    said = tok.dec(list(step_ids), specials=False).strip()
                    assert pointed.lower() == said.lower(), (pointed, said, out[0])
                checked += 1
    assert checked >= 20
