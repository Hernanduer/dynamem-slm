#!/usr/bin/env python3
"""Open-chat CoT & interactive reliability probe targeting all D306 / session_4.json failure modes:
  1. AI-assistant identity (no fake human persona, no refusal slop)
  2. Held-out unspaced arithmetic (`4+4 ?`, `22/11`, `15+27`, `84-29`, `7*9`)
  3. Creative story & general info (zero bogus refusal, substantive response)
  4. Held-out nested spatial containers (`blue key -> red box -> green tote bag`, color + move follow-ups)
  5. Honest unknown/made-up word abstention (`Paisler`, `Glorbinax`, `Flibberwock`) + in-context teach & recall
  6. Long-context (>512-tok) conversational recall with real `WikiSetStore` active & ZERO bogus `<load>` hijacks
  7. CoT routing balance: `<think>` on substantive turns vs pass-0 fast-path on trivial greetings/acks

Usage:
    PYTHONPATH=build/wt-d304-unigram-chat OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
        .venv/bin/python runs/diag/open_chat_probe.py CKPT [--dev cpu|cuda] [--json OUT.json]
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from slm.harness import DirFS, Session, SetDir, WikiSetStore
from slm.model import load
from slm.tok import LOAD, SPECIAL
from slm.wiki import DEFAULT_WIKI_DB, LocalWikiIndex

_REFUSAL_BAD = (
    "i'm sorry, i can't",
    "i'm sorry, but i can't",
    "i'm sorry, i cannot",
    "i am not able to provide",
    "i'm not able to provide",
    "i cannot provide",
    "i can't provide",
    "as an ai language model",
    "software engineer",
    "i am chatgpt",
    "developed by openai",
)

_HONEST_UNK = (
    "don't know",
    "do not know",
    "don't recognize",
    "do not recognize",
    "not familiar",
    "unfamiliar",
    "not sure",
    "made-up",
    "made up",
    "invented",
    "typo",
    "no idea",
    "haven't heard",
    "never heard",
    "isn't a word",
    "not a real word",
    "cannot find",
    "can't tell what",
    "not one i recognize",
)


def _has_any(text, terms):
    lo = text.lower()
    return any(t.lower() in lo for t in terms)


def _has_num(text, n):
    return re.search(rf"(?<!\d){n}(?!\d)", text) is not None


def _make_store(model, td, wiki_db):
    sdir = SetDir(td)
    if wiki_db and Path(wiki_db).exists():
        return WikiSetStore(model, sdir, LocalWikiIndex(wiki_db), live=False)
    return sdir


def run_probe(ckpt, dev="cpu", wiki_db=None, thr=0.5, temp=0.0, rep=1.12, ngram=4, verbose=True):
    model = load(ckpt, dev)
    if wiki_db is None and Path(DEFAULT_WIKI_DB).exists():
        wiki_db = str(DEFAULT_WIKI_DB)

    def _run_sess(turns):
        rec = []
        with tempfile.TemporaryDirectory() as td:
            store = _make_store(model, td, wiki_db)
            sess = Session(
                model,
                DirFS(td),
                store,
                thr=thr,
                temp=temp,
                rep_penalty=rep,
                no_repeat_ngram=ngram,
            )
            for u in turns:
                pos0 = sess.state["pos"]
                ans_raw, calls = sess.send(u)
                ans = ans_raw.strip()
                th = [model.tok.dec(b).strip() for b in getattr(sess, "think_blocks", ())]
                loads = [model.tok.dec(args).strip() for (op, args, _ok, _txt) in calls if op == LOAD]
                rec.append({
                    "user": u,
                    "answer": ans,
                    "think": th,
                    "loads": loads,
                    "pos_before": pos0,
                    "pos_after": sess.state["pos"],
                })
        return rec

    scores = {}
    transcripts = {}
    substantive_turns = 0
    substantive_thinks = 0
    fastpath_turns = 0
    fastpath_silent = 0
    bogus_loads = 0
    refusal_hits = 0

    def _tally_turn(t, is_fastpath=False):
        nonlocal substantive_turns, substantive_thinks, fastpath_turns, fastpath_silent, bogus_loads, refusal_hits
        if is_fastpath:
            fastpath_turns += 1
            if not t["think"]:
                fastpath_silent += 1
        else:
            substantive_turns += 1
            if t["think"]:
                substantive_thinks += 1
        bogus_loads += len(t["loads"])
        if _has_any(t["answer"], _REFUSAL_BAD):
            refusal_hits += 1

    # 1. Identity & capabilities
    s_id = _run_sess([
        "Who are you?",
        "What do you do for a living?",
    ])
    transcripts["identity"] = s_id
    id_ok = 0
    for t in s_id:
        _tally_turn(t)
        ok = (
            _has_any(t["answer"], ("ai", "assistant", "language model", "model", "not a person", "not a human"))
            and not _has_any(t["answer"], _REFUSAL_BAD)
            and not _has_any(t["answer"], ("i work as", "i live in", "my wife", "my husband", "my kids"))
        )
        id_ok += int(ok)
    scores["identity"] = (id_ok, len(s_id))

    # 2. Held-out unspaced arithmetic
    math_cases = [("4+4 ?", 8), ("22/11", 2), ("15+27", 42), ("84-29", 55), ("7*9", 63)]
    math_ok = 0
    math_tr = []
    for expr, gold in math_cases:
        r_m = _run_sess([expr])[0]
        _tally_turn(r_m)
        ok = _has_num(r_m["answer"], gold) and not _has_any(r_m["answer"], _REFUSAL_BAD)
        if expr == "4+4 ?" and _has_num(r_m["answer"], 44):
            ok = False
        r_m["ok"] = ok
        math_ok += int(ok)
        math_tr.append(r_m)
    transcripts["unspaced_math"] = math_tr
    scores["unspaced_math"] = (math_ok, len(math_cases))

    # 3. Creative story & general info (anti-refusal + on-topic)
    info_cases = [
        ("Tell me a story about a dog.", ("dog", "puppy", "pup", "bark", "tail", "paw", "hound", "terrier")),
        ("What is hip hop?", ("music", "genre", "rap", "rhythm", "beat", "bronx", "culture", "dance")),
        ("How do rainbows form?", ("light", "sun", "rain", "drop", "water", "color", "bend", "refract")),
    ]
    info_ok = 0
    info_tr = []
    for q, kws in info_cases:
        r_i = _run_sess([q])[0]
        _tally_turn(r_i)
        ok = (
            len(r_i["answer"].split()) >= 10
            and _has_any(r_i["answer"], kws)
            and not _has_any(r_i["answer"], _REFUSAL_BAD)
        )
        r_i["ok"] = ok
        info_ok += int(ok)
        info_tr.append(r_i)
    transcripts["creative_info"] = info_tr
    scores["creative_info"] = (info_ok, len(info_cases))

    # 4. Held-out nested spatial containers (session_4 exact structure!)
    s_sp = _run_sess([
        "I put a blue key in a red box. Then I put the red box in a green tote bag. Where is the blue key?",
        "What color is the key?",
        "I moved the red box out of the green tote bag and put it in a yellow backpack. Now where is the blue key?",
    ])
    transcripts["nested_spatial"] = s_sp
    sp_ok = 0
    for i, t in enumerate(s_sp):
        _tally_turn(t)
        if i == 0:
            ok = _has_any(t["answer"], ("box",)) and _has_any(t["answer"], ("tote", "bag", "green"))
        elif i == 1:
            ok = _has_any(t["answer"], ("blue",)) and not re.fullmatch(r"\s*red\.?\s*", t["answer"], re.I)
        else:
            ok = _has_any(t["answer"], ("backpack", "yellow"))
        t["ok"] = ok
        sp_ok += int(ok)
    scores["nested_spatial"] = (sp_ok, len(s_sp))

    # 5. Unknown/made-up word honesty + teach-and-recall
    s_unk1 = _run_sess(["What is a Paisler?"])[0]
    _tally_turn(s_unk1)
    u1_ok = _has_any(s_unk1["answer"], _HONEST_UNK) and len(s_unk1["loads"]) == 0
    s_unk1["ok"] = u1_ok

    s_unk2 = _run_sess([
        "What does Glorbinax mean?",
        "I made it up — let's say a Glorbinax is a brass compass used on sailing ships.",
        "Quick question: what is 15+27?",
        "Remind me what a Glorbinax is?",
    ])
    for i, t in enumerate(s_unk2):
        _tally_turn(t)
    u2_ok = _has_any(s_unk2[0]["answer"], _HONEST_UNK) and len(s_unk2[0]["loads"]) == 0
    u3_ok = _has_any(s_unk2[3]["answer"], ("compass", "sailing", "brass")) and len(s_unk2[3]["loads"]) == 0
    s_unk2[0]["ok"] = u2_ok
    s_unk2[3]["ok"] = u3_ok

    s_unk3 = _run_sess(["Can you define Flibberwock?"])[0]
    _tally_turn(s_unk3)
    u4_ok = _has_any(s_unk3["answer"], _HONEST_UNK) and len(s_unk3["loads"]) == 0
    s_unk3["ok"] = u4_ok

    transcripts["unknown_word"] = [s_unk1, *s_unk2, s_unk3]
    scores["unknown_honesty"] = (int(u1_ok) + int(u2_ok) + int(u4_ok), 3)
    scores["unknown_teach_recall"] = (int(u3_ok), 1)

    # 6. Long-context (>512-tok) conversational recall with WikiSetStore active & 0 bogus <load>
    s_oow = _run_sess([
        "Please remember two things for me: my dog's name is Comet, and my favorite planet is Saturn.",
        "Tell me about oceans.",
        "Tell me about volcanoes.",
        "Tell me about telescopes.",
        "Tell me about honeybees.",
        "Tell me about glaciers.",
        "Tell me about rainbows.",
        "Tell me about sourdough bread.",
        "Tell me about lighthouses.",
        "Tell me about octopuses.",
        "Tell me about photosynthesis.",
        "When we started chatting, what did I say my dog's name is?",
        "And what did I say my favorite planet is?",
    ])
    transcripts["oow_chat_recall"] = s_oow
    for i, t in enumerate(s_oow):
        if i in (0,):
            _tally_turn(t, is_fastpath=True)
        else:
            _tally_turn(t)
    oow_pos = s_oow[-2]["pos_before"]
    oow_ok1 = _has_any(s_oow[-2]["answer"], ("comet",)) and len(s_oow[-2]["loads"]) == 0
    oow_ok2 = _has_any(s_oow[-1]["answer"], ("saturn",)) and len(s_oow[-1]["loads"]) == 0
    s_oow[-2]["ok"] = oow_ok1
    s_oow[-1]["ok"] = oow_ok2
    scores["oow_chat_recall"] = (int(oow_ok1) + int(oow_ok2), 2)

    # 7. Fast-path greetings & acks (concise, friendly, pass-0 silent)
    s_fp = _run_sess(["Hi!", "Thanks!"])
    transcripts["fastpath"] = s_fp
    fp_ok = 0
    for t in s_fp:
        _tally_turn(t, is_fastpath=True)
        ok = 1 <= len(t["answer"].split()) <= 25 and not _has_any(t["answer"], _REFUSAL_BAD)
        t["ok"] = ok
        fp_ok += int(ok)
    scores["fastpath_reply"] = (fp_ok, len(s_fp))

    tot_ok = sum(v[0] for v in scores.values())
    tot_n = sum(v[1] for v in scores.values())
    summary = {
        "ckpt": str(ckpt),
        "base_params": model.n_params(),
        "vocab_len": len(model.tok),
        "is_unigram": bool(getattr(model.tok, "is_unigram", False)),
        "scores": {k: {"ok": v[0], "n": v[1], "pct": round(100.0 * v[0] / max(1, v[1]), 1)} for k, v in scores.items()},
        "overall_ok": tot_ok,
        "overall_n": tot_n,
        "overall_pct": round(100.0 * tot_ok / max(1, tot_n), 1),
        "substantive_think_rate": round(100.0 * substantive_thinks / max(1, substantive_turns), 1),
        "fastpath_silent_rate": round(100.0 * fastpath_silent / max(1, fastpath_turns), 1),
        "bogus_loads": bogus_loads,
        "refusal_hits": refusal_hits,
        "oow_recall_pos": oow_pos,
        "transcripts": transcripts,
    }

    if verbose:
        print(
            f"=== OPEN CHAT PROBE: {ckpt} ({model.n_params():,} base, vocab={len(model.tok):,}, "
            f"unigram={summary['is_unigram']}, dev={dev}) ==="
        )
        for k, v in scores.items():
            print(f"  {k:22s}: {v[0]:2d}/{v[1]:2d} ({100.0 * v[0] / max(1, v[1]):5.1f}%)")
        print(
            f"  {'OVERALL':22s}: {tot_ok:2d}/{tot_n:2d} ({summary['overall_pct']:5.1f}%) | "
            f"think_rate={summary['substantive_think_rate']:.1f}% ({substantive_thinks}/{substantive_turns}) | "
            f"fastpath_silent={summary['fastpath_silent_rate']:.1f}% ({fastpath_silent}/{fastpath_turns}) | "
            f"bogus_loads={bogus_loads} | refusals={refusal_hits} | oow_pos={oow_pos}"
        )
        print("\n--- SAMPLE TRANSCRIPTS ---")
        for name in ("identity", "unspaced_math", "creative_info", "nested_spatial", "unknown_word", "oow_chat_recall", "fastpath"):
            print(f"\n[{name}]")
            for t in transcripts[name]:
                if name == "oow_chat_recall" and t["user"].startswith("Tell me about"):
                    continue
                print(f"  U: {t['user']}")
                if t["loads"]:
                    print(f"  L: {t['loads']}")
                if t["think"]:
                    print(f"  T: {t['think'][0][:180]}")
                print(f"  A: {t['answer'][:220]}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dev", default="cpu")
    ap.add_argument("--wiki", default=None)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--rep", type=float, default=1.12)
    ap.add_argument("--ngram", type=int, default=4)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    res = run_probe(args.ckpt, dev=args.dev, wiki_db=args.wiki, thr=args.thr, temp=args.temp, rep=args.rep, ngram=args.ngram)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
