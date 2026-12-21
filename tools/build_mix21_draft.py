#!/usr/bin/env python3
"""Build `mix21-train.json` + `data/mix21/train/*` from `mix20-train.json` + Data Studio exemplars.

Features:
  1. Applies zero-LLM grounded Wikipedia `<|load|>`/`<|sheet|>` injection (`tools/inject_dm_loads.py`)
     to 12 factual QA/chat sources (leaving all `mix18`/`mix19`/`mix20` files untouched).
  2. Automatically reads `data/cot_studio/annotations.json` on every rebuild:
     - Replaces matching stock records/turns IN-PLACE in `data/mix21/train/*` (matching by canonical
       dataset stem + `record_idx`/`turn_idx` OR normalized prompt text, so stock originals are never
       duplicated alongside authored rewrites).
     - Auto-hydrates grounded Wikipedia `<|sheet|>...<|/sheet|>` bodies from `data/wiki/local_wiki.sqlite`
       for every `ok=True` `<load>` call inside an authored exemplar so real `dM` loading trains on them.
     - Collects non-real exemplars (`chat_transcript`, `custom`, `synthetic`) and any unmatched real
       exemplars into `data/mix21/train/user_exemplars-train.txt` as a live part in `mix21-train.json`.
     - Cleanly skips exemplars containing unwired planned tools (`web`, `weather`, `python`, `calc`),
       leaving their stock conversations untouched until those tools exist in `slm/tok.py`.
  3. Verifies `slm.stories.Corpus` + `_encode_reply` + `story_conv` parse rewritten & exemplar records.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

HERE = Path(__file__).resolve()
CODE_ROOT = HERE.parents[1]
REPO_ROOT = Path("/home/lucas/agents/slm")
sys.path.insert(0, str(CODE_ROOT))

from tools.inject_dm_loads import process_file, _make_sheet_snippet
from slm.sheet_loads import clean_slug
from slm.wiki import LocalWikiIndex, clean_ascii
from slm.stories import Corpus, story_conv, _encode_reply
from slm.tok import Vocab


BUILTIN_OPS = frozenset({"load", "read", "write", "append", "ls"})

# (source basename in mix20-train.json, out basename in data/mix21/train/, convert_passaged, passaged_rate, seed)
TARGETS = [
    ("alpaca_cleaned_unified-train.txt", "alpaca_cleaned_unified_dm-train.txt", False, 0.0, 2101),
    ("smolchat_unified-train.txt", "smolchat_unified_dm-train.txt", False, 0.0, 2102),
    ("smoltalk2_chat_unified-train.txt", "smoltalk2_chat_unified_dm-train.txt", False, 0.0, 2103),
    ("smoltalk2_think_unified-train.txt", "smoltalk2_think_unified_dm-train.txt", False, 0.0, 2104),
    ("strategyqa-train.txt", "strategyqa_dm-train.txt", False, 0.0, 2105),
    ("sciq-train.txt", "sciq_dm-train.txt", False, 0.0, 2106),
    ("qasc-train.txt", "qasc_dm-train.txt", False, 0.0, 2107),
    ("scienceqa_text_cot-train.txt", "scienceqa_text_cot_dm-train.txt", False, 0.0, 2108),
    ("dolly-train.txt", "dolly_dm-train.txt", False, 0.0, 2109),
    ("oasst1-train.txt", "oasst1_dm-train.txt", False, 0.0, 2110),
    ("hotpot_clues_cot-train.txt", "hotpot_clues_cot_dm-train.txt", True, 0.50, 2111),
    ("hotpotqa-train.txt", "hotpotqa_dm-train.txt", True, 0.50, 2112),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            blk = f.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _canon_stem(filename: str) -> str:
    """Normalize mix18/mix19/mix21 dataset filenames to a shared stem (e.g. `oasst1_dm-train.txt` -> `oasst1`)."""
    s = Path(filename).name.lower()
    s = re.sub(r"-train\.txt$", "", s)
    s = re.sub(r"(?:_unified)?(?:_dm|_ex)?$", "", s)
    return s


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _lookup_sheet_for_slug(idx: LocalWikiIndex, slug: str, answer_hint: str) -> str:
    """Resolve a grounded Wikipedia `<|sheet|>` body for an authored `<load> slug` call."""
    for q in (slug.replace("_", " "), slug):
        h = idx.lookup(q)
        if h is not None and not (str(h.get("slug") or "").startswith("dict_") or h.get("source") == "wiktionary"):
            return _make_sheet_snippet(h["body"], answer_hint, max_chars=1100)
    return ""


def _format_exemplar_turn_reply(t: dict, idx: LocalWikiIndex) -> tuple[str, int, int]:
    """Serialize one authored Data Studio turn's reply into native `mix21` inline format.
    Returns `(reply_str, n_loads, n_sheets_hydrated)`."""
    want = t.get("want_think", "conditional")
    th = (t.get("unified_think") or "").strip()
    ans = (t.get("unified_answer") or t.get("original_answer") or "").strip()
    calls = t.get("tool_calls") or []

    chunks: list[str] = []
    n_loads = 0
    n_sheets = 0
    if want != "never" and th:
        chunks.append(f"<|think|>{th}<|/think|>")
    for tc in calls:
        op = (tc.get("op") or "").strip().lower()
        args = (tc.get("args") or "").strip()
        ok = tc.get("ok", True) is not False
        res_txt = (tc.get("result") or ("ok" if ok else "no set")).strip()
        post_th = (tc.get("post_think") or "").strip()
        if op == "load":
            sl = clean_slug(args) or args
            n_loads += 1
            if ok:
                sh = (tc.get("sheet") or "").strip()
                if not sh:
                    sh = _lookup_sheet_for_slug(idx, sl, ans or post_th)
                if sh:
                    n_sheets += 1
                    chunks.append(f"<|load|>{sl}<|res|>{res_txt}<|/res|><|sheet|>{clean_ascii(sh)}<|/sheet|>")
                else:
                    chunks.append(f"<|load|>{sl}<|res|>{res_txt}<|/res|>")
            else:
                chunks.append(f"<|load|>{sl}<|err|>{res_txt}<|/err|>")
        if want != "never" and post_th:
            chunks.append(f"<|think|>{post_th}<|/think|>")
    if ans:
        chunks.append(ans)
    return "".join(chunks).strip(), n_loads, n_sheets


def _format_exemplar_record(ann: dict, idx: LocalWikiIndex) -> tuple[str, int, int]:
    """Serialize a full single- or multi-turn exemplar into a `<|endoftext|>`-ready record string."""
    t_list = ann.get("turns") if (isinstance(ann.get("turns"), list) and ann.get("turns")) else [ann]
    out_parts: list[str] = []
    tot_loads = tot_sheets = 0
    for ti, t in enumerate(t_list):
        pr = (t.get("prompt") or "").strip()
        rep, nl, ns = _format_exemplar_turn_reply(t, idx)
        if not pr or not rep:
            continue
        tot_loads += nl
        tot_sheets += ns
        if ti == 0:
            out_parts.append(f"{pr}\n<|reply|>\n{rep}")
        else:
            out_parts.append(f"<|user|>\n{pr}\n<|reply|>\n{rep}")
    return "\n".join(out_parts).strip(), tot_loads, tot_sheets


def _load_exemplars(store_dir: Path) -> tuple[list[dict], list[dict]]:
    """Return `(eligible_exemplars, skipped_planned_tool_exemplars)` from `annotations.json`."""
    p = store_dir / "annotations.json"
    if not p.exists():
        return [], []
    raw = json.loads(p.read_text(encoding="utf-8"))
    eligible, skipped = [], []
    for a in raw:
        t_list = a.get("turns") if (isinstance(a.get("turns"), list) and a.get("turns")) else [a]
        ops = {(tc.get("op") or "").strip().lower() for t in t_list for tc in (t.get("tool_calls") or []) if tc.get("op")}
        if ops - BUILTIN_OPS:
            skipped.append(a)
        else:
            eligible.append(a)
    return eligible, skipped


def _apply_real_exemplars_to_file(
    path: Path,
    stem: str,
    real_anns: list[dict],
    idx: LocalWikiIndex,
    applied_ids: set[str],
) -> tuple[int, int, int]:
    """Replace matching stock records/turns IN-PLACE in `path` using authored exemplars for `stem`.
    Returns `(n_replaced_records, n_added_loads, n_hydrated_sheets)`."""
    mine = [a for a in real_anns if _canon_stem((a.get("source_ref") or {}).get("file", "")) == stem]
    if not mine:
        return 0, 0, 0

    # Index exemplars by (record_idx -> list[ann]) AND by normalized first-turn prompt / per-turn prompt
    by_rec: dict[int, list[dict]] = {}
    by_turn_prompt: dict[str, dict] = {}
    for a in mine:
        sr = a.get("source_ref") or {}
        t_list = a.get("turns") if (isinstance(a.get("turns"), list) and a.get("turns")) else [a]
        p0 = _norm_prompt(t_list[0].get("prompt") or a.get("prompt") or "")
        if p0:
            by_turn_prompt[p0] = a
        if sr.get("record_idx") is not None:
            by_rec.setdefault(int(sr["record_idx"]), []).append(a)

    raw_text = path.read_text(encoding="utf-8", errors="replace")
    raw_docs = [d.strip() for d in raw_text.split("<|endoftext|>") if d.strip()]
    new_docs: list[str] = []
    n_replaced = 0
    n_loads = 0
    n_sheets = 0

    for rec_idx, doc in enumerate(raw_docs):
        if "<|reply|>" not in doc:
            new_docs.append(doc)
            continue
        raw_turns = doc.split("<|user|>")
        parsed_turns: list[tuple[str, str]] = []
        for seg in raw_turns:
            if "<|reply|>" not in seg:
                continue
            u, _, a_txt = seg.partition("<|reply|>")
            parsed_turns.append((u.strip(), a_txt.strip()))
        if not parsed_turns:
            new_docs.append(doc)
            continue

        # Find any exemplars matching this record by normalized turn prompt OR exact (same-file record_idx + prompt sanity)
        turn_overrides: dict[int, dict] = {}
        whole_override: dict | None = None
        for ti, (u_txt, _) in enumerate(parsed_turns):
            np = _norm_prompt(u_txt)
            if np in by_turn_prompt:
                ann = by_turn_prompt[np]
                t_list = ann.get("turns") if (isinstance(ann.get("turns"), list) and ann.get("turns")) else [ann]
                sr = ann.get("source_ref") or {}
                if sr.get("mode") == "conversation" or len(t_list) > 1:
                    whole_override = ann
                    break
                turn_overrides[ti] = ann

        # Also check exact record_idx match when prompt prefix agrees (handles minor whitespace diffs)
        if whole_override is None and not turn_overrides and rec_idx in by_rec:
            for ann in by_rec[rec_idx]:
                sr = ann.get("source_ref") or {}
                ti = int(sr.get("turn_idx", 0))
                if 0 <= ti < len(parsed_turns):
                    p_ann = _norm_prompt(ann.get("prompt") or "")[:60]
                    p_doc = _norm_prompt(parsed_turns[ti][0])[:60]
                    if p_ann and p_doc and (p_ann == p_doc or p_ann[:32] == p_doc[:32]):
                        t_list = ann.get("turns") if (isinstance(ann.get("turns"), list) and ann.get("turns")) else [ann]
                        if sr.get("mode") == "conversation" or len(t_list) > 1:
                            whole_override = ann
                            break
                        turn_overrides[ti] = ann

        if whole_override is not None:
            rec_str, nl, ns = _format_exemplar_record(whole_override, idx)
            if rec_str:
                new_docs.append(rec_str)
                applied_ids.add(whole_override["id"])
                n_replaced += 1
                n_loads += nl
                n_sheets += ns
                continue
        elif turn_overrides:
            rebuilt = []
            changed = False
            for ti, (u_txt, a_txt) in enumerate(parsed_turns):
                if ti in turn_overrides:
                    ann = turn_overrides[ti]
                    t_list = ann.get("turns") if (isinstance(ann.get("turns"), list) and ann.get("turns")) else [ann]
                    t0 = t_list[0]
                    rep, nl, ns = _format_exemplar_turn_reply(t0, idx)
                    pr_use = (t0.get("prompt") or u_txt).strip()
                    if rep:
                        a_txt = rep
                        u_txt = pr_use
                        applied_ids.add(ann["id"])
                        n_loads += nl
                        n_sheets += ns
                        changed = True
                if ti == 0:
                    rebuilt.append(f"{u_txt}\n<|reply|>\n{a_txt}")
                else:
                    rebuilt.append(f"<|user|>\n{u_txt}\n<|reply|>\n{a_txt}")
            if changed:
                n_replaced += 1
            new_docs.append("\n".join(rebuilt))
            continue

        new_docs.append(doc)

    if n_replaced > 0:
        path.write_text("\n<|endoftext|>\n".join(new_docs) + "\n<|endoftext|>\n", encoding="utf-8")
    return n_replaced, n_loads, n_sheets


def main() -> int:
    t0 = time.time()
    mix_dir = REPO_ROOT / "data" / "mix"
    src_manifest = mix_dir / "mix20-train.json"
    out_dir = REPO_ROOT / "data" / "mix21" / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_manifest = mix_dir / "mix21-train.json"
    store_dir = REPO_ROOT / "data" / "cot_studio"

    eligible_anns, skipped_anns = _load_exemplars(store_dir)
    real_anns = [a for a in eligible_anns if a.get("source_type") == "real"]
    non_real_anns = [a for a in eligible_anns if a.get("source_type") != "real"]
    real_target_stems = {_canon_stem((a.get("source_ref") or {}).get("file", "")) for a in real_anns}
    print(f"Data Studio exemplars: {len(eligible_anns)} eligible ({len(real_anns)} real, {len(non_real_anns)} synth/chat/custom), {len(skipped_anns)} held (planned tools)", flush=True)
    for sa in skipped_anns:
        print(f"  [HELD planned-tool] {sa['id']} ({sa.get('family_id')}): {(sa.get('prompt') or '')[:60]!r}", flush=True)

    base = json.loads(src_manifest.read_text(encoding="utf-8"))
    out_data = copy.deepcopy(base)
    out_data["format"] = (
        "mix21-draft Stage-1/2a raw-UTF-8 corpus: mix20 + zero-LLM grounded Wikipedia "
        "<|load|>/<|sheet|> injection on 12 factual QA/chat sources + live Data Studio exemplars (in-place overrides)"
    )

    by_basename = {src_bn: (out_bn, conv_p, p_rate, seed) for src_bn, out_bn, conv_p, p_rate, seed in TARGETS}
    idx = LocalWikiIndex()
    applied_ids: set[str] = set()
    total_replaced = 0

    for part in out_data["parts"]:
        rel = part["file"]
        bn = Path(rel).name
        stem = _canon_stem(bn)
        in_dm_targets = bn in by_basename
        has_real_override = stem in real_target_stems
        if not in_dm_targets and not has_real_override:
            continue

        src_path = (mix_dir / rel).resolve()
        if in_dm_targets:
            out_bn, conv_p, p_rate, seed = by_basename[bn]
            out_path = out_dir / out_bn
            t_file = time.time()
            stats = process_file(
                src=src_path,
                out=out_path,
                idx=idx,
                convert_passaged=conv_p,
                passaged_rate=p_rate,
                preview=0,
                seed=seed,
            )
            mode_str = f"passaged@{int(p_rate*100)}%" if conv_p else "closed_book_wiki"
        else:
            # Copy untouched mix19/mix20 file to data/mix21/train/ so we can splice authored exemplars in-place safely!
            out_bn = bn.replace("-train.txt", "_ex-train.txt")
            out_path = out_dir / out_bn
            t_file = time.time()
            raw_txt = src_path.read_text(encoding="utf-8", errors="replace")
            out_path.write_text(raw_txt, encoding="utf-8")
            n_d = sum(1 for d in raw_txt.split("<|endoftext|>") if d.strip())
            stats = {"docs": n_d, "turns": n_d, "rewritten": 0}
            mode_str = "exemplar_override"

        n_rep, ex_loads, ex_sheets = _apply_real_exemplars_to_file(out_path, stem, real_anns, idx, applied_ids)
        total_replaced += n_rep

        # Recount exact <load> turns after in-place exemplar overrides
        final_txt = out_path.read_text(encoding="utf-8", errors="replace")
        final_docs = [d.strip() for d in final_txt.split("<|endoftext|>") if d.strip()]
        n_docs = len(final_docs)
        n_load_turns = sum(1 for d in final_docs for seg in d.split("<|user|>") if "<|load|>" in seg)

        old_bytes = max(1, src_path.stat().st_size)
        new_bytes = out_path.stat().st_size
        ratio = new_bytes / old_bytes
        old_tpt = float(part.get("tok_per_text", 200.0))
        new_tpt = round(old_tpt * ratio, 1)
        new_tok_m = round(n_docs * new_tpt / 1e6, 2)
        rate_pct = round(100.0 * n_load_turns / max(1, stats["turns"]), 2)

        part["file"] = f"../mix21/train/{out_bn}"
        tag_lbl = "[+dM <load>]" if in_dm_targets else "[+exemplars]"
        if n_rep > 0 and in_dm_targets:
            tag_lbl = f"[+dM <load>, {n_rep} ex]"
        part["name"] = f"{part['name']} {tag_lbl}"
        part["end"] = n_docs
        part["sha256"] = _sha256_file(out_path)
        part["tok_per_text"] = new_tpt
        part["tok_per_text_full"] = new_tpt
        part["tokens_M"] = new_tok_m
        part["dm_loads"] = {
            "rewritten_turns": n_load_turns,
            "total_turns": stats["turns"],
            "docs": n_docs,
            "rate_pct": rate_pct,
            "mode": mode_str,
            "exemplars_replaced": n_rep,
        }
        dt = time.time() - t_file
        ex_note = f" | ex_replaced={n_rep} (sheets={ex_sheets})" if n_rep else ""
        print(
            f"  {bn:36s} -> {out_bn:38s} | docs={n_docs:6d} loads={n_load_turns:5d} ({rate_pct:5.2f}%){ex_note} | {new_bytes/1e6:5.2f} MB ({dt:.1f}s)",
            flush=True,
        )

    # Collect non-real exemplars + any unmatched real exemplars into `data/mix21/train/user_exemplars-train.txt`
    extra_anns = list(non_real_anns) + [a for a in real_anns if a["id"] not in applied_ids]
    ex_records: list[str] = []
    ex_tot_loads = 0
    ex_tot_sheets = 0
    for a in extra_anns:
        rec_s, nl, ns = _format_exemplar_record(a, idx)
        if rec_s:
            ex_records.append(rec_s)
            ex_tot_loads += nl
            ex_tot_sheets += ns

    if ex_records:
        ex_path = out_dir / "user_exemplars-train.txt"
        ex_path.write_text("\n<|endoftext|>\n".join(ex_records) + "\n<|endoftext|>\n", encoding="utf-8")
        ex_share = 0.05
        # Trim 0.05% from ClimbMix ext so total_share remains exact 100.0
        for p in out_data["parts"]:
            if "climbmix_ext" in p["file"]:
                p["share"] = round(float(p["share"]) - ex_share, 4)
                break
        ex_bytes = ex_path.stat().st_size
        est_tpt = round((ex_bytes / max(1, len(ex_records))) / 3.8, 1)
        out_data["parts"].append({
            "name": f"User CoT Exemplars ({len(ex_records)} authored)",
            "file": "../mix21/train/user_exemplars-train.txt",
            "start": 0,
            "end": len(ex_records),
            "how": "qa",
            "share": ex_share,
            "tok_per_text": est_tpt,
            "tok_per_text_full": est_tpt,
            "ans_tok_per_text": round(est_tpt * 0.75, 1),
            "tokens_M": round(len(ex_records) * est_tpt / 1e6, 4),
            "sha256": _sha256_file(ex_path),
            "source": "data/cot_studio/annotations.json",
            "chat": True,
            "raw_utf8": True,
            "dm_loads": {
                "rewritten_turns": ex_tot_loads,
                "total_turns": len(ex_records),
                "docs": len(ex_records),
                "rate_pct": round(100.0 * ex_tot_loads / max(1, len(ex_records)), 2),
                "mode": "user_exemplars",
                "exemplars_replaced": 0,
            },
        })
        print(
            f"  [EXEMPLARS] In-place replaced {total_replaced} stock records ({len(applied_ids)} real exemplars); "
            f"wrote {len(ex_records)} remaining exemplars -> user_exemplars-train.txt (share={ex_share}%, loads={ex_tot_loads}, sheets={ex_tot_sheets})",
            flush=True,
        )

    out_data["total_share"] = round(sum(float(p["share"]) for p in out_data["parts"]), 4)
    out_data["total_docs"] = sum(int(p.get("end", 0)) - int(p.get("start", 0)) for p in out_data["parts"])
    out_manifest.write_text(json.dumps(out_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nWrote {out_manifest} (parts={len(out_data['parts'])}, total_share={out_data['total_share']}, total_docs={out_data['total_docs']:,}) in {time.time()-t0:.1f}s", flush=True)

    # Remove any stale .idx.npy in data/mix21/train/ and build fresh byte-offset indices for every mix21 file
    for p_txt in sorted(out_dir.glob("*-train.txt")):
        idx_f = Path(str(p_txt) + ".idx.npy")
        if idx_f.exists():
            idx_f.unlink()
        c_one = Corpus(str(p_txt))
        assert len(c_one) > 0, f"Empty index for {p_txt.name}"
    print(f"  [INDEXED] Built fresh .idx.npy for all {len(list(out_dir.glob('*-train.txt')))} files in {out_dir}", flush=True)

    # Also build `data/mix/mix21-anneal.json` from `data/mix/mix20-anneal.json` using the exact same mix21 files!
    src_anneal = mix_dir / "mix20-anneal.json"
    out_anneal = mix_dir / "mix21-anneal.json"
    if src_anneal.exists():
        # Map canonical stem -> rebuilt mix21 part metadata
        mix21_by_stem = {}
        ex_part_meta = None
        for p in out_data["parts"]:
            if p["file"].startswith("../mix21/train/"):
                if p["file"].endswith("/user_exemplars-train.txt"):
                    ex_part_meta = copy.deepcopy(p)
                else:
                    mix21_by_stem[_canon_stem(p["file"])] = copy.deepcopy(p)
        an_data = json.loads(src_anneal.read_text(encoding="utf-8"))
        an_data["format"] = (
            "mix21 Stage-2c cooldown/anneal raw-UTF-8 corpus: mix20-anneal + zero-LLM grounded Wikipedia "
            "<|load|>/<|sheet|> injection on 12 factual QA/chat sources + live Data Studio exemplars (in-place overrides)"
        )
        n_an_swapped = 0
        for p in an_data["parts"]:
            st = _canon_stem(p["file"])
            if st in mix21_by_stem:
                m = mix21_by_stem[st]
                keep_share = p["share"]
                p["file"] = m["file"]
                p["name"] = m["name"]
                p["start"] = m["start"]
                p["end"] = m["end"]
                p["sha256"] = m["sha256"]
                p["tok_per_text"] = m["tok_per_text"]
                p["tok_per_text_full"] = m["tok_per_text_full"]
                p["tokens_M"] = m["tokens_M"]
                p["dm_loads"] = copy.deepcopy(m["dm_loads"])
                p["share"] = keep_share
                n_an_swapped += 1
        if ex_part_meta is not None:
            ex_share = float(ex_part_meta["share"])
            for p in an_data["parts"]:
                if "climbmix_ext" in p["file"]:
                    p["share"] = round(float(p["share"]) - ex_share, 4)
                    break
            an_data["parts"].append(ex_part_meta)
        an_data["total_share"] = round(sum(float(p["share"]) for p in an_data["parts"]), 4)
        an_data["total_docs"] = sum(int(p.get("end", 0)) - int(p.get("start", 0)) for p in an_data["parts"])
        out_anneal.write_text(json.dumps(an_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out_anneal} (parts={len(an_data['parts'])}, swapped={n_an_swapped}, total_share={an_data['total_share']}, total_docs={an_data['total_docs']:,})", flush=True)

    # End-to-end Corpus + _encode_reply + story_conv verification!
    vocab = Vocab()
    corp = Corpus(str(out_manifest))
    if out_anneal.exists():
        corp_an = Corpus(str(out_anneal))
        print(f"  [VERIFIED] Corpus({out_anneal.name}) loaded {len(corp_an._parts)} parts cleanly.", flush=True)
    r_chk = random.Random(21)
    for check_bn in ("alpaca_cleaned_unified_dm-train.txt", "oasst1_dm-train.txt", "hotpot_clues_cot_dm-train.txt"):
        p_check = out_dir / check_bn
        checked = 0
        for rec in p_check.read_text(encoding="utf-8").split("<|endoftext|>"):
            if "<|load|>" not in rec or "<|reply|>" not in rec:
                continue
            _, _, ans = rec.partition("<|reply|>")
            tail, tail_mask, final_ans, t_loads, t_sheets = _encode_reply(
                r_chk, check_bn, ans.strip(), vocab, think_story=0.75, allow_loads=True
            )
            assert len(tail) == len(tail_mask), f"mask mismatch on {check_bn}"
            assert t_loads and t_sheets, f"missing loads/sheets on {check_bn}: {t_loads}, {list(t_sheets)}"
            checked += 1
            if checked >= 10:
                break
        assert checked >= 5, f"expected >=5 <load> records in {check_bn}, got {checked}"
        print(f"  [VERIFIED] _encode_reply parsed {checked} <load> records from {check_bn} into real sheets + loads!", flush=True)

    conv = story_conv(r_chk, corp, 2048, vocab, think_story=0.75)
    print(f"  [VERIFIED] Corpus({out_manifest.name}) loaded {len(corp._parts)} parts; sample story_conv toks={sum(len(t.toks) for t in conv.turns)} turns={len(conv.turns)} sheets={len(conv.sheets)}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
