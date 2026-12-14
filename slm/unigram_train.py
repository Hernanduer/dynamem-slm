"""Zero-dependency Kudo (2018) EM trainer for slm's 3-band UTF-8 Byte-Fallback Unigram vocabulary.

Usage:
    .venv/bin/python -m slm.unigram_train --mix data/mix/mix18-train.json --out runs/diag/words/unigram24k-mix18.json
"""
import argparse
import array
from collections import Counter
import ctypes
import json
import math
from pathlib import Path
import random
import re
import time

from slm.tok import VOCAB, Vocab, _load_unigram_lib, pretokenize_utf8

_PROTO_RE = re.compile(r"<\|(?:endoftext|user|asst|reply|think|/think)\|>")

_PINNED_GAP = (
    b"->", b"...", b"==", b"!=", b"<=", b">=", b"::", b":=", b"//", b"**",
    b"'s", b"'t", b"'re", b"'ve", b"'ll", b"'d", b"'m",
    b"\xe2\x80\x99s", b"\xe2\x80\x99t", b"\xe2\x80\x99re", b"\xe2\x80\x99ve",
    b"\xe2\x80\x99ll", b"\xe2\x80\x99d", b"\xe2\x80\x99m",
    b"\n\n", b"  ", b"    ",
    b"\xe2\x80\x94", b"\xe2\x80\x93", b"\xe2\x80\x9c", b"\xe2\x80\x9d",
    b"\xe2\x80\x98", b"\xe2\x80\x99", b"\xe2\x80\xa6",
)


def _utf8_char_bounds(b):
    """Byte offsets of every UTF-8 codepoint boundary in `b` (including len(b))."""
    offs = [i for i, x in enumerate(b) if (x & 0xC0) != 0x80]
    offs.append(len(b))
    return offs


def _sample_mix_chunks(mix_path, target_mb=90.0, seed=42):
    """Stratified-sample text proportional to mix JSON `share`s and aggregate `(word_counts, gap_counts)`."""
    rng = random.Random(seed)
    mp = Path(mix_path)
    spec = json.loads(mp.read_text(encoding="utf-8"))
    parts = spec["parts"]
    tot_share = sum(float(p["share"]) for p in parts)
    target_bytes = int(target_mb * 1_000_000)

    word_counts = Counter()
    gap_counts = Counter()
    samples_by_part = {}
    total_read = 0

    for part in parts:
        name = part["name"]
        share = float(part["share"]) / tot_share
        want = max(40_000, int(target_bytes * share))
        rel = part.get("file") or part.get("path")
        fpath = Path(rel)
        if not fpath.is_absolute():
            # Resolve relative to manifest directory first (mix17/mix18 convention: "../mix17/train/...")
            for base in (mp.parent, mp.parent.parent.parent, Path.cwd()):
                cand = (base / fpath).resolve()
                if cand.exists():
                    fpath = cand
                    break
        if not fpath.exists():
            print(f"  [warn] missing part {name}: {fpath}", flush=True)
            continue
        fsize = fpath.stat().st_size
        if fsize <= 0:
            continue
        # Sample up to 16 evenly-spaced windows across large files so every part is unbiased
        n_win = 1 if fsize <= want else min(24, max(4, want // 250_000))
        win_sz = min(fsize, max(16_384, want // n_win))
        chunks = []
        with fpath.open("rb") as f:
            if n_win == 1:
                chunks.append(f.read(fsize))
            else:
                stride = max(1, (fsize - win_sz) // n_win)
                for k in range(n_win):
                    off = min(fsize - win_sz, k * stride + rng.randrange(0, max(1, stride // 3)))
                    f.seek(off)
                    raw = f.read(win_sz)
                    # Trim partial first/last UTF-8 lines
                    nl0 = raw.find(b"\n")
                    nl1 = raw.rfind(b"\n")
                    if 0 <= nl0 < nl1:
                        raw = raw[nl0 + 1:nl1]
                    chunks.append(raw)
        buf_txt = b"\n".join(chunks).decode("utf-8", "ignore")
        buf_txt = _PROTO_RE.sub(" ", buf_txt)
        total_read += len(buf_txt.encode("utf-8"))
        # Keep a 20KB snippet per part for fertility diagnostics
        samples_by_part[name] = buf_txt[:20_000]
        for kind, ch in pretokenize_utf8(buf_txt):
            if kind == "word":
                word_counts[ch] += 1
            elif kind == "gap":
                gap_counts[ch] += 1
    return word_counts, gap_counts, samples_by_part, total_read


def _run_cpp_em(mode, chunk_items, piece_items, target_size, shrink=0.78, sub_iters=2, final_iters=4):
    """Call `utok_train_em` in `libunigram_fast.so`.
    `chunk_items`: list of `(bytes, float_freq)`
    `piece_items`: list of `(bytes, kind_0_or_1, pinned_0_or_1, init_score)`
    Returns list of `(bytes, kind, final_score)` for active pieces."""
    lib = _load_unigram_lib()
    assert lib is not None, "g++ / libunigram_fast.so is required to train the Unigram tokenizer"

    c_blob = bytearray()
    c_offs = array.array("i")
    c_freqs = array.array("d")
    for ch, fr in chunk_items:
        c_offs.append(len(c_blob))
        c_blob.extend(ch)
        c_freqs.append(float(fr))
    c_offs.append(len(c_blob))
    c_arr = array.array("B", c_blob if c_blob else b"\x00")

    p_blob = bytearray()
    p_offs = array.array("i")
    p_kind = array.array("B")
    p_pin = array.array("B")
    p_scores = array.array("d")
    p_active = array.array("B")
    for pb, k, pin, sc in piece_items:
        p_offs.append(len(p_blob))
        p_blob.extend(pb)
        p_kind.append(int(k))
        p_pin.append(int(pin))
        p_scores.append(float(sc))
        p_active.append(1)
    p_offs.append(len(p_blob))
    p_arr = array.array("B", p_blob if p_blob else b"\x00")

    kept = lib.utok_train_em(
        int(mode),
        len(chunk_items),
        c_arr.buffer_info()[0],
        c_offs.buffer_info()[0],
        c_freqs.buffer_info()[0],
        len(piece_items),
        p_arr.buffer_info()[0],
        p_offs.buffer_info()[0],
        p_kind.buffer_info()[0],
        p_pin.buffer_info()[0],
        p_scores.buffer_info()[0],
        p_active.buffer_info()[0],
        int(target_size),
        float(shrink),
        int(sub_iters),
        int(final_iters),
    )
    out = []
    for i, (pb, k, _, _) in enumerate(piece_items):
        if p_active[i]:
            out.append((pb, k, float(p_scores[i])))
    assert len(out) == kept
    return out


def train_unigram(
    mix_path,
    out_path,
    vocab_size=24576,
    n_gap=1792,
    sample_mb=90.0,
    seed=42,
    exclude_t4_oov=True,
):
    """Train a 3-band UTF-8 Byte-Fallback Unigram tokenizer and write it to `out_path`."""
    t0 = time.time()
    print(f"[unigram_train] sampling ~{sample_mb:.0f} MB stratified from {mix_path}...", flush=True)
    word_counts, gap_counts, samples_by_part, total_bytes = _sample_mix_chunks(mix_path, sample_mb, seed)
    print(
        f"[unigram_train] sampled {total_bytes / 1e6:.2f} MB in {time.time() - t0:.1f}s: "
        f"{len(word_counts):,} unique words ({sum(word_counts.values()):,} occ), "
        f"{len(gap_counts):,} unique gaps ({sum(gap_counts.values()):,} occ)",
        flush=True,
    )

    # Collect OOV exclusion names and core task words from slm.tasks
    excluded_words = set()
    pinned_words = set()
    try:
        import slm.tasks as T
        if exclude_t4_oov:
            for nm in T.T4_OOV_NAMES:
                excluded_words.add(nm.encode("utf-8"))
                excluded_words.add(nm.lower().encode("utf-8"))
        for pool in (T.WORDS, T.ATTRS, T.COLORS, T.ANIMALS, T.FOODS, T.PEOPLE, T.THINGS, T.PREPS):
            for w in pool:
                if w.isascii() and w.isalpha() and w.islower():
                    pinned_words.add(w.encode("utf-8"))
        for extra in ("yes", "no", "true", "false", "nothing", "unknown", "ok", "none", "both", "neither", "not"):
            pinned_words.add(extra.encode("utf-8"))
    except Exception as exc:
        print(f"[unigram_train] note: could not import slm.tasks pools ({exc})", flush=True)

    # ---- Band 0 (Gap) seed + EM ----
    t1 = time.time()
    gap_sub = Counter()
    for ch, cnt in gap_counts.items():
        if len(ch) > 48:
            continue
        bounds = _utf8_char_bounds(ch)
        nc = len(bounds) - 1
        # Full gap chunk + char-aligned substrings up to 12 bytes
        for i in range(nc):
            bi = bounds[i]
            for j in range(i + 1, min(nc + 1, i + 9)):
                bj = bounds[j]
                if bj - bi < 2 or bj - bi > 16:
                    continue
                sub = ch[bi:bj]
                if any(48 <= x <= 57 for x in sub):
                    continue
                gap_sub[sub] += cnt

    gap_seed = {}
    for pb in _PINNED_GAP:
        gap_seed[pb] = (1, max(100, gap_sub.get(pb, 100)))
    for pb, cnt in gap_sub.most_common(6500):
        if pb not in gap_seed:
            gap_seed[pb] = (0, cnt)
    tot_g = sum(v[1] for v in gap_seed.values()) + 1.0
    gap_pieces = [(pb, 0, pin, math.log((cnt + 1.0) / tot_g)) for pb, (pin, cnt) in gap_seed.items()]
    # Keep top 40,000 most frequent gap chunks for EM speed
    gap_chunks = [(ch, float(cnt)) for ch, cnt in gap_counts.most_common(40_000) if len(ch) <= 64]
    kept_gap = _run_cpp_em(0, gap_chunks, gap_pieces, target_size=n_gap, shrink=0.75, sub_iters=2, final_iters=4)
    kept_gap.sort(key=lambda x: (-x[2], x[0]))
    print(f"[unigram_train] Band 0 (gap): {len(gap_pieces):,} -> {len(kept_gap):,} in {time.time() - t1:.1f}s", flush=True)

    # ---- Band 1 + Band 2 (Word) seed + EM ----
    t2 = time.time()
    n_word_target = vocab_size - len(kept_gap)
    # Keep top 250,000 unique words (covers >99.3% of all word occurrences!)
    top_words = [(w, float(cnt)) for w, cnt in word_counts.most_common(250_000) if 1 <= len(w) <= 32]
    b2_cand = Counter()
    b1_cand = Counter()

    for w, cnt in top_words:
        icnt = int(cnt)
        bounds = _utf8_char_bounds(w)
        nc = len(bounds) - 1
        # Whole word (Band 2)
        if len(w) <= 20 and w not in excluded_words:
            b2_cand[w] += icnt
        # Word-start prefixes (Band 2, length 2..10 bytes)
        for j in range(1, min(nc, 9)):
            bj = bounds[j]
            if 2 <= bj <= 10:
                pref = w[:bj]
                if pref not in excluded_words:
                    b2_cand[pref] += icnt
        # Continuation substrings (Band 1, starting at char index >= 1, length 2..10 bytes)
        if nc >= 2:
            for i in range(1, nc):
                bi = bounds[i]
                for j in range(i + 1, min(nc + 1, i + 8)):
                    bj = bounds[j]
                    if 2 <= bj - bi <= 10:
                        b1_cand[w[bi:bj]] += icnt

    # Build initial Word seed (~65k Band 2 + ~25k Band 1)
    b2_seed = {}
    # Mandatory 52 single ASCII letters (pinned!)
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
        b = ch.encode("ascii")
        b2_seed[b] = (1, max(1000, word_counts.get(b, 1000)))
    for b in pinned_words:
        if b not in excluded_words:
            b2_seed[b] = (1, max(200, b2_cand.get(b, 200)))
    # Top whole words first (up to 48,000), then prefixes up to 65,000 total Band 2
    for w, cnt in word_counts.most_common(55_000):
        if len(b2_seed) >= 48_000:
            break
        if 2 <= len(w) <= 20 and w not in excluded_words and w not in b2_seed:
            b2_seed[w] = (0, cnt)
    for pref, cnt in b2_cand.most_common(45_000):
        if len(b2_seed) >= 65_000:
            break
        if pref not in b2_seed and pref not in excluded_words:
            b2_seed[pref] = (0, cnt)

    b1_seed = {}
    for sub, cnt in b1_cand.most_common(25_000):
        b1_seed[sub] = (0, cnt)

    tot_w = sum(v[1] for v in b2_seed.values()) + sum(v[1] for v in b1_seed.values()) + 1.0
    word_pieces = []
    for pb, (pin, cnt) in b2_seed.items():
        word_pieces.append((pb, 1, pin, math.log((cnt + 1.0) / tot_w)))
    for pb, (pin, cnt) in b1_seed.items():
        word_pieces.append((pb, 0, pin, math.log((cnt + 1.0) / tot_w)))

    print(
        f"[unigram_train] Band 1+2 seed: {len(b1_seed):,} cont + {len(b2_seed):,} word_start = {len(word_pieces):,} -> target {n_word_target:,}",
        flush=True,
    )
    kept_word = _run_cpp_em(1, top_words, word_pieces, target_size=n_word_target, shrink=0.78, sub_iters=2, final_iters=4)
    kept_b1 = [x for x in kept_word if x[1] == 0]
    kept_b2 = [x for x in kept_word if x[1] == 1]
    kept_b1.sort(key=lambda x: (-x[2], x[0]))
    kept_b2.sort(key=lambda x: (-x[2], x[0]))
    print(
        f"[unigram_train] Band 1+2 done in {time.time() - t2:.1f}s: "
        f"{len(kept_b1):,} cont + {len(kept_b2):,} word_start = {len(kept_word):,}",
        flush=True,
    )

    # Assemble 3 contiguous bands
    pieces = [x[0] for x in kept_gap] + [x[0] for x in kept_b1] + [x[0] for x in kept_b2]
    scores = [x[2] for x in kept_gap] + [x[2] for x in kept_b1] + [x[2] for x in kept_b2]
    lex_min_id = VOCAB + len(kept_gap)
    word_min_id = lex_min_id + len(kept_b1)
    tok = Vocab.unigram(pieces, scores, lex_min_id, word_min_id, use_cpp=True)
    tok.save_file(out_path)
    print(
        f"[unigram_train] saved {out_path}: W={len(tok):,} (total={VOCAB + len(tok):,}) "
        f"| Band0={len(kept_gap):,} Band1={len(kept_b1):,} Band2={len(kept_b2):,} "
        f"| plain={len(tok.plain):,} | lex_min={lex_min_id} word_min={word_min_id}",
        flush=True,
    )

    # Verify roundtrip, C++ == Python parity, fertility & OOV defs
    tok_py = Vocab.unigram(pieces, scores, lex_min_id, word_min_id, use_cpp=False)
    tot_chars = tot_bytes = tot_toks = 0
    b_raw = b_0 = b_1 = b_2 = 0
    per_part = []
    for name, txt in samples_by_part.items():
        ids_cpp = tok.enc(txt)
        # Check exact roundtrip on every single part sample!
        dec = tok.dec(ids_cpp)
        assert dec == txt, f"roundtrip mismatch on {name}!"
        # Check C++ == Python exact parity on first 2KB of every part
        sub = txt[:2000]
        assert tok.enc(sub) == tok_py.enc(sub), f"C++ vs Python parity mismatch on {name}!"
        nc, nb, nt = len(txt), len(txt.encode("utf-8")), len(ids_cpp)
        tot_chars += nc
        tot_bytes += nb
        tot_toks += nt
        for t in ids_cpp:
            if t < 256:
                b_raw += 1
            elif t < lex_min_id:
                b_0 += 1
            elif t < word_min_id:
                b_1 += 1
            else:
                b_2 += 1
        per_part.append((nc / max(1, nt), name, nc, nt))

    print(
        f"[unigram_train] sample fertility: {tot_chars / max(1, tot_toks):.3f} chars/tok, "
        f"{tot_bytes / max(1, tot_toks):.3f} bytes/tok | "
        f"raw={100 * b_raw / tot_toks:.1f}% Band0={100 * b_0 / tot_toks:.1f}% "
        f"Band1={100 * b_1 / tot_toks:.1f}% Band2={100 * b_2 / tot_toks:.1f}%",
        flush=True,
    )
    per_part.sort()
    print("[unigram_train] lowest 8 parts (chars/tok): " + ", ".join(f"{nm}={r:.2f}" for r, nm, _, _ in per_part[:8]), flush=True)
    print("[unigram_train] highest 8 parts (chars/tok): " + ", ".join(f"{nm}={r:.2f}" for r, nm, _, _ in per_part[-8:]), flush=True)

    try:
        from slm.stories import WikiSheets
        oov_tr = WikiSheets.load_oov_defs(tok, "train")
        oov_he = WikiSheets.load_oov_defs(tok, "held")
        print(f"[unigram_train] WikiSheets oov_defs: train={len(oov_tr):,}, held={len(oov_he):,}", flush=True)
    except Exception as exc:
        print(f"[unigram_train] oov_defs check skipped ({exc})", flush=True)
    return tok


def main():
    ap = argparse.ArgumentParser(description="Train slm 3-band UTF-8 Byte-Fallback Unigram vocabulary")
    ap.add_argument("--mix", required=True, help="path to mix JSON manifest (e.g. data/mix/mix18-train.json)")
    ap.add_argument("--out", required=True, help="output Unigram JSON path")
    ap.add_argument("--vocab-size", type=int, default=24576, help="number of learned pieces above VOCAB=272 (default 24576)")
    ap.add_argument("--n-gap", type=int, default=1792, help="Band 0 non-lexical gap piece budget (default 1792)")
    ap.add_argument("--sample-mb", type=float, default=90.0, help="MB of stratified text to sample (default 90)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    train_unigram(args.mix, args.out, vocab_size=args.vocab_size, n_gap=args.n_gap, sample_mb=args.sample_mb, seed=args.seed)


if __name__ == "__main__":
    main()
