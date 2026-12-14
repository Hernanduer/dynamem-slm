"""Talk to a trained model. Its tool calls act on the files in --dir and nowhere else.

    python chat.py runs/v0/model.pt --dir sandbox

Transcripts are logged automatically to cwd/.slm/transcript/session_1.json (incrementing per session).

Commands:
    /ingest NAME FILE   turn a fact sheet in --dir into the memory set NAME, which the model can <load>
    /sets, /files       list memory sets, list files
    /save PATH, /load PATH   the conversation's memory (KV window plus overlay)
    /temp X, /rep X, /topp X, /minp X, /ngram N   decoding controls
    /reset, /quit
"""
import argparse
from contextlib import nullcontext
import datetime
import json
import os
import re
import time
from pathlib import Path

import torch

from slm.cache import Window
from slm.harness import DirFS, Session, SetDir, ToolError, WikiSetStore, ingest
from slm.model import load
from slm.tok import ASST, BOS, SPECIAL, USER
from slm.wiki import DEFAULT_WIKI_DB, LocalWikiIndex

_SESSION_RE = re.compile(r"^session_(\d+)\.json$")
_HELP = "commands: /ingest NAME FILE  /sets  /files  /save PATH  /load PATH  /wiki-live on|off  /temp X  /rep X  /topp X  /minp X  /ngram N  /prior-ngram N  /reset  /quit"


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def open_transcript(cwd=None):
    """Create the next unused `<cwd>/.slm/transcript/session_<N>.json` (N >= 1) exclusively and return its Path."""
    root = (Path.cwd() if cwd is None else Path(cwd)) / ".slm" / "transcript"
    root.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for p in root.iterdir() if (m := _SESSION_RE.match(p.name))]
    n = max(nums, default=0) + 1
    while True:
        path = root / f"session_{n}.json"
        try:
            with path.open("x", encoding="utf-8") as fh:
                fh.write("{}\n")
            return path
        except FileExistsError:
            n += 1


class Transcript:
    """Auto-flushed JSON session transcript written atomically after every event."""

    def __init__(self, meta, cwd=None):
        self.path = open_transcript(cwd)
        self.data = {"started": _now(), **meta, "turns": []}
        self.flush()

    def record(self, entry):
        self.data["turns"].append({"ts": _now(), **entry})
        self.flush()

    def close(self):
        self.data["ended"] = _now()
        self.flush()

    def flush(self):
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dir", default="sandbox")
    ap.add_argument("--sets", default="sets", help="directory of memory sets")
    ap.add_argument("--thr", type=float, default=0.5, help="halt threshold; higher thinks longer")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature; 0 always takes the likeliest token")
    ap.add_argument("--rep", "--rep-penalty", dest="rep", type=float, default=1.12, help="repetition penalty on non-digit answer tokens (1.0 disables)")
    ap.add_argument("--top-p", type=float, default=0.9, help="nucleus sampling cutoff when temp > 0")
    ap.add_argument("--min-p", type=float, default=0.05, help="min-p sampling cutoff when temp > 0")
    ap.add_argument("--ngram", "--no-repeat-ngram", dest="ngram", type=int, default=4, help="block repeated word n-grams in an answer (0 disables)")
    ap.add_argument("--prior-ngram", "--no-repeat-prior-ngram", dest="prior_ngram", type=int, default=6,
                    help="block verbatim n-grams copied from prior assistant turns (0 disables)")
    ap.add_argument("--max-gen", type=int, default=1280, help="max generated tokens per turn including <think>")
    ap.add_argument("--max-think", type=int, default=512, help="max tokens inside a <think> block before auto-closing")
    ap.add_argument("--wiki-db", default=str(DEFAULT_WIKI_DB),
                    help="offline SQLite Wikipedia index for grounded <load> lookups ('' disables)")
    ap.add_argument("--wiki-live", action="store_true",
                    help="opt-in live Wikipedia REST API fallback on local <load> miss (caches into --sets)")
    ap.add_argument("--bf16", action="store_true",
                    help="opt-in bf16 autocast on CUDA (native fp32 + bf16 KV cache is faster at B=1 on desktop GPUs)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = (dev == "cuda" and a.bf16 and torch.cuda.is_bf16_supported())
    model, fs, set_dir = load(a.ckpt, dev), DirFS(a.dir), SetDir(a.sets)
    model.requires_grad_(False)
    if dev == "cuda":
        # Warm Triton decode kernels (1-pass + multi-pass) once at startup so Turn 1 runs at full speed.
        _w_ac = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with _w_ac:
            _wst = model.init_state(1, torch.device(dev))
            _wt = torch.tensor([[BOS, USER, 65]], dtype=torch.long, device=dev)
            model.prefill(_wt, _wst, overlay=True)
            _wasst = torch.tensor([ASST], dtype=torch.long, device=dev)
            model.step(_wasst, _wst, overlay=True, thr=0.0, pad_thoughts=False)
            model.step(_wt[:, -1], _wst, overlay=True, thr=0.99, pad_thoughts=False)
            del _wst, _wt, _wasst
    wiki_idx = LocalWikiIndex(a.wiki_db) if (a.wiki_db and os.path.isfile(a.wiki_db)) else None
    sets = WikiSetStore(model, set_dir, wiki_index=wiki_idx, live=a.wiki_live) if (wiki_idx is not None or a.wiki_live) else set_dir

    def make_sess(state=None):
        return Session(model, fs, sets, state=state, thr=a.thr, temp=a.temp,
                       max_gen=a.max_gen, max_think=a.max_think,
                       top_p=a.top_p, min_p=a.min_p, rep_penalty=a.rep, no_repeat_ngram=a.ngram,
                       no_repeat_prior_ngram=a.prior_ngram)

    sess = make_sess()
    transcript = Transcript({
        "ckpt": str(a.ckpt),
        "params": model.n_params(),
        "device": dev,
        "bf16": use_bf16,
        "thr": a.thr,
        "temp": a.temp,
        "rep_penalty": a.rep,
        "top_p": a.top_p,
        "min_p": a.min_p,
        "no_repeat_ngram": a.ngram,
        "no_repeat_prior_ngram": a.prior_ngram,
        "wiki_db": str(a.wiki_db) if wiki_idx is not None else "",
        "wiki_live": bool(a.wiki_live),
        "dir": str(fs.root),
        "sets": str(sets.root),
    })

    def log_cmd(text, output, print_out=False):
        if print_out:
            print(output)
        transcript.record({"type": "command", "input": text, "output": output})

    wiki_desc = (f"offline wiki ({len(wiki_idx):,} articles)" + (" + live fallback" if a.wiki_live else "")
                 if wiki_idx is not None else ("live wiki fallback" if a.wiki_live else "local sets only"))
    print(f"{model.n_params():,} parameters. files in {fs.root}, memory sets in {sets.root} ({wiki_desc}). "
          f"logging to {transcript.path}. /quit to leave.")
    # Keep a single outer autocast context open across the entire REPL so cached BF16 weight projections
    # stay alive at fixed addresses across turns (safe with persistent per-state CUDA Graphs).
    ac_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    ac_ctx.__enter__()
    try:
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            cmd, _, arg = text.partition(" ")
            if not text:
                continue
            if cmd == "/quit":
                log_cmd(text, "quit")
                break
            if cmd == "/reset":
                sess = make_sess()
                log_cmd(text, "session reset")
            elif cmd == "/files":
                log_cmd(text, " ".join(fs.ls()) or "(none)", print_out=True)
            elif cmd == "/sets":
                log_cmd(text, " ".join(sets.names()) or "(none)", print_out=True)
            elif cmd == "/ingest" and len(arg.split()) == 2:
                name, path = arg.split()
                try:
                    sets[name] = ingest(model, fs.read(path))
                    log_cmd(text, f"memory set {name} written from {path}", print_out=True)
                except (ToolError, ValueError) as e:
                    log_cmd(text, f"error: {e}", print_out=True)
            elif cmd == "/save" and arg:
                torch.save({**{k: v for k, v in sess.state.items() if k != "_cg"}, "loaded": sorted(sess.stream.loaded)}, arg)
                log_cmd(text, f"saved state -> {arg}")
            elif cmd == "/load" and arg:
                state = torch.load(arg, map_location=dev)
                if Window.stale(state):  # the window's layout changed on 2026-11-16 (slm/cache.py)
                    log_cmd(text, "error: that session was saved by an older version of the code and cannot be carried on",
                            print_out=True)
                    continue
                loaded = set(state.pop("loaded", ()))
                sess = make_sess(state)
                sess.stream.loaded = loaded
                log_cmd(text, f"loaded state <- {arg}")
            elif cmd == "/temp" and arg.replace(".", "", 1).isdigit():
                sess.temp = a.temp = float(arg)
                log_cmd(text, f"temp={sess.temp}")
            elif cmd == "/rep" and arg.replace(".", "", 1).isdigit():
                sess.rep_penalty = a.rep = float(arg)
                log_cmd(text, f"rep_penalty={sess.rep_penalty}")
            elif cmd == "/topp" and arg.replace(".", "", 1).isdigit():
                sess.top_p = a.top_p = float(arg)
                log_cmd(text, f"top_p={sess.top_p}")
            elif cmd == "/minp" and arg.replace(".", "", 1).isdigit():
                sess.min_p = a.min_p = float(arg)
                log_cmd(text, f"min_p={sess.min_p}")
            elif cmd == "/ngram" and arg.isdigit():
                sess.no_repeat_ngram = a.ngram = int(arg)
                log_cmd(text, f"no_repeat_ngram={sess.no_repeat_ngram}")
            elif cmd == "/prior-ngram" and arg.isdigit():
                sess.no_repeat_prior_ngram = a.prior_ngram = int(arg)
                log_cmd(text, f"no_repeat_prior_ngram={sess.no_repeat_prior_ngram}")
            elif cmd == "/wiki-live" and arg.lower() in ("on", "off", "1", "0", "true", "false"):
                want = arg.lower() in ("on", "1", "true")
                a.wiki_live = want
                if isinstance(sets, WikiSetStore):
                    sets.live = want
                elif want:
                    sets = WikiSetStore(model, set_dir, wiki_index=wiki_idx, live=True)
                    sess.stream.sets = sets
                log_cmd(text, f"wiki_live={want}", print_out=True)
            elif cmd.startswith("/"):
                log_cmd(text, _HELP, print_out=True)
            else:
                pos, passes = sess.state["pos"], float(sess.state["passes"])
                t_send = time.perf_counter()
                answer, calls = sess.send(text)
                dt = time.perf_counter() - t_send
                call_records = []
                for op, args, ok, result in calls:
                    arg_text = model.tok.dec(args)
                    res_val = result if isinstance(result, (str, int, float, bool, type(None))) else repr(result)
                    call_records.append({"op": SPECIAL[op], "args": arg_text, "ok": bool(ok), "result": res_val})
                think_records = [model.tok.dec(blk).strip() for blk in getattr(sess, "think_blocks", ())]
                thought_records = [[model.tok.dec(item).strip() for item in chain] for chain in sess.thoughts]
                events = getattr(sess, "events", None) or (
                    [("call", c) for c in calls]
                    + [("thought", c, "outer") for c in sess.thoughts]
                    + [("think", b) for b in getattr(sess, "think_blocks", ())]
                )
                for ev in events:
                    kind = ev[0]
                    if kind == "call":
                        op, args, ok, result = ev[1]
                        print(f"  {SPECIAL[op]}{model.tok.dec(args)} -> {'' if ok else 'error: '}{result!r}")
                    elif kind == "think":
                        blk = model.tok.dec(ev[1]).strip()
                        print("  think: " + " ".join(blk.splitlines()))
                    elif kind == "thought":
                        steps = [model.tok.dec(item).strip() for item in ev[1]]
                        tag = "thought (in think)" if len(ev) > 2 and ev[2] == "in_think" else "thought"
                        print(f"  {tag}: " + " | ".join(steps))
                print(answer)
                n = sess.state["pos"] - pos
                tps = n / max(dt, 1e-6)
                lpt = (float(sess.state["passes"]) - passes) / max(n, 1)
                norm = float(sess.state["dM"].norm())
                print(f"  [{n} tokens, {tps:.1f} tok/s, {lpt:.2f} loops/token, position {sess.state['pos']}, overlay norm {norm:.2f}]")
                transcript.record({
                    "type": "turn",
                    "input": text,
                    "calls": call_records,
                    "think": think_records,
                    "thoughts": thought_records,
                    "answer": answer,
                    "tokens": n,
                    "tok_per_s": round(tps, 2),
                    "loops_per_token": round(lpt, 4),
                    "pos": sess.state["pos"],
                    "overlay_norm": round(norm, 4),
                })
    finally:
        ac_ctx.__exit__(None, None, None)
        transcript.close()


if __name__ == "__main__":
    main()
