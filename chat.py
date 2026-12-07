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
import datetime
import json
import os
import re
from pathlib import Path

import torch

from slm.cache import Window
from slm.harness import DirFS, Session, SetDir, ToolError, ingest
from slm.model import load
from slm.tok import SPECIAL

_SESSION_RE = re.compile(r"^session_(\d+)\.json$")
_HELP = "commands: /ingest NAME FILE  /sets  /files  /save PATH  /load PATH  /temp X  /rep X  /topp X  /minp X  /ngram N  /prior-ngram N  /reset  /quit"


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
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, fs, sets = load(a.ckpt, dev), DirFS(a.dir), SetDir(a.sets)

    def make_sess(state=None):
        return Session(model, fs, sets, state=state, thr=a.thr, temp=a.temp,
                       top_p=a.top_p, min_p=a.min_p, rep_penalty=a.rep, no_repeat_ngram=a.ngram,
                       no_repeat_prior_ngram=a.prior_ngram)

    sess = make_sess()
    transcript = Transcript({
        "ckpt": str(a.ckpt),
        "params": model.n_params(),
        "device": dev,
        "thr": a.thr,
        "temp": a.temp,
        "rep_penalty": a.rep,
        "top_p": a.top_p,
        "min_p": a.min_p,
        "no_repeat_ngram": a.ngram,
        "no_repeat_prior_ngram": a.prior_ngram,
        "dir": str(fs.root),
        "sets": str(sets.root),
    })

    def log_cmd(text, output, print_out=False):
        if print_out:
            print(output)
        transcript.record({"type": "command", "input": text, "output": output})

    print(f"{model.n_params():,} parameters. files in {fs.root}, memory sets in {sets.root}. "
          f"logging to {transcript.path}. /quit to leave.")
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
                torch.save({**sess.state, "loaded": sorted(sess.stream.loaded)}, arg)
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
            elif cmd.startswith("/"):
                log_cmd(text, _HELP, print_out=True)
            else:
                pos, passes = sess.state["pos"], float(sess.state["passes"])
                answer, calls = sess.send(text)
                call_records = []
                for op, args, ok, result in calls:
                    arg_text = model.tok.dec(args)
                    print(f"  {SPECIAL[op]}{arg_text} -> {'' if ok else 'error: '}{result!r}")
                    res_val = result if isinstance(result, (str, int, float, bool, type(None))) else repr(result)
                    call_records.append({"op": SPECIAL[op], "args": arg_text, "ok": bool(ok), "result": res_val})
                think_records = [model.tok.dec(blk).strip() for blk in getattr(sess, "think_blocks", ())]
                for blk in think_records:
                    print("  think: " + " ".join(blk.splitlines()))
                thought_records = []
                for chain in sess.thoughts:  # what the passes said before a token, a step each
                    steps = [model.tok.dec(item).strip() for item in chain]
                    print("  thought: " + " | ".join(steps))
                    thought_records.append(steps)
                print(answer)
                n = sess.state["pos"] - pos
                lpt = (float(sess.state["passes"]) - passes) / max(n, 1)
                norm = float(sess.state["dM"].norm())
                print(f"  [{n} tokens, {lpt:.2f} loops/token, position {sess.state['pos']}, overlay norm {norm:.2f}]")
                transcript.record({
                    "type": "turn",
                    "input": text,
                    "calls": call_records,
                    "think": think_records,
                    "thoughts": thought_records,
                    "answer": answer,
                    "tokens": n,
                    "loops_per_token": round(lpt, 4),
                    "pos": sess.state["pos"],
                    "overlay_norm": round(norm, 4),
                })
    finally:
        transcript.close()


if __name__ == "__main__":
    main()
