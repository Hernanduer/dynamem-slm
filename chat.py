"""Talk to a trained model. Its tool calls act on the files in --dir and nowhere else.

    python chat.py runs/v0/model.pt --dir sandbox

Commands:
    /ingest NAME FILE   turn a fact sheet in --dir into the memory set NAME, which the model can <load>
    /sets, /files       list memory sets, list files
    /save PATH, /load PATH   the conversation's memory (KV window plus overlay)
    /temp X             sampling temperature: 0 for exact work, about 0.7 for stories
    /reset, /quit
"""
import argparse

import torch

from slm.harness import DirFS, Session, SetDir, ToolError, ingest
from slm.model import load
from slm.tok import SPECIAL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--dir", default="sandbox")
    ap.add_argument("--sets", default="sets", help="directory of memory sets")
    ap.add_argument("--thr", type=float, default=0.5, help="halt threshold; higher thinks longer")
    ap.add_argument("--temp", type=float, default=0.0, help="sampling temperature; 0 always takes the likeliest token")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, fs, sets = load(a.ckpt, dev), DirFS(a.dir), SetDir(a.sets)
    sess = Session(model, fs, sets, thr=a.thr, temp=a.temp)
    print(f"{model.n_params():,} parameters. files in {fs.root}, memory sets in {sets.root}. /quit to leave.")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        cmd, _, arg = text.partition(" ")
        if not text:
            continue
        if cmd == "/quit":
            break
        if cmd == "/reset":
            sess = Session(model, fs, sets, thr=a.thr, temp=a.temp)
        elif cmd == "/files":
            print(" ".join(fs.ls()) or "(none)")
        elif cmd == "/sets":
            print(" ".join(sets.names()) or "(none)")
        elif cmd == "/ingest" and len(arg.split()) == 2:
            name, path = arg.split()
            try:
                sets[name] = ingest(model, fs.read(path))
                print(f"memory set {name} written from {path}")
            except (ToolError, ValueError) as e:
                print(f"error: {e}")
        elif cmd == "/save" and arg:
            torch.save({**sess.state, "loaded": sorted(sess.stream.loaded)}, arg)
        elif cmd == "/load" and arg:
            state = torch.load(arg, map_location=dev)
            if any(isinstance(kv, list) for kv in state["kv"]):  # the state's layout changed on 2026-11-16 (see `SLM.step`)
                print("error: that session was saved by an older version of the code and cannot be carried on")
                continue
            loaded = set(state.pop("loaded", ()))
            sess = Session(model, fs, sets, state, a.thr, a.temp)
            sess.stream.loaded = loaded
        elif cmd == "/temp" and arg.replace(".", "", 1).isdigit():
            sess.temp = a.temp = float(arg)
        elif cmd.startswith("/"):
            print("commands: /ingest NAME FILE  /sets  /files  /save PATH  /load PATH  /temp X  /reset  /quit")
        else:
            pos, passes = sess.state["pos"], float(sess.state["passes"])
            answer, calls = sess.send(text)
            for op, args, ok, result in calls:
                print(f"  {SPECIAL[op]}{model.tok.dec(args)} -> {'' if ok else 'error: '}{result!r}")
            for chain in sess.thoughts:  # what the passes said before a token, a step each
                print("  thought: " + " | ".join(model.tok.dec(item).strip() for item in chain))
            print(answer)
            n = sess.state["pos"] - pos
            print(f"  [{n} tokens, {(float(sess.state['passes']) - passes) / n:.2f} loops/token, "
                  f"position {sess.state['pos']}, overlay norm {sess.state['dM'].norm():.2f}]")


if __name__ == "__main__":
    main()
