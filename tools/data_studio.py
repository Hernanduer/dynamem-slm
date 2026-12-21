#!/usr/bin/env python3
"""Launch the SLM Data & CoT Studio web application (or run headless export).

Examples:
    # Start web server (accessible at http://localhost:8765):
    .venv/bin/python tools/data_studio.py --host 0.0.0.0 --port 8765

    # Headless export of saved CoT exemplars & synthetic blueprints:
    .venv/bin/python tools/data_studio.py --export
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent))

from data_studio.catalog import DataStudio
from data_studio.server import create_server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SLM Data & CoT Studio web app & exporter")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default 0.0.0.0 for WSL/localhost)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    ap.add_argument("--code-root", type=Path, default=None, help="Path containing slm/tasks.py")
    ap.add_argument("--repo-root", type=Path, default=None, help="Path containing data/ and runs/")
    ap.add_argument("--store-dir", type=Path, default=None, help="Override annotation store directory")
    ap.add_argument("--export", action="store_true", help="Export saved exemplars & synthetic blueprints and exit")
    a = ap.parse_args(argv)

    if a.export:
        studio = DataStudio(code_root=a.code_root, repo_root=a.repo_root, store_dir=a.store_dir)
        res = studio.export_bundle()
        print(json.dumps(res, indent=2))
        return 0

    httpd, studio = create_server(
        host=a.host, port=a.port,
        code_root=a.code_root, repo_root=a.repo_root, store_dir=a.store_dir,
    )
    print(
        f"SLM Data & CoT Studio running at http://localhost:{a.port} (bound {a.host}:{a.port})\n"
        f"  tokenizer : {studio._tok_name}\n"
        f"  code_root : {studio.code_root}\n"
        f"  data_root : {studio.data_root}\n"
        f"  store_dir : {studio.store_dir}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SLM Data & CoT Studio.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
