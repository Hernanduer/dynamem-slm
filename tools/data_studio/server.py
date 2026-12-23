"""HTTP server for SLM Data & CoT Studio (stdlib ThreadingHTTPServer, zero external deps)."""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import traceback
from urllib.parse import parse_qs, unquote, urlparse

from .catalog import DataStudio, strip_boilerplate

STATIC_DIR = Path(__file__).resolve().parent / "static"


def make_handler(studio: DataStudio):
    class StudioHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            # Keep server stdout concise; errors still print via log_error
            pass

        def _send_json(self, payload: object, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            if n > 8 * 1024 * 1024:
                raise ValueError("Request body too large (>8 MB)")
            raw = self.rfile.read(n)
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, req_path: str) -> None:
            rel = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
            cand = (STATIC_DIR / rel).resolve()
            if STATIC_DIR.resolve() not in cand.parents and cand != STATIC_DIR.resolve():
                self._send_json({"error": "Forbidden"}, status=403)
                return
            if not cand.exists() or not cand.is_file():
                self._send_json({"error": f"Not found: {req_path}"}, status=404)
                return
            ctype, _ = mimetypes.guess_type(str(cand))
            if not ctype:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
                ctype += "; charset=utf-8"
            self._send_bytes(cand.read_bytes(), ctype)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            qs = parse_qs(parsed.query)
            q1 = lambda k, default="": (qs.get(k, [default])[0] if qs.get(k) else default)

            if not path.startswith("/api/"):
                self._serve_static(path)
                return

            try:
                if path == "/api/health":
                    self._send_json({"ok": True, "tokenizer": studio._tok_name})
                elif path == "/api/overview":
                    self._send_json(studio.get_overview())
                elif path == "/api/synthetics":
                    self._send_json(studio.list_synthetics())
                elif path == "/api/synthetics/sample":
                    task = q1("task")
                    if not task:
                        self._send_json({"error": "Missing query param: task"}, status=400)
                        return
                    n = int(q1("n", "5"))
                    seed = int(q1("seed", "42"))
                    split = q1("split", "train")
                    self._send_json(studio.sample_synthetic(task, n=n, seed=seed, split=split))
                elif path == "/api/rlvr_pools":
                    self._send_json(studio.get_rlvr_pools())
                elif path == "/api/mixes":
                    self._send_json({"mixes": studio.list_mixes()})
                elif path.startswith("/api/mixes/"):
                    mix_name = path[len("/api/mixes/"):]
                    run_audit = q1("audit", "1") not in ("0", "false", "no")
                    self._send_json(studio.get_mix_detail(mix_name, run_audit=run_audit))
                elif path == "/api/real/items":
                    rel = q1("file")
                    if not rel:
                        self._send_json({"error": "Missing query param: file"}, status=400)
                        return
                    self._send_json(studio.read_real_items(
                        rel_path=rel,
                        how=q1("how", "qa"),
                        offset=int(q1("offset", "0")),
                        limit=int(q1("limit", "12")),
                        filter_mode=q1("filter", "all"),
                        query=q1("q", ""),
                        max_scan=int(q1("max_scan", "1500")),
                    ))
                elif path == "/api/real/record":
                    rel = q1("file")
                    rec_idx = q1("record_idx")
                    if not rel or rec_idx == "":
                        self._send_json({"error": "Missing query params: file, record_idx"}, status=400)
                        return
                    self._send_json(studio.read_real_record(
                        rel_path=rel,
                        record_idx=int(rec_idx),
                        how=q1("how", "qa"),
                    ))
                elif path == "/api/real/audit":
                    rel = q1("file")
                    if not rel:
                        self._send_json({"error": "Missing query param: file"}, status=400)
                        return
                    self._send_json(studio.audit_real_file(
                        rel_path=rel,
                        how=q1("how", "qa"),
                        sample_n=int(q1("sample_n", "80")),
                        force=q1("force", "0") in ("1", "true"),
                    ))
                elif path == "/api/transcripts":
                    self._send_json({"transcripts": studio.list_transcripts()})
                elif path.startswith("/api/transcripts/"):
                    tid = path[len("/api/transcripts/"):]
                    self._send_json(studio.read_transcript(tid))
                elif path == "/api/annotations":
                    fid = q1("family_id") or None
                    self._send_json({"annotations": studio.get_annotations(fid)})
                elif path == "/api/families":
                    self._send_json({"families": studio.get_families()})
                elif path == "/api/style_guide":
                    self._send_json(studio.get_style_guide())
                else:
                    self._send_json({"error": f"Unknown endpoint: {path}"}, status=404)
            except FileNotFoundError as exc:
                self._send_json({"error": str(exc)}, status=404)
            except (KeyError, ValueError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                body = self._read_json_body()
                if path == "/api/lint":
                    self._send_json(studio.lint_cot(
                        prompt=body.get("prompt", ""),
                        think_text=body.get("think", ""),
                        answer_text=body.get("answer", ""),
                        want_think=body.get("want_think", "conditional"),
                        tool_calls=body.get("tool_calls") or [],
                    ))
                elif path == "/api/strip_boilerplate":
                    cleaned = strip_boilerplate(str(body.get("text", "")))
                    self._send_json({"cleaned": cleaned, "tokens": studio.count_tokens(cleaned)})
                elif path == "/api/annotations":
                    rec = studio.upsert_annotation(body)
                    self._send_json({"ok": True, "annotation": rec}, status=HTTPStatus.CREATED)
                elif path == "/api/families":
                    fid = str(body.get("family_id", "")).strip()
                    if not fid:
                        self._send_json({"error": "Missing family_id"}, status=400)
                        return
                    rec = studio.save_family(fid, body)
                    self._send_json({"ok": True, "family": rec})
                elif path == "/api/style_guide":
                    guide = studio.save_style_guide(body)
                    self._send_json({"ok": True, "style_guide": guide})
                elif path == "/api/export":
                    res = studio.export_bundle()
                    self._send_json({"ok": True, "export": res})
                else:
                    self._send_json({"error": f"Unknown POST endpoint: {path}"}, status=404)
            except (KeyError, ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            try:
                if path.startswith("/api/annotations/"):
                    ann_id = path[len("/api/annotations/"):]
                    ok = studio.delete_annotation(ann_id)
                    if not ok:
                        self._send_json({"error": f"Annotation not found: {ann_id}"}, status=404)
                        return
                    self._send_json({"ok": True, "deleted": ann_id})
                else:
                    self._send_json({"error": f"Unknown DELETE endpoint: {path}"}, status=404)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)

    return StudioHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    code_root: Path | None = None,
    repo_root: Path | None = None,
    store_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, DataStudio]:
    studio = DataStudio(code_root=code_root, repo_root=repo_root, store_dir=store_dir)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((host, int(port)), make_handler(studio))
    return httpd, studio
