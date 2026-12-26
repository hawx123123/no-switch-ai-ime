# -*- coding: utf-8 -*-
"""Low-overhead local HTTP Daemon for v3_neural (binds 127.0.0.1:18092, BELOW_NORMAL priority, 0 MB VRAM).
Drop-in compatible with PIME v2 JSON contract:
  GET  /health  -> "ok v3_neural"
  POST /predict -> {text, context, app} -> {candidates, pred, route, latency_ms}
"""
from __future__ import annotations
import argparse
import ctypes
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from infer.engine_v3 import EngineV3
from common.case_postproc import normalize_mixed_proper_nouns
from common.user_dict import UserLexicon

ENGINE: EngineV3 | None = None
USER_DICT: UserLexicon | None = None
ENGINE_LOCK = threading.Lock()

# Zero-intercept English passthrough apps: AutoCAD / Blender / Games / IDEs / Terminals
# (Users type natively at 0ms latency; pressing Tab sends force_convert=True to convert once!)
CODE_APPS = {
    "code.exe", "windowsterminal.exe", "cmd.exe", "powershell.exe", "pwsh.exe",
    "idea64.exe", "pycharm64.exe", "devenv.exe", "wt.exe", "mintty.exe", "vim.exe", "nvim.exe",
    "acad.exe", "blender.exe", "3dsmax.exe", "maya.exe", "revit.exe", "rhino.exe", "sketchup.exe",
    "photoshop.exe", "illustrator.exe", "afterfx.exe", "adobe premiere pro.exe",
    "valorant-win64-shipping.exe", "cs2.exe", "league of legends.exe", "dota2.exe", "overwatch.exe",
}


def _set_below_normal_priority():
    if sys.platform == "win32":
        try:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)  # BELOW_NORMAL_PRIORITY_CLASS
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return  # quiet background service

    def _send_json(self, code: int, payload: object):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            body = b"ok v3_neural"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"error": "invalid json"})
            return

        if self.path == "/predict":
            text = str(data.get("text", ""))
            ctx = str(data.get("context", ""))
            app = str(data.get("app", "")).lower()
            force_cn = bool(data.get("force_convert", False))
            if app in CODE_APPS and not force_cn:
                self._send_json(200, {"pred": text, "candidates": [text], "route": "L0_APP_CODE", "latency_ms": 0.1})
                return
            with ENGINE_LOCK:
                res = ENGINE.predict(text, context=ctx)
            if res.get("route") != "L0_EN_LOCK":
                res = dict(res)
                use_pp = bool(data.get("case_postproc", True))
                def _pol(s: str) -> str:
                    t = normalize_mixed_proper_nouns(s, text) if use_pp else s
                    return USER_DICT.apply(t, text) if USER_DICT is not None else t
                res["pred"] = _pol(str(res["pred"]))
                res["candidates"] = [_pol(str(c)) for c in res.get("candidates", [])]
            self._send_json(200, res)
        elif self.path == "/commit":
            self._send_json(200, {"ok": True})
        else:
            self.send_error(404)


def main():
    global ENGINE, USER_DICT
    if (ROOT / "onnx_v6_prod" / "model_a_encoder_int8.onnx").exists():
        default_onnx = ROOT / "onnx_v6_prod"
    elif (ROOT / "onnx_v5_prod" / "model_a_encoder_int8.onnx").exists():
        default_onnx = ROOT / "onnx_v5_prod"
    elif (ROOT / "onnx_v4_prod" / "model_a_encoder_int8.onnx").exists():
        default_onnx = ROOT / "onnx_v4_prod"
    elif (ROOT / "onnx_v3_prod" / "model_a_encoder.onnx").exists():
        default_onnx = ROOT / "onnx_v3_prod"
    else:
        default_onnx = ROOT / "onnx_full"
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx-dir", type=str, default=str(default_onnx))
    ap.add_argument("--port", type=int, default=18092)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    _set_below_normal_priority()
    USER_DICT = UserLexicon(ROOT / "user_dict.json")
    ENGINE = EngineV3(args.onnx_dir, num_threads=args.threads, beam_size=args.beam)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[daemon_v3] Ready on http://127.0.0.1:{args.port} (model={args.onnx_dir})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
