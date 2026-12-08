"""Serve a pre-downloaded Qwen3.5 model + LoRA for the Chinese prose lane."""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8018)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    if not args.base.is_dir() or not args.adapter.is_dir():
        parser.error("--base and --adapter must be existing local directories")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if args.device == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 1))
    dtype = {"cpu": torch.float32, "cuda": torch.bfloat16, "mps": torch.float16}[args.device]
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    # The adapter's keys include model.language_model. The conditional model
    # owns that namespace; requests here supply text tokens only.
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base, local_files_only=True, dtype=dtype
    )
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True)
    model = model.to(args.device).eval()
    generation_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, data: dict[str, Any]) -> None:
            payload = json.dumps(data, ensure_ascii=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except OSError:
                pass  # the router may have reached its deadline

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.respond(404, {"error": "unknown path"})
                return
            if not generation_lock.acquire(blocking=False):
                self.respond(503, {"error": "model busy"})
                return
            try:
                self.handle_generation()
            finally:
                generation_lock.release()

        def handle_generation(self) -> None:
            try:
                self.connection.settimeout(10)
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 65536:
                    raise ValueError
                request = json.loads(self.rfile.read(size))
                messages = request["messages"]
                cap = int(request["max_tokens"])
                if (
                    request.get("model") != "kompress_zh"
                    or request.get("stream") is not False
                    or not 0 < cap <= 1536
                    or [message["role"] for message in messages] != ["system", "user"]
                    or not all(isinstance(message["content"], str) for message in messages)
                ):
                    raise ValueError
            except (KeyError, ValueError, TypeError, OSError):
                self.respond(400, {"error": "invalid request"})
                return
            try:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=True,
                    return_tensors="pt",
                ).to(args.device)
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=cap, do_sample=False)
                new_tokens = generated[0, inputs["input_ids"].shape[-1] :]
                answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            except Exception as exc:
                print(f"Generation failed ({type(exc).__name__})", flush=True)
                self.respond(503, {"error": "generation failed"})
                return
            reason = "length" if len(new_tokens) == cap else "stop"
            self.respond(
                200, {"choices": [{"finish_reason": reason, "message": {"content": answer}}]}
            )

        def log_message(self, *_args: object) -> None:
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"kompress_zh ready on 127.0.0.1:{server.server_port} ({args.device})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
