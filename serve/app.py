"""
Pure-CPU Streaming Web Chat UI + OpenAI-Compatible API for Dice Pure-RNN (0 Attention, 0 KV Cache, Weight-Space CalcExpert).

Zero extra dependencies beyond PyTorch + tokenizers (uses Python stdlib ThreadingHTTPServer + SSE streaming).
Runs 100% on CPU (Dice v2: 595.2M params, Per-Channel INT8, 0% GPU load, 6.23 MB O(1) constant recurrent state).

Usage:
    python serve/app.py --port 7860
    Open http://127.0.0.1:7860 in your browser!
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch

from generate import load_pure_rnn_checkpoint
from models.pure_rnn import sample_logits


DEFAULT_CKPT = "results_pure_frontier/checkpoints/dice_v2_qwen25_05b_pure_rnn_int8.pt"

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Dice · Pure-RNN · 0 Attention · CPU INT8</title>
<style>
  :root {
    --bg: #0b0d12;
    --panel: #131722;
    --panel2: #1a2030;
    --border: #262f44;
    --text: #e6ebf5;
    --muted: #8b96ad;
    --accent: #3b82f6;
    --green: #10b981;
    --amber: #f59e0b;
    --radius: 12px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  }
  .app {
    display: flex; flex-direction: column;
    max-width: 920px; height: 100vh; height: 100dvh; margin: 0 auto; padding: 12px;
    gap: 10px;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding: 12px 16px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
  }
  .title { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 8px; }
  .pill {
    font-size: 11px; padding: 3px 8px; border-radius: 999px;
    background: rgba(16,185,129,0.14); color: var(--green);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .meta { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    padding: 10px 14px; background: var(--panel);
    border: 1px solid var(--border); border-radius: var(--radius);
  }
  .mode-btn {
    background: var(--panel2); color: var(--muted); border: 1px solid var(--border);
    padding: 6px 12px; border-radius: 8px; font-size: 12.5px; cursor: pointer;
    transition: all 0.12s;
  }
  .mode-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
  .controls {
    margin-left: auto; display: flex; flex-wrap: wrap; align-items: center; gap: 12px;
    font-size: 12px; color: var(--muted);
  }
  .controls label { display: inline-flex; align-items: center; gap: 5px; }
  .controls input[type="range"] { width: 76px; accent-color: var(--accent); }
  .examples {
    display: flex; flex-wrap: wrap; gap: 6px;
  }
  .ex-chip {
    background: var(--panel); color: var(--muted); border: 1px solid var(--border);
    padding: 5px 10px; border-radius: 999px; font-size: 11.5px; cursor: pointer;
  }
  .ex-chip:hover { color: var(--text); border-color: var(--accent); }
  #chat {
    flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px;
    padding: 14px; background: var(--panel);
    border: 1px solid var(--border); border-radius: var(--radius);
  }
  .msg {
    max-width: 88%; padding: 10px 14px; border-radius: 12px;
    line-height: 1.5; font-size: 14px; white-space: pre-wrap; word-break: break-word;
  }
  .msg.user {
    align-self: flex-end; background: #1e3a8a; color: #eff6ff;
    border-bottom-right-radius: 4px;
  }
  .msg.bot {
    align-self: flex-start; background: var(--panel2); color: var(--text);
    border: 1px solid var(--border); border-bottom-left-radius: 4px;
  }
  .msg-stats {
    margin-top: 6px; font-size: 11px; color: var(--muted);
    font-family: ui-monospace, monospace; display: flex; flex-wrap: wrap; gap: 8px;
  }
  .expert-tag {
    color: var(--amber); background: rgba(245,158,11,0.14);
    padding: 1px 6px; border-radius: 4px;
  }
  form {
    display: flex; gap: 8px;
  }
  textarea {
    flex: 1; resize: none; min-height: 46px; max-height: 140px;
    padding: 10px 14px; border-radius: var(--radius);
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    font: inherit; font-size: 16px; outline: none;
  }
  textarea:focus { border-color: var(--accent); }
  button.send {
    padding: 0 20px; border-radius: var(--radius); border: none;
    background: var(--accent); color: #fff; font-weight: 600; font-size: 15px; cursor: pointer;
  }
  button.send:disabled { opacity: 0.5; cursor: not-allowed; }
  @media (max-width: 600px) {
    .app { padding: 8px; gap: 8px; }
    header { padding: 10px 12px; }
    .toolbar { padding: 8px 10px; gap: 6px; }
    .controls { margin-left: 0; width: 100%; justify-content: space-between; }
    .examples { overflow-x: auto; flex-wrap: nowrap; padding-bottom: 2px; }
    .ex-chip { white-space: nowrap; flex-shrink: 0; }
    .msg { max-width: 94%; font-size: 15px; }
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title">
      <span id="titleName">Dice · Pure-RNN</span> <span class="pill" id="titlePill">CPU INT8 · 0% GPU</span>
    </div>
    <div class="meta" id="modelMeta">Loading...</div>
  </header>

  <div class="toolbar">
    <button class="mode-btn active" data-mode="chat">Chat Q&amp;A</button>
    <button class="mode-btn" data-mode="calc">Exact Math</button>
    <button class="mode-btn" data-mode="raw">Raw Prompt</button>
    <div class="controls">
      <label>Temp <input id="temp" type="range" min="0" max="1.2" step="0.05" value="0.55" /><span id="tempVal">0.55</span></label>
      <label>Tokens <input id="maxTok" type="range" min="16" max="256" step="16" value="128" /><span id="tokVal">128</span></label>
      <button class="mode-btn" id="clearBtn" type="button">Clear</button>
    </div>
  </div>

  <div class="examples">
    <button class="ex-chip" data-mode="chat" data-text="Who are you?">Who are you?</button>
    <button class="ex-chip" data-mode="chat" data-text="what do you know about life">Life</button>
    <button class="ex-chip" data-mode="chat" data-text="whats 784219*306">784219*306</button>
    <button class="ex-chip" data-mode="chat" data-text="whats 15% of 400">15% of 400</button>
    <button class="ex-chip" data-mode="chat" data-text="whats the sqrt of 17">sqrt(17)</button>
    <button class="ex-chip" data-mode="chat" data-text="bruh explain black holes like im 10">Black holes (ELI10)</button>
  </div>

  <div id="chat">
    <div class="msg bot" id="welcomeMsg">Hey, I'm Dice! 100% Pure Dense RNN (0 Attention, 0 KV Cache, O(1) constant state, built-in exact calculator, running strictly on CPU INT8). Type anything or tap a chip above.</div>
  </div>

  <form id="form">
    <textarea id="input" rows="1" placeholder="Ask Dice anything or test 24-digit math..."></textarea>
    <button class="send" id="sendBtn" type="submit">Send</button>
  </form>
</div>

<script>
let mode = "chat";
let busy = false;
let chatHistory = [];
let sessionId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : ("s_" + Math.random().toString(36).slice(2));
const chat = document.getElementById("chat");
const input = document.getElementById("input");
const tempEl = document.getElementById("temp");
const tempVal = document.getElementById("tempVal");
const tokEl = document.getElementById("maxTok");
const tokVal = document.getElementById("tokVal");
const sendBtn = document.getElementById("sendBtn");

fetch("/health").then(r => r.json()).then(d => {
  document.getElementById("titleName").textContent = `Dice · Pure-RNN ${d.params_m}M`;
  document.getElementById("titlePill").textContent = `${d.device.toUpperCase()} INT8 · ${d.ckpt_mb} MB · 0% GPU`;
  document.getElementById("modelMeta").textContent =
    `${d.state_mb} MB O(1) state · 0 Attention · 0 KV Cache`;
  document.getElementById("welcomeMsg").textContent =
    `Ready! 100% Pure Dense RNN (${d.params_m}M params, 0 Attention, 0 KV Cache, ${d.state_mb} MB O(1) state on CPU INT8) with Layer-${d.calc_layer} CalcExpert. Type anything below or tap an example.`;
});

function setMode(m) {
  mode = m;
  document.querySelectorAll(".mode-btn[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
  if (m === "calc" || m === "vm") {
    tempEl.value = "0"; tempVal.textContent = "0.00";
    tokEl.value = "32"; tokVal.textContent = "32";
  } else {
    tempEl.value = "0.55"; tempVal.textContent = "0.55";
    tokEl.value = "128"; tokVal.textContent = "128";
  }
}

document.querySelectorAll(".mode-btn[data-mode]").forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));
tempEl.addEventListener("input", () => tempVal.textContent = Number(tempEl.value).toFixed(2));
tokEl.addEventListener("input", () => tokVal.textContent = tokEl.value);
document.getElementById("clearBtn").addEventListener("click", () => {
  chat.innerHTML = "";
  chatHistory = [];
  sessionId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : ("s_" + Math.random().toString(36).slice(2));
});

document.querySelectorAll(".ex-chip").forEach(c => {
  c.addEventListener("click", () => {
    setMode(c.dataset.mode);
    input.value = c.dataset.text;
    input.focus();
  });
});

input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    document.getElementById("form").requestSubmit();
  }
});

document.getElementById("form").addEventListener("submit", async e => {
  e.preventDefault();
  const raw = input.value.trim();
  if (!raw || busy) return;
  busy = true;
  sendBtn.disabled = true;
  input.value = "";

  const uDiv = document.createElement("div");
  uDiv.className = "msg user";
  uDiv.textContent = `[${mode}] ${raw}`;
  chat.appendChild(uDiv);

  const bDiv = document.createElement("div");
  bDiv.className = "msg bot";
  const bodySpan = document.createElement("span");
  bodySpan.textContent = "";
  const statsDiv = document.createElement("div");
  statsDiv.className = "msg-stats";
  statsDiv.textContent = "thinking...";
  bDiv.appendChild(bodySpan);
  bDiv.appendChild(statsDiv);
  chat.appendChild(bDiv);
  chat.scrollTop = chat.scrollHeight;

  try {
    const reqMessages = mode === "chat" ? [...chatHistory, {role: "user", content: raw}] : [];
    const resp = await fetch("/api/stream", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt: raw,
        messages: reqMessages,
        session_id: sessionId,
        mode,
        temperature: parseFloat(tempEl.value),
        max_tokens: parseInt(tokEl.value, 10),
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += decoder.decode(value, {stream: true});
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const msg = JSON.parse(part.slice(6));
        if (msg.type === "token") {
          bodySpan.textContent = msg.text;
          statsDiv.textContent = `${msg.n_tokens} tok · ${msg.tok_per_s} tok/s`;
          chat.scrollTop = chat.scrollHeight;
        } else if (msg.type === "done") {
          bodySpan.textContent = msg.text;
          if (mode === "chat") {
            chatHistory.push({role: "user", content: raw});
            chatHistory.push({role: "assistant", content: msg.text});
          }
          let html = `<span>${msg.n_tokens} tok · ${msg.tok_per_s} tok/s · ${msg.elapsed_s}s</span>`;
          if (msg.experts && msg.experts.length) {
            html += `<span class="expert-tag">Expert Fired: ${msg.experts.join(", ")}</span>`;
          }
          statsDiv.innerHTML = html;
        }
      }
    }
  } catch (err) {
    bodySpan.textContent = "Error: " + err.message;
  } finally {
    busy = false;
    sendBtn.disabled = false;
    input.focus();
  }
});
</script>
</body>
</html>
"""


class ModelRuntime:
    def __init__(self, ckpt_path: Path):
        self.ckpt_path = ckpt_path
        self.device = torch.device("cpu")
        t0 = time.perf_counter()
        self.model, self.tok, self.meta, self.device = load_pure_rnn_checkpoint(ckpt_path, self.device)
        self.model.eval()
        self.load_s = round(time.perf_counter() - t0, 2)
        self.lock = threading.Lock()
        # Count ALL weights including dynamically-quantized qint8 linear layers (stored as packed buffers!)
        total_p = sum(p.numel() for p in self.model.parameters())
        for mod in self.model.modules():
            if hasattr(mod, "weight") and callable(mod.weight):
                try:
                    total_p += int(mod.weight().numel())
                except Exception:
                    pass
        self.params_m = round(float(self.meta.get("params", total_p)) / 1e6, 1)
        self.state_mb = round(self.model.state_memory_kb() / 1024.0, 2)
        self.ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
        self.chat_format = str(self.meta.get("chat_format", "instruct"))
        self.stop_ids = set(int(i) for i in self.meta.get("stop_token_ids", [self.tok.eos_id]))
        self.im_start_id = int(getattr(self.tok, "im_start_id", None) or 1)
        self.im_end_id = int(getattr(self.tok, "im_end_id", None) or 2)
        self.calc_layer = int(self.model.cfg.calc_expert_layer)
        # Precompute digit/number token IDs so adaptive sampling NEVER rolls random dice on numbers/math!
        self.digit_token_ids: set[int] = set()
        for piece, tid in self.tok.tok.get_vocab().items():
            if any("0" <= ch <= "9" for ch in piece):
                self.digit_token_ids.add(int(tid))
        # O(1) Recurrent State Cache (up to 4 concurrent sessions x 5.01 MB -> 5-10x faster multi-turn!)
        self.sessions: dict[str, dict[str, Any]] = {}

    def format_prompt(self, prompt: str, mode: str, messages: list[dict[str, str]] | None = None) -> str:
        if mode != "chat":
            return prompt
        msgs = [m for m in (messages or []) if m.get("role") in ("user", "assistant", "system") and m.get("content")]
        if not msgs:
            msgs = [{"role": "user", "content": prompt}]
        if self.chat_format == "chatml":
            parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs]
            return "".join(parts) + "<|im_start|>assistant\n"
        if "### Instruction:" in prompt:
            return prompt
        # Multi-turn fallback for legacy ### Instruction checkpoints
        parts = []
        for m in msgs[:-1]:
            tag = "### Instruction:" if m["role"] == "user" else "### Response:"
            parts.append(f"{tag}\n{m['content']}\n\n")
        parts.append(f"### Instruction:\n{msgs[-1]['content']}\n\n### Response:\n")
        return "".join(parts)

    @torch.no_grad()
    def stream_generate(
        self,
        prompt: str,
        mode: str = "chat",
        temperature: float = 0.65,
        max_tokens: int = 128,
        messages: list[dict[str, str]] | None = None,
        session_id: str | None = None,
    ):
        formatted = self.format_prompt(prompt, mode, messages=messages)
        p_ids = self.tok.encode(formatted)
        if not p_ids:
            p_ids = [self.tok.eos_id]
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=self.device)

        rep_p = 1.10 if temperature > 0 else 1.0
        pres_p = 0.10 if temperature > 0 else 0.0
        isolate = (self.chat_format != "chatml")

        with self.lock:
            t0 = time.perf_counter()
            st = None
            lg = None
            start_t = 0
            # True O(1) RNN State Reuse: if this session's cached prefix matches, skip re-prefilling history!
            if mode == "chat" and session_id and session_id in self.sessions:
                sess = self.sessions[session_id]
                c_ids = sess["ids"]
                if len(c_ids) > 0 and len(p_ids) > len(c_ids) and p_ids[: len(c_ids)] == c_ids:
                    st = sess["state"]
                    start_t = len(c_ids)

            trace_log: list[dict[str, Any]] = []
            k_exp = self.model.cfg.calc_expert_layer
            user_tid = self.tok.encode("user")[0] if self.chat_format == "chatml" else -1
            for t in range(start_t, prompt_t.size(1)):
                tok_val = int(prompt_t[0, t].item())
                # In multi-turn ChatML, clear Layer-k Calc/VM scratchpads at each new `<|im_start|>user` turn
                # (NOT at `<|im_end|>` after user!) while keeping all 30 RNN language layers' memory intact!
                if (
                    self.chat_format == "chatml"
                    and tok_val == self.im_start_id
                    and t + 1 < prompt_t.size(1)
                    and int(prompt_t[0, t + 1].item()) == user_tid
                    and st is not None
                    and k_exp >= 0
                ):
                    self.model.clear_expert_states(st)
                    trace_log.clear()
                lg, st = self.model.step(prompt_t[:, t], states=st, isolate_docs=isolate, trace_log=trace_log)

            hist = prompt_t.clone()
            prompt_len = prompt_t.size(1)
            gen_ids: list[int] = []
            for _ in range(max(1, min(512, int(max_tokens)))):
                in_exp_read = self.model.is_expert_reading(st)
                if in_exp_read:
                    nxt = lg.argmax(dim=-1)
                else:
                    # Apply repetition penalty ONLY to tokens generated in the CURRENT reply (never prompt/history!)
                    gen_only = hist[:, prompt_len:]
                    nxt = sample_logits(
                        lg,
                        recent_tokens=gen_only[:, -64:] if gen_only.size(1) > 0 else None,
                        temperature=float(temperature),
                        min_p=0.12,
                        top_p=0.90,
                        repetition_penalty=rep_p,
                        presence_penalty=pres_p,
                        adaptive_temp=True,
                        greedy_token_ids=self.digit_token_ids,
                    )
                tid = int(nxt.item())
                hist = torch.cat([hist, nxt.unsqueeze(1)], dim=1)
                if tid in self.stop_ids:
                    break
                gen_ids.append(tid)
                elapsed = max(1e-4, time.perf_counter() - t0)
                yield {
                    "type": "token",
                    "text": self.tok.decode(gen_ids),
                    "n_tokens": len(gen_ids),
                    "tok_per_s": round(len(gen_ids) / elapsed, 1),
                }
                lg, st = self.model.step(nxt, states=st, isolate_docs=isolate, trace_log=trace_log)

            # Advance cached O(1) RNN state through turn-closing tokens (`<|im_end|>\n`) for instant next turn!
            if mode == "chat" and session_id and st is not None and self.chat_format == "chatml":
                close_ids = [self.im_end_id] + self.tok.encode("\n")
                for cid in close_ids:
                    _, st = self.model.step(torch.tensor([cid], dtype=torch.long, device=self.device), states=st, isolate_docs=False)
                self.sessions[session_id] = {"ids": p_ids + gen_ids + close_ids, "state": st, "ts": time.time()}
                if len(self.sessions) > 4:
                    oldest = min(self.sessions, key=lambda k: self.sessions[k]["ts"])
                    self.sessions.pop(oldest, None)

            elapsed = max(1e-4, time.perf_counter() - t0)
            experts = []
            for ev in trace_log:
                if not ev:
                    continue
                md = str(ev.get("mode", "Expert"))
                val = ev.get("val", None)
                lbl = f"Layer-{k_exp} {'VMExpert' if 'VM' in md else 'CalcExpert'}"
                if val is not None:
                    lbl += f" = {val}"
                if lbl not in experts:
                    experts.append(lbl)
            yield {
                "type": "done",
                "text": self.tok.decode(gen_ids),
                "n_tokens": len(gen_ids),
                "tok_per_s": round(len(gen_ids) / elapsed, 1),
                "elapsed_s": round(elapsed, 2),
                "experts": experts,
            }


def make_handler(rt: ModelRuntime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "checkpoint": rt.ckpt_path.name,
                    "ckpt_mb": rt.ckpt_mb,
                    "params_m": rt.params_m,
                    "state_mb": rt.state_mb,
                    "calc_layer": rt.calc_layer,
                    "device": str(rt.device),
                    "load_s": rt.load_s,
                })
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

            if self.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for ev in rt.stream_generate(
                    prompt=str(body.get("prompt", "")),
                    mode=str(body.get("mode", "chat")),
                    temperature=float(body.get("temperature", 0.65)),
                    max_tokens=int(body.get("max_tokens", 128)),
                    messages=body.get("messages"),
                    session_id=body.get("session_id"),
                ):
                    chunk = f"data: {json.dumps(ev)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    self.wfile.flush()
                return

            if self.path == "/v1/chat/completions":
                msgs = body.get("messages", [])
                user_msg = next((m.get("content", "") for m in reversed(msgs) if m.get("role") == "user"), "")
                temp = float(body.get("temperature", 0.65))
                max_t = int(body.get("max_tokens", 128))
                final_ev: dict[str, Any] = {"text": "", "n_tokens": 0}
                for ev in rt.stream_generate(user_msg, mode="chat", temperature=temp, max_tokens=max_t, messages=msgs):
                    final_ev = ev
                self._send_json(200, {
                    "id": f"purernn-{int(time.time())}",
                    "object": "chat.completion",
                    "model": rt.ckpt_path.stem,
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": final_ev["text"]},
                        "finish_reason": "stop",
                    }],
                    "usage": {"completion_tokens": final_ev["n_tokens"]},
                })
                return

            self._send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, default=os.environ.get("PURERNN_CHECKPOINT", DEFAULT_CKPT))
    ap.add_argument("--host", type=str, default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    args = ap.parse_args()

    # Strictly force CPU-only execution (0% GPU load!)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
    ckpt_p = Path(args.checkpoint)
    rt = ModelRuntime(ckpt_p)
    print(
        f"[Pure-RNN Server Ready] http://{args.host}:{args.port} | "
        f"{ckpt_p.name} ({rt.ckpt_mb} MB) | {rt.params_m}M params | "
        f"{rt.state_mb} MB O(1) state | CPU-only (loaded in {rt.load_s}s)",
        flush=True,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(rt))
    server.serve_forever()


if __name__ == "__main__":
    main()
