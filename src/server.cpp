#include "dicernn/server.hpp"
#include "dicernn/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static inline void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t INVALID_SOCKET = -1;
static inline void close_sock(sock_t s) { close(s); }
#endif

namespace dicernn {

namespace {

const char* HTML_PAGE = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Dice · Pure-RNN · C/C++ CPU INT8</title>
<style>
  :root {
    --bg: #0b0d12; --panel: #131722; --panel2: #1a2030;
    --border: #262f44; --text: #e6ebf5; --muted: #8b96ad;
    --accent: #3b82f6; --green: #10b981; --amber: #f59e0b; --radius: 12px;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text); font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
  .app { display: flex; flex-direction: column; max-width: 920px; height: 100vh; height: 100dvh; margin: 0 auto; padding: 12px; gap: 10px; }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding: 12px 16px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .title { font-weight: 700; font-size: 15px; display: flex; align-items: center; gap: 8px; }
  .pill { font-size: 11px; padding: 3px 8px; border-radius: 999px; background: rgba(16,185,129,0.14); color: var(--green); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .meta { font-size: 12px; color: var(--muted); font-family: ui-monospace, monospace; }
  .toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .mode-btn { background: var(--panel2); color: var(--muted); border: 1px solid var(--border); padding: 6px 12px; border-radius: 8px; font-size: 12.5px; cursor: pointer; transition: all 0.12s; }
  .mode-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600; }
  .controls { margin-left: auto; display: flex; flex-wrap: wrap; align-items: center; gap: 12px; font-size: 12px; color: var(--muted); }
  .controls label { display: inline-flex; align-items: center; gap: 5px; }
  .controls input[type="range"] { width: 76px; accent-color: var(--accent); }
  .examples { display: flex; flex-wrap: wrap; gap: 6px; }
  .ex-chip { background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 5px 10px; border-radius: 999px; font-size: 11.5px; cursor: pointer; }
  .ex-chip:hover { color: var(--text); border-color: var(--accent); }
  #chat { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding: 14px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .msg { max-width: 88%; padding: 10px 14px; border-radius: 12px; line-height: 1.5; font-size: 14px; white-space: pre-wrap; word-break: break-word; }
  .msg.user { align-self: flex-end; background: #1e3a8a; color: #eff6ff; border-bottom-right-radius: 4px; }
  .msg.bot { align-self: flex-start; background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-bottom-left-radius: 4px; }
  .msg-stats { margin-top: 6px; font-size: 11px; color: var(--muted); font-family: ui-monospace, monospace; display: flex; flex-wrap: wrap; gap: 8px; }
  .expert-tag { color: var(--amber); background: rgba(245,158,11,0.14); padding: 1px 6px; border-radius: 4px; }
  details.think-box { margin-bottom: 8px; padding: 8px 10px; border-radius: 8px; background: rgba(59,130,246,0.08); border: 1px solid rgba(59,130,246,0.28); font-size: 12.5px; color: var(--muted); }
  details.think-box summary { cursor: pointer; font-weight: 600; color: var(--accent); user-select: none; }
  select.effort-sel { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }
  form { display: flex; gap: 8px; }
  textarea { flex: 1; resize: none; min-height: 46px; max-height: 140px; padding: 10px 14px; border-radius: var(--radius); background: var(--panel); color: var(--text); border: 1px solid var(--border); font: inherit; font-size: 16px; outline: none; }
  textarea:focus { border-color: var(--accent); }
  button.send { padding: 0 20px; border-radius: var(--radius); border: none; background: var(--accent); color: #fff; font-weight: 600; font-size: 15px; cursor: pointer; }
  button.send:disabled { opacity: 0.5; cursor: not-allowed; }
  @media (max-width: 600px) {
    .app { padding: 8px; gap: 8px; } header { padding: 10px 12px; } .toolbar { padding: 8px 10px; gap: 6px; }
    .controls { margin-left: 0; width: 100%; justify-content: space-between; }
    .examples { overflow-x: auto; flex-wrap: nowrap; padding-bottom: 2px; } .ex-chip { white-space: nowrap; flex-shrink: 0; }
    .msg { max-width: 94%; font-size: 15px; }
  }
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="title">
      <span id="titleName">Dice · Pure-RNN (C/C++)</span> <span class="pill" id="titlePill">C++ CPU INT8 · 0% GPU</span>
    </div>
    <div class="meta" id="modelMeta">Loading...</div>
  </header>
  <div class="toolbar">
    <button class="mode-btn active" data-mode="chat">Chat Q&amp;A</button>
    <button class="mode-btn" data-mode="calc">Exact Math</button>
    <button class="mode-btn" data-mode="raw">Raw Prompt</button>
    <div class="controls">
      <label>Reasoning
        <select id="effort" class="effort-sel">
          <option value="none">Off</option>
          <option value="low">Low (R=1)</option>
          <option value="medium" selected>Med (R=2)</option>
          <option value="high">High (R=3)</option>
        </select>
      </label>
      <label>Temp <input id="temp" type="range" min="0" max="1.2" step="0.05" value="0.55" /><span id="tempVal">0.55</span></label>
      <label>Tokens <input id="maxTok" type="range" min="32" max="2048" step="32" value="512" /><span id="tokVal">512</span></label>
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
    <div class="msg bot" id="welcomeMsg">Hey, I'm Dice! 100% Pure Dense RNN running in native C/C++ (0 Attention, 0 KV Cache, O(1) constant state, built-in exact calculator, 0% GPU).</div>
  </div>
  <form id="form">
    <textarea id="input" rows="1" placeholder="Ask Dice anything or test 24-digit math..."></textarea>
    <button class="send" id="sendBtn" type="submit">Send</button>
  </form>
</div>
<script>
let mode = "chat", busy = false, chatHistory = [];
let sessionId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : ("s_" + Math.random().toString(36).slice(2));
const chat = document.getElementById("chat"), input = document.getElementById("input");
const tempEl = document.getElementById("temp"), tempVal = document.getElementById("tempVal");
const tokEl = document.getElementById("maxTok"), tokVal = document.getElementById("tokVal");
const effortEl = document.getElementById("effort");
const sendBtn = document.getElementById("sendBtn");

function renderBotText(container, rawText) {
  const s = rawText || "";
  const i0 = s.indexOf("<think>");
  if (i0 === -1) { container.textContent = s; return; }
  const i1 = s.indexOf("</think>", i0 + 7);
  container.innerHTML = "";
  const thought = (i1 === -1) ? s.slice(i0 + 7) : s.slice(i0 + 7, i1);
  const ans = (i1 === -1) ? "" : s.slice(i1 + 8).replace(/^\n+/, "");
  if (thought.trim().length > 0 || i1 === -1) {
    const det = document.createElement("details");
    det.className = "think-box";
    if (i1 === -1) det.open = true;
    const sum = document.createElement("summary");
    sum.textContent = (i1 === -1) ? "Thinking..." : "Reasoning trace";
    const pre = document.createElement("div");
    pre.style.marginTop = "6px";
    pre.textContent = thought.trim();
    det.appendChild(sum); det.appendChild(pre);
    container.appendChild(det);
  }
  const ansSpan = document.createElement("div");
  ansSpan.textContent = ans;
  container.appendChild(ansSpan);
}

fetch("/health").then(r => r.json()).then(d => {
  document.getElementById("titleName").textContent = `Dice · Pure-RNN ${d.params_m}M`;
  document.getElementById("titlePill").textContent = `C/C++ ${d.simd} · ${d.ckpt_mb} MB · 0% GPU` + (d.wsp_enabled ? " · Model-WSP" : "");
  document.getElementById("modelMeta").textContent = `${d.state_mb} MB O(1) state · 0 Attention · 0 KV Cache`;
  document.getElementById("welcomeMsg").textContent =
    `Ready! Native C/C++ Pure Dense RNN (${d.params_m}M params, 0 Attention, 0 KV Cache, ${d.state_mb} MB O(1) state on CPU INT8) with Layer-${d.calc_layer} CalcExpert` +
    (d.wsp_enabled ? " + Live Model-Level Self-WSP." : ".") + " Type anything below or tap an example.";
});

function setMode(m) {
  mode = m;
  document.querySelectorAll(".mode-btn[data-mode]").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
  if (m === "calc") { tempEl.value = "0"; tempVal.textContent = "0.00"; tokEl.value = "32"; tokVal.textContent = "32"; }
  else { tempEl.value = "0.55"; tempVal.textContent = "0.55"; tokEl.value = "128"; tokVal.textContent = "128"; }
}
document.querySelectorAll(".mode-btn[data-mode]").forEach(b => b.addEventListener("click", () => setMode(b.dataset.mode)));
tempEl.addEventListener("input", () => tempVal.textContent = Number(tempEl.value).toFixed(2));
tokEl.addEventListener("input", () => tokVal.textContent = tokEl.value);
document.getElementById("clearBtn").addEventListener("click", () => {
  chat.innerHTML = ""; chatHistory = [];
  sessionId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : ("s_" + Math.random().toString(36).slice(2));
});
document.querySelectorAll(".ex-chip").forEach(c => c.addEventListener("click", () => {
  setMode(c.dataset.mode); input.value = c.dataset.text; input.focus();
}));
input.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); document.getElementById("form").requestSubmit(); }
});
document.getElementById("form").addEventListener("submit", async e => {
  e.preventDefault();
  const raw = input.value.trim();
  if (!raw || busy) return;
  busy = true; sendBtn.disabled = true; input.value = "";
  const uDiv = document.createElement("div"); uDiv.className = "msg user"; uDiv.textContent = `[${mode}] ${raw}`; chat.appendChild(uDiv);
  const bDiv = document.createElement("div"); bDiv.className = "msg bot";
  const bodySpan = document.createElement("span"); const statsDiv = document.createElement("div");
  statsDiv.className = "msg-stats"; statsDiv.textContent = "thinking...";
  bDiv.appendChild(bodySpan); bDiv.appendChild(statsDiv); chat.appendChild(bDiv); chat.scrollTop = chat.scrollHeight;
  try {
    const reqMessages = mode === "chat" ? [...chatHistory, {role: "user", content: raw}] : [];
    const resp = await fetch("/api/stream", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({ prompt: raw, messages: reqMessages, session_id: sessionId, mode, reasoning_effort: effortEl.value, temperature: parseFloat(tempEl.value), max_tokens: parseInt(tokEl.value, 10) }),
    });
    const reader = resp.body.getReader(); const decoder = new TextDecoder(); let buf = "";
    while (true) {
      const {value, done} = await reader.read(); if (done) break;
      buf += decoder.decode(value, {stream: true});
      const parts = buf.split("\n\n"); buf = parts.pop();
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const msg = JSON.parse(part.slice(6));
        if (msg.type === "token") { renderBotText(bodySpan, msg.text); statsDiv.textContent = `${msg.n_tokens} tok · ${msg.tok_per_s} tok/s`; chat.scrollTop = chat.scrollHeight; }
        else if (msg.type === "done") {
          renderBotText(bodySpan, msg.text);
          if (mode === "chat") { chatHistory.push({role: "user", content: raw}); chatHistory.push({role: "assistant", content: msg.text}); }
          let html = `<span>${msg.n_tokens} tok · ${msg.tok_per_s} tok/s · ${msg.elapsed_s}s</span>`;
          if (msg.wsp_edits && msg.wsp_edits > 0) html += `<span class="expert-tag" style="color:var(--green);background:rgba(16,185,129,0.14)">Model-WSP: ${msg.wsp_edits} edits</span>`;
          if (msg.experts && msg.experts.length) html += `<span class="expert-tag">Expert Fired: ${msg.experts.join(", ")}</span>`;
          statsDiv.innerHTML = html;
        }
      }
    }
  } catch (err) { bodySpan.textContent = "Error: " + err.message; }
  finally { busy = false; sendBtn.disabled = false; input.focus(); }
});
</script>
</body>
</html>)HTML";

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

/* Minimal RFC-8259 JSON parser (zero external deps!) */
struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::unordered_map<std::string, JsonVal> obj;

    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = obj.find(k);
        return (it != obj.end() && it->second.type == Str) ? it->second.str : def;
    }
    double get_num(const std::string& k, double def = 0.0) const {
        auto it = obj.find(k);
        return (it != obj.end() && it->second.type == Num) ? it->second.num : def;
    }
};

struct JsonParser {
    const std::string& s;
    size_t i = 0;

    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i; }

    std::string parse_str() {
        std::string out;
        if (i >= s.size() || s[i] != '"') return out;
        ++i;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < s.size()) {
                ++i;
                char c = s[i++];
                switch (c) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (i + 4 <= s.size()) {
                            uint32_t cp = (uint32_t)strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                            i += 4;
                            if (cp < 0x80) out.push_back((char)cp);
                            else if (cp < 0x800) { out.push_back((char)(0xC0 | (cp >> 6))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                            else { out.push_back((char)(0xE0 | (cp >> 12))); out.push_back((char)(0x80 | ((cp >> 6) & 0x3F))); out.push_back((char)(0x80 | (cp & 0x3F))); }
                        }
                        break;
                    }
                    default: out.push_back(c); break;
                }
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i < s.size() && s[i] == '"') ++i;
        return out;
    }

    JsonVal parse_val() {
        ws();
        JsonVal v;
        if (i >= s.size()) return v;
        char c = s[i];
        if (c == '"') {
            v.type = JsonVal::Str;
            v.str = parse_str();
            return v;
        }
        if (c == '{') {
            v.type = JsonVal::Obj;
            ++i;
            ws();
            if (i < s.size() && s[i] == '}') { ++i; return v; }
            while (i < s.size()) {
                ws();
                std::string k = parse_str();
                ws();
                if (i < s.size() && s[i] == ':') ++i;
                v.obj[k] = parse_val();
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; break; }
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = JsonVal::Arr;
            ++i;
            ws();
            if (i < s.size() && s[i] == ']') { ++i; return v; }
            while (i < s.size()) {
                v.arr.push_back(parse_val());
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; break; }
                break;
            }
            return v;
        }
        if (s.compare(i, 4, "true") == 0)  { v.type = JsonVal::Bool; v.b = true;  i += 4; return v; }
        if (s.compare(i, 5, "false") == 0) { v.type = JsonVal::Bool; v.b = false; i += 5; return v; }
        if (s.compare(i, 4, "null") == 0)  { v.type = JsonVal::Null; i += 4; return v; }
        char* endp = nullptr;
        v.type = JsonVal::Num;
        v.num = strtod(s.c_str() + i, &endp);
        if (endp && endp > s.c_str() + i) i = (size_t)(endp - s.c_str());
        else ++i;
        return v;
    }
};

bool send_all(sock_t s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, data + sent, (int)(len - sent), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

void send_http(sock_t s, int code, const char* status, const char* ctype, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << ctype << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string hdr = oss.str();
    send_all(s, hdr.data(), hdr.size());
    if (!body.empty()) send_all(s, body.data(), body.size());
}

} // namespace

HttpServer::HttpServer(PureRnnModel& model, bool enable_wsp, const std::string& wsp_patch_path)
    : model_(model) {
    auto uids = model_.tokenizer().encode("user");
    if (!uids.empty()) user_tid_ = uids[0];

    bool auto_wsp = (model_.header().flags & DICERNN_FLAG_MODEL_WSP) != 0;
    wsp_enabled_ = enable_wsp || auto_wsp || !wsp_patch_path.empty();
    if (wsp_enabled_) {
        wsp_template_ = model_.init_state();
        if (!wsp_template_.wsp.cfg.enabled) {
            ModelWspConfig wc{};
            wc.enabled = true;
            model_.enable_wsp(wsp_template_, wc);
        }
        if (!wsp_patch_path.empty()) {
            if (!model_.load_wsp_patch(wsp_template_, wsp_patch_path)) {
                fprintf(stderr, "[DiceRNN WSP] Warning: failed to load sidecar %s\n", wsp_patch_path.c_str());
            } else {
                printf("[DiceRNN WSP] Loaded sidecar patch %s (%llu edits)\n",
                       wsp_patch_path.c_str(), (unsigned long long)wsp_template_.wsp.edits_applied);
            }
        } else if (wsp_template_.wsp.ret_out_rank == 0) {
            model_.calibrate_wsp_retention(wsp_template_, {
                "Who are you?",
                "whats 784219*306",
                "whats 15% of 400",
                "what do you know about life"
            });
            printf("[DiceRNN WSP] Calibrated retention nullspace (ret_out rank=%d)\n",
                   wsp_template_.wsp.ret_out_rank);
        }
        model_.set_wsp_adapting(wsp_template_, false);
    }
}

ModelState HttpServer::make_fresh_state(int num_loops) const {
    if (wsp_enabled_ && (num_loops <= 0 || num_loops == (int)model_.header().loop_iters)) return wsp_template_;
    auto st = model_.init_state(num_loops);
    if (wsp_enabled_) {
        ModelWspConfig wc{};
        wc.enabled = true;
        model_.enable_wsp(st, wc);
        model_.set_wsp_adapting(st, false);
    }
    return st;
}

bool HttpServer::serve(const std::string& host, int port) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == INVALID_SOCKET) return false;

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (host.empty() || host == "0.0.0.0") {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    }

    if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0 || listen(srv, 32) != 0) {
        close_sock(srv);
        return false;
    }

    printf("[DiceRNN C++ Server Ready] http://%s:%d | %s (%.1f MB) | %.1fM params | %.2f MB O(1) state | %s | %d threads | 0%% GPU%s (loaded in %.3fs)\n",
           host.c_str(), port, model_.model_name().c_str(), model_.file_mb(),
           (double)model_.header().total_params / 1e6, model_.state_memory_kb() / 1024.0,
           dicernn_simd_info(), model_.num_threads(),
           wsp_enabled_ ? " | Model-WSP LIVE" : "", model_.load_seconds());
    fflush(stdout);

    while (true) {
        sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == INVALID_SOCKET) continue;
        std::thread([this, cli]() { handle_client((uintptr_t)cli); }).detach();
    }
    close_sock(srv);
    return true;
}

void HttpServer::handle_client(uintptr_t sock_handle) {
    sock_t cli = (sock_t)sock_handle;
    std::string req;
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        int n = recv(cli, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, (size_t)n);
        if (hdr_end == std::string::npos) {
            hdr_end = req.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = req.substr(0, hdr_end);
                /* Case-insensitive Content-Length */
                std::string low = hdrs;
                for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                size_t clp = low.find("content-length:");
                if (clp != std::string::npos) {
                    content_len = (size_t)strtoull(low.c_str() + clp + 15, nullptr, 10);
                }
            }
        }
        if (hdr_end != std::string::npos && req.size() >= hdr_end + 4 + content_len) break;
        if (req.size() > 2 * 1024 * 1024) break;
    }

    if (hdr_end == std::string::npos) { close_sock(cli); return; }
    std::string line0 = req.substr(0, req.find("\r\n"));
    std::istringstream iss(line0);
    std::string method, path;
    iss >> method >> path;
    std::string body = (req.size() >= hdr_end + 4) ? req.substr(hdr_end + 4, content_len) : "";

    if (method == "GET" && (path == "/" || path == "/index.html")) {
        send_http(cli, 200, "OK", "text/html; charset=utf-8", HTML_PAGE);
    } else if (method == "GET" && path == "/health") {
        std::ostringstream js;
        js << std::fixed << std::setprecision(2)
           << "{\"status\":\"ok\",\"checkpoint\":\"" << json_escape(model_.model_name()) << "\","
           << "\"ckpt_mb\":" << model_.file_mb() << ","
           << "\"params_m\":" << std::setprecision(1) << ((double)model_.header().total_params / 1e6) << ","
           << "\"state_mb\":" << std::setprecision(2) << (model_.state_memory_kb() / 1024.0) << ","
           << "\"calc_layer\":" << model_.header().calc_expert_layer << ","
           << "\"vm_layer\":" << model_.header().vm_expert_layer << ","
           << "\"wsp_enabled\":" << (wsp_enabled_ ? "true" : "false") << ","
           << "\"device\":\"cpu\",\"backend\":\"c++\",\"simd\":\"" << json_escape(dicernn_simd_info()) << "\","
           << "\"threads\":" << model_.num_threads() << ","
           << "\"load_s\":" << std::setprecision(3) << model_.load_seconds() << "}";
        send_http(cli, 200, "OK", "application/json", js.str());
    } else if (method == "POST" && path == "/api/stream") {
        handle_stream(sock_handle, body);
    } else if (method == "POST" && path == "/v1/chat/completions") {
        handle_oai_chat(sock_handle, body);
    } else {
        send_http(cli, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
    }
    close_sock(cli);
}

void HttpServer::handle_stream(uintptr_t sock_handle, const std::string& body) {
    sock_t cli = (sock_t)sock_handle;
    JsonParser jp{body};
    JsonVal root = jp.parse_val();

    std::string prompt     = root.get_str("prompt", "");
    std::string mode       = root.get_str("mode", "chat");
    std::string session_id = root.get_str("session_id", "");
    std::string effort     = root.get_str("reasoning_effort", "none");
    float temperature      = (float)root.get_num("temperature", 0.55);
    int   max_tokens       = std::max(1, std::min(2048, (int)root.get_num("max_tokens", 128)));

    int num_loops = 0;
    if (model_.header().loop_iters > 1) {
        if (effort == "low")         num_loops = 1;
        else if (effort == "medium") num_loops = 2;
        else if (effort == "high")   num_loops = 3;
    }

    std::vector<PureRnnModel::ChatMsg> msgs;
    bool has_sys = false;
    auto mit = root.obj.find("messages");
    if (mit != root.obj.end() && mit->second.type == JsonVal::Arr) {
        for (const auto& item : mit->second.arr) {
            if (item.type == JsonVal::Obj) {
                std::string r = item.get_str("role");
                if (r == "system") has_sys = true;
                msgs.push_back({r, item.get_str("content")});
            }
        }
    }
    if (mode == "chat" && !has_sys && (effort == "low" || effort == "medium" || effort == "high")) {
        msgs.insert(msgs.begin(), {"system", "Reasoning: " + effort});
    }

    const char* sse_hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    send_all(cli, sse_hdr, strlen(sse_hdr));

    std::string formatted = model_.format_prompt(prompt, mode, msgs);
    std::vector<int32_t> p_ids = model_.tokenizer().encode(formatted);
    if (p_ids.empty()) p_ids.push_back(model_.header().eos_id);

    const bool is_chatml = (model_.header().chat_format == DICERNN_CHAT_CHATML);
    const bool isolate   = !is_chatml;
    const int  V         = (int)model_.header().vocab_size;

    SampleParams sp{};
    sp.temperature        = temperature;
    sp.repetition_penalty = (temperature > 0.0f) ? 1.10f : 1.0f;
    sp.presence_penalty   = (temperature > 0.0f) ? 0.10f : 0.0f;

    std::lock_guard<std::mutex> lk(gen_mu_);
    auto t0 = std::chrono::steady_clock::now();

    ModelState st;
    size_t start_t = 0;
    bool reused = false;
    if (mode == "chat" && !session_id.empty()) {
        auto sit = sessions_.find(session_id);
        if (sit != sessions_.end()) {
            const auto& c_ids = sit->second.ids;
            if (!c_ids.empty() && sit->second.num_loops == num_loops && p_ids.size() > c_ids.size() &&
                std::equal(c_ids.begin(), c_ids.end(), p_ids.begin())) {
                st = sit->second.state;
                start_t = c_ids.size();
                reused = true;
            }
        }
    }
    if (!reused) st = make_fresh_state(num_loops);

    std::vector<float> logits((size_t)V);
    std::vector<ExpertEvent> trace_log;
    if (st.wsp.cfg.enabled) model_.set_wsp_adapting(st, true);
    for (size_t t = start_t; t < p_ids.size(); ++t) {
        int32_t tv = p_ids[t];
        if (is_chatml && tv == model_.header().im_start_id && t + 1 < p_ids.size() && p_ids[t + 1] == user_tid_) {
            model_.clear_expert_states(st);
            trace_log.clear();
        }
        bool need_logits = (t + 1 == p_ids.size());
        model_.step(tv, st, need_logits ? logits.data() : nullptr, isolate, &trace_log, num_loops);
    }
    if (st.wsp.cfg.enabled) model_.set_wsp_adapting(st, false);

    std::mt19937 rng((uint32_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::vector<int32_t> gen_ids;
    gen_ids.reserve((size_t)max_tokens);

    for (int step = 0; step < max_tokens; ++step) {
        bool in_read = model_.is_expert_reading(st);
        int32_t nxt = model_.sample(logits.data(), gen_ids, sp, rng, in_read);
        if (model_.is_stop_token(nxt)) break;
        gen_ids.push_back(nxt);
        double elapsed = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        std::string txt = model_.tokenizer().decode(gen_ids, true);

        std::ostringstream ev;
        ev << std::fixed << std::setprecision(1)
           << "data: {\"type\":\"token\",\"text\":\"" << json_escape(txt)
           << "\",\"n_tokens\":" << gen_ids.size()
           << ",\"tok_per_s\":" << ((double)gen_ids.size() / elapsed) << "}\n\n";
        std::string chunk = ev.str();
        if (!send_all(cli, chunk.data(), chunk.size())) break;

        model_.step(nxt, st, logits.data(), isolate, &trace_log, num_loops);
    }

    uint64_t wsp_edits = st.wsp.cfg.enabled ? st.wsp.edits_applied : 0;

    /* Advance cached O(1) state through `<|im_end|>\n` for instant next turn! */
    if (mode == "chat" && !session_id.empty() && is_chatml) {
        if (st.wsp.cfg.enabled) model_.set_wsp_adapting(st, false);
        std::vector<int32_t> close_ids = { model_.header().im_end_id };
        auto nl = model_.tokenizer().encode("\n");
        close_ids.insert(close_ids.end(), nl.begin(), nl.end());
        for (int32_t cid : close_ids) model_.step(cid, st, nullptr, false, nullptr, num_loops);
        std::vector<int32_t> full_ids = p_ids;
        full_ids.insert(full_ids.end(), gen_ids.begin(), gen_ids.end());
        full_ids.insert(full_ids.end(), close_ids.begin(), close_ids.end());
        uint64_t now_ts = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        sessions_[session_id] = SessionEntry{std::move(full_ids), std::move(st), num_loops, now_ts};
        if (sessions_.size() > 4) {
            auto oldest = std::min_element(sessions_.begin(), sessions_.end(),
                                           [](const auto& a, const auto& b) { return a.second.ts < b.second.ts; });
            if (oldest != sessions_.end()) sessions_.erase(oldest);
        }
    }

    double elapsed = std::max(1e-4, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::string final_txt = model_.tokenizer().decode(gen_ids, true);

    std::vector<std::string> experts;
    int k_exp = model_.header().calc_expert_layer;
    for (const auto& ev : trace_log) {
        std::string lbl = "Layer-" + std::to_string(k_exp) + (ev.mode.find("VM") != std::string::npos ? " VMExpert" : " CalcExpert");
        if (!ev.val_str.empty()) lbl += " = " + ev.val_str;
        if (std::find(experts.begin(), experts.end(), lbl) == experts.end()) experts.push_back(lbl);
    }

    std::ostringstream done_js;
    done_js << std::fixed
            << "data: {\"type\":\"done\",\"text\":\"" << json_escape(final_txt)
            << "\",\"n_tokens\":" << gen_ids.size()
            << ",\"tok_per_s\":" << std::setprecision(1) << ((double)gen_ids.size() / elapsed)
            << ",\"elapsed_s\":" << std::setprecision(2) << elapsed
            << ",\"wsp_edits\":" << wsp_edits
            << ",\"experts\":[";
    for (size_t i = 0; i < experts.size(); ++i) {
        if (i) done_js << ",";
        done_js << "\"" << json_escape(experts[i]) << "\"";
    }
    done_js << "]}\n\n";
    std::string dstr = done_js.str();
    send_all(cli, dstr.data(), dstr.size());
}

void HttpServer::handle_oai_chat(uintptr_t sock_handle, const std::string& body) {
    sock_t cli = (sock_t)sock_handle;
    JsonParser jp{body};
    JsonVal root = jp.parse_val();
    float temperature = (float)root.get_num("temperature", 0.55);
    int   max_tokens  = std::max(1, std::min(2048, (int)root.get_num("max_tokens", 256)));
    std::string effort = root.get_str("reasoning_effort", "none");
    int num_loops = 0;
    if (model_.header().loop_iters > 1) {
        if (effort == "low")         num_loops = 1;
        else if (effort == "medium") num_loops = 2;
        else if (effort == "high")   num_loops = 3;
    }

    std::vector<PureRnnModel::ChatMsg> msgs;
    std::string user_msg;
    bool has_sys = false;
    auto mit = root.obj.find("messages");
    if (mit != root.obj.end() && mit->second.type == JsonVal::Arr) {
        for (const auto& item : mit->second.arr) {
            if (item.type == JsonVal::Obj) {
                std::string r = item.get_str("role");
                std::string c = item.get_str("content");
                if (r == "system") has_sys = true;
                msgs.push_back({r, c});
                if (r == "user") user_msg = c;
            }
        }
    }
    if (!has_sys && (effort == "low" || effort == "medium" || effort == "high")) {
        msgs.insert(msgs.begin(), {"system", "Reasoning: " + effort});
    }

    std::string formatted = model_.format_prompt(user_msg, "chat", msgs);
    std::vector<int32_t> p_ids = model_.tokenizer().encode(formatted);
    if (p_ids.empty()) p_ids.push_back(model_.header().eos_id);

    const bool is_chatml = (model_.header().chat_format == DICERNN_CHAT_CHATML);
    const bool isolate   = !is_chatml;
    SampleParams sp{};
    sp.temperature        = temperature;
    sp.repetition_penalty = (temperature > 0.0f) ? 1.10f : 1.0f;
    sp.presence_penalty   = (temperature > 0.0f) ? 0.10f : 0.0f;

    std::lock_guard<std::mutex> lk(gen_mu_);
    ModelState st = make_fresh_state(num_loops);
    std::vector<float> logits((size_t)model_.header().vocab_size);
    if (st.wsp.cfg.enabled) model_.set_wsp_adapting(st, true);
    for (size_t t = 0; t < p_ids.size(); ++t) {
        if (is_chatml && p_ids[t] == model_.header().im_start_id && t + 1 < p_ids.size() && p_ids[t + 1] == user_tid_) {
            model_.clear_expert_states(st);
        }
        model_.step(p_ids[t], st, (t + 1 == p_ids.size()) ? logits.data() : nullptr, isolate, nullptr, num_loops);
    }
    if (st.wsp.cfg.enabled) model_.set_wsp_adapting(st, false);

    std::mt19937 rng((uint32_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
    std::vector<int32_t> gen_ids;
    for (int step = 0; step < max_tokens; ++step) {
        int32_t nxt = model_.sample(logits.data(), gen_ids, sp, rng, model_.is_expert_reading(st));
        if (model_.is_stop_token(nxt)) break;
        gen_ids.push_back(nxt);
        model_.step(nxt, st, logits.data(), isolate, nullptr, num_loops);
    }
    std::string reply = model_.tokenizer().decode(gen_ids, true);

    std::ostringstream resp;
    resp << "{\"id\":\"dicernn-cpp\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(model_.model_name()) << "\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(reply) << "\"},\"finish_reason\":\"stop\"}],"
         << "\"usage\":{\"completion_tokens\":" << gen_ids.size() << "}}";
    send_http(cli, 200, "OK", "application/json", resp.str());
}

} // namespace dicernn
