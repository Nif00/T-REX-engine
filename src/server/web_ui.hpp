#pragma once
// The chat page served at "/". Self-contained: no outside scripts, and text from the
// model is only ever set as text, never as HTML. Kept in pieces because MSVC limits
// the length of one string literal.

namespace trex {

inline const char* const WEB_UI_HEAD = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>t-rex-engine</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1c1d1a;--dim:#6b6e66;--line:#dcded6;--accent:#2f6f4e;--on:#fff;--user:#e8f0ea}
@media (prefers-color-scheme:dark){:root{--bg:#161714;--card:#1f211d;--ink:#e8e9e3;--dim:#989c90;--line:#34372f;--accent:#6fbd92;--on:#0f1a13;--user:#24302a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,"Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column}
header{display:flex;gap:12px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line)}
header b{flex:1;min-width:0;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
button,select,input,textarea{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:7px 10px}
button{cursor:pointer}
button.go{background:var(--accent);color:var(--on);border-color:var(--accent)}
button:disabled{opacity:.5;cursor:default}
details.settings{padding:8px 16px;border-bottom:1px solid var(--line)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:8px}
.grid label{display:flex;flex-direction:column;gap:3px;color:var(--dim);font-size:13px}
.grid .wide{grid-column:1/-1}
main{flex:1;overflow:auto;padding:16px}
.msg{max-width:820px;margin:0 auto 14px;padding:10px 14px;border-radius:12px;background:var(--card);border:1px solid var(--line)}
.msg.user{background:var(--user)}
.msg .text{white-space:pre-wrap;overflow-wrap:anywhere}
.msg .think{white-space:pre-wrap;color:var(--dim);font-size:14px;margin:4px 0 8px}
.msg summary{color:var(--dim);cursor:pointer;font-size:13px}
.msg .meta{color:var(--dim);font-size:12px;margin-top:6px}
.msg img{max-width:220px;max-height:220px;border-radius:8px;display:block;margin-bottom:6px}
.msg.error{border-color:#c0564a}
form{display:flex;gap:8px;align-items:flex-end;padding:12px 16px;border-top:1px solid var(--line);max-width:852px;width:100%;margin:0 auto}
textarea{flex:1;resize:none;max-height:200px}
#pending{max-width:820px;margin:0 auto;padding:0 16px;width:100%;color:var(--dim);font-size:13px}
</style>
</head>
<body>
<header><b id="model">t-rex-engine</b><button id="clear" type="button">New chat</button></header>
<details class="settings"><summary>Settings</summary>
<div class="grid">
<label>Thinking<select id="effort"><option value="high">High</option><option value="low">Low</option><option value="max">Max</option><option value="none">Off</option></select></label>
<label>Temperature<input id="temperature" type="number" min="0" max="2" step="0.05" value="0"></label>
<label>Longest reply (tokens)<input id="maxtok" type="number" min="1" value="1024"></label>
<label>API key, if the server has one<input id="key" type="password" autocomplete="off"></label>
<label class="wide">System prompt<textarea id="system" rows="2"></textarea></label>
</div>
</details>
<main id="log" aria-live="polite"></main>
<div id="pending"></div>
<form id="form">
<button id="attach" type="button" hidden>Image</button>
<input id="file" type="file" accept="image/png,image/jpeg" hidden>
<textarea id="input" rows="2" placeholder="Message (Enter to send, Shift+Enter for a new line)" aria-label="Message"></textarea>
<button id="send" class="go" type="submit">Send</button>
</form>
)HTML";

inline const char* const WEB_UI_SCRIPT = R"HTML(<script>
"use strict";
const $ = id => document.getElementById(id);
let history = [], images = [], abort = null;

function headers() {
  const h = {"Content-Type": "application/json"};
  if ($("key").value) h.Authorization = "Bearer " + $("key").value;
  return h;
}
async function loadInfo() {
  try {
    const r = await fetch("/v1/engine/status", {headers: headers()});
    if (!r.ok) return;
    const s = await r.json();
    $("model").textContent = s.model + " · " + s.max_ctx + " token context";
    $("attach").hidden = !s.vision;
  } catch (e) {}
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function bubble(role) {
  const box = el("div", "msg " + role);
  $("log").appendChild(box);
  return box;
}
function follow() {
  const log = $("log");
  if (log.scrollHeight - log.scrollTop - log.clientHeight < 120) log.scrollTop = log.scrollHeight;
}
function showPending() {
  $("pending").textContent = images.length ? images.length + " image(s) attached" : "";
}
$("attach").onclick = () => $("file").click();
$("file").onchange = () => {
  for (const f of $("file").files) {
    const reader = new FileReader();
    reader.onload = () => { images.push(reader.result); showPending(); };
    reader.readAsDataURL(f);
  }
  $("file").value = "";
};
$("clear").onclick = () => {
  if (abort) abort.abort();
  history = []; images = []; showPending();
  $("log").textContent = "";
};
$("key").onchange = loadInfo;
$("input").onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!abort) $("form").requestSubmit(); }
};
$("form").onsubmit = async e => {
  e.preventDefault();
  if (abort) { abort.abort(); return; }
  const text = $("input").value.trim();
  if (!text && !images.length) return;
  const mine = bubble("user");
  for (const src of images) { const img = el("img"); img.src = src; img.alt = "attached image"; mine.appendChild(img); }
  mine.appendChild(el("div", "text", text));
  const content = images.length
    ? images.map(u => ({type: "image_url", image_url: {url: u}})).concat([{type: "text", text}])
    : text;
  history.push({role: "user", content});
  $("input").value = ""; images = []; showPending();

  const reply = bubble("assistant");
  const thinkBox = el("details"), think = el("div", "think"), out = el("div", "text"), meta = el("div", "meta", "Reading…");
  thinkBox.append(el("summary", "", "Thinking"), think);
  thinkBox.hidden = true;
  reply.append(thinkBox, out, meta);
  $("log").scrollTop = $("log").scrollHeight;

  const messages = $("system").value.trim() ? [{role: "system", content: $("system").value}].concat(history) : history;
  let answer = "", reasoning = "", tokens = 0, started = 0;
  abort = new AbortController();
  $("send").textContent = "Stop";
  try {
    const r = await fetch("/v1/chat/completions", {method: "POST", headers: headers(), signal: abort.signal,
      body: JSON.stringify({messages, stream: true, stream_options: {include_usage: true},
        temperature: Number($("temperature").value), max_tokens: Number($("maxtok").value),
        reasoning_effort: $("effort").value})});
    if (!r.ok) {
      const body = await r.json().catch(() => null);
      throw new Error(body && body.error ? body.error.message : "HTTP " + r.status);
    }
    const reader = r.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      let at;
      while ((at = buffer.indexOf("\n\n")) >= 0) {
        const line = buffer.slice(0, at);
        buffer = buffer.slice(at + 2);
        if (!line.startsWith("data: ") || line === "data: [DONE]") continue;
        const chunk = JSON.parse(line.slice(6));
        if (chunk.usage) tokens = chunk.usage.completion_tokens;
        const delta = chunk.choices.length ? chunk.choices[0].delta : {};
        if (delta.reasoning_content) { reasoning += delta.reasoning_content; think.textContent = reasoning; thinkBox.hidden = false; }
        if (delta.content) { answer += delta.content; out.textContent = answer; }
        if (delta.reasoning_content || delta.content) {
          if (!started) started = performance.now();
          meta.textContent = "Writing…";
        }
        follow();
      }
    }
    const seconds = (performance.now() - started) / 1000;
    meta.textContent = tokens && started ? tokens + " tokens · " + (tokens / Math.max(seconds, 0.001)).toFixed(1) + " per second" : "";
  } catch (err) {
    if (err.name === "AbortError") meta.textContent = "Stopped";
    else { reply.classList.add("error"); meta.textContent = err.message; }
  }
  if (answer || reasoning) history.push({role: "assistant", content: answer, reasoning_content: reasoning});
  else history.pop();
  abort = null;
  $("send").textContent = "Send";
  follow();
};
loadInfo();
</script>
</body>
</html>
)HTML";

} // namespace trex
