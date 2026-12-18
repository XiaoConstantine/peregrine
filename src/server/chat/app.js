"use strict";

// This tab owns the transcript. No saved history, external rendering or HTML
// from a message. Only successful turns are sent back as conversation context.
const $ = id => document.getElementById(id);
const input = $("input"), scroller = $("scroll");
const turns = [];
let server, pending, checking = false, online = false;
let systemPrompt = "", outputLimit, follow = true;

function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text) el.textContent = text;
  return el;
}

function action(icon, label, click) {
  const button = node("button");
  const svg = $("send").firstElementChild.cloneNode(true);
  svg.firstElementChild.setAttribute("href", "#" + icon);
  button.append(svg, label);
  button.onclick = click;
  return button;
}

async function copy(button, text) {
  const original = Array.from(button.childNodes);
  button.disabled = true;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "Copied";
  } catch {
    button.textContent = "Select and copy manually";
  }
  $("announce").textContent = button.textContent;
  setTimeout(() => {
    button.replaceChildren(...original);
    button.disabled = false;
  }, 1600);
}

// Keep prose and code as text, including any HTML the model writes. Do this
// once, after the stream ends. The unmodified reply is used for copying.
function format(answer, text) {
  answer.replaceChildren();
  for (const [index, block] of text.split(/^```/m).entries()) {
    if (index % 2) {
      const end = block.indexOf("\n");
      const lang = end < 0 ? "" : block.slice(0, end).trim();
      const code = block.slice(end + 1).replace(/\n$/, "");
      const snippet = node("div", "snippet");
      const head = node("div", "", lang || "Code");
      head.append(action("copy", "Copy code", e => copy(e.currentTarget, code)));
      snippet.append(head, node("pre", "", code));
      answer.append(snippet);
    } else {
      const inline = /`([^`\n]+)`|\*\*([^\n*]+)\*\*|^#{1,6} (.+)$/gm;
      let offset = 0;
      for (const match of block.matchAll(inline)) {
        answer.append(block.slice(offset, match.index),
          node(match[1] ? "code" : "strong", "", match[1] || match[2] || match[3]));
        offset = match.index + match[0].length;
      }
      answer.append(block.slice(offset));
    }
  }
}

function update() {
  $("fresh").disabled = !!pending || (!turns.length && !input.value);
  $("settings").disabled = !server || !!pending;
  $("thinking").disabled = !!pending;
  const send = $("send");
  send.disabled = !pending && (!online || !input.value.trim());
  send.title = pending ? "Stop generating" : "Send message";
  send.setAttribute("aria-label", send.title);
  send.querySelector("use").setAttribute("href", pending ? "#stop" : "#arrow");
  $("chat").classList.toggle("active", !!turns.length);
  $("welcome").hidden = $("examples").hidden = !!turns.length;
  scroller.hidden = !turns.length;
  $("custom").textContent = outputLimit ? outputLimit.toLocaleString() : systemPrompt ? "Custom" : "";
}

function resize() {
  input.rows = turns.length ? 1 : 2;
  input.style.height = "auto";
  input.style.height = input.scrollHeight + "px";
  update();
}

function scrollDown() {
  if (follow) scroller.scrollTop = scroller.scrollHeight;
  $("jump").hidden = follow;
}

scroller.onscroll = () => {
  follow = scroller.scrollHeight - scroller.scrollTop - scroller.clientHeight < 60;
  $("jump").hidden = follow;
};
$("jump").onclick = () => { follow = true; scrollDown(); };
$("fresh").onclick = () => {
  turns.length = 0;
  $("messages").replaceChildren();
  input.value = "";
  follow = true;
  scrollDown();
  resize();
  input.focus();
};
for (const button of $("examples").children) {
  button.onclick = () => {
    input.value = button.dataset.prompt;
    resize();
    input.focus();
  };
}

function details(data) {
  const s = data.settings, r = data.requests;
  const rows = [
    ["Model", s.name.replace(" (4-bit)", "")], ["API model ID", s.model],
    ["Context", s.max_total_tokens.toLocaleString() + " tokens"],
    ["Batch limit", s.batch_limit], ["Draft", s.draft],
    ["Metal at startup", (s.metal_bytes_at_start / 2**30).toFixed(2) + " GiB"],
    ["In flight", r.in_flight], ["Chat requests", r.chat],
  ];
  if (s.systemone !== "off") rows.push(["System One requests", r.systemone]);
  $("values").replaceChildren();
  for (const [key, value] of rows) $("values").append(node("dt", "", key), node("dd", "", String(value)));
  $("dashboard").hidden = !s.dashboard;
}

async function refresh() {
  // With one connection, the stream itself holds the only slot. A status
  // poll on tab focus could otherwise time out and report a false disconnect.
  if (checking || (pending && server?.max_active_connections === 1)) return;
  checking = true;
  const timeout = new AbortController();
  const timer = setTimeout(() => timeout.abort(), 5000);
  try {
    const response = await fetch("/status", {signal: timeout.signal, cache: "no-store"});
    const data = await response.json();
    if (!response.ok || data.service !== "peregrine" || !data.ready) throw new Error();
    const s = data.settings;
    if (outputLimit > s.max_new_tokens) outputLimit = s.max_new_tokens;
    server = s;
    online = true;
    $("model").textContent = s.name.replace(" (4-bit)", "");
    const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
    $("location").textContent = (local ? "Running locally" : location.host) +
      " · " + s.max_total_tokens.toLocaleString() + " tokens of context";
    details(data);
  } catch {
    online = false;
    $("details").close();
    $("model").textContent = "Offline";
    $("location").textContent = "Disconnected";
    $("notice").firstElementChild.textContent = "Can’t reach Peregrine. Start the server and wait for Ready.";
  } finally {
    clearTimeout(timer);
    checking = false;
    $("notice").hidden = online;
    $("signal").classList.toggle("online", online);
    update();
  }
}

$("endpoint").textContent = location.origin + "/v1";
$("copy-url").onclick = e => copy(e.currentTarget, $("endpoint").textContent);
$("server").onclick = () => {
  if (online) $("details").showModal();
  refresh();
};
$("reconnect").onclick = refresh;
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!pending && !document.hidden) refresh(); }, 15000);

for (const close of document.querySelectorAll(".close")) close.onclick = () => close.closest("dialog").close();
$("thinking").onclick = e => {
  const button = e.currentTarget;
  button.setAttribute("aria-pressed", button.getAttribute("aria-pressed") !== "true");
};
$("settings").onclick = () => {
  $("instruction").value = systemPrompt;
  $("limit").max = server.max_new_tokens;
  $("limit").value = outputLimit ?? server.max_new_tokens;
  $("allowed").textContent = "Up to " + server.max_new_tokens.toLocaleString() + " tokens per reply, including thinking.";
  $("options").showModal();
};
$("defaults").onclick = () => {
  $("instruction").value = "";
  $("limit").value = server.max_new_tokens;
};
$("generation").onsubmit = event => {
  event.preventDefault();
  systemPrompt = $("instruction").value.trim();
  const limit = $("limit").valueAsNumber;
  outputLimit = limit === server.max_new_tokens ? undefined : limit;
  $("options").close();
  update();
};

input.oninput = resize;
input.onkeydown = e => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    if (!pending) $("composer").requestSubmit();
  }
};
$("composer").onsubmit = event => {
  event.preventDefault();
  if (pending) return pending.abort();
  if (!online || !input.value.trim()) return;
  const text = input.value;
  input.value = "";
  ask(text);
};
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && !document.querySelector("dialog[open]")) pending?.abort();
});

// The server writes one data line per event. Reads can split lines and UTF-8
// characters or contain multiple events. EOF without [DONE] is not success.
async function stream(response, receive) {
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error?.message || "Server returned HTTP " + response.status);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let partial = "";
  try {
    while (true) {
      const {value, done} = await reader.read();
      if (done) throw new Error("The server disconnected before finishing this reply.");
      const lines = (partial + decoder.decode(value, {stream: true})).split("\n");
      partial = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (payload === "[DONE]") return;
        const event = JSON.parse(payload);
        if (event.error) throw new Error(event.error.message || "Generation failed.");
        receive(event);
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function conversation() {
  const messages = [];
  if (systemPrompt) messages.push({role: "system", content: systemPrompt});
  for (const turn of turns) {
    if (!turn.complete) continue;
    messages.push({role: "user", content: turn.prompt}, {role: "assistant", content: turn.answer});
  }
  return messages;
}

function showUsage(meta, usage, start, firstText) {
  const elapsed = (performance.now() - start) / 1000;
  const count = usage.completion_tokens;
  const parts = [usage.prompt_tokens.toLocaleString() + " input tokens",
    (usage.prompt_tokens_details?.cached_tokens || 0).toLocaleString() + " cached"];
  if (firstText) parts.push(Math.round(firstText - start) + " ms to first text");
  if (elapsed > 0) parts.push((count / elapsed).toFixed(1) + " tokens/s including prompt time");
  const more = node("div", "usage", parts.join(" · "));
  more.hidden = true;
  const timing = action("drop", node("span", "", count.toLocaleString() +
    (count === 1 ? " token" : " tokens") + " · " + elapsed.toFixed(2) + " s"), () => {
    more.hidden = !more.hidden;
    timing.setAttribute("aria-expanded", String(!more.hidden));
    if (!more.hidden && meta.closest("section:last-child")) scrollDown();
  });
  timing.title = "Token counts and timing";
  timing.setAttribute("aria-expanded", "false");
  meta.append(timing);
  meta.after(more);
}

// Chat explicitly requests the server's full allowance unless the user sets
// a shorter reply. A longer retry applies only to that request.
async function ask(prompt, {limit = outputLimit, thinking} = {}) {
  const maximum = server.max_new_tokens;
  const maxTokens = Math.min(limit ?? maximum, maximum);
  const enableThinking = thinking ?? ($("thinking").getAttribute("aria-pressed") === "true");
  const control = new AbortController();
  pending = control;
  const turn = {prompt, answer: "", complete: false};
  const messages = conversation();
  messages.push({role: "user", content: prompt});
  turns.push(turn);

  const section = node("section");
  const byline = node("div", "byline", "Peregrine");
  byline.prepend(document.querySelector(".brand img").cloneNode());
  const answer = node("div", "answer");
  const thought = node("details"), reasoning = node("div");
  thought.append(node("summary", "", "Thinking"), reasoning);
  const progress = node("div", "progress", "Reading prompt");
  const meta = node("div", "meta");
  const issue = node("div", "issue");
  const recovery = node("div", "recovery");
  issue.hidden = thought.hidden = answer.hidden = true;
  section.append(node("div", "user", prompt), byline, thought, progress, answer, issue, recovery, meta);
  $("messages").append(section);
  $("announce").textContent = "Generating reply";
  follow = true;
  resize();
  scrollDown();

  async function retry(options) {
    if (!online) await refresh();
    if (!online || pending || turn !== turns.at(-1)) return;
    turns.pop();
    section.remove();
    ask(prompt, options);
  }

  const start = performance.now();
  let usage, finish, firstText, frame = 0;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST", signal: control.signal,
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        model: server.model, messages, max_tokens: maxTokens, stream: true,
        stream_options: {include_usage: true},
        enable_thinking: enableThinking,
      }),
    });
    await stream(response, event => {
      const choice = event.choices?.[0];
      const delta = choice?.delta;
      if (event.usage) usage = event.usage;
      if (choice?.finish_reason) finish = choice.finish_reason;
      if (!firstText && (delta?.reasoning_content || delta?.content)) firstText = performance.now();
      if (delta?.reasoning_content) {
        thought.hidden = false;
        progress.textContent = "Thinking";
        reasoning.append(delta.reasoning_content);
      }
      if (delta?.content) {
        progress.hidden = true;
        answer.hidden = false;
        turn.answer += delta.content;
        answer.append(delta.content);
      }
      if (!frame) frame = requestAnimationFrame(() => { frame = 0; scrollDown(); });
    });
    if (finish === "length" && usage?.total_tokens >= server.max_total_tokens) {
      issue.textContent = "Context full. Start a new chat or shorten your prompt.";
    } else if (finish === "length") {
      const kind = maxTokens === maximum ? "server" : "reply";
      issue.textContent = "Reached the " + maxTokens.toLocaleString() + "-token " + kind + " limit.";
      if (turn.answer) {
        recovery.append(action("arrow", "Continue", async () => {
          if (!online) await refresh();
          if (online && !pending && turn === turns.at(-1)) {
            ask("Continue where you left off without repeating the previous text.");
          }
        }));
      } else if (enableThinking) {
        recovery.append(action("again", "Retry without thinking", () => retry({thinking: false})));
      }
      if (maxTokens < maximum) {
        recovery.append(action("again", "Retry with " + maximum.toLocaleString() + " tokens",
          () => retry({limit: maximum})));
      } else if (!turn.answer && !enableThinking) {
        issue.textContent += " Restart with a higher --max-new-tokens to allow a longer answer.";
      }
    } else if (!turn.answer) {
      issue.textContent = "No answer returned. Try more output tokens or disable thinking.";
    }
    turn.complete = !!turn.answer;
  } catch (error) {
    if (control.signal.aborted) {
      issue.textContent = "Generation stopped.";
    } else {
      issue.textContent = error instanceof TypeError ? "Lost connection to Peregrine." : error.message;
      queueMicrotask(refresh);
    }
  } finally {
    cancelAnimationFrame(frame);
    pending = null;
    progress.hidden = true;
    issue.hidden = !issue.textContent;
    if (usage) showUsage(meta, usage, start, firstText);
    if (turn.answer) {
      format(answer, turn.answer);
      meta.append(action("copy", "Copy", e => copy(e.currentTarget, turn.answer)));
    }
    const retryButton = action("again", "Retry", () => retry());
    retryButton.className = "retry";
    meta.append(retryButton);
    $("announce").textContent = issue.textContent || "Reply complete";
    update();
    scrollDown();
  }
}

resize();
refresh();
