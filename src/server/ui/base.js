"use strict";

const $ = id => document.getElementById(id);

function node(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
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

function showServer(data) {
  $("signal").classList.toggle("online", !!data);
  if (!data) {
    $("details").close();
    $("model").textContent = "Offline";
    return;
  }
  const s = data.settings, r = data.requests;
  const name = s.name.replace(" (4-bit)", "");
  const rows = [
    ["Model", name], ["API model ID", s.model],
    ["Context", s.max_total_tokens.toLocaleString() + " tokens"],
    ["Batch limit", s.batch_limit], ["Draft", s.draft],
    ["Metal at startup", (s.metal_bytes_at_start / 2**30).toFixed(2) + " GiB"],
    ["In flight", r.in_flight], ["Chat requests", r.chat],
  ];
  if (s.systemone !== "off") rows.push(["System One requests", r.systemone]);
  if (s.systemone_max_tokens != null) {
    const limit = s.systemone_max_tokens;
    rows.push(["System One limit", limit ? limit.toLocaleString() + " tokens per question with state" : "Off"]);
  }
  $("values").replaceChildren();
  for (const [key, value] of rows) $("values").append(node("dt", "", key), node("dd", "", String(value)));
  $("model").textContent = name;
}

$("endpoint").textContent = location.origin + "/v1";
$("copy-url").onclick = e => copy(e.currentTarget, $("endpoint").textContent);

for (const close of document.querySelectorAll(".close")) close.onclick = () => close.closest("dialog").close();
