"use strict";

const isNum = v => typeof v === "number" && Number.isFinite(v);
const dash = "–";
const fmt = (v, digits = 1) => isNum(v) ? v.toFixed(digits) : dash;
const fmtInt = v => isNum(v) ? v.toLocaleString() : dash;
const time = ms => new Date(ms).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
const modes = {mtp: "MTP", greedy: "Greedy", sampled: "Sampled", dflash: "DFlash2", speculative: "Local draft", systemone: "Scoring"};
const apis = {chat: "Chat", responses: "Responses", messages: "Messages", systemone: "System One"};
const failures = {client_disconnect: "Disconnected", validation: "Invalid", generation: "Failed", internal: "Internal error"};

// A request can succeed over HTTP but still run out of output tokens.
const interruptions = {length: "Output limit", no_answer: "No answer", repetition: "Repetition"};
const reasons = {...interruptions, stop: "End of turn", tool_calls: "Tool call", stop_sequence: "Client stop",
  reasoning_budget: "Thinking limit", unclosed_thought: "Unclosed thought"};

// A single 2,048-token entry can use less than 1% of the RAM budget.
function pct(v) {
  if (!isNum(v)) return dash;
  if (v > 0 && v < .01) return "<1%";
  if (v > .99 && v < 1) return ">99%";
  return Math.round(100 * v) + "%";
}

function fmtMs(v) {
  if (!isNum(v)) return dash;
  if (v > 0 && v < 1) return (v * 1000).toFixed(0) + " µs";
  if (v >= 1000) return (v / 1000).toFixed(2) + " s";
  return (v && v < 10 ? v.toFixed(1) : Math.round(v)) + " ms";
}

function svg(tag, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text != null) el.textContent = text;
  return el;
}

const icons = {
  timer: "M9 2h6m-3 8v4l2 1m3-8 2-2M20 14a8 8 0 1 0-16 0 8 8 0 0 0 16 0Z",
  speed: "M3 17a10 10 0 1 1 18 0m-9-2 5-6M5 19h14",
  reuse: "M20 8a9 9 0 0 0-15-2L3 9m0-5v5h5m-4 7a9 9 0 0 0 15 2l2-3m0 5v-5h-5",
  streams: "M3 6h18M3 12h18M3 18h18M7 4v4m9 2v4m-6 2v4",
  tokens: "m12 3 10 5-10 5L2 8l10-5ZM2 12l10 5 10-5M2 16l10 5 10-5",
  check: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM8 12l3 3 5-6",
};

function metric(label, value, unit, caption, icon) {
  const card = node("div", "metric");
  const heading = node("h3");
  const mark = svg("svg", {viewBox: "0 0 24 24", "aria-hidden": "true"});
  mark.append(svg("path", {d: icons[icon]}));
  heading.append(mark, label);
  const number = node("div", "value", value);
  if (unit && value !== dash) number.append(node("span", "unit", unit));
  card.append(heading, number, node("div", "caption", caption));
  return card;
}

function showOverview(m, chats, decisions) {
  const r = m.recent, last = chats.at(-1), score = decisions.at(-1);
  const grid = $("hero-grid"), batch = m.batch;
  const avg = (value, unit = "") => value === dash ? "No samples yet" : "Avg. " + value + unit;
  $("overview").textContent = last ? `Latest generation #${last.request_id} · ${apis[last.api] || "Chat"}` :
    score ? `Latest decision #${score.request_id}` : "Live overview";
  if (!last && score) {
    grid.replaceChildren(
      metric("Decision time", fmtMs(score.duration_ms), "", avg(fmtMs(r.systemone_ms_avg)), "timer"),
      metric("Questions", fmtInt(score.questions), "", `${score.cached_questions} from cache`, "check"),
      metric("Input tokens", fmtInt(score.prompt_tokens), "", `${fmtInt(score.reuse_tokens)} reused`, "tokens"),
      metric("Queue time", fmtMs(score.queue_ms), "", `Scoring ${fmtMs(score.score_ms)}`, "streams")
    );
  } else {
    const accepted = m.dflash_enabled ? r.dflash_acceptance : r.mtp_acceptance;
    const decode = avg(fmt(r.decode_tok_s_avg), " tok/s");
    grid.replaceChildren(
      metric("First token", fmtMs(last?.ttft_ms), "", last ? avg(fmtMs(r.ttft_ms_avg)) : "Time to first output", "timer"),
      metric("Decode", fmt(last?.tok_s), "tok/s", !last ? "Tokens per second" :
        last.generated_tokens === 1 ? "1 token · " + decode : decode, "speed"),
      m.dflash_enabled || settings.draft === "MTP"
        ? metric(settings.draft + " acceptance", pct(accepted), "", "Weighted by draft tokens", "check")
        : metric("Prompt reused", pct(last?.prefix_hit_ratio), "", last ? avg(pct(r.prefix_hit_ratio_avg)) : "From prefix cache", "reuse"),
      batch
        ? metric("Active streams", fmtInt(batch.active_streams), "/ " + fmtInt(batch.limit),
            last ? `Up to ${last.batch_size} during #${last.request_id}` : "Live decode batch", "streams")
        : metric("Tokens per step", fmt(last?.tokens_per_step, 2), "", avg(fmt(r.tokens_per_step, 2)), "tokens")
    );
  }

  const stats = [
    ["Requests", m.requests_total], ["Failed", m.requests_failed],
    ["Input tokens", m.prompt_tokens_total], ["Generated", m.generated_tokens_total],
    ["Reused", m.reuse_tokens_total], ["Computed", m.computed_tokens_total],
    ...(m.systemone ? [["System One", m.systemone.requests], ["Cached answers", m.systemone.cached_questions]] :
      [["Prefix hits", m.prefix_cache.hits], ["Evictions", m.prefix_cache.evictions]])
  ];
  $("stat-strip").replaceChildren(...stats.map(([label, value]) => {
    const cell = node("div");
    cell.append(node("span", "", label), node("strong", "", fmtInt(value)));
    return cell;
  }));
}

function axisLabel(v, opts) {
  if (opts.percent) return pct(v);
  if (opts.timing) return fmtMs(v);
  if (v >= 1e6) return fmt(v / 1e6) + "M";
  if (v >= 1e3) return fmt(v / 1e3) + "k";
  return Number.isInteger(v) ? fmtInt(v) : fmt(v, v < 10 ? 2 : 1);
}

// Position points in completion order. Request IDs may finish out of order
// and some requests have no sample for a given field.
function chart(records, label, field, color, opts = {}) {
  const series = records.filter(r => isNum(r[field]));
  const card = node("div", "chart panel " + color);
  const heading = node("h3", "", label);
  card.append(heading);
  if (!series.length) {
    card.append(node("div", "empty", "No samples yet"));
    return card;
  }

  const values = series.map(r => r[field]);
  const low = Math.min(...values), high = Math.max(...values);
  const pad = (high - low) * .08 || high * .1 || 1;
  const min = opts.min ?? Math.max(0, low - pad);
  const max = opts.max ?? (opts.min != null ? high || 1 : high + pad);
  const w = 344, h = 104, left = opts.timing ? 54 : 42, right = w - 7, top = 10, bottom = h - 9;
  const x = i => left + (right - left) * (values.length === 1 ? .5 : i / (values.length - 1));
  const y = v => bottom - (bottom - top) * (v - min) / (max - min || 1);
  const last = series.at(-1);
  const latest = axisLabel(last[field], opts);
  heading.append(node("strong", "", latest));
  const plot = svg("svg", {
    class: "chart-svg", viewBox: `0 0 ${w} ${h}`, role: "img",
    "aria-label": `${label}. ${series.length} samples. Latest ${latest} on request #${last.request_id}.`
  });
  for (const v of [min, (min + max) / 2, max]) {
    plot.append(svg("line", {x1: left, y1: y(v), x2: right, y2: y(v)}));
    if (v === min || v === max) plot.append(svg("text", {x: 0, y: y(v) + 4}, axisLabel(v, opts)));
  }
  const end = x(values.length - 1);
  if (values.length > 1) {
    const points = values.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    plot.append(svg("polygon", {points: `${left},${bottom} ${points} ${right},${bottom}`}),
      svg("polyline", {points}));
  }
  plot.append(svg("circle", {cx: end, cy: y(last[field]), r: 3.5}));
  const range = node("div", "chart-range");
  range.append(node("span", "", "#" + series[0].request_id));
  if (series.length > 1) range.append(node("span", "", "#" + last.request_id));
  card.append(plot, range);
  return card;
}

function showCharts(m, chats, decisions) {
  const timing = {timing: true};
  const percent = {min: 0, max: 1, percent: true};
  const cards = [];
  if (chats.length) {
    cards.push(
      chart(chats, "First token", "ttft_ms", "ember", timing),
      chart(chats, "Decode · tok/s", "tok_s", "leaf"),
      chart(chats, "Prompt reused", "prefix_hit_ratio", "gold", percent),
      chart(chats, "Prefill", "prefill_ms", "rose", timing)
    );
    if (m.dflash_enabled || settings.draft === "MTP")
      cards.push(chart(chats, settings.draft + " acceptance", "acceptance", "teal", percent));
    else if (m.batch)
      cards.push(chart(chats, "Peak streams", "batch_size", "teal", {min: 0, max: m.batch.limit}));
    else
      cards.push(chart(chats, "Output tokens", "generated_tokens", "teal", {min: 0}));
    if (!decisions.length) {
      cards.push(m.batch && !m.dflash_enabled
        ? chart(chats, "Queue time", "queue_ms", "plum", timing)
        : chart(chats, "Tokens per step", "tokens_per_step", "plum", {min: 0}));
    }
  }
  if (decisions.length) {
    cards.push(chart(decisions, "System One latency", "duration_ms", "plum", timing));
    if (!chats.length) cards.push(
      chart(decisions, "Questions", "questions", "ember", {min: 0}),
      chart(decisions, "Cached answers", "cached_questions", "teal", {min: 0})
    );
  }
  const count = records.filter(r => r.ok).length;
  $("window").textContent = !cards.length ? "" : records.length === 1 ? "First completed request" :
    `${fmtInt(count)} of ${fmtInt(records.length)} succeeded · In completion order`;
  $("chart-grid").replaceChildren(...cards);
  $("no-samples").hidden = cards.length > 0;
}

function cacheSection(title, value, subtitle, ratio, items) {
  const section = node("div", "cache-section");
  section.append(node("h3", "", title));
  if (value != null) {
    const summary = node("div", "occupancy");
    summary.append(node("strong", "", value), node("span", "", subtitle));
    section.append(summary);
  }
  if (ratio !== undefined) {
    const bar = node("progress");
    bar.setAttribute("aria-label", title);
    bar.value = isNum(ratio) ? ratio : 0;
    if (!isNum(ratio)) bar.setAttribute("aria-hidden", "true");
    section.append(bar);
  }
  const stats = node("div", "cache-stats");
  for (const [label, text] of items) {
    const item = node("div");
    item.append(node("span", "", label), node("strong", "", text));
    stats.append(item);
  }
  section.append(stats);
  return section;
}

function showCache(m, last) {
  const pc = m.prefix_cache, sys = m.systemone;
  const used = pc.reserved_tokens ?? last?.cache_reserved_tokens;
  const limit = pc.max_cache_tokens;
  const ratio = limit && isNum(used) ? used / limit : null;
  const size = b => isNum(b) ? fmt(b / 2**30) + " GiB" : dash;
  const cache = [
    ["Entries", fmtInt(pc.resident_entries ?? last?.cache_resident_entries)],
    ["Evictions", fmtInt(pc.evictions ?? last?.cache_evictions_total)],
    ["Resident", fmtInt(pc.resident_tokens ?? last?.cache_resident_tokens)]
  ];
  if (sys) {
    if (pc.disk_limit_bytes) {
      cache.push(isNum(pc.disk_entries) ? ["SSD entries", fmtInt(pc.disk_entries)] : ["Parked", fmtInt(pc.parked_entries)],
        ["SSD used", size(pc.disk_bytes)], ["SSD limit", size(pc.disk_limit_bytes)]);
    } else cache.push(["SSD", "Off"]);
  } else {
    cache.push(["Pinned", fmtInt(pc.pinned_entries ?? last?.cache_pinned_entries)],
      ["Logits", pc.cached_logits == null ? dash : pc.cached_logits ? "Yes" : "No"]);
  }
  const hit = sys?.questions ? sys.cached_questions / sys.questions : null;
  $("cache-title").textContent = sys ? "Cache and System One" : "Prefix cache";
  $("cache-note").hidden = !pc.busy;
  $("cache-panel").replaceChildren(
    cacheSection("RAM prefix cache", limit ? pct(ratio) : "Off",
      limit ? `${fmtInt(used)} / ${fmtInt(limit)} tokens` : "", ratio, cache),
    cacheSection("Chat prefix reuse", pct(pc.token_hit_ratio), `${fmtInt(pc.prefill_chunk_tokens)} tokens per chunk`,
      pc.token_hit_ratio, [
        ["Hits", fmtInt(pc.hits)], ["Misses", fmtInt(pc.misses)],
        ["Reused", fmtInt(pc.hit_tokens)], ["Computed", fmtInt(pc.computed_tokens)]
      ]),
    sys ? cacheSection("System One", fmtMs(m.recent.systemone_ms_avg), "Recent average latency", undefined, [
      ["Requests", fmtInt(sys.requests)], ["Questions", fmtInt(sys.questions)],
      ["Cached", fmtInt(sys.cached_questions)], ["Hit rate", pct(hit)]
    ]) : cacheSection("Prefill settings", null, "", undefined, [
      ["Chunk tokens", fmtInt(pc.prefill_chunk_tokens)], ["Chunk group", fmtInt(pc.prefill_chunk_group_size)],
      ["Token budget", fmtInt(limit)], ["Window", fmtInt(m.recent.window_capacity)]
    ])
  );
}

function showRows() {
  const pick = $("filter").value;
  const rows = records.filter(r => pick === "all" || pick === r.api ||
    (pick === "failed" && !r.ok) || (pick === "all-chat" && r.mode !== "systemone")).reverse();
  const showBatch = settings?.systemone !== "off" || settings?.glimmer_decode;
  const cols = ["ID", "API", "Mode", "Result", "Total", "Time", "Input", "Reused", "Output", "First token", "Tok/s"];
  if (showBatch) cols.push("Batch", "Queue", "Answers hit");
  cols.push("Prefill", "Tok/step", "Accept");
  $("columns").replaceChildren(...cols.map(label => {
    const th = node("th", "", label);
    th.scope = "col";
    return th;
  }));
  $("empty").hidden = rows.length > 0;
  $("empty").textContent = records.length ? "No matching requests." : "No completed requests yet.";
  $("req-table").parentElement.hidden = !rows.length;
  const focus = document.activeElement?.closest("#req-body tr")?.dataset.id;
  const body = $("req-body");
  body.replaceChildren(...rows.map(r => {
    const decision = r.mode === "systemone";
    const mode = Object.hasOwn(modes, r.mode) ? r.mode : "greedy";
    const interruption = interruptions[r.stop_reason];
    const outcome = r.ok ? interruption || "OK" : failures[r.error_kind] || "Failed";
    const tr = node("tr", !r.ok ? "failed" : interruption ? "interrupted" : "");
    tr.dataset.id = r.request_id;
    const button = node("button", "", "#" + r.request_id);
    button.setAttribute("aria-haspopup", "dialog");
    button.setAttribute("aria-label", `Request ${r.request_id} details`);
    const values = [
      button, apis[r.api] || dash, node("span", "mode " + mode, modes[mode]),
      node("span", "result", outcome), fmtMs(r.duration_ms), time(r.completed_unix_ms),
      fmtInt(r.prompt_tokens), fmtInt(r.reuse_tokens), decision ? dash : fmtInt(r.generated_tokens),
      fmtMs(r.ttft_ms), fmt(r.tok_s)
    ];
    if (showBatch) values.push(fmtInt(r.batch_size || null), fmtMs(r.queue_ms),
      r.questions ? `${r.cached_questions}/${r.questions}` : dash);
    values.push(fmtMs(r.prefill_ms), fmt(r.tokens_per_step, 2), pct(r.acceptance));
    for (const value of values) {
      const td = node("td", value === dash ? "muted" : "");
      td.append(value);
      tr.append(td);
    }
    return tr;
  }));
  if (focus) body.querySelector(`tr[data-id="${CSS.escape(focus)}"] button`)?.focus({preventScroll: true});
}

function showDetail(r) {
  if (!r) return;
  $("request-title").textContent = `Request #${r.request_id}`;
  const result = r.ok ? interruptions[r.stop_reason] || "Completed" : failures[r.error_kind] || "Failed";
  const when = new Date(r.completed_unix_ms);
  const stamp = node("time", "", when.toLocaleString());
  stamp.dateTime = when.toISOString();
  const summary = [apis[r.api], modes[r.mode]];
  if (r.sampled && r.mode !== "sampled") summary.push("Sampled");
  if (r.tool_loop_turns) summary.push("Tool loop (" + r.tool_loop_turns + " identical turns)");
  $("request-summary").replaceChildren([...summary, result].join(" · "), stamp);
  const fields = [
    ["Response format", r.stream == null ? dash : r.stream ? "Streaming (SSE)" : "JSON"],
    ["Total duration", fmtMs(r.duration_ms)], ["Queue time", fmtMs(r.queue_ms)],
    ["Input tokens", fmtInt(r.prompt_tokens)], ["Reused", fmtInt(r.reuse_tokens)],
    ["Computed", fmtInt(r.computed_tokens)]
  ];
  if (r.tool_loop_collapsed_turns) {
    fields.push(["Repeated turns omitted", fmtInt(r.tool_loop_collapsed_turns)],
      ["Input tokens omitted", fmtInt(r.tool_loop_collapsed_tokens)]);
  }
  if (r.mode === "systemone") {
    fields.push(["Questions", fmtInt(r.questions)], ["Cached answers", fmtInt(r.cached_questions)],
      ["Scoring", fmtMs(r.score_ms)]);
    if (r.decision_prefill_tokens != null) fields.push(["Prefill tokens processed", fmtInt(r.decision_prefill_tokens)]);
  } else {
    fields.push(["Generated tokens", fmtInt(r.generated_tokens)], ["Output limit", fmtInt(r.max_new_tokens || null)]);
    if (isNum(r.reasoning_tokens)) {
      fields.push(["Reasoning tokens", fmtInt(r.reasoning_tokens)],
        ["Other output tokens", fmtInt(r.generated_tokens - r.reasoning_tokens)]);
    }
    if (r.thinking_transition_tokens != null) fields.push(["Transition tokens", fmtInt(r.thinking_transition_tokens)]);
    if (r.closed_thinking_reason) fields.push(["Thinking closed by", reasons[r.closed_thinking_reason] || r.closed_thinking_reason]);
    if (r.stop_reason) fields.push(["Stop reason", reasons[r.stop_reason] || r.stop_reason]);
    fields.push(["Peak streams", fmtInt(r.batch_size || null)],
      ["Setup", fmtMs(r.setup_ms)], ["Prefill", fmtMs(r.prefill_ms)], ["First token", fmtMs(r.ttft_ms)],
      ["Decode time", fmtMs(r.decode_ms)], ["Tokens per second", fmt(r.tok_s)],
      ["Decode steps", fmtInt(r.decode_steps)], ["Tokens per step", fmt(r.tokens_per_step, 2)],
      ["Draft seed time", fmtMs(r.drafter_seed_ms)]);
    if (r.attempted) fields.push([modes[r.mode] + " accepted", `${r.accepted} / ${r.attempted} (${pct(r.acceptance)})`]);
  }
  if (r.cache_max_cache_tokens) {
    fields.push(["RAM cache at completion", `${fmtInt(r.cache_reserved_tokens)} / ${fmtInt(r.cache_max_cache_tokens)} tokens`],
      ["Resident entries", fmtInt(r.cache_resident_entries)]);
  }
  const dl = $("breakdown");
  dl.replaceChildren();
  for (const [name, value] of fields) {
    if (value === dash) continue;
    dl.append(node("dt", "", name), node("dd", "", value));
  }
  $("detail").showModal();
}

let settings, lastKey, lastSnapshot, records = [];
$("req-body").addEventListener("click", e => {
  const row = e.target.closest("tr");
  if (row) showDetail(records.find(r => r.request_id === Number(row.dataset.id)));
});
$("filter").addEventListener("change", showRows);

async function fetchJSON(url) {
  const response = await fetch(url, {cache: "no-store", signal: AbortSignal.timeout(10000)});
  if (!response.ok) throw new Error(response.status);
  return response.json();
}

async function refreshServer() {
  const data = await fetchJSON("/status");
  settings = data.settings;
  showServer(data);
  const filter = $("filter");
  const hideDecisions = settings.systemone === "off";
  filter.querySelector('[value="systemone"]').hidden = hideDecisions;
  if (hideDecisions && filter.value === "systemone") filter.value = "all";
}

$("server").onclick = () => {
  if (settings) $("details").showModal();
};

async function render(m) {
  // Requests can finish out of order. Fetch the ring only when it changes.
  const key = `${m.history.count}/${m.history.newest_request_id}`;
  if (key !== lastKey) {
    records = (await fetchJSON("/v1/metrics/history")).records;
    showRows();
  }
  const chats = records.filter(r => r.ok && r.mode !== "systemone" && r.generated_tokens);
  const decisions = records.filter(r => r.ok && r.mode === "systemone");
  showOverview(m, chats, decisions);
  if (key !== lastKey) showCharts(m, chats, decisions);
  showCache(m, records.at(-1));
  lastKey = key;
}

async function poll() {
  const status = $("status");
  try {
    if (!settings || $("details").open) await refreshServer();
    const m = await fetchJSON("/v1/metrics");
    // Preserve selections and avoid announcing the same state every second.
    const snapshot = JSON.stringify(m);
    if (snapshot !== lastSnapshot) {
      await render(m);
      $("notice").hidden = true;
      status.textContent = m.busy ? "Busy" : "Idle";
      status.className = m.busy ? "busy" : "idle";
      lastSnapshot = snapshot;
    }
    $("poll-time").textContent = "Updated " + time(Date.now());
  } catch {
    settings = lastKey = lastSnapshot = null;
    showServer(null);
    $("notice").hidden = false;
    if (status.className !== "offline") status.textContent = "Reconnecting";
    status.className = "offline";
  }
  setTimeout(poll, 1000);
}

poll();
