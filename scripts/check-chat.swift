// Optional end-to-end test for scripts/check-server --browser.
// Use the system WebKit with no visible window or persistent browser state.
import AppKit
import WebKit

let checks = #"""
const find = selector => document.querySelector(selector)
async function waitFor(ready, problem) {
  const deadline = Date.now() + 30000
  while (!ready()) {
    if (Date.now() > deadline) throw Error(problem)
    await new Promise(resolve => setTimeout(resolve, 40))
  }
}
await waitFor(() => find("#signal.online"), "Waiting for /status")
find("#server").click()
if (find("#endpoint").textContent !== location.origin + "/v1") throw Error("Wrong API endpoint")
if (find("#dashboard").hidden || find("#dashboard").href !== location.origin + "/dashboard" ||
    find("#dashboard").target !== "_blank") throw Error("Missing dashboard link")
find("#details .close").click()

// An event can split in the middle of a UTF-8 character. Require a final
// [DONE] even when all preceding events are well formed.
const sample = "réponse 🐦 你好"
const bytes = new TextEncoder().encode('data: ' + JSON.stringify({sample}) + '\r\n\r\ndata: [DONE]\n\n')
let result
await stream(new Response(new ReadableStream({start(c) {
  for (const b of bytes) c.enqueue(new Uint8Array([b]))
  c.close()
}})), event => { result = event.sample })
if (result !== sample) throw Error("Corrupted split UTF-8")
let truncated = false
try { await stream(new Response("data: {}\n\n"), () => {}) } catch { truncated = true }
if (!truncated) throw Error("Accepted an incomplete stream")
const text = document.createElement("div")
format(text, "**bold** <em>literal</em>")
if (text.querySelector("em") || !text.textContent.includes("<em>literal</em>")) throw Error("Rendered model HTML")

// Force length stops without spending thousands of tokens. Verify the actual
// chat payloads and transcript, then restore the live endpoint for the UI test.
const {max_new_tokens: maximum, max_total_tokens: context, warm_on_type: hints} = (await (await fetch("/status")).json()).settings
const originalFetch = window.fetch, requests = []
// This test view has no visible window. Simulate a foreground tab, use
// native input events and inspect the real, same-origin hint response.
const calls = []
window.fetch = (url, options) => {
  const response = originalFetch(url, options)
  if (url === "/chat/warm") calls.push({options, response})
  return response
}
try {
  const box = find("#input")
  box.focus()
  Object.defineProperty(document, "hidden", {value: true, configurable: true})
  document.execCommand("insertText", false, "hidden")
  if (calls.length) throw Error("Background typing hint")
  Object.defineProperty(document, "hidden", {value: false, configurable: true})
  for (const part of ["draft", " only"]) document.execCommand("insertText", false, part)
  if (box.value !== "hiddendraft only" || calls.length !== (hints ? 1 : 0)) throw Error("Typing hint count")
  if (hints) {
    const {options, response} = calls[0]
    if (options.method !== "POST" || options.body != null || options.mode !== "same-origin" ||
        options.credentials !== "omit" || options.referrerPolicy !== "no-referrer" ||
        JSON.stringify(options.headers) !== '{"X-Peregrine-Warm":"1"}' || (await response).status !== 204)
      throw Error("Expected an empty same-origin typing hint")
  }
  find("#fresh").click()
} finally {
  delete document.hidden
  window.fetch = originalFetch
}
let full = false
window.fetch = (url, options) => {
  if (url !== "/v1/chat/completions") return originalFetch(url, options)
  const body = JSON.parse(options.body)
  requests.push(body)
  const delta = body.enable_thinking ? {reasoning_content: "thinking"} : {content: "partial"}
  const event = {choices: [{delta, finish_reason: "length"}]}
  if (full) event.usage = {total_tokens: context, prompt_tokens: context - 1, completion_tokens: 1}
  return Promise.resolve(new Response("data: " + JSON.stringify(event) + "\n\ndata: [DONE]\n\n"))
}
const last = selector => find("section:last-child " + selector)
const finished = () => waitFor(() => last(".retry"), "Waiting for truncated reply")
try {
  find("#settings").click()
  if (find("#limit").valueAsNumber !== maximum) throw Error("Wrong default reply limit")
  find("#options .close").click()
  find("#examples button").click()
  find("#send").click()
  await finished()
  if (requests[0].max_tokens !== maximum) throw Error("Chat used the API fallback")
  last(".recovery button").click()
  await finished()
  const followup = requests[1].messages
  if (followup.length !== 3 || followup[1].content !== "partial" || followup[2].role !== "user") throw Error("Lost partial reply")
  find("#fresh").click()
  find("#settings").click()
  find("#limit").value = 1
  find("#generation").requestSubmit()
  find("#examples button").click()
  find("#send").click()
  await finished()
  if (maximum > 1) {
    last(".recovery button:last-child").click()
    await finished()
    if (requests.at(-1).max_tokens !== maximum || requests.at(-1).messages.length !== 1) throw Error("Longer retry failed")
  }
  find("#thinking").click()
  last(".retry").click()
  await finished()
  if (requests.at(-1).max_tokens !== 1 || !requests.at(-1).enable_thinking) throw Error("Retry changed settings")
  last(".recovery button").click()
  await finished()
  if (requests.at(-1).enable_thinking || find(".answer").textContent !== "partial") throw Error("Thinking retry failed")
  find("#thinking").click()
  full = true
  last(".retry").click()
  await finished()
  if (last(".recovery button") || !last(".issue").textContent.includes("Context full")) throw Error("Wrong context warning")
  find("#fresh").click()
} finally {
  window.fetch = originalFetch
}

find("#settings").click()
find("#defaults").click()
if (find("#limit").valueAsNumber !== maximum) throw Error("Reset restored the API fallback")
find("#limit").value = Math.min(32, Number(find("#limit").max))
find("#generation").requestSubmit()
find("#examples button").click()
if (!find("#input").value) throw Error("Example did not fill the composer")
find("#send").click()
find("#send").click()
await waitFor(() => find(".issue")?.textContent.includes("stopped"), "Stop did not cancel the reply")
find("#fresh").click()
if (find("#messages").childElementCount) throw Error("New chat kept old messages")
const input = find("#input")
input.value = "Write a short greeting."
input.dispatchEvent(new Event("input"))
input.dispatchEvent(new KeyboardEvent("keydown", {key: "Enter", cancelable: true}))
for (let i = 0; i < 2; i++) {
  await waitFor(() => find(".retry"), "Reply did not finish")
  if (!find(".answer").textContent || !find(".meta span")) throw Error("Expected text and token counts")
  find(".meta [aria-expanded]").click()
  if (find(".usage").hidden || !find(".usage").textContent.includes("ms to first text")) throw Error("Missing timing")
  if (find("#messages").childElementCount !== 1) throw Error("Retry duplicated the prompt")
  if (i === 0) find(".retry").click()
}
return "PASS WebKit chat, reply limits, continue, streaming, stop, new chat, send and retry"
"""#

let dashboard = #"""
const find = selector => document.querySelector(selector)
const end = Date.now() + 15000
while (!find("#status.idle, #status.busy")) {
  if (Date.now() > end) throw Error("Dashboard failed to render")
  await new Promise(resolve => setTimeout(resolve, 50))
}
if (!find(".chart-svg circle") || !find("#req-body tr:nth-child(2)")) throw Error("Missing charts or requests")
if (document.documentElement.scrollWidth > innerWidth) throw Error("Dashboard overflows mobile screen")
if (!find('#signal.online') || !find('header a[href="/chat"]')) throw Error("Missing server or chat link")
find("#server").click()
if (!find("#details[open]") || find("#endpoint").textContent !== location.origin + "/v1" ||
    !find("#values").textContent.includes(find("#model").textContent)) throw Error("Wrong dashboard server details")
find("#details .close").click()
if (find("script:not([src]), style, [style]")) throw Error("Unexpected inline script or style")
if (pct(2048 / 532480) !== "<1%" || pct(.997) !== ">99%" || pct(0) !== "0%" || pct(1) !== "100%")
  throw Error("Incorrect cache percentage near empty or full")
const filter = find("#filter")
function select(value) {
  filter.value = value
  filter.dispatchEvent(new Event("change"))
  find("#req-body button").click()
  if (!find("#detail[open]") || !find("#breakdown").textContent.includes("Input tokens")) throw Error("Missing details")
  find("#detail button").click()
}
select("chat")
for (const [api, label] of [["responses", "Responses"], ["messages", "Messages"]]) {
  select(api)
  if (!find("#request-summary").textContent.includes(label) || !find("#breakdown").textContent.includes("Response format"))
    throw Error("Missing API details")
  if (Array.from(document.querySelectorAll("#req-body tr")).some(row => row.cells[1].textContent !== label))
    throw Error("Wrong API in filtered history")
}
if (!filter.querySelector('[value="systemone"]').hidden) {
  select("systemone")
  if (!find("#breakdown").textContent.includes("Questions") || find("#breakdown").textContent.includes("Decode")) throw Error("Wrong decision metrics")
}
return "PASS WebKit dashboard, charts, request filters and details"
"""#

final class Check: NSObject, WKNavigationDelegate {
    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        let onDashboard = view.url?.path == "/dashboard"
        view.callAsyncJavaScript(onDashboard ? dashboard : checks, arguments: [:], in: nil, in: .page) { result in
            switch result {
            case .success(let message):
                print(message)
                if onDashboard { exit(0) }
                view.load(URLRequest(url: URL(string: "/dashboard", relativeTo: view.url)!.absoluteURL))
            case .failure(let error): print("WebKit failed", error); exit(1)
            }
        }
    }
    func webView(_ view: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        print("Failed to open chat", error)
        exit(1)
    }
}

guard CommandLine.arguments.count == 2, let port = UInt16(CommandLine.arguments[1]) else {
    print("Run ./scripts/check-server --browser --port PORT")
    exit(2)
}
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let config = WKWebViewConfiguration()
config.websiteDataStore = .nonPersistent()
let frame = NSRect(x: 0, y: 0, width: 390, height: 760)
let window = NSWindow(contentRect: frame, styleMask: .borderless, backing: .buffered, defer: false)
let view = WKWebView(frame: frame, configuration: config)
let check = Check()
window.contentView = view
view.navigationDelegate = check
view.load(URLRequest(url: URL(string: "http://127.0.0.1:\(port)/")!))
DispatchQueue.main.asyncAfter(deadline: .now() + 100) {
    print("Timed out testing the chat page")
    exit(1)
}
app.run()
