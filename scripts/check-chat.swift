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

find("#settings").click()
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
return "PASS WebKit chat, streaming, stop, new chat, send and retry"
"""#

final class Check: NSObject, WKNavigationDelegate {
    func webView(_ view: WKWebView, didFinish navigation: WKNavigation!) {
        view.callAsyncJavaScript(checks, arguments: [:], in: nil, in: .page) { result in
            switch result {
            case .success(let message): print(message); exit(0)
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
