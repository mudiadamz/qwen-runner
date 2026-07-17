# Qwen Runner

A desktop chat app for running Qwen models on [OpenRouter](https://openrouter.ai).
Rust + Tauri 2 backend, dependency-free HTML frontend. No bundler, no npm runtime deps.

Default model: `qwen/qwen3.6-27b` (262K context). The picker reads OpenRouter's live
catalog, so newer models appear without a code change.

## Run it

```sh
cd src-tauri && cargo check          # or, for the app:
npx @tauri-apps/cli@2 dev            # dev window
npx @tauri-apps/cli@2 build          # -> src-tauri/target/release/bundle (msi + nsis)
```

Requires Rust, MSVC build tools, and WebView2 (bundled with Windows 11).
On first launch, paste an OpenRouter key ([get one](https://openrouter.ai/keys)).

## Where the API key lives

The key is the reason this is a desktop app and not a web page:

- Stored in the **Windows Credential Manager** via the `keyring` crate — not a file, not localStorage.
- **All OpenRouter HTTP happens in Rust.** The key goes credential store → `Authorization` header.
- It is **never sent to the webview**. `key_status` returns a bool; no command returns the key.
  Even a full XSS in the frontend cannot read it — the worst it can do is ask the backend to
  make a request on its behalf.
- The webview's CSP has no `connect-src` to any remote host, so the frontend cannot call out at all.

To rotate: 🔑 → paste new key. To remove: 🔑 → Remove (deletes the credential).

## Filesystem access

Read-only and always user-initiated — there is no agent loop and the model cannot touch disk.

- **📎 / Ctrl+O** — OS file picker.
- **Drag and drop** files onto the window.
- Contents are wrapped in `<file path="...">` blocks and prepended to your next message.
- Binaries are rejected (NUL-byte sniff); files are capped at 256 KB each and marked `✂` when truncated.
- Attachments show as removable chips before you send, so nothing goes to the API unseen.

## Features

- Live model catalog with search, price ($/1M in–out) and context length per model
- Streaming with a working Stop button (cancellation flag checked per chunk in Rust)
- Reasoning traces in a collapsible block with think-time
- **Syntax-highlighted code blocks** — highlight.js, vendored locally (`src/highlight.min.js` +
  `highlight-theme.css`, served same-origin so it works offline). Explicit fence language is used
  when given, otherwise the language is auto-detected. Model output is escaped, then highlighted.
- Per-message cost, token counts, tok/s
- System prompt, temperature, top_p, max tokens, history depth (⚙)
- Edit a message to fork; retry a reply
- Conversation + settings persist in localStorage (last 100 messages)

## Layout

```
src/index.html        frontend: UI, markdown renderer, IPC calls
src-tauri/src/lib.rs  backend: keyring, OpenRouter streaming, file reads
src-tauri/tauri.conf.json
```

## Tests

```sh
cd src-tauri && cargo test    # 6 tests: binary sniff, truncation, UTF-8 chunk splits
```

The frontend's markdown renderer and SSE parser have a JS test suite (20 and 5 cases)
covering HTML escaping of model output, `javascript:` URL rejection, and chunk-boundary splits.

## Notes

- `reqwest 0.13` defaults to rustls; `keyring 4` re-exports `Entry` via its `v1` feature.
- SSE is parsed as **bytes**, not text: a TCP chunk can split a multi-byte UTF-8 character,
  which matters a lot for a model that emits CJK. Lines are only decoded once complete.
