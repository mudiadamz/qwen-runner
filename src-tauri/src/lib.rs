//! Qwen Runner — Tauri backend.
//!
//! Design rule: the OpenRouter API key never enters the webview. It lives in the
//! OS credential store, is read here, and goes straight into an Authorization
//! header. No command ever returns it to the frontend.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, State};

const SERVICE: &str = "qwen-runner";
const ACCOUNT: &str = "openrouter";
const API: &str = "https://openrouter.ai/api/v1";

/// Per-file cap for attachments. Big enough for real source files, small enough
/// that a stray log file can't blow up the context window (and your bill).
const MAX_ATTACH_BYTES: usize = 256 * 1024;

pub struct AppState {
    http: reqwest::Client,
    /// Cancellation flags keyed by request id, set by `chat_cancel`.
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
}

// ─── Key management ──────────────────────────────────────────────────────────

fn entry() -> Result<keyring::Entry, String> {
    keyring::Entry::new(SERVICE, ACCOUNT).map_err(|e| format!("credential store unavailable: {e}"))
}

/// Whether a key is stored. Deliberately returns a bool, never the key itself.
#[tauri::command]
fn key_status() -> Result<bool, String> {
    match entry()?.get_password() {
        Ok(k) => Ok(!k.trim().is_empty()),
        Err(keyring::Error::NoEntry) => Ok(false),
        Err(e) => Err(e.to_string()),
    }
}

#[tauri::command]
fn key_set(key: String) -> Result<(), String> {
    let key = key.trim();
    if key.is_empty() {
        return Err("Key is empty.".into());
    }
    if !key.starts_with("sk-or-") {
        return Err("That doesn't look like an OpenRouter key — expected it to start with \"sk-or-\".".into());
    }
    entry()?
        .set_password(key)
        .map_err(|e| format!("could not save to credential store: {e}"))
}

#[tauri::command]
fn key_clear() -> Result<(), String> {
    match entry()?.delete_credential() {
        Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}

fn read_key() -> Result<String, String> {
    match entry()?.get_password() {
        Ok(k) if !k.trim().is_empty() => Ok(k),
        Ok(_) | Err(keyring::Error::NoEntry) => {
            Err("No API key stored. Click the key button to add one.".into())
        }
        Err(e) => Err(e.to_string()),
    }
}

// ─── Models ──────────────────────────────────────────────────────────────────

/// The catalog is public, so this works before a key is set.
#[tauri::command]
async fn list_models(state: State<'_, AppState>) -> Result<Value, String> {
    let http = state.http.clone();
    let res = http
        .get(format!("{API}/models"))
        .send()
        .await
        .map_err(|e| format!("could not reach OpenRouter: {e}"))?;

    let status = res.status();
    if !status.is_success() {
        return Err(format!("model list failed: HTTP {status}"));
    }
    res.json().await.map_err(|e| format!("bad model list: {e}"))
}

// ─── Chat streaming ──────────────────────────────────────────────────────────

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ChatReq {
    id: String,
    model: String,
    messages: Vec<Value>,
    temperature: f64,
    top_p: f64,
    max_tokens: Option<u32>,
}

#[derive(Clone, Serialize)]
struct Delta<'a> {
    id: &'a str,
    content: Option<String>,
    reasoning: Option<String>,
}

#[tauri::command]
async fn chat_stream(app: AppHandle, state: State<'_, AppState>, req: ChatReq) -> Result<(), String> {
    let key = read_key()?;
    let http = state.http.clone();

    let cancel = Arc::new(AtomicBool::new(false));
    {
        // Scoped: a MutexGuard is not Send and must not be held across an await.
        let mut m = state.cancels.lock().map_err(|_| "state lock poisoned")?;
        m.insert(req.id.clone(), cancel.clone());
    }

    let result = run_stream(&app, &http, &key, &req, &cancel).await;

    if let Ok(mut m) = state.cancels.lock() {
        m.remove(&req.id);
    }

    match result {
        Ok(stopped) => {
            let _ = app.emit("chat:done", json!({ "id": req.id, "stopped": stopped }));
            Ok(())
        }
        Err(e) => {
            let _ = app.emit("chat:error", json!({ "id": req.id, "message": e }));
            Ok(()) // reported via event; not a command failure
        }
    }
}

/// Returns Ok(true) if the user stopped it, Ok(false) on natural end.
async fn run_stream(
    app: &AppHandle,
    http: &reqwest::Client,
    key: &str,
    req: &ChatReq,
    cancel: &AtomicBool,
) -> Result<bool, String> {
    let mut body = json!({
        "model": req.model,
        "messages": req.messages,
        "stream": true,
        "temperature": req.temperature,
        "top_p": req.top_p,
        "usage": { "include": true },
    });
    if let Some(mt) = req.max_tokens {
        body["max_tokens"] = json!(mt);
    }

    let res = http
        .post(format!("{API}/chat/completions"))
        .bearer_auth(key)
        .header("HTTP-Referer", "https://github.com/local/qwen-runner")
        .header("X-Title", "Qwen Runner")
        .json(&body)
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;

    let status = res.status();
    if !status.is_success() {
        let text = res.text().await.unwrap_or_default();
        // Surface OpenRouter's own error message when it sends one.
        let detail = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v["error"]["message"].as_str().map(str::to_string))
            .unwrap_or(text);
        return Err(format!("{status} — {detail}"));
    }

    let mut stream = res.bytes_stream();
    // Bytes, not String: a chunk can split a multi-byte UTF-8 char, and Qwen
    // emits plenty of CJK. '\n' is ASCII and UTF-8 is self-synchronizing, so
    // splitting on it is safe; we only decode once a line is complete.
    let mut buf: Vec<u8> = Vec::new();

    while let Some(chunk) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Ok(true);
        }
        let bytes = chunk.map_err(|e| format!("stream broke: {e}"))?;
        buf.extend_from_slice(&bytes);

        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim();

            if line.is_empty() || line.starts_with(':') {
                continue; // ": OPENROUTER PROCESSING" keepalive
            }
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                continue;
            }
            let Ok(j) = serde_json::from_str::<Value>(data) else {
                continue; // ignore frames we can't parse rather than killing the stream
            };
            if let Some(msg) = j["error"]["message"].as_str() {
                return Err(msg.to_string());
            }

            let d = &j["choices"][0]["delta"];
            let content = d["content"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
            let reasoning = d["reasoning"].as_str().filter(|s| !s.is_empty()).map(str::to_string);
            if content.is_some() || reasoning.is_some() {
                let _ = app.emit("chat:delta", Delta { id: &req.id, content, reasoning });
            }
            if j["usage"].is_object() {
                let _ = app.emit("chat:usage", json!({ "id": req.id, "usage": j["usage"] }));
            }
        }
    }
    Ok(cancel.load(Ordering::Relaxed))
}

#[tauri::command]
fn chat_cancel(state: State<'_, AppState>, id: String) -> Result<(), String> {
    if let Ok(m) = state.cancels.lock() {
        if let Some(f) = m.get(&id) {
            f.store(true, Ordering::Relaxed);
        }
    }
    Ok(())
}

// ─── File attachments (read-only, always user-initiated) ─────────────────────

/// Images/PDFs are base64'd into the prompt, and base64 inflates ~33%, so keep
/// the raw cap well under what a request can carry. 12 MiB raw ≈ 16 MiB encoded.
const MAX_BINARY_BYTES: usize = 12 * 1024 * 1024;

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Attachment {
    name: String,
    path: String,
    bytes: usize,
    /// "text" | "image" | "pdf" — tells the frontend how to build the content part.
    kind: String,
    /// MIME for image/pdf; empty for text.
    mime: String,
    /// Populated for `kind == "text"`.
    text: String,
    /// `data:<mime>;base64,...` for image/pdf; empty for text.
    data_url: String,
    truncated: bool,
}

/// Reject binaries we don't otherwise recognise: a NUL byte in the first 8 KiB is
/// the classic heuristic and keeps us from pasting a random binary as mojibake.
fn looks_binary(b: &[u8]) -> bool {
    b.iter().take(8192).any(|&c| c == 0)
}

fn ext_of(name: &str) -> String {
    name.rsplit('.').next().map(|s| s.to_ascii_lowercase()).unwrap_or_default()
}

fn image_mime(ext: &str) -> Option<&'static str> {
    Some(match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        _ => return None,
    })
}

fn to_data_url(mime: &str, bytes: &[u8]) -> String {
    use base64::Engine;
    format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
}

fn read_one(path: &std::path::Path) -> Result<Attachment, String> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| path.to_string_lossy().to_string());

    let meta = std::fs::metadata(path).map_err(|e| format!("{name}: {e}"))?;
    if meta.is_dir() {
        return Err(format!("{name} is a folder — pick files instead."));
    }

    let raw = std::fs::read(path).map_err(|e| format!("{name}: {e}"))?;
    let ext = ext_of(&name);
    let mk = |kind: &str, mime: &str, text: String, data_url: String, truncated: bool| Attachment {
        name: name.clone(),
        path: path.to_string_lossy().to_string(),
        bytes: raw.len(),
        kind: kind.into(),
        mime: mime.into(),
        text,
        data_url,
        truncated,
    };

    // 1. Images — send as an image_url data URI (needs a vision-capable model).
    if let Some(mime) = image_mime(&ext) {
        if raw.len() > MAX_BINARY_BYTES {
            return Err(format!("{name} is {:.1} MB — over the {} MB image limit.",
                raw.len() as f64 / 1048576.0, MAX_BINARY_BYTES / 1048576));
        }
        let url = to_data_url(mime, &raw);
        return Ok(mk("image", mime, String::new(), url, false));
    }

    // 2. PDFs — send as a file data URI; OpenRouter parses them server-side.
    if ext == "pdf" {
        if raw.len() > MAX_BINARY_BYTES {
            return Err(format!("{name} is {:.1} MB — over the {} MB document limit.",
                raw.len() as f64 / 1048576.0, MAX_BINARY_BYTES / 1048576));
        }
        let url = to_data_url("application/pdf", &raw);
        return Ok(mk("pdf", "application/pdf", String::new(), url, false));
    }

    // 3. Everything else is treated as text; reject if it sniffs binary.
    if looks_binary(&raw) {
        return Err(format!("{name}: unsupported binary type. Attach images (png/jpg/gif/webp), PDFs, or text/code files."));
    }
    let truncated = raw.len() > MAX_ATTACH_BYTES;
    let slice = if truncated { &raw[..MAX_ATTACH_BYTES] } else { &raw[..] };
    Ok(mk("text", "", String::from_utf8_lossy(slice).to_string(), String::new(), truncated))
}

#[derive(Serialize)]
struct ReadResult {
    files: Vec<Attachment>,
    /// Per-file failures, surfaced to the user instead of silently dropped.
    errors: Vec<String>,
}

fn read_many(paths: Vec<std::path::PathBuf>) -> ReadResult {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    for p in paths {
        match read_one(&p) {
            Ok(a) => files.push(a),
            Err(e) => errors.push(e),
        }
    }
    ReadResult { files, errors }
}

/// Open the OS file picker and read whatever the user chooses.
#[tauri::command]
async fn pick_files(app: AppHandle) -> Result<ReadResult, String> {
    use tauri_plugin_dialog::DialogExt;

    let (tx, rx) = tokio::sync::oneshot::channel();
    app.dialog()
        .file()
        .set_title("Attach files to the prompt")
        .pick_files(move |paths| {
            let _ = tx.send(paths);
        });

    let picked = rx.await.map_err(|e| format!("dialog closed unexpectedly: {e}"))?;
    let Some(picked) = picked else {
        return Ok(ReadResult { files: vec![], errors: vec![] }); // user cancelled
    };

    let paths = picked
        .into_iter()
        .filter_map(|p| p.into_path().ok())
        .collect();
    Ok(read_many(paths))
}

/// Read paths handed over by a drag-and-drop onto the window.
#[tauri::command]
fn read_paths(paths: Vec<String>) -> ReadResult {
    read_many(paths.into_iter().map(std::path::PathBuf::from).collect())
}

// ─── Entry point ─────────────────────────────────────────────────────────────

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let http = reqwest::Client::builder()
        .user_agent(concat!("qwen-runner/", env!("CARGO_PKG_VERSION")))
        // No global timeout: a long reasoning turn can legitimately stall before
        // the first token. Cap connect time only.
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .expect("failed to build HTTP client");

    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState { http, cancels: Mutex::new(HashMap::new()) })
        .invoke_handler(tauri::generate_handler![
            key_status,
            key_set,
            key_clear,
            list_models,
            chat_stream,
            chat_cancel,
            pick_files,
            read_paths,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_detection() {
        assert!(looks_binary(b"\x89PNG\r\n\x1a\n\x00\x00"));
        assert!(!looks_binary(b"fn main() {}\n"));
        assert!(!looks_binary("日本語のテキスト".as_bytes()));
        assert!(!looks_binary(b""));
    }

    #[test]
    fn truncation_marks_flag() {
        let dir = std::env::temp_dir().join("qr-test-trunc");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("big.txt");
        std::fs::write(&p, "x".repeat(MAX_ATTACH_BYTES + 500)).unwrap();
        let a = read_one(&p).unwrap();
        assert!(a.truncated);
        assert_eq!(a.text.len(), MAX_ATTACH_BYTES);
        assert_eq!(a.bytes, MAX_ATTACH_BYTES + 500);
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn small_file_not_truncated() {
        let dir = std::env::temp_dir().join("qr-test-small");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("s.rs");
        std::fs::write(&p, "fn main() {}").unwrap();
        let a = read_one(&p).unwrap();
        assert_eq!(a.kind, "text");
        assert!(!a.truncated);
        assert_eq!(a.text, "fn main() {}");
        assert!(a.data_url.is_empty());
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn image_becomes_data_url() {
        let dir = std::env::temp_dir().join("qr-test-img");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("pic.png");
        // Not a real PNG, but classification is by extension and we base64 the bytes.
        std::fs::write(&p, b"\x89PNG\r\n\x1a\n whatever bytes").unwrap();
        let a = read_one(&p).unwrap();
        assert_eq!(a.kind, "image");
        assert_eq!(a.mime, "image/png");
        assert!(a.data_url.starts_with("data:image/png;base64,"));
        assert!(a.text.is_empty(), "image must not be pasted as text");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn pdf_becomes_file_data_url() {
        let dir = std::env::temp_dir().join("qr-test-pdf");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("doc.pdf");
        std::fs::write(&p, b"%PDF-1.7\n...\x00binary").unwrap();  // NUL inside; must NOT be rejected
        let a = read_one(&p).unwrap();
        assert_eq!(a.kind, "pdf");
        assert!(a.data_url.starts_with("data:application/pdf;base64,"));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn unknown_binary_rejected() {
        let dir = std::env::temp_dir().join("qr-test-bin");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("mystery.dat");
        std::fs::write(&p, b"\x00\x01\x02\x03bad").unwrap();
        assert!(read_one(&p).is_err(), "unknown binary should be refused, not mangled");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn missing_file_errors_not_panics() {
        assert!(read_one(std::path::Path::new("C:/definitely/not/here.txt")).is_err());
    }

    #[test]
    fn read_many_isolates_failures() {
        let dir = std::env::temp_dir().join("qr-test-many");
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.txt");
        std::fs::write(&good, "hello").unwrap();
        let r = read_many(vec![good.clone(), dir.join("missing.txt")]);
        assert_eq!(r.files.len(), 1, "good file should still come through");
        assert_eq!(r.errors.len(), 1, "bad file should be reported, not dropped");
        std::fs::remove_file(&good).ok();
    }

    /// Guards the UTF-8 chunk-boundary bug: CJK split across TCP chunks must not
    /// turn into replacement characters.
    #[test]
    fn sse_line_split_preserves_utf8() {
        let payload = "你好世界".as_bytes();
        let mid = 5; // deliberately inside a 3-byte char
        let (a, b) = payload.split_at(mid);

        let mut buf: Vec<u8> = Vec::new();
        let mut out = String::new();
        for part in [a, b, b"\n"] {
            buf.extend_from_slice(part);
            while let Some(pos) = buf.iter().position(|&c| c == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                out.push_str(String::from_utf8_lossy(&line).trim());
            }
        }
        assert_eq!(out, "你好世界", "UTF-8 must survive a mid-character chunk split");
    }
}
