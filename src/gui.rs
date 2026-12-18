//! Localhost browser GUI. No external dependencies: a tiny HTTP server
//! on 127.0.0.1 serving an embedded dashboard plus JSON APIs for the
//! hardware probe, the unified placement planner, and the benchmark.

use std::io::{Read, Write};
use std::net::TcpListener;

use crate::bench::{run_bench, BenchConfig};
use crate::hw::{fmt_bytes, probe};
use crate::plan::{plan, PlanInput};

pub fn serve(port: u16, model: Option<String>) -> std::io::Result<()> {
    let _ = std::fs::create_dir_all(data_dir().join("models"));
    // CLI model wins; otherwise auto-load last used model.
    let model = model.or_else(|| config_get("model"));
    if let Some(m) = model {
        if !std::path::Path::new(&m).exists() {
            // Stale saved path: skip auto-load.
        } else {
            save_config(&[("model", &m)]);
            let body = format!(
                "path={}&gpu={}",
                url_encode(&m),
                config_get("gpu").unwrap_or_else(|| "1".into())
            );
            let _ = chat_load(&body);
        }
    }
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!("TileGGUF GUI: http://127.0.0.1:{port}/  (Ctrl+C to stop)");
    for stream in listener.incoming() {
        match stream {
            Ok(mut s) => {
                // Thread per connection so progress polling keeps working
                // while a conversion/benchmark runs.
                std::thread::spawn(move || {
                    let _ = handle(&mut s);
                });
            }
            Err(e) => eprintln!("accept error: {e}"),
        }
    }
    Ok(())
}

fn handle(stream: &mut std::net::TcpStream) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    // Read headers, then body per Content-Length.
    let header_end = loop {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break buf.len();
        }
        buf.extend_from_slice(&chunk[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        if buf.len() > 65536 {
            break buf.len();
        }
    };
    let headers = String::from_utf8_lossy(&buf[..header_end.min(buf.len())]).into_owned();
    let content_length: usize = headers
        .lines()
        .find_map(|l| {
            l.to_lowercase()
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse().ok())
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_length {
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    let path = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    let body_text = String::from_utf8_lossy(&buf[header_end.min(buf.len())..]).into_owned();

    if path.starts_with("/api/chat/send_stream") {
        return chat_send_stream(stream, &body_text);
    }
    let (content_type, body) = route(&path, &body_text);
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes())?;
    stream.flush()
}

fn route(path: &str, body: &str) -> (&'static str, String) {
    let (route, query) = match path.split_once('?') {
        Some((r, q)) => (r, q),
        None => (path, ""),
    };
    match route {
        "/" => ("text/html; charset=utf-8", INDEX_HTML.to_string()),
        "/api/probe" => ("application/json", probe_json()),
        "/api/plan" => ("application/json", plan_json(query)),
        "/api/bench" => ("application/json", bench_json(query)),
        "/api/convert/start" => ("application/json", convert_start(query)),
        "/api/convert/status" => ("application/json", convert_status()),
        "/api/chat/load" => ("application/json", chat_load(body)),
        "/api/chat/status" => ("application/json", chat_status()),
        "/api/chat/send" => ("application/json", chat_send(body)),
        "/api/chat/history" => ("application/json", chat_history()),
        "/api/chat/clear" => ("application/json", chat_clear()),
        "/api/chat/models" => ("application/json", chat_models()),
        "/api/chat/config" => ("application/json", chat_config(body)),
        "/api/chat/chats" => ("application/json", chat_list()),
        "/api/chat/open" => ("application/json", chat_open(body)),
        "/api/chat/delete" => ("application/json", chat_delete(body)),
        "/api/chat/stop" => {
            crate::engine::request_stop();
            ("application/json", "{\"ok\":true}".into())
        }
        "/api/chat/rename" => ("application/json", chat_rename(body)),
        "/api/chat/download" => ("application/json", chat_download(body)),
        "/api/chat/regen" => ("application/json", chat_regen()),
        _ => ("application/json", "{\"error\":\"not found\"}".to_string()),
    }
}

fn param(query: &str, key: &str, default: f64) -> f64 {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                if let Ok(parsed) = v.parse::<f64>() {
                    return parsed;
                }
            }
        }
    }
    default
}

fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn probe_json() -> String {
    let hw = probe();
    let gpus: Vec<String> = hw
        .gpus
        .iter()
        .map(|g| {
            format!(
                "{{\"name\":\"{}\",\"vram_total\":{},\"vram_free\":{},\"vram_free_h\":\"{}\"}}",
                esc(&g.name),
                g.vram_total,
                g.vram_free,
                fmt_bytes(g.vram_free)
            )
        })
        .collect();
    format!(
        "{{\"cpu_name\":\"{}\",\"cpu_physical_cores\":{},\"cpu_threads\":{},\"simd\":[{}],\"ram_total\":{},\"ram_total_h\":\"{}\",\"ram_available\":{},\"ram_available_h\":\"{}\",\"storage_free_h\":\"{}\",\"gpus\":[{}]}}",
        esc(&hw.cpu_name),
        hw.cpu_physical_cores,
        hw.cpu_threads,
        hw.simd
            .iter()
            .map(|s| format!("\"{}\"", esc(s)))
            .collect::<Vec<_>>()
            .join(","),
        hw.ram_total,
        fmt_bytes(hw.ram_total),
        hw.ram_available,
        fmt_bytes(hw.ram_available),
        fmt_bytes(hw.storage_free),
        gpus.join(",")
    )
}

fn plan_json(query: &str) -> String {
    let hw = probe();
    let gib = 1024f64 * 1024.0 * 1024.0;
    let vram_free = hw.gpus.iter().map(|g| g.vram_free).sum::<u64>();
    let input = PlanInput {
        model_bytes: (param(query, "model_gb", 4.9) * 1e9) as u64,
        kv_bytes: (param(query, "kv_gb", 1.0) * 1e9) as u64,
        ffn_fraction: param(query, "ffn", 0.7),
        ram_available: param(query, "ram_gb", 0.0).mul_add(gib, 0.0).max(0.0) as u64,
        vram_free: if param(query, "vram_gb", -1.0) >= 0.0 {
            (param(query, "vram_gb", 0.0) * 1e9) as u64
        } else {
            vram_free
        },
        gpu_bandwidth_gbs: param(query, "gpu_bw", 300.0),
        ram_bandwidth_gbs: param(query, "ram_bw", 40.0),
        ssd_bandwidth_gbs: param(query, "ssd_bw", 5.0),
    };
    let input = if input.ram_available == 0 {
        PlanInput {
            ram_available: hw.ram_available,
            ..input
        }
    } else {
        input
    };
    let skip = param(query, "skip", 0.7);
    let p = plan(&input, skip);
    let notes: Vec<String> = p.notes.iter().map(|n| format!("\"{}\"", esc(n))).collect();
    format!(
        "{{\"mode\":\"{}\",\"gpu_bytes\":{},\"ram_bytes\":{},\"ssd_bytes\":{},\"gpu_h\":\"{}\",\"ram_h\":\"{}\",\"ssd_h\":\"{}\",\"gpu_share\":{:.3},\"cpu_share\":{:.3},\"tok_s_dense\":{:.2},\"tok_s_tile\":{:.2},\"notes\":[{}]}}",
        p.mode.label(),
        p.gpu_bytes,
        p.ram_bytes,
        p.ssd_bytes,
        fmt_bytes(p.gpu_bytes),
        fmt_bytes(p.ram_bytes),
        fmt_bytes(p.ssd_bytes),
        p.gpu_work_share,
        p.cpu_work_share,
        p.est_tok_s_dense,
        p.est_tok_s_tile,
        notes.join(",")
    )
}

fn bench_json(query: &str) -> String {
    let cfg = BenchConfig {
        hidden: param(query, "hidden", 1024.0) as usize,
        intermediate: param(query, "intermediate", 4096.0) as usize,
        tile_neurons: param(query, "tile", 128.0) as usize,
        tokens: (param(query, "tokens", 20.0) as usize).clamp(1, 200),
        keep_fraction: param(query, "keep", 0.3).clamp(0.05, 1.0),
        threads: (param(query, "threads", 4.0) as usize).clamp(1, 64),
        cache_bytes: (param(query, "cache_mb", 2.0) * 1024.0 * 1024.0) as u64,
        io_threads: (param(query, "io_threads", 4.0) as usize).clamp(1, 64),
    };
    if cfg.hidden % 32 != 0 || cfg.intermediate % cfg.tile_neurons != 0 || cfg.tile_neurons == 0 {
        return "{\"error\":\"hidden must be multiple of 32; intermediate multiple of tile\"}"
            .to_string();
    }
    let report = run_bench(&cfg);
    let rows: Vec<String> = report
        .rows
        .iter()
        .map(|r| {
            format!(
                "{{\"mode\":\"{}\",\"ms_per_token\":{:.3},\"tok_s\":{:.2},\"bytes_per_token\":{},\"io_bytes_per_token\":{},\"cache_hits\":{},\"cache_misses\":{},\"rel_error\":{:.4}}}",
                r.mode,
                r.ms_per_token,
                r.tok_s,
                r.bytes_per_token,
                r.io_bytes_per_token,
                r.cache_hits,
                r.cache_misses,
                r.rel_error
            )
        })
        .collect();
    format!(
        "{{\"tiles\":{},\"tile_bytes\":{},\"model_bytes\":{},\"model_h\":\"{}\",\"pinned_ram\":{},\"rows\":[{}]}}",
        report.tiles,
        report.tile_bytes,
        report.model_bytes,
        fmt_bytes(report.model_bytes),
        report.pinned_ram,
        rows.join(",")
    )
}

const INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TileGGUF Chat</title>
<style>
:root{color-scheme:dark;--bg:#212121;--side:#171717;--panel:#2f2f2f;--text:#ececec;--muted:#b4b4b4;--accent:#10a37f;--border:#3a3a3a}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);height:100vh;display:flex;overflow:hidden}
aside{width:280px;background:var(--side);padding:14px;display:flex;flex-direction:column;gap:12px;flex-shrink:0;height:100vh}.chat-list{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:4px;min-height:0}.chat-item{display:flex;justify-content:space-between;align-items:center;gap:6px;padding:9px 10px;border-radius:9px;cursor:pointer;font-size:13.5px;color:var(--text)}.chat-item:hover{background:var(--panel)}.chat-item.current{background:var(--panel)}.chat-item span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.chat-del{background:transparent;border:0;color:var(--muted);cursor:pointer;font-size:13px;flex-shrink:0}.chat-del:hover{color:#f87171}
aside h1{font-size:17px;margin:2px 4px}
.newchat{background:transparent;border:1px solid var(--border);color:var(--text);border-radius:10px;padding:10px;text-align:left;cursor:pointer;font-size:14px}
.newchat:hover{background:var(--panel)}
label{font-size:12px;color:var(--muted);display:block;margin:8px 0 4px}
select,input[type=text],input[type=number]{width:100%;background:var(--panel);color:var(--text);border:1px solid var(--border);border-radius:8px;padding:8px;font-size:13px}
button.primary{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:9px 14px;font-weight:600;cursor:pointer;width:100%}
button.primary:disabled{opacity:.5}
.note{font-size:12px;color:var(--muted);line-height:1.5;word-break:break-word}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#666;margin-right:6px}
.dot.on{background:var(--accent)}
main{flex:1;display:flex;flex-direction:column;min-width:0}
.topbar{padding:12px 20px;border-bottom:1px solid var(--border);display:flex;justify-content:space-between;align-items:center}
.topbar b{font-size:15px}
#msgs{flex:1;overflow-y:auto;padding:24px 16px}
.thread{max-width:768px;margin:0 auto;display:flex;flex-direction:column;gap:22px}
.row{display:flex;gap:12px}
.avatar{width:30px;height:30px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:700}
.row.user{justify-content:flex-end}
.row.user .bubble{background:var(--panel);border-radius:20px;padding:10px 16px;max-width:75%;white-space:pre-wrap;word-break:break-word;line-height:1.55;font-size:15px}
.row.assistant .avatar{background:var(--accent);color:#fff}
.row.assistant .bubble{flex:1;min-width:0;line-height:1.65;font-size:15px;word-break:break-word}
.bubble p{margin:0 0 10px}
.bubble code.inline{background:#3a3a3a;border-radius:5px;padding:1px 5px;font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13px}
.codeblock{background:#0d0d0d;border:1px solid var(--border);border-radius:10px;margin:10px 0;overflow:hidden}
.codehead{display:flex;justify-content:space-between;align-items:center;background:#2a2a2a;padding:6px 12px;font-size:12px;color:var(--muted)}
.settings-page{position:fixed;inset:0;background:rgba(0,0,0,.6);display:flex;align-items:center;justify-content:center;z-index:50}.settings-page[hidden]{display:none}.settings-card{background:#2f2f2f;border:1px solid var(--border);border-radius:16px;padding:22px;width:min(520px,92vw);max-height:90vh;overflow-y:auto}.settings-head{display:flex;justify-content:space-between;align-items:center}.settings-head h2{margin:0;font-size:18px}.settings summary{cursor:pointer;font-size:14px;font-weight:600;padding:8px 4px;list-style:none}.settings summary::-webkit-details-marker{display:none}.copybtn{white-space:nowrap;background:transparent;border:0;color:var(--text);cursor:pointer;font-size:12px;padding:2px 6px;border-radius:6px}
.copybtn:hover{background:#3a3a3a}
.codeblock pre{margin:0;padding:14px;overflow-x:auto}
.codeblock code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:13.5px;line-height:1.55;color:#e6edf3;white-space:pre}
.mdh{margin:14px 0 6px}.mdlist{margin:6px 0 10px;padding-left:22px}.mdlist li{margin:3px 0}.mdtable{border-collapse:collapse;margin:10px 0;font-size:13.5px}.mdtable th,.mdtable td{border:1px solid var(--border);padding:6px 10px;text-align:left}.mdtable th{background:var(--panel)}.meta{font-size:11px;color:var(--muted);margin-top:6px}
.empty{text-align:center;color:var(--muted);margin-top:18vh}
.empty h2{color:var(--text);font-size:26px;font-weight:600}
.composer-wrap{padding:10px 16px 18px}
.composer{max-width:768px;margin:0 auto;background:var(--panel);border:1px solid var(--border);border-radius:24px;display:flex;align-items:flex-end;padding:8px 8px 8px 18px;gap:8px}
.composer textarea{flex:1;background:transparent;border:0;color:var(--text);font:inherit;font-size:15px;resize:none;outline:none;max-height:180px;padding:6px 0}
.sendbtn{width:36px;height:36px;border-radius:50%;border:0;background:var(--text);color:#111;font-size:17px;cursor:pointer;flex-shrink:0}
.sendbtn:disabled{opacity:.35}
.disclaimer{text-align:center;font-size:11px;color:var(--muted);margin-top:8px}
.cursor::after{content:"▋";animation:blink 1s steps(1) infinite;color:var(--muted)}
@keyframes blink{50%{opacity:0}}
@media(max-width:760px){aside{display:none}}
</style></head><body>
<aside>
<h1>TileGGUF</h1>
<button class="newchat" id="new_chat">＋ New chat</button>
<input type="text" id="chat_search" placeholder="Search chats…">
<div id="chat_list" class="chat-list"></div>
<button class="newchat" id="open_settings">⚙ Settings</button>
</aside>
<div id="settings_page" class="settings-page" hidden>
<div class="settings-card">
<div class="settings-head"><h2>Settings</h2><button class="copybtn" id="close_settings">✕ Close</button></div>
<label>Model</label>
<select id="model_pick"><option value="">— pick a discovered model —</option></select>
<label>Or GGUF path</label>
<input type="text" id="model_path" placeholder="/home/you/model.gguf">
<label>Compute</label>
<select id="gpu_sel"><option value="0">CPU only</option><option value="1">CPU + GPU</option></select>
<button class="primary" id="load_btn">Load model</button>
<label>Or download GGUF from URL (Hugging Face direct link)</label>
<input type="text" id="dl_url" placeholder="https://huggingface.co/.../model.gguf">
<button class="newchat" id="dl_btn" style="width:100%;text-align:center">Download model</button>
<p class="note"><span class="dot" id="status_dot"></span><span id="status">no model loaded</span></p>
<label>Temperature</label>
<input type="number" id="temp" value="0" min="0" max="2" step="0.1">
<label>Max tokens</label>
<input type="number" id="tokens" value="256" min="1" max="2048">
<p class="note" id="data_dir"></p>
<p class="note">Converted tiles + settings are saved in the data dir and reused — no reconverting.</p>
</div>
</div>
<main>
<div class="topbar"><b id="top_model">TileGGUF Chat</b><span><button class="copybtn" id="regen_btn">↻ Regenerate</button> <span class="note" id="top_status"></span></span></div>
<div id="msgs"><div class="thread" id="thread">
<div class="empty" id="empty"><h2>What can I help with?</h2><p>Pick a model on the left, load it, and start chatting.</p></div>
</div></div>
<div class="composer-wrap">
<div class="composer">
<textarea id="input" rows="1" placeholder="Message TileGGUF…"></textarea>
<button class="sendbtn" id="stop_btn" title="Stop" hidden>■</button><button class="sendbtn" id="send_btn" title="Send">↑</button>
</div>
<div class="disclaimer">TileGGUF runs locally on your CPU/GPU. Enter to send, Shift+Enter for new line.</div>
</div>
</main>
<script>
const $=id=>document.getElementById(id);
const escHtml=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
// Markdown-lite: fenced code blocks with copy, inline code, bold, paragraphs.
function renderMd(text){
  // Line-based fence parser: handles ```lang, bare ```, and
  // unclosed final fence (streaming / token limit).
  const lines=text.split('\n');
  let html='',buf=[],inCode=false,lang='code';
  const flushText=()=>{if(buf.length){html+=renderText(buf.join('\n'));buf=[];}};
  const flushCode=()=>{
    html+=`<div class="codeblock"><div class="codehead"><span>${escHtml(lang)}</span><button class="copybtn" onclick="copyCode(this)">Copy code</button></div><pre><code>${escHtml(buf.join('\n').replace(/\n+$/,''))}</code></pre></div>`;
    buf=[];
  };
  for(const line of lines){
    const fence=line.match(/^\s*```\s*([A-Za-z0-9_+-]*)\s*$/);
    if(fence){
      if(inCode){flushCode();inCode=false;lang='code';}
      else{flushText();inCode=true;lang=fence[1]||'code';}
    }else{
      buf.push(line);
    }
  }
  if(inCode)flushCode();else flushText();
  return html;
}
function renderText(t){
  if(!t.trim()) return '';
  const inline=x=>escHtml(x)
    .replace(/`([^`]+)`/g,'<code class="inline">$1</code>')
    .replace(/\*\*([^*]+)\*\*/g,'<b>$1</b>')
    .replace(/\*([^*]+)\*/g,'<i>$1</i>');
  let html='',list=null,table=[];
  const flushList=()=>{if(list){html+=`</${list}>`;list=null;}};
  const flushTable=()=>{
    if(table.length>=2){
      const head=table[0],rows=table.slice(2);
      html+='<table class="mdtable"><thead><tr>'+head.map(c=>`<th>${inline(c)}</th>`).join('')+'</tr></thead><tbody>'+
        rows.map(r=>'<tr>'+r.map(c=>`<td>${inline(c)}</td>`).join('')+'</tr>').join('')+'</tbody></table>';
    }else if(table.length){html+='<p>'+table.map(r=>inline(r.join(' | '))).join('<br>')+'</p>';}
    table=[];
  };
  for(const line of t.split('\n')){
    const h=line.match(/^(#{1,4})\s+(.*)/);
    const ul=line.match(/^\s*[-*]\s+(.*)/);
    const ol=line.match(/^\s*\d+[.)]\s+(.*)/);
    const isTable=/^\s*\|.*\|\s*$/.test(line);
    if(isTable){flushList();table.push(line.trim().replace(/^\||\|$/g,'').split('|').map(c=>c.trim()));continue;}
    flushTable();
    if(h){flushList();const n=h[1].length+2;html+=`<h${n} class="mdh">${inline(h[2])}</h${n}>`;}
    else if(ul){if(list!=='ul'){flushList();html+='<ul class="mdlist">';list='ul';}html+=`<li>${inline(ul[1])}</li>`;}
    else if(ol){if(list!=='ol'){flushList();html+='<ol class="mdlist">';list='ol';}html+=`<li>${inline(ol[1])}</li>`;}
    else if(line.trim()){flushList();html+=`<p>${inline(line)}</p>`;}
    else flushList();
  }
  flushList();flushTable();
  return html;
}
window.copyCode=btn=>{
  const code=btn.closest('.codeblock').querySelector('code').innerText;
  navigator.clipboard.writeText(code).then(()=>{btn.textContent='Copied!';setTimeout(()=>btn.textContent='Copy code',1500);});
};
function addMsg(role,text,meta){
  $('empty')?.remove();
  const row=document.createElement('div');row.className='row '+role;
  if(role==='assistant') row.innerHTML='<div class="avatar">T</div><div class="bubble"></div>';
  else row.innerHTML='<div class="bubble"></div>';
  const bubble=row.querySelector('.bubble');
  if(role==='assistant') bubble.innerHTML=renderMd(text);
  else bubble.textContent=text;
  if(meta){const m=document.createElement('div');m.className='meta';m.textContent=meta;bubble.appendChild(m);}
  $('thread').appendChild(row);
  $('msgs').scrollTop=$('msgs').scrollHeight;
  return bubble;
}
function renderHistory(hist){
  $('thread').innerHTML='';
  if(!hist.length){$('thread').innerHTML='<div class="empty" id="empty"><h2>What can I help with?</h2><p>Pick a model on the left, load it, and start chatting.</p></div>';return;}
  hist.forEach(m=>addMsg(m.role,m.text));
}
async function refreshStatus(){
  try{
    const s=await (await fetch('/api/chat/status')).json();
    $('status').textContent=s.message;
    $('status_dot').className='dot'+(s.loaded?' on':'');
    $('top_model').textContent=s.loaded?s.model:'TileGGUF Chat';
    $('top_status').textContent=(s.loading?'loading…':(s.loaded?'ready':''))+(window._ram?' · RAM free '+window._ram:'');
    $('load_btn').disabled=s.loading;
    $('load_btn').textContent=s.loading?'Loading…':'Load model';
  }catch(e){}
}
async function loadModels(){
  try{
    const r=await (await fetch('/api/chat/models')).json();
    const sel=$('model_pick');
    sel.innerHTML='<option value="">— pick a discovered model —</option>'+
      r.models.map(m=>`<option value="${escHtml(m.path)}">${escHtml(m.name)} (${m.size_h})</option>`).join('');
    if(r.last_model){$('model_path').value=r.last_model;sel.value=r.last_model;}
    $('gpu_sel').value=r.gpu;$('temp').value=r.temp;$('tokens').value=r.tokens;
    $('data_dir').textContent='Data dir: '+r.data_dir;
  }catch(e){}
}
$('open_settings').addEventListener('click',()=>{$('settings_page').hidden=false;loadModels();});
$('close_settings').addEventListener('click',()=>{$('settings_page').hidden=true;});
$('settings_page').addEventListener('click',e=>{if(e.target.id==='settings_page')e.target.hidden=true;});
$('dl_btn').addEventListener('click',async()=>{
  const url=$('dl_url').value.trim();if(!url)return;
  $('status').textContent='downloading…';
  const body=new URLSearchParams({url});
  const r=await (await fetch('/api/chat/download',{method:'POST',body})).json();
  $('status').textContent=r.error||('downloaded: '+r.path);
  if(r.path){$('model_path').value=r.path;loadModels();}
});
$('model_pick').addEventListener('change',e=>{if(e.target.value)$('model_path').value=e.target.value;});
$('load_btn').addEventListener('click',async()=>{
  const path=$('model_path').value.trim();if(!path)return;
  const body=new URLSearchParams({path,gpu:$('gpu_sel').value});
  const r=await (await fetch('/api/chat/load',{method:'POST',body})).json();
  if(r.error)$('status').textContent=r.error;
  refreshStatus();
});
$('new_chat').addEventListener('click',async()=>{
  await fetch('/api/chat/clear',{method:'POST'});renderHistory([]);loadChatList();
});
async function loadChatList(){
  try{
    const r=await (await fetch('/api/chat/chats')).json();
    const box=$('chat_list');
    if(!r.chats.length){box.innerHTML='<p class="note">No chats yet</p>';return;}
    box.innerHTML=r.chats.filter(c=>c.title.toLowerCase().includes(($('chat_search').value||'').toLowerCase())).map(c=>`<div class="chat-item${c.current?' current':''}" data-id="${escHtml(c.id)}"><span title="Double-click to rename">${escHtml(c.title)}</span><button class="chat-del" data-export="${escHtml(c.id)}" title="Export">⬇</button><button class="chat-del" data-del="${escHtml(c.id)}" title="Delete">🗑</button></div>`).join('');
    box.querySelectorAll('.chat-item').forEach(el=>el.addEventListener('click',async e=>{
      if(e.target.dataset.del)return;
      const body=new URLSearchParams({id:el.dataset.id});
      const r=await (await fetch('/api/chat/open',{method:'POST',body})).json();
      if(r.history)renderHistory(r.history);
      loadChatList();
    }));
    box.querySelectorAll('[data-del]').forEach(btn=>btn.addEventListener('click',async()=>{
      const body=new URLSearchParams({id:btn.dataset.del});
      await fetch('/api/chat/delete',{method:'POST',body});
      loadChatList();
    }));
    box.querySelectorAll('[data-export]').forEach(btn=>btn.addEventListener('click',async e=>{
      e.stopPropagation();
      const body=new URLSearchParams({id:btn.dataset.export});
      const r=await (await fetch('/api/chat/open',{method:'POST',body})).json();
      const text=(r.history||[]).map(m=>m.role+': '+m.text).join('\n\n');
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([text],{type:'text/plain'}));
      a.download=btn.dataset.export+'.txt';a.click();
      if(r.history)renderHistory(r.history);
      loadChatList();
    }));
    box.querySelectorAll('.chat-item span').forEach(el=>el.addEventListener('dblclick',async()=>{
      const id=el.parentElement.dataset.id;
      const title=prompt('Rename chat',el.textContent);
      if(!title)return;
      const body=new URLSearchParams({id,title});
      await fetch('/api/chat/rename',{method:'POST',body});
      loadChatList();
    }));
  }catch(e){}
}
for(const id of ['temp','tokens','gpu_sel']){
  $(id).addEventListener('change',()=>{
    const body=new URLSearchParams({temp:$('temp').value,tokens:$('tokens').value,gpu:$('gpu_sel').value});
    fetch('/api/chat/config',{method:'POST',body});
  });
}
let sending=false;
async function send(){
  const text=$('input').value.trim();
  if(!text||sending)return;
  sending=true;$('send_btn').disabled=true;$('stop_btn').hidden=false;
  $('input').value='';$('input').style.height='auto';
  addMsg('user',text);
  const bubble=addMsg('assistant','');
  bubble.classList.add('cursor');
  let acc='';
  try{
    const body=new URLSearchParams({message:text,temp:$('temp').value,tokens:$('tokens').value});
    const resp=await fetch('/api/chat/send_stream',{method:'POST',body});
    const reader=resp.body.getReader();const dec=new TextDecoder();let buf='';
    while(true){
      const {done,value}=await reader.read();if(done)break;
      buf+=dec.decode(value,{stream:true});
      let idx;
      while((idx=buf.indexOf('\n'))>=0){
        const line=buf.slice(0,idx);buf=buf.slice(idx+1);
        if(!line.trim())continue;
        const j=JSON.parse(line);
        if(j.delta){acc+=j.delta;bubble.innerHTML=renderMd(acc);$('msgs').scrollTop=$('msgs').scrollHeight;}
        if(j.error){acc='Error: '+j.error;bubble.innerHTML=renderMd(acc);}
        if(j.done){
          bubble.innerHTML=renderMd(j.reply||acc);
          const m=document.createElement('div');m.className='meta';
          m.textContent=j.tokens+' tokens · '+j.tok_s.toFixed(1)+' tok/s';
          bubble.appendChild(m);
        }
      }
    }
  }catch(e){bubble.textContent='Error: '+e;}
  bubble.classList.remove('cursor');
  sending=false;$('send_btn').disabled=false;$('stop_btn').hidden=true;$('input').focus();loadChatList();
  $('msgs').scrollTop=$('msgs').scrollHeight;
}
$('send_btn').addEventListener('click',send);
$('regen_btn').addEventListener('click',async()=>{
  const r=await (await fetch('/api/chat/regen',{method:'POST'})).json();
  if(r.message){$('input').value=r.message;send();}
});
$('stop_btn').addEventListener('click',()=>fetch('/api/chat/stop',{method:'POST'}));
$('chat_search').addEventListener('input',loadChatList);
$('input').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();send();}
});
$('input').addEventListener('input',e=>{
  e.target.style.height='auto';
  e.target.style.height=Math.min(180,e.target.scrollHeight)+'px';
});
(async()=>{await loadModels();loadChatList();refreshStatus();setInterval(refreshStatus,1000);setInterval(async()=>{try{const h=await (await fetch('/api/probe')).json();window._ram=h.ram_available_h;}catch(e){}},5000);
  try{const h=await (await fetch('/api/chat/history')).json();if(h.history.length)renderHistory(h.history);}catch(e){}
})();
</script></body></html>"#;

// ---- Conversion with live progress (GUI panel) ----

#[derive(Clone)]
struct ConvertState {
    running: bool,
    done_layers: usize,
    total_layers: usize,
    message: String,
}

fn convert_state() -> &'static std::sync::Mutex<ConvertState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<ConvertState>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| {
        std::sync::Mutex::new(ConvertState {
            running: false,
            done_layers: 0,
            total_layers: 0,
            message: "idle".into(),
        })
    })
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn param_str(query: &str, key: &str) -> String {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return url_decode(v);
            }
        }
    }
    String::new()
}

fn convert_start(query: &str) -> String {
    let input = param_str(query, "input");
    let output = param_str(query, "output");
    let tile = param(query, "tile", 128.0) as usize;
    if input.is_empty() || output.is_empty() {
        return "{\"error\":\"input and output paths required\"}".into();
    }
    {
        let mut st = convert_state().lock().unwrap();
        if st.running {
            return "{\"error\":\"conversion already running\"}".into();
        }
        st.running = true;
        st.done_layers = 0;
        st.total_layers = 0;
        st.message = "starting".into();
    }
    std::thread::spawn(move || {
        let started = std::time::Instant::now();
        let mut progress = |done: usize, total: usize| {
            let mut st = convert_state().lock().unwrap();
            st.done_layers = done;
            st.total_layers = total;
            st.message = format!("converting layer {done}/{total}");
        };
        let result = crate::converter::convert(
            std::path::Path::new(&input),
            std::path::Path::new(&output),
            tile.max(1),
            true,
            3,
            &mut progress,
        );
        let mut st = convert_state().lock().unwrap();
        st.running = false;
        st.message = match result {
            Ok(r) => format!(
                "done in {:.1}s: {} layers, {} -> {}",
                started.elapsed().as_secs_f64(),
                r.layers,
                crate::hw::fmt_bytes(r.source_ffn_bytes),
                crate::hw::fmt_bytes(r.ggt_bytes)
            ),
            Err(e) => format!("failed: {e}"),
        };
        if st.total_layers > 0 && !st.message.starts_with("failed") {
            st.done_layers = st.total_layers;
        }
    });
    "{\"ok\":true}".into()
}

fn convert_status() -> String {
    let st = convert_state().lock().unwrap().clone();
    let pct = if st.total_layers == 0 {
        0
    } else {
        st.done_layers * 100 / st.total_layers
    };
    format!(
        "{{\"running\":{},\"done_layers\":{},\"total_layers\":{},\"percent\":{},\"message\":\"{}\"}}",
        st.running,
        st.done_layers,
        st.total_layers,
        pct,
        esc(&st.message)
    )
}

// ---- Chat: load GGUF (auto-convert to tiles), history, generate ----

struct ChatState {
    loading: bool,
    loaded: bool,
    model_name: String,
    message: String,
    history: Vec<(String, String)>, // (role, text)
    chat_id: String,
}

fn chat_state() -> &'static std::sync::Mutex<ChatState> {
    static STATE: std::sync::OnceLock<std::sync::Mutex<ChatState>> = std::sync::OnceLock::new();
    STATE.get_or_init(|| {
        std::sync::Mutex::new(ChatState {
            loading: false,
            loaded: false,
            model_name: String::new(),
            message: "no model loaded".into(),
            history: Vec::new(),
            chat_id: new_chat_id(),
        })
    })
}

fn chat_model() -> &'static std::sync::Mutex<Option<crate::engine::Model>> {
    static MODEL: std::sync::OnceLock<std::sync::Mutex<Option<crate::engine::Model>>> =
        std::sync::OnceLock::new();
    MODEL.get_or_init(|| std::sync::Mutex::new(None))
}

fn chat_load(body: &str) -> String {
    let path = param_str(body, "path");
    let threads = (param(body, "threads", 0.0) as usize).min(64);
    let gpu = param_str(body, "gpu");
    if path.is_empty() {
        return "{\"error\":\"model path required\"}".into();
    }
    {
        let mut st = chat_state().lock().unwrap();
        if st.loading {
            return "{\"error\":\"already loading\"}".into();
        }
        st.loading = true;
        st.loaded = false;
        st.message = "starting".into();
    }
    std::thread::spawn(move || {
        let gguf = std::path::PathBuf::from(&path);
        // Converted tiles cached in save dir, reused across runs.
        let ggt = cached_ggt_path(&gguf);
        save_config(&[("model", &path), ("gpu", &gpu)]);
        let fail = |msg: String| {
            let mut st = chat_state().lock().unwrap();
            st.loading = false;
            st.loaded = false;
            st.message = msg;
        };
        if !gguf.exists() {
            fail(format!("file not found: {path}"));
            return;
        }
        // Auto-convert to tiles if .ggt missing or older than .gguf.
        let fingerprint = source_fingerprint(&gguf);
        let need_convert = !ggt.exists()
            || config_get(&format!("fp:{}", ggt.display()))
                .map(|v| v != fingerprint)
                .unwrap_or(true);
        if need_convert {
            {
                let mut st = chat_state().lock().unwrap();
                st.message = "converting GGUF to tiles…".into();
            }
            let mut progress = |done: usize, total: usize| {
                let mut st = chat_state().lock().unwrap();
                st.message = format!("converting layer {done}/{total}");
            };
            if let Err(e) = crate::converter::convert(&gguf, &ggt, 128, true, 3, &mut progress) {
                fail(format!("convert failed: {e}"));
                return;
            }
            save_config(&[(&format!("fp:{}", ggt.display()), &fingerprint)]);
        }
        {
            let mut st = chat_state().lock().unwrap();
            st.message = "loading model…".into();
        }
        if gpu == "0" {
            std::env::set_var("TILEGGUF_GPU", "0");
        } else {
            std::env::remove_var("TILEGGUF_GPU");
        }
        let threads = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        } else {
            threads
        };
        let started = std::time::Instant::now();
        match crate::engine::Model::load(&gguf, Some(&ggt), threads) {
            Ok(model) => {
                *chat_model().lock().unwrap() = Some(model);
                let mut st = chat_state().lock().unwrap();
                st.loading = false;
                st.loaded = true;
                st.model_name = gguf
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.clone());
                st.message = format!("loaded in {:.1}s", started.elapsed().as_secs_f64());
            }
            Err(e) => fail(format!("load failed: {e}")),
        }
    });
    "{\"ok\":true}".into()
}

fn chat_status() -> String {
    let st = chat_state().lock().unwrap();
    format!(
        "{{\"loading\":{},\"loaded\":{},\"model\":\"{}\",\"message\":\"{}\",\"history_len\":{}}}",
        st.loading,
        st.loaded,
        esc(&st.model_name),
        esc(&st.message),
        st.history.len()
    )
}

fn history_json(history: &[(String, String)]) -> String {
    let items: Vec<String> = history
        .iter()
        .map(|(role, text)| format!("{{\"role\":\"{}\",\"text\":\"{}\"}}", esc(role), esc(text)))
        .collect();
    format!("[{}]", items.join(","))
}

fn chat_history() -> String {
    let st = chat_state().lock().unwrap();
    format!("{{\"history\":{}}}", history_json(&st.history))
}

fn chat_clear() -> String {
    persist_current_chat();
    let mut st = chat_state().lock().unwrap();
    st.history.clear();
    st.chat_id = new_chat_id();
    "{\"ok\":true,\"history\":[]}".into()
}

fn chat_send(body: &str) -> String {
    crate::engine::reset_stop();
    let message = param_str(body, "message");
    let temperature = param(body, "temp", 0.0) as f32;
    let max_tokens = (param(body, "tokens", 256.0) as usize).clamp(1, 2048);
    if message.trim().is_empty() {
        return "{\"error\":\"empty message\"}".into();
    }
    let history = {
        let mut st = chat_state().lock().unwrap();
        if !st.loaded {
            return "{\"error\":\"no model loaded\"}".into();
        }
        st.history.push(("user".into(), message));
        st.history.clone()
    };
    let guard = chat_model().lock().unwrap();
    let model = match guard.as_ref() {
        Some(m) => m,
        None => return "{\"error\":\"no model loaded\"}".into(),
    };
    // Build ChatML prompt from full history.
    let mut ids = Vec::new();
    if let Some(im_start) = model.tokenizer.special_id("<|im_start|>") {
        let im_end = model.tokenizer.special_id("<|im_end|>");
        ids.push(im_start);
        ids.extend(model.tokenizer.encode(
            "system\nYou are a helpful assistant. Use the conversation history to answer follow-up questions.",
        ));
        if let Some(end) = im_end {
            ids.push(end);
        }
        ids.extend(model.tokenizer.encode("\n"));
        for (role, text) in &history {
            ids.push(im_start);
            ids.extend(model.tokenizer.encode(&format!("{role}\n{text}")));
            if let Some(end) = im_end {
                ids.push(end);
            }
            ids.extend(model.tokenizer.encode("\n"));
        }
        ids.push(im_start);
        ids.extend(model.tokenizer.encode("assistant\n"));
    } else {
        let text = history
            .iter()
            .map(|(r, t)| format!("{r}: {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        ids = model.tokenizer.encode(&format!("{text}\nassistant:"));
    }
    let started = std::time::Instant::now();
    let generated = model.generate(&ids, max_tokens, temperature, |_| {});
    let elapsed = started.elapsed().as_secs_f64();
    let reply = model
        .tokenizer
        .decode(&generated)
        .replace("<|im_end|>", "")
        .trim()
        .to_string();
    drop(guard);
    let tok_s = if elapsed > 0.0 {
        generated.len() as f64 / elapsed
    } else {
        0.0
    };
    let mut st = chat_state().lock().unwrap();
    st.history.push(("assistant".into(), reply.clone()));
    let history_out = history_json(&st.history);
    drop(st);
    persist_current_chat();
    format!(
        "{{\"reply\":\"{}\",\"tokens\":{},\"tok_s\":{:.2},\"history\":{}}}",
        esc(&reply),
        generated.len(),
        tok_s,
        history_out
    )
}

// ---- Save dir, config, model discovery ----

fn data_dir() -> std::path::PathBuf {
    if let Ok(d) = std::env::var("TILEGGUF_HOME") {
        return std::path::PathBuf::from(d);
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    std::path::PathBuf::from(home).join(".tilegguf")
}

fn config_path() -> std::path::PathBuf {
    data_dir().join("config.json")
}

/// Tiny key=value config stored as JSON-ish lines in config.json
/// (no external deps; values escaped with esc()).
fn config_get(key: &str) -> Option<String> {
    let text = std::fs::read_to_string(config_path()).ok()?;
    let needle = format!("\"{}\":\"", esc(key));
    let start = text.find(&needle)? + needle.len();
    let mut out = String::new();
    let mut chars = text[start..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => break,
            },
            c => out.push(c),
        }
    }
    None
}

fn save_config(pairs: &[(&str, &str)]) {
    let _ = std::fs::create_dir_all(data_dir());
    // Merge with existing keys we know about by re-reading raw.
    let mut entries: Vec<(String, String)> = Vec::new();
    if let Ok(text) = std::fs::read_to_string(config_path()) {
        // Parse "key":"value" pairs simply.
        let mut rest = text.as_str();
        while let Some(q1) = rest.find('"') {
            let Some(q2) = rest[q1 + 1..].find('"') else {
                break;
            };
            let key = &rest[q1 + 1..q1 + 1 + q2];
            let after = &rest[q1 + 1 + q2 + 1..];
            let Some(colon) = after.find(':') else { break };
            let after = &after[colon + 1..];
            let Some(v1) = after.find('"') else { break };
            // value with escapes
            let mut val = String::new();
            let mut chars = after[v1 + 1..].chars();
            let mut consumed = 0usize;
            while let Some(c) = chars.next() {
                consumed += c.len_utf8();
                match c {
                    '"' => break,
                    '\\' => {
                        if let Some(n) = chars.next() {
                            consumed += n.len_utf8();
                            val.push(match n {
                                'n' => '\n',
                                'r' => '\r',
                                't' => '\t',
                                o => o,
                            });
                        }
                    }
                    c => val.push(c),
                }
            }
            entries.push((key.to_string(), val));
            rest = &after[v1 + 1 + consumed..];
        }
    }
    for (k, v) in pairs {
        entries.retain(|(ek, _)| ek != k);
        entries.push((k.to_string(), v.to_string()));
    }
    let body = entries
        .iter()
        .map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v)))
        .collect::<Vec<_>>()
        .join(",");
    let _ = std::fs::write(config_path(), format!("{{{body}}}"));
}

fn source_fingerprint(gguf: &std::path::Path) -> String {
    match std::fs::metadata(gguf) {
        Ok(m) => {
            let mtime = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            format!("{}:{}", m.len(), mtime)
        }
        Err(_) => "missing".into(),
    }
}

fn cached_ggt_path(gguf: &std::path::Path) -> std::path::PathBuf {
    let stem = gguf
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());
    // Short hash of full path so same-named models don't clash.
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in gguf.to_string_lossy().bytes() {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let dir = data_dir().join("models");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!("{stem}-{hash:08x}.ggt"))
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'/' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Discover .gguf files in common places for the model picker.
fn chat_models() -> String {
    let home = std::env::var("HOME").unwrap_or_default();
    let mut dirs = vec![
        std::path::PathBuf::from("."),
        std::path::PathBuf::from(&home),
        std::path::PathBuf::from(&home).join("Downloads"),
        std::path::PathBuf::from(&home).join("models"),
        std::path::PathBuf::from(&home).join("TileGGUF"),
        data_dir().join("models"),
    ];
    if let Some(last) = config_get("model") {
        if let Some(parent) = std::path::Path::new(&last).parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    // Also scan one level of subdirectories under home.
    if let Ok(entries) = std::fs::read_dir(&home) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                dirs.push(entry.path());
            }
        }
    }
    let mut found: Vec<(String, u64)> = Vec::new();
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "gguf") {
                    let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let p = path.to_string_lossy().into_owned();
                    if !found.iter().any(|(f, _)| f == &p) {
                        found.push((p, size));
                    }
                }
            }
        }
    }
    found.sort();
    let items: Vec<String> = found
        .iter()
        .map(|(p, size)| {
            format!(
                "{{\"path\":\"{}\",\"name\":\"{}\",\"size_h\":\"{}\"}}",
                esc(p),
                esc(std::path::Path::new(p)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default()
                    .as_str()),
                fmt_bytes(*size)
            )
        })
        .collect();
    format!(
        "{{\"models\":[{}],\"last_model\":\"{}\",\"gpu\":\"{}\",\"temp\":\"{}\",\"tokens\":\"{}\",\"data_dir\":\"{}\"}}",
        items.join(","),
        esc(&config_get("model").unwrap_or_default()),
        esc(&config_get("gpu").unwrap_or_else(|| "1".into())),
        esc(&config_get("temp").unwrap_or_else(|| "0".into())),
        esc(&config_get("tokens").unwrap_or_else(|| "256".into())),
        esc(&data_dir().to_string_lossy())
    )
}

fn chat_config(body: &str) -> String {
    let mut pairs: Vec<(String, String)> = Vec::new();
    for key in ["temp", "tokens", "gpu", "model"] {
        let v = param_str(body, key);
        if !v.is_empty() {
            pairs.push((key.to_string(), v));
        }
    }
    let refs: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    if !refs.is_empty() {
        save_config(&refs);
    }
    "{\"ok\":true}".into()
}

/// Streaming chat: chunked HTTP, one JSON line per token chunk
/// ({"delta":"..."}), final line {"done":true,...}.
fn chat_send_stream(stream: &mut std::net::TcpStream, body: &str) -> std::io::Result<()> {
    crate::engine::reset_stop();
    let message = param_str(body, "message");
    let temperature = param(body, "temp", 0.0) as f32;
    let max_tokens = (param(body, "tokens", 256.0) as usize).clamp(1, 2048);
    stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
    )?;
    let send_chunk = |stream: &mut std::net::TcpStream, text: &str| {
        let _ = write!(stream, "{:x}\r\n{text}\r\n", text.len());
        let _ = stream.flush();
    };
    if message.trim().is_empty() {
        send_chunk(stream, "{\"error\":\"empty message\"}\n");
        send_chunk(stream, "");
        return Ok(());
    }
    let history = {
        let mut st = chat_state().lock().unwrap();
        if !st.loaded {
            drop(st);
            send_chunk(stream, "{\"error\":\"no model loaded\"}\n");
            send_chunk(stream, "");
            return Ok(());
        }
        st.history.push(("user".into(), message));
        st.history.clone()
    };
    let guard = chat_model().lock().unwrap();
    let model = match guard.as_ref() {
        Some(m) => m,
        None => {
            send_chunk(stream, "{\"error\":\"no model loaded\"}\n");
            send_chunk(stream, "");
            return Ok(());
        }
    };
    let mut ids = Vec::new();
    if let Some(im_start) = model.tokenizer.special_id("<|im_start|>") {
        let im_end = model.tokenizer.special_id("<|im_end|>");
        ids.push(im_start);
        ids.extend(model.tokenizer.encode(
            "system\nYou are a helpful assistant. Use the conversation history to answer follow-up questions.",
        ));
        if let Some(end) = im_end {
            ids.push(end);
        }
        ids.extend(model.tokenizer.encode("\n"));
        for (role, text) in &history {
            ids.push(im_start);
            ids.extend(model.tokenizer.encode(&format!("{role}\n{text}")));
            if let Some(end) = im_end {
                ids.push(end);
            }
            ids.extend(model.tokenizer.encode("\n"));
        }
        ids.push(im_start);
        ids.extend(model.tokenizer.encode("assistant\n"));
    } else {
        let text = history
            .iter()
            .map(|(r, t)| format!("{r}: {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        ids = model.tokenizer.encode(&format!("{text}\nassistant:"));
    }
    let started = std::time::Instant::now();
    let mut prev_text = String::new();
    let mut generated_ids: Vec<u32> = Vec::new();
    // Stream deltas: decode cumulative ids, send the new suffix.
    let stream_ptr = stream as *mut std::net::TcpStream;
    let generated = model.generate(&ids, max_tokens, temperature, |token| {
        generated_ids.push(token);
        let text = model.tokenizer.decode(&generated_ids);
        if text.len() > prev_text.len() && text.starts_with(&prev_text) {
            let delta = &text[prev_text.len()..];
            if !delta.contains("<|im_end|>") {
                let line = format!("{{\"delta\":\"{}\"}}\n", esc(delta));
                // SAFETY: single-threaded use during generate.
                let s = unsafe { &mut *stream_ptr };
                let _ = write!(s, "{:x}\r\n{line}\r\n", line.len());
                let _ = s.flush();
            }
            prev_text = text;
        }
    });
    let elapsed = started.elapsed().as_secs_f64();
    let reply = model
        .tokenizer
        .decode(&generated)
        .replace("<|im_end|>", "")
        .trim()
        .to_string();
    drop(guard);
    let tok_s = if elapsed > 0.0 {
        generated.len() as f64 / elapsed
    } else {
        0.0
    };
    let mut st = chat_state().lock().unwrap();
    st.history.push(("assistant".into(), reply.clone()));
    let final_line = format!(
        "{{\"done\":true,\"reply\":\"{}\",\"tokens\":{},\"tok_s\":{:.2},\"history\":{}}}\n",
        esc(&reply),
        generated.len(),
        tok_s,
        history_json(&st.history)
    );
    drop(st);
    persist_current_chat();
    send_chunk(stream, &final_line);
    send_chunk(stream, "");
    Ok(())
}

// ---- Persistent chats (data_dir/chats/<id>.txt) ----

fn new_chat_id() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("chat-{secs}")
}

fn chats_dir() -> std::path::PathBuf {
    let dir = data_dir().join("chats");
    let _ = std::fs::create_dir_all(&dir);
    dir
}

fn persist_current_chat() {
    let (id, history) = {
        let st = chat_state().lock().unwrap();
        (st.chat_id.clone(), st.history.clone())
    };
    if history.is_empty() {
        return;
    }
    let mut out = String::new();
    for (role, text) in &history {
        out.push_str(role);
        out.push('\t');
        out.push_str(&esc(text));
        out.push('\n');
    }
    let _ = std::fs::write(chats_dir().join(format!("{id}.txt")), out);
}

fn unesc(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(o) => out.push(o),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn read_chat_file(path: &std::path::Path) -> Vec<(String, String)> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| {
            let (role, body) = line.split_once('\t')?;
            Some((role.to_string(), unesc(body)))
        })
        .collect()
}

fn chat_list() -> String {
    persist_current_chat();
    let current = chat_state().lock().unwrap().chat_id.clone();
    let mut items: Vec<(String, String, usize)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(chats_dir()) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "txt") {
                let id = path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let history = read_chat_file(&path);
                let title = config_get(&format!("title:{id}")).unwrap_or_else(|| {
                    history
                        .iter()
                        .find(|(r, _)| r == "user")
                        .map(|(_, t)| t.chars().take(48).collect::<String>())
                        .unwrap_or_else(|| "New chat".into())
                });
                items.push((id, title, history.len()));
            }
        }
    }
    items.sort_by(|a, b| b.0.cmp(&a.0));
    let json: Vec<String> = items
        .iter()
        .map(|(id, title, n)| {
            format!(
                "{{\"id\":\"{}\",\"title\":\"{}\",\"messages\":{},\"current\":{}}}",
                esc(id),
                esc(title),
                n,
                id == &current
            )
        })
        .collect();
    format!("{{\"chats\":[{}]}}", json.join(","))
}

fn chat_open(body: &str) -> String {
    let id = param_str(body, "id");
    if id.is_empty() || id.contains('/') || id.contains("..") {
        return "{\"error\":\"bad chat id\"}".into();
    }
    persist_current_chat();
    let history = read_chat_file(&chats_dir().join(format!("{id}.txt")));
    let mut st = chat_state().lock().unwrap();
    st.chat_id = id;
    st.history = history;
    format!("{{\"ok\":true,\"history\":{}}}", history_json(&st.history))
}

fn chat_delete(body: &str) -> String {
    let id = param_str(body, "id");
    if id.is_empty() || id.contains('/') || id.contains("..") {
        return "{\"error\":\"bad chat id\"}".into();
    }
    let _ = std::fs::remove_file(chats_dir().join(format!("{id}.txt")));
    let mut st = chat_state().lock().unwrap();
    if st.chat_id == id {
        st.history.clear();
        st.chat_id = new_chat_id();
    }
    "{\"ok\":true}".into()
}

fn chat_rename(body: &str) -> String {
    let id = param_str(body, "id");
    let title = param_str(body, "title");
    if id.is_empty() || id.contains('/') || id.contains("..") || title.trim().is_empty() {
        return "{\"error\":\"bad rename\"}".into();
    }
    save_config(&[(&format!("title:{id}"), title.trim())]);
    "{\"ok\":true}".into()
}

fn chat_download(body: &str) -> String {
    let url = param_str(body, "url");
    if !url.starts_with("https://") || !url.contains(".gguf") {
        return "{\"error\":\"give a direct https .gguf URL\"}".into();
    }
    let name = url
        .rsplit('/')
        .next()
        .unwrap_or("model.gguf")
        .split('?')
        .next()
        .unwrap_or("model.gguf")
        .to_string();
    let dir = data_dir().join("downloads");
    let _ = std::fs::create_dir_all(&dir);
    let dest = dir.join(&name);
    // curl handles HTTPS; zero-dep binary shells out for downloads.
    let status = std::process::Command::new("curl")
        .args(["-fL", "-o"])
        .arg(&dest)
        .arg(&url)
        .status();
    match status {
        Ok(s) if s.success() && dest.exists() => {
            save_config(&[("model", &dest.to_string_lossy())]);
            format!(
                "{{\"ok\":true,\"path\":\"{}\"}}",
                esc(&dest.to_string_lossy())
            )
        }
        _ => "{\"error\":\"download failed (curl)\"}".into(),
    }
}

/// Pop last assistant+user pair, return user text for resend.
fn chat_regen() -> String {
    let mut st = chat_state().lock().unwrap();
    if st.history.last().is_some_and(|(r, _)| r == "assistant") {
        st.history.pop();
    }
    match st.history.pop() {
        Some((role, text)) if role == "user" => {
            format!("{{\"message\":\"{}\"}}", esc(&text))
        }
        Some(pair) => {
            st.history.push(pair);
            "{\"error\":\"nothing to regenerate\"}".into()
        }
        None => "{\"error\":\"nothing to regenerate\"}".into(),
    }
}
