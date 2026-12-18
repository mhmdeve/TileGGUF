//! Localhost browser GUI. No external dependencies: a tiny HTTP server
//! on 127.0.0.1 serving an embedded dashboard plus JSON APIs for the
//! hardware probe, the unified placement planner, and the benchmark.

use std::io::{Read, Write};
use std::net::TcpListener;

use crate::bench::{run_bench, BenchConfig};
use crate::hw::{fmt_bytes, probe};
use crate::plan::{plan, PlanInput};

pub fn serve(port: u16) -> std::io::Result<()> {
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

    let (content_type, body) = route(&path, &body_text);
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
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
<title>TileGGUF — unified CPU/GPU/RAM/SSD</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:#0b0f17;color:#e6edf3}
header{padding:20px 24px;border-bottom:1px solid #1e293b;display:flex;flex-wrap:wrap;gap:12px;align-items:baseline}
h1{font-size:22px;margin:0} .sub{color:#94a3b8;font-size:13px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px;padding:20px 24px;max-width:1400px;margin:0 auto}
.card{background:#111827;border:1px solid #1e293b;border-radius:14px;padding:16px}
.card h2{font-size:15px;margin:0 0 12px;color:#7dd3fc}
.kv{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px dashed #1e293b;font-size:13px}
.kv b{font-weight:600}
label{display:block;font-size:12px;color:#94a3b8;margin:10px 0 4px}
input[type=range]{width:100%} input[type=number]{width:90px;background:#0b0f17;color:#e6edf3;border:1px solid #334155;border-radius:8px;padding:5px 8px}
.val{color:#e6edf3;font-weight:600}
.bar{display:flex;height:26px;border-radius:8px;overflow:hidden;margin:12px 0 6px;background:#1e293b}
.bar div{display:flex;align-items:center;justify-content:center;font-size:11px;min-width:0;white-space:nowrap;overflow:hidden}
.gpu{background:#0ea5e9}.ram{background:#22c55e}.ssd{background:#f59e0b;color:#111}
.big{font-size:26px;font-weight:700}.unit{color:#94a3b8;font-size:12px}
.row{display:flex;gap:20px;flex-wrap:wrap;margin-top:8px}
button{background:#0ea5e9;color:#fff;border:0;border-radius:10px;padding:10px 16px;font-weight:600;cursor:pointer}
button:disabled{opacity:.5}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:12px}
th,td{text-align:right;padding:6px 6px;border-bottom:1px solid #1e293b}th:first-child,td:first-child{text-align:left}
.note{font-size:12px;color:#94a3b8;margin:4px 0}
.mode{font-size:16px;font-weight:700;color:#7dd3fc}
.chat-wrap{display:flex;flex-direction:column;height:560px}
#chat_msgs{flex:1;overflow-y:auto;padding:8px 2px;display:flex;flex-direction:column;gap:10px}
.msg{max-width:85%;padding:10px 14px;border-radius:14px;font-size:14px;line-height:1.5;white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:#0ea5e9;color:#fff;border-bottom-right-radius:4px}
.msg.assistant{align-self:flex-start;background:#1e293b;border-bottom-left-radius:4px}
.msg .meta{display:block;font-size:11px;opacity:.75;margin-top:6px}
.chat-input{display:flex;gap:8px;margin-top:10px}
.chat-input textarea{flex:1;background:#0b0f17;color:#e6edf3;border:1px solid #334155;border-radius:12px;padding:10px 12px;font:inherit;font-size:14px;resize:none}
input[type=text]{background:#0b0f17;color:#e6edf3;border:1px solid #334155;border-radius:8px;padding:7px 10px}
select{background:#0b0f17;color:#e6edf3;border:1px solid #334155;border-radius:8px;padding:6px}
</style></head><body>
<header><h1>TileGGUF</h1><span class="sub">one scheduler over CPU + GPU + RAM + SSD — placement adapts to what is available, max combined power</span></header>
<main>
<section class="card" style="grid-column:1/-1"><h2>Chat</h2>
<div class="chat-wrap">
<div>
<label style="margin-top:0">GGUF model path (auto-converts to tiles if needed)</label>
<div style="display:flex;gap:8px;flex-wrap:wrap">
<input type="text" id="chat_path" style="flex:1;min-width:260px" placeholder="/home/you/model.gguf">
<select id="chat_gpu"><option value="1">CPU+GPU</option><option value="0">CPU only</option></select>
<button id="chat_load">Load model</button>
<button id="chat_clear" style="background:#334155">New chat</button>
</div>
<p class="note" id="chat_status">no model loaded</p>
</div>
<div id="chat_msgs"><p class="note">Load a model, then chat here. History is kept on the server.</p></div>
<div>
<label>Temperature <input type="number" id="chat_temp" value="0" min="0" max="2" step="0.1">
&nbsp; Max tokens <input type="number" id="chat_tokens" value="256" min="1" max="2048"></label>
<div class="chat-input">
<textarea id="chat_input" rows="2" placeholder="Message… (Enter to send, Shift+Enter for new line)"></textarea>
<button id="chat_send">Send</button>
</div>
</div>
</div></section>
<section class="card"><h2>Hardware (live probe)</h2><div id="hw">loading…</div></section>

<section class="card"><h2>Unified placement planner</h2>
<label style="margin-top:0"><input type="checkbox" id="auto_hw" checked> Auto from hardware (available RAM / free VRAM, refreshed live)</label>
<label>Model size <span class="val" id="model_gb_v"></span> GB</label>
<input type="range" id="model_gb" min="0.5" max="80" step="0.1" value="4.9">
<label>KV cache <span class="val" id="kv_gb_v"></span> GB</label>
<input type="range" id="kv_gb" min="0" max="16" step="0.25" value="1">
<label>Free VRAM <span class="val" id="vram_gb_v"></span> GB (0 = CPU only)</label>
<input type="range" id="vram_gb" min="0" max="48" step="0.5" value="8">
<label>Available RAM <span class="val" id="ram_gb_v"></span> GiB</label>
<input type="range" id="ram_gb" min="1" max="128" step="0.5" value="16">
<label>Tile skip (FFN bytes avoided) <span class="val" id="skip_v"></span></label>
<input type="range" id="skip" min="0" max="0.9" step="0.05" value="0.7">
<div class="mode" id="plan_mode">—</div>
<div class="bar"><div class="gpu" id="bar_gpu"></div><div class="ram" id="bar_ram"></div><div class="ssd" id="bar_ssd"></div></div>
<div class="row">
<div><div class="big" id="tok_dense">–</div><div class="unit">est. tok/s dense</div></div>
<div><div class="big" id="tok_tile">–</div><div class="unit">est. tok/s tile-skip</div></div>
<div><div class="big" id="share">–</div><div class="unit">GPU / CPU work share</div></div>
</div><div id="plan_notes"></div></section>

<section class="card"><h2>Built-in benchmark (synthetic FFN tiles)</h2>
<label>Keep fraction <span class="val" id="keep_v"></span></label>
<input type="range" id="keep" min="0.1" max="1" step="0.05" value="0.3">
<label>Threads <input type="number" id="threads" value="4" min="1" max="64">
&nbsp; SSD cache MB <input type="number" id="cache_mb" value="2" min="0" max="1024">
&nbsp; IO threads (parallel SSD reads) <input type="number" id="io_threads" value="4" min="1" max="64"></label>
<p><button id="run_bench">Run benchmark</button> <span class="note" id="bench_meta"></span></p>
<table><thead><tr><th>mode</th><th>ms/token</th><th>tok/s</th><th>bytes/token</th><th>SSD IO/token</th><th>rel. error</th></tr></thead>
<tbody id="bench_rows"><tr><td colspan="6" class="note">not run yet</td></tr></tbody></table>
<p class="note">Synthetic power-law FFN, Q4_0 tiles. Structure/kernel proof only — real quality needs a real GGUF perplexity test.</p>
</section>
<section class="card" style="grid-column:1/-1"><h2>Convert GGUF to tiles</h2>
<label>Input .gguf path <input type="text" id="conv_in" size="52" placeholder="/home/you/Downloads/model.gguf"></label>
<label>Output .ggt path <input type="text" id="conv_out" size="52" placeholder="model.ggt">
&nbsp; Tile <input type="number" id="conv_tile" value="128" min="1" max="1024"></label>
<p><button id="conv_btn">Convert</button> <span id="conv_msg" class="note">idle</span></p>
<div style="background:#1b2740;border-radius:8px;height:16px;overflow:hidden">
<div id="conv_bar" style="background:#38bdf8;height:100%;width:0%;transition:width .3s"></div></div>
<p class="note" id="conv_pct">0%</p></section>
</main>
<script>
const $=id=>document.getElementById(id);
const fmtB=n=>n>=1e9?(n/1e9).toFixed(2)+' GB':n>=1e6?(n/1e6).toFixed(1)+' MB':n>=1e3?(n/1e3).toFixed(1)+' KB':n+' B';
async function loadHw(){
  const h=await (await fetch('/api/probe')).json();
  let rows=[['CPU',h.cpu_name],
    ['Cores',h.cpu_physical_cores+' physical / '+h.cpu_threads+' threads'],
    ['SIMD',h.simd.join(', ')],
    ['RAM total',h.ram_total_h],['RAM available',h.ram_available_h],
    ['Storage free',h.storage_free_h]];
  if(h.gpus.length) h.gpus.forEach(g=>rows.push(['GPU',
    g.name+(g.vram_free>0?' · free '+g.vram_free_h:' · VRAM unknown, set slider manually')]));
  else rows.push(['GPU','none detected (planner can simulate one)']);
  $('hw').innerHTML=rows.map(r=>`<div class="kv"><span>${r[0]}</span><b>${r[1]}</b></div>`).join('');
  if($('auto_hw').checked){
    // Auto-fill planner + benchmark from live available hardware.
    $('ram_gb').value=Math.max(1,Math.round(h.ram_available/1073741824*2)/2);
    const vramFree=h.gpus.reduce((sum,g)=>sum+g.vram_free,0);
    $('vram_gb').value=Math.round(vramFree/1e9*2)/2;
    $('threads').value=h.cpu_threads;
    loadPlan();
  }
}
function syncLabels(){
  for(const id of ['model_gb','kv_gb','vram_gb','ram_gb']) $(id+'_v').textContent=$(id).value;
  $('skip_v').textContent=Math.round($('skip').value*100)+'%';
  $('keep_v').textContent=Math.round($('keep').value*100)+'%';
}
let planTimer;
async function loadPlan(){
  syncLabels();
  const q=new URLSearchParams({model_gb:$('model_gb').value,kv_gb:$('kv_gb').value,
    vram_gb:$('vram_gb').value,ram_gb:$('ram_gb').value,skip:$('skip').value});
  const p=await (await fetch('/api/plan?'+q)).json();
  $('plan_mode').textContent=p.mode;
  const total=Math.max(1,p.gpu_bytes+p.ram_bytes+p.ssd_bytes);
  const set=(id,bytes,label)=>{const el=$(id);el.style.width=(bytes/total*100)+'%';
    el.textContent=bytes>0?label+' '+fmtB(bytes):'';};
  set('bar_gpu',p.gpu_bytes,'GPU');set('bar_ram',p.ram_bytes,'RAM');set('bar_ssd',p.ssd_bytes,'SSD');
  $('tok_dense').textContent=p.tok_s_dense.toFixed(1);
  $('tok_tile').textContent=p.tok_s_tile.toFixed(1);
  $('share').textContent=Math.round(p.gpu_share*100)+'% / '+Math.round(p.cpu_share*100)+'%';
  $('plan_notes').innerHTML=p.notes.map(n=>`<p class="note">• ${n}</p>`).join('');
}
for(const id of ['model_gb','kv_gb','vram_gb','ram_gb','skip'])
  $(id).addEventListener('input',()=>{
    if(id==='ram_gb'||id==='vram_gb') $('auto_hw').checked=false; // manual override
    clearTimeout(planTimer);planTimer=setTimeout(loadPlan,120);});
$('auto_hw').addEventListener('change',loadHw);
$('keep').addEventListener('input',syncLabels);
$('run_bench').addEventListener('click',async()=>{
  const btn=$('run_bench');btn.disabled=true;btn.textContent='running…';
  try{
    const q=new URLSearchParams({keep:$('keep').value,threads:$('threads').value,cache_mb:$('cache_mb').value,io_threads:$('io_threads').value});
    const b=await (await fetch('/api/bench?'+q)).json();
    $('bench_meta').textContent=`${b.tiles} tiles · model ${b.model_h} · RAM pinned: ${b.pinned_ram}`;
    $('bench_rows').innerHTML=b.rows.map(r=>`<tr><td>${r.mode}</td><td>${r.ms_per_token.toFixed(2)}</td>
      <td>${r.tok_s.toFixed(1)}</td><td>${fmtB(r.bytes_per_token)}</td>
      <td>${fmtB(r.io_bytes_per_token)}</td><td>${r.rel_error.toFixed(4)}</td></tr>`).join('');
  }finally{btn.disabled=false;btn.textContent='Run benchmark';}
});
$('conv_btn').addEventListener('click',async()=>{
  const q=new URLSearchParams({input:$('conv_in').value,output:$('conv_out').value,tile:$('conv_tile').value});
  const r=await (await fetch('/api/convert/start?'+q)).json();
  $('conv_msg').textContent=r.error||'converting…';
});
async function pollConvert(){
  try{
    const s=await (await fetch('/api/convert/status')).json();
    $('conv_bar').style.width=s.percent+'%';
    $('conv_pct').textContent=s.percent+'%'+(s.total_layers?' · layer '+s.done_layers+'/'+s.total_layers:'');
    $('conv_msg').textContent=s.message;
    $('conv_btn').disabled=s.running;
  }catch(e){}
}
setInterval(pollConvert,500);pollConvert();
loadHw();setInterval(loadHw,5000); // live available RAM/VRAM refresh

const escHtml=t=>t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function renderHistory(hist){
  const box=$('chat_msgs');
  if(!hist.length){box.innerHTML='<p class="note">Load a model, then chat here. History is kept on the server.</p>';return;}
  box.innerHTML=hist.map(m=>`<div class="msg ${m.role}">${escHtml(m.text)}</div>`).join('');
  box.scrollTop=box.scrollHeight;
}
async function chatStatus(){
  try{
    const s=await (await fetch('/api/chat/status')).json();
    $('chat_status').textContent=(s.loaded?'● '+s.model+' — ':'')+s.message;
    $('chat_load').disabled=s.loading;
    $('chat_load').textContent=s.loading?'Loading…':'Load model';
  }catch(e){}
}
$('chat_load').addEventListener('click',async()=>{
  const body=new URLSearchParams({path:$('chat_path').value,gpu:$('chat_gpu').value});
  const r=await (await fetch('/api/chat/load',{method:'POST',body})).json();
  if(r.error) $('chat_status').textContent=r.error;
  chatStatus();
});
$('chat_clear').addEventListener('click',async()=>{
  await fetch('/api/chat/clear',{method:'POST'});
  renderHistory([]);
});
async function sendChat(){
  const text=$('chat_input').value.trim();
  if(!text) return;
  $('chat_input').value='';
  const box=$('chat_msgs');
  if(box.querySelector('.note')) box.innerHTML='';
  box.innerHTML+=`<div class="msg user">${escHtml(text)}</div>`;
  box.innerHTML+='<div class="msg assistant" id="chat_typing">thinking…</div>';
  box.scrollTop=box.scrollHeight;
  $('chat_send').disabled=true;
  try{
    const body=new URLSearchParams({message:text,temp:$('chat_temp').value,tokens:$('chat_tokens').value});
    const r=await (await fetch('/api/chat/send',{method:'POST',body})).json();
    if(r.error){$('chat_typing').textContent='Error: '+r.error;}
    else{
      renderHistory(r.history);
      const last=box.lastElementChild;
      if(last) last.innerHTML+=`<span class="meta">${r.tokens} tokens · ${r.tok_s.toFixed(1)} tok/s</span>`;
      box.scrollTop=box.scrollHeight;
    }
  }catch(e){const t=$('chat_typing');if(t)t.textContent='Error: '+e;}
  $('chat_send').disabled=false;
  $('chat_input').focus();
}
$('chat_send').addEventListener('click',sendChat);
$('chat_input').addEventListener('keydown',e=>{
  if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendChat();}
});
(async()=>{chatStatus();setInterval(chatStatus,1000);
  try{const h=await (await fetch('/api/chat/history')).json();renderHistory(h.history);}catch(e){}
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
        let ggt = gguf.with_extension("ggt");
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
        let need_convert = match (std::fs::metadata(&gguf), std::fs::metadata(&ggt)) {
            (Ok(g), Ok(t)) => match (g.modified(), t.modified()) {
                (Ok(gm), Ok(tm)) => gm > tm,
                _ => false,
            },
            _ => true,
        };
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
                st.history.clear();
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
    chat_state().lock().unwrap().history.clear();
    "{\"ok\":true,\"history\":[]}".into()
}

fn chat_send(body: &str) -> String {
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
    format!(
        "{{\"reply\":\"{}\",\"tokens\":{},\"tok_s\":{:.2},\"history\":{}}}",
        esc(&reply),
        generated.len(),
        tok_s,
        history_json(&st.history)
    )
}
