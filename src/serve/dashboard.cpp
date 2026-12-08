#include "serve/dashboard.h"

#include <string>

namespace ninfer::serve {
namespace {

// Adjacent raw literals stay below the MSVC per-literal size limit.
constexpr std::string_view kHead = R"HTML(<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ninfer</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f9;--card:#fff;--fg:#1b1f24;--mute:#68717d;--line:#e2e5ea;--dec:#2a7de1;--pre:#d9822b;--acc:#2e9e6b;--bad:#cf4a4a}
@media(prefers-color-scheme:dark){:root{--bg:#121417;--card:#1b1e23;--fg:#e6e8eb;--mute:#8b94a0;--line:#2b3037;--dec:#5aa0f2;--pre:#e8a255;--acc:#4fc08b;--bad:#e46a6a}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px}
header{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:16px}
h1{font-size:18px;margin:0}.sub{color:var(--mute)}
.pill{padding:2px 10px;border-radius:99px;font-size:12px;font-weight:600;background:var(--line);color:var(--mute)}
.pill.idle{background:color-mix(in srgb,var(--acc) 20%,transparent);color:var(--acc)}
.pill.busy{background:color-mix(in srgb,var(--pre) 22%,transparent);color:var(--pre)}
.pill.down{background:color-mix(in srgb,var(--bad) 20%,transparent);color:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card h2{font-size:12px;font-weight:600;color:var(--mute);text-transform:uppercase;letter-spacing:.04em;margin:0 0 6px}
.big{font-size:28px;font-weight:600;font-variant-numeric:tabular-nums}.unit{font-size:13px;color:var(--mute);font-weight:400}
.small{color:var(--mute);font-size:12px;margin-top:2px;font-variant-numeric:tabular-nums}
.wide{grid-column:1/-1}
canvas{width:100%;height:150px;display:block}
.legend{display:flex;gap:14px;font-size:12px;color:var(--mute);margin-bottom:4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}
.bar{height:8px;border-radius:4px;background:var(--line);overflow:hidden;margin:6px 0 2px}.bar>div{height:100%;background:var(--dec)}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:5px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:12px;color:var(--mute);font-weight:600}
.scroll{overflow-x:auto}
</style></head><body><main>
<header><h1>ninfer</h1><span id="model" class="sub"></span><span id="state" class="pill">connecting</span><span id="up" class="sub"></span></header>
<div class="grid">
<div class="card"><h2>Decode</h2><div class="big"><span id="dec">0</span> <span class="unit">tok/s</span></div><div class="small" id="decsub"></div></div>
<div class="card"><h2>Prefill</h2><div class="big"><span id="pre">0</span> <span class="unit">tok/s</span></div><div class="small" id="presub"></div></div>
<div class="card"><h2>Requests</h2><div class="big"><span id="run">0</span> <span class="unit">running</span></div><div class="small" id="reqsub"></div></div>
<div class="card"><h2>Speculative accept</h2><div class="big"><span id="acc">-</span></div><div class="small" id="accsub"></div></div>
<div class="card"><h2>Prefix cache</h2><div class="big"><span id="hit">-</span></div><div class="small" id="hitsub"></div></div>
<div class="card"><h2>GPU memory</h2><div class="big"><span id="mem">-</span></div><div class="bar"><div id="membar" style="width:0"></div></div><div class="small" id="memsub"></div></div>
</div>
<div class="grid"><div class="card wide"><div class="legend"><span><i style="background:var(--dec)"></i>decode tok/s</span><span><i style="background:var(--pre)"></i>prefill tok/s</span><span><i style="background:var(--acc)"></i>accept rate (right axis)</span><span id="span"></span></div><canvas id="chart"></canvas></div></div>
<div class="grid"><div class="card wide"><h2>KV pools</h2><div id="kv"></div></div></div>
<div class="grid"><div class="card wide"><h2>Recent requests</h2><div class="scroll"><table><thead><tr><th>finished</th><th>prompt</th><th>cached</th><th>output</th><th>TTFT</th><th>total</th><th>decode tok/s</th><th>accept</th></tr></thead><tbody id="rows"></tbody></table></div></div></div>
</main>
)HTML";

constexpr std::string_view kScript = R"HTML(<script>
const HIST=300;let key=null,prev=null,hist=[],last=null;
{const m=location.hash.match(/key=([^&]*)/);if(m){key=decodeURIComponent(m[1]);sessionStorage.setItem('k',key);history.replaceState(null,'',location.pathname)}else key=sessionStorage.getItem('k')}
const $=id=>document.getElementById(id);
const fmt=(v,d=1)=>Number.isFinite(v)?v.toFixed(d):'-';
const gib=b=>(b/1073741824).toFixed(1)+' GiB';
const pct=(a,b)=>b>0?(100*a/b).toFixed(1)+'%':'-';
const dur=s=>s<1?(s*1000).toFixed(0)+' ms':s<100?s.toFixed(1)+' s':(s/60).toFixed(1)+' min';
function uptime(s){s=Math.max(0,Math.floor(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return 'up '+(h?h+'h ':'')+m+'m '+s%60+'s'}
function sample(d){
  const t=performance.now()/1000,c=d.counters;
  if(prev&&t>prev.t){
    const dt=t-prev.t,p=prev.c;
    const dec=(c.decode_tokens-p.decode_tokens)/dt,pre=(c.prefill_tokens-p.prefill_tokens)/dt;
    const dd=c.spec_draft_tokens-p.spec_draft_tokens;
    const acc=dd>0?(c.spec_accepted_tokens-p.spec_accepted_tokens)/dd:null;
    last={dec,pre,acc};hist.push({t,dec,pre,acc});if(hist.length>HIST)hist.shift();
  }
  prev={t,c};
}
function niceTop(mx){const mag=Math.pow(10,Math.floor(Math.log10(mx)));for(const k of [1,2,5,10])if(mag*k>=mx*1.05)return mag*k;return mag*10}
function draw(){
  const cv=$('chart'),r=devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;
  cv.width=w*r;cv.height=h*r;const g=cv.getContext('2d');g.scale(r,r);
  const css=getComputedStyle(document.body),col=n=>css.getPropertyValue(n).trim();
  const L=44,R=40,T=6,B=6,pw=w-L-R,ph=h-T-B;
  let mx=10;for(const s of hist)mx=Math.max(mx,s.dec,s.pre);
  const top=niceTop(mx);
  g.font='11px system-ui';g.fillStyle=col('--mute');g.strokeStyle=col('--line');g.lineWidth=1;
  for(let i=0;i<=4;i++){const y=T+ph*(1-i/4);g.beginPath();g.moveTo(L,y+.5);g.lineTo(L+pw,y+.5);g.stroke();
    g.textAlign='right';g.fillText(fmt(top*i/4,0),L-6,y+4);g.textAlign='left';g.fillText((25*i)+'%',L+pw+6,y+4)}
  const off=HIST-hist.length,X=i=>L+pw*(i/(HIST-1));
  const line=(k,c,scale)=>{g.strokeStyle=col(c);g.lineWidth=1.6;g.beginPath();let on=false;
    hist.forEach((s,i)=>{const v=s[k];if(v==null){on=false;return}const y=T+ph*(1-v/scale),x=X(i+off);on?g.lineTo(x,y):g.moveTo(x,y);on=true});g.stroke()};
  line('pre','--pre',top);line('dec','--dec',top);line('acc','--acc',1);
  $('span').textContent=hist.length>1?'last '+Math.round(hist[hist.length-1].t-hist[0].t)+' s':'';
}
)HTML";

constexpr std::string_view kScript2 = R"HTML(
function render(d){
  const g=d.gauges,c=d.counters,rq=d.requests;
  $('model').textContent=d.model+' · '+d.speculative_backend;
  const st=$('state');
  if(!d.ready){st.textContent='unavailable';st.className='pill down'}
  else if(g.running||g.waiting){st.textContent=g.prefilling?'prefill':'generating';st.className='pill busy'}
  else{st.textContent='idle';st.className='pill idle'}
  $('up').textContent=uptime(d.now_unix_seconds-d.start_unix_seconds);
  const l=last||{dec:0,pre:0};
  $('dec').textContent=fmt(l.dec);$('pre').textContent=fmt(l.pre,0);
  $('decsub').textContent=c.decode_tokens.toLocaleString()+' decoded since start';
  $('presub').textContent=c.prefill_tokens.toLocaleString()+' prefilled since start';
  $('run').textContent=g.running;
  $('reqsub').textContent=g.waiting+' waiting · '+g.paused+' paused · '+rq.completed+' done · '+rq.cancelled+' cancelled · '+rq.failed+' failed';
  $('acc').textContent=c.spec_draft_tokens?pct(c.spec_accepted_tokens,c.spec_draft_tokens):'-';
  $('accsub').textContent=c.spec_draft_tokens?(c.spec_accepted_tokens/Math.max(1,c.spec_rounds)).toFixed(2)+' accepted / round · window '+d.draft_window:'no speculative work yet';
  $('hit').textContent=pct(c.reused_prompt_tokens,c.prompt_tokens);
  $('hitsub').textContent=c.reused_prompt_tokens.toLocaleString()+' of '+c.prompt_tokens.toLocaleString()+' prompt tokens reused';
  const m=d.memory;
  if(m.device_valid){const used=m.device_total_bytes-m.device_free_bytes;
    $('mem').textContent=gib(used);$('membar').style.width=(100*used/m.device_total_bytes)+'%';
    $('memsub').textContent='of '+gib(m.device_total_bytes)+' · '+gib(m.device_free_bytes)+' free (all processes)'}
  else{$('mem').textContent=gib(m.device_budget_bytes);$('memsub').textContent='planned budget'}
  $('kv').innerHTML=d.kv_pools.map(p=>{const f=p.capacity?100*p.used/p.capacity:0;
    return '<div class="small" style="margin-top:8px">'+p.label+' · '+p.used+' / '+p.capacity+' page groups ('+f.toFixed(1)+'%)</div><div class="bar"><div style="width:'+f+'%"></div></div>'}).join('')||'<div class="small">none</div>';
  $('rows').innerHTML=d.recent.map(r=>{const a=r.draft_tokens?pct(r.accepted_tokens,r.draft_tokens):'-';
    const ago=Math.max(0,d.now_unix_seconds-r.finished);
    return '<tr><td>'+dur(ago)+' ago'+(r.cancelled?' (cancelled)':'')+'</td><td>'+r.prompt_tokens+'</td><td>'+r.cached_tokens+'</td><td>'+r.completion_tokens+'</td><td>'+dur(r.ttft)+'</td><td>'+dur(r.total)+'</td><td>'+(r.decode_tps?r.decode_tps.toFixed(1):'-')+'</td><td>'+a+'</td></tr>'}).join('')||'<tr><td colspan="8" class="small">no requests yet</td></tr>';
  draw();
}
async function poll(){
  try{
    const r=await fetch('/dashboard/stats',{headers:key?{Authorization:'Bearer '+key}:{},cache:'no-store'});
    if(r.status===401){key=prompt('API key')||'';sessionStorage.setItem('k',key);return}
    const d=await r.json();sample(d);render(d);
  }catch(e){const s=$('state');s.textContent='disconnected';s.className='pill down';prev=null}
}
poll();setInterval(poll,1000);addEventListener('resize',draw);
</script></body></html>
)HTML";

const std::string& assembled() {
    static const std::string page = [] {
        std::string out;
        out.reserve(kHead.size() + kScript.size() + kScript2.size());
        out.append(kHead).append(kScript).append(kScript2);
        return out;
    }();
    return page;
}

} // namespace

std::string_view dashboard_html() { return assembled(); }

} // namespace ninfer::serve
