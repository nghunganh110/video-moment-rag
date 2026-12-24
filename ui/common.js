/* Shared by every MomentSearch page: identity, API calls, markdown, moment
 * cards and the player modal. No build step — plain <script> before the page's
 * own script.
 */
const $=s=>document.querySelector(s);
const $$=s=>Array.from(document.querySelectorAll(s));
const esc=s=>String(s==null?"":s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const USER_NAME="admin";
const AUTH_TOKEN_KEY = "momentsearch.bearer";
function authToken(){ return sessionStorage.getItem(AUTH_TOKEN_KEY) || ""; }
function signInUrl(){
  const target = location.pathname === "/demo" ? "/demo" : "/app";
  return "/signin?next=" + encodeURIComponent(target);
}
if(window.MS_AUTH_REQUIRED && window.MS_MODE !== "signin" && !authToken()){
  location.replace(signInUrl());
}

/* ---------- top-nav affordance ----------
   The pages that need a way into the workspace carry one #navAuth link in the
   header, so their top-right is identical. The landing page deliberately has
   none — its hero button is the primary CTA and a second copy of it in the
   header only raises the question of how they differ. Call once after the
   header exists; harmless (a no-op) where there is no link. */
function wireNav(){
  const a=$("#navAuth"); if(!a) return;
  a.href="/app"; a.textContent="Workspace →"; a.title="Open the workspace";
}

async function api(path, opts={}){
  const headers=new Headers(opts.headers || {});
  const url = new URL(path, location.href);
  if(url.origin === location.origin && url.pathname.startsWith("/api/") && authToken()){
    if(!headers.has("Authorization")) headers.set("Authorization", "Bearer " + authToken());
  }
  const response=await fetch(path, {...opts, headers});
  if(response.status===401 && window.MS_AUTH_REQUIRED && window.MS_MODE !== "signin"){
    sessionStorage.removeItem(AUTH_TOKEN_KEY);
    location.replace(signInUrl());
  }
  return response;
}
async function apiJSON(path, opts){
  const r=await api(path, opts);
  const d=await r.json().catch(()=>({}));
  if(!r.ok) throw new Error(d.detail || r.statusText || "Request failed");
  return d;
}

/* ---------- markdown (bold, code, bullets, [n] citation pills) ---------- */
function mdInline(t){
  t=esc(t).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>').replace(/`([^`]+?)`/g,'<code class="px-1 rounded bg-paper2 text-[13px]">$1</code>');
  return t.replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g,(_,g)=>g.split(/\s*,\s*/).map(n=>
    `<span class="cite" data-n="${n.trim()}" title="Play this moment">${n.trim()}</span>`).join(''));
}
/* Blocks: GFM tables (the "Who said what" table), ### headings, - bullets, and
   paragraphs. Tables are the reason this exists — without them the answer's
   `| Speaker | … |` rows render as literal-pipe paragraphs. */
function renderMarkdown(md){
  const lines=(md||"").split(/\n/); let html="",inUl=false,i=0;
  const closeUl=()=>{if(inUl){html+="</ul>";inUl=false;}};
  const isRow=s=>/^\|.*\|$/.test(s);
  const cells=s=>s.replace(/^\||\|$/g,"").split("|").map(c=>c.trim());
  const isSep=s=>isRow(s)&&cells(s).every(c=>/^:?-{2,}:?$/.test(c));
  const nextNonBlank=k=>{ while(k<lines.length && lines[k].trim()==="") k++; return k; };
  while(i<lines.length){
    const l=(lines[i]||"").trim();
    // GFM table: a header row whose next non-blank line is a `---` separator.
    // Blank lines between rows are tolerated (models often emit them).
    if(isRow(l)){
      const sep=nextNonBlank(i+1);
      if(sep<lines.length && isSep(lines[sep].trim())){
        closeUl();
        const head=cells(l); let body="",j=sep+1;
        while(j<lines.length){
          const jl=lines[j].trim();
          if(jl===""){ j++; continue; }
          if(!isRow(jl)) break;
          body+=`<tr>${cells(jl).map(c=>`<td class="px-3 py-2 border-t border-line align-top">${mdInline(c)}</td>`).join("")}</tr>`;
          j++;
        }
        html+=`<div class="overflow-x-auto my-4"><table class="w-full text-[13px] border border-line rounded-lg">`
          +`<thead><tr class="bg-paper2">${head.map(c=>`<th class="px-3 py-2 text-left font-600">${mdInline(c)}</th>`).join("")}</tr></thead>`
          +`<tbody>${body}</tbody></table></div>`;
        i=j; continue;
      }
    }
    // headings (### Who said what -> a modest subheading)
    const h=l.match(/^#{1,6}\s+(.*)$/);
    if(h){ closeUl(); html+=`<div class="display font-600 text-[15px] mt-5 mb-2">${mdInline(h[1])}</div>`; i++; continue; }
    // bullets
    if(/^[-*]\s+/.test(l)){ if(!inUl){html+="<ul>";inUl=true;} html+=`<li>${mdInline(l.replace(/^[-*]\s+/,''))}</li>`; i++; continue; }
    // paragraph
    closeUl(); if(l) html+=`<p class="mb-3">${mdInline(l)}</p>`; i++;
  }
  closeUl(); return html;
}

/* ---------- moment cards ---------- */
function ytIdOf(c){
  if(c.video_id && c.video_id.startsWith("yt_")) return c.video_id.slice(3);
  const m=(c.url||"").match(/(?:youtu\.be\/|v=)([\w-]{11})/); return m?m[1]:null;
}
function modTags(mods){
  const labels = {frame: "Visual", text: "Transcript", ocr: "OCR"};
  return (mods || []).filter(m => Object.hasOwn(labels, m)).map(m =>
    `<span class="text-[9px] px-1 rounded bg-paper2 text-ink">${labels[m]}</span>`
  ).join(" ");
}
/* Multi-part questions (server: MULTI_QUERY). The server splits "what does A say,
   and how does B respond?" into parts and searches each; every moment then says
   which part(s) found it (Q1/Q2), and the answer lists the parts it searched as.
   A single-part answer carries neither, so both render nothing. */
function partTags(parts){
  return (parts||[]).map(p=>
    `<span class="text-[9px] px-1 rounded border border-line text-muted" title="found for part ${p} of your question">Q${p}</span>`).join(" ");
}
function partsLine(parts){
  if(!parts || parts.length<2) return "";
  return `<div class="text-[11.5px] text-muted mt-3 leading-relaxed">
    <span class="text-[10px] uppercase tracking-wider font-semibold mr-1">Searched as</span>
    ${parts.map((p,i)=>`<span class="inline-block mr-2"><span class="text-[9px] px-1 rounded border border-line text-muted mr-1">Q${i+1}</span>${esc(p)}</span>`).join("")}
  </div>`;
}
function thumbOf(c){
  return c.thumbnail || c.preview || null;
}
function nearbyFrame(c){
  if(c.preview_only) return "Video preview";
  return c.frame_ms != null && c.frame_ms !== c.ms ? `Nearby frame · ${c.frame_timestamp}` : "";
}
function momentGroups(citations, answer, columns){
  const cited=new Set(Array.from((answer||"").matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g))
    .flatMap(match=>match[1].split(",").map(Number)));
  const referenced=citations.filter(c=>cited.has(c.n));
  const remaining=citations.filter(c=>!cited.has(c.n));
  return [
    ["Cited moments", referenced],
    [referenced.length ? "Other retrieved moments" : "Retrieved moments", remaining],
  ].filter(([, cards])=>cards.length).map(([label, cards])=>`
    <section class="moment-group">
      <h3 class="text-[13px] font-semibold mb-2">${label}</h3>
      <div class="grid ${columns}">${cards.map((c,i)=>momentCard(c,i)).join("")}</div>
    </section>`).join("");
}
/* A /api/videos row as something openMoment() can play: the video itself, from
   0:00, with no matched moment attached. */
function wholeVideo(v){
  return {n:0, whole:true, video_id:v.id, title:v.title||v.id, url:v.url||"",
          author:v.author, ms:0, timestamp:"0:00", deeplink:v.url,
          thumbnail:v.thumbnail, media_url:v.media_url};
}
/* "youtu.be/LPZh9BOjkQs" — a URL you can read at 12px. */
function shortUrl(url){
  return String(url||"").replace(/^https?:\/\//,"").replace(/^www\./,"").replace(/\/+$/,"");
}
function momentCard(c, i){
  const img=thumbOf(c);
  const nearby=nearbyFrame(c);
  const thumb = img
    ? `<img loading="lazy" alt="" src="${esc(img)}" class="w-full h-full object-cover" onerror="this.style.opacity=0">`
    : `<div class="w-full h-full flex items-center justify-center text-muted text-xs p-2 text-center">No matching frame</div>`;
  const quote = c.transcript
    ? `<div class="text-[11px] text-muted italic mt-1 line-clamp-2">“${esc(c.transcript)}”</div>` : "";
  const onscreen = c.ocr_text
    ? `<div class="text-[11px] text-muted mt-1 line-clamp-2">OCR · ${esc(c.ocr_text)}</div>` : "";
  // Who said it (diarization), when present.
  const spk = c.speaker
    ? `<div class="text-[10px] font-600 text-coral2 mt-1 truncate">🎙 ${esc(c.speaker)}</div>` : "";
  // Relevance as a real "% match" (the moment's match strength, computed server-side
  // in src/rag/search.py — NOT the rank-based score). Banded in the app's green /
  // amber; falls back to the raw score if an older response has no `match`.
  const m = c.match;
  const relCls = m>=80 ? "text-[#1f7a43]" : m>=65 ? "text-[#8a6d1a]" : "text-muted";
  const rel = (m!=null)
    ? `<span class="text-[11px] font-600 ${relCls} ml-auto" title="how strongly this moment matched your question">${m}% match</span>`
    : `<span class="text-[11px] text-muted ml-auto">score ${c.score}</span>`;
  return `
  <button class="source pop text-left bg-card border border-line rounded-2xl overflow-hidden shadow-sm hover:border-coral transition" data-n="${c.n}" style="--i:${i||0}">
    <div class="aspect-video bg-paper2 overflow-hidden">${thumb}</div>
    <div class="p-3">
      <div class="flex items-center gap-2 mb-1">
        <span class="text-[10px] font-bold text-white bg-coral rounded px-1.5 py-0.5">${c.n}</span>
        <span class="text-[11px] text-muted">${esc(c.timestamp)}</span>
        ${modTags(c.modalities)}
        ${partTags(c.parts)}
        ${rel}
      </div>
      <div class="text-[12px] font-600 leading-snug line-clamp-2">${esc(c.title||c.video_id)}</div>
      ${nearby ? `<div class="text-[11px] text-muted mt-1">${esc(nearby)}</div>` : ""}
      ${spk}
      ${quote}
      ${onscreen}
    </div>
  </button>`;
}

/* ---------- player modal + synced transcript ----------
   openMoment(list, n) — click a card or a [n] pill; the moment opens seeked.
   YouTube plays through the IFrame Player API (so JS can seek AND read the
   current time — that's what moves the transcript); uploads through <video>.
   The full transcript comes from /api/transcript (durable GCP copy): every line
   is click-to-seek, and the line at the current time highlights + auto-scrolls. */
let YTP=null, VIDEOEL=null, SYNC=null, CUES=[], ACTIVELINE=-1, _ytApiP=null;
let playerRequest=null, playerTimeout=null, modalOpener=null;

function ytApi(){
  if(window.YT?.Player) return Promise.resolve(window.YT);
  if(_ytApiP) return _ytApiP;
  const script=document.createElement("script");
  _ytApiP=new Promise((resolve,reject)=>{
    const previous=window.onYouTubeIframeAPIReady;
    window.onYouTubeIframeAPIReady=()=>{ if(previous) previous(); resolve(window.YT); };
    script.src="https://www.youtube.com/iframe_api";
    script.onerror=reject;
    document.head.appendChild(script);
  }).catch(error=>{
    script.remove();
    _ytApiP=null;
    throw error;
  });
  return _ytApiP;
}
function fmtT(s){ s=Math.max(0,Math.floor(s||0)); return `${Math.floor(s/60)}:${String(s%60).padStart(2,"0")}`; }
function stopSync(){ clearInterval(SYNC); SYNC=null; }
function teardownPlayer(){
  playerRequest?.abort();
  playerRequest=null;
  clearTimeout(playerTimeout);
  stopSync();
  try{ YTP?.destroy(); }catch{}
  VIDEOEL?.pause();
  YTP=null; VIDEOEL=null; CUES=[]; ACTIVELINE=-1;
  $("#playerBox").replaceChildren();
  $("#transcriptPanel").replaceChildren();
  $("#transcriptWrap").classList.add("hidden");
  $("#mTranscriptHint").classList.add("hidden");
}
function seekTo(t){
  if(YTP?.seekTo){ YTP.seekTo(t,true); YTP.playVideo(); }
  else if(VIDEOEL){
    VIDEOEL.currentTime=t;
    VIDEOEL.play().catch(()=>{});
  }
}
function highlightAt(t){                            // move the transcript with time
  if(!CUES.length) return;
  let idx=-1;
  for(let i=0;i<CUES.length;i++){ if(t >= (CUES[i].t_start||0)-0.05) idx=i; else break; }
  if(idx===ACTIVELINE) return;
  ACTIVELINE=idx;
  const lines=$$("#transcriptPanel .tline");
  lines.forEach((el,i)=>el.classList.toggle("active", i===idx));
  if(idx>=0 && lines[idx]) lines[idx].scrollIntoView({block:"nearest", behavior:"smooth"});
}
async function loadTranscript(c, secs, request){
  try{
    const {chunks}=await apiJSON(`/api/transcript/${encodeURIComponent(c.video_id)}`, {signal:request.signal});
    if(request.signal.aborted || !chunks?.length) return;
    CUES=chunks;
    $("#transcriptPanel").innerHTML=CUES.map(cu=>
      `<button class="tline" data-t="${Number(cu.t_start)||0}"><span class="ts">${fmtT(cu.t_start)}</span>${esc(cu.text||"")}</button>`
    ).join("");
    $$("#transcriptPanel .tline").forEach(el=>el.onclick=()=>seekTo(+el.dataset.t));
    $("#transcriptWrap").classList.remove("hidden");
    $("#mTranscriptHint").classList.remove("hidden");
    highlightAt(VIDEOEL?.currentTime || secs);
  }catch{}  // Playback also works if the transcript request fails.
}

function openMoment(list, n){
  const c=list?.find(x=>x.n===n); if(!c) return;
  if($("#modal").classList.contains("hidden")) modalOpener=document.activeElement;
  teardownPlayer();
  const request=playerRequest=new AbortController();
  const secs=(c.ms||0)/1000;
  $("#mTitle").textContent=c.title||c.video_id;
  $("#mMeta").textContent=c.whole ? (c.author ? `By ${c.author}` : "")
    : c.transcript ? `“${c.transcript}”` : `Moment at ${c.timestamp}`;
  const preview=thumbOf(c), frame=$("#mFrame");
  const nearby=nearbyFrame(c);
  frame.hidden=!preview;
  if(preview) frame.src=preview; else frame.removeAttribute("src");
  $("#mFrameLabel").textContent=c.whole ? "Video source"
    : nearby || `Moment at ${c.timestamp}`;
  $("#mFrameDesc").textContent=c.ocr_text ? `OCR at ${c.timestamp} · ${c.ocr_text}`
    : c.semantic_caption || "";
  const source=$("#mOut");
  const link=c.deeplink || c.url;
  const sourceAvailable=/^https?:\/\//i.test(link||"");
  source.classList.toggle("hidden", !sourceAvailable);
  if(sourceAvailable) source.href=link; else source.removeAttribute("href");

  $("#modal").classList.remove("hidden");
  document.body.style.overflow="hidden";
  $("#mClose").focus();
  const box=$("#playerBox"), yid=ytIdOf(c);
  const unavailable=()=>{
    if(request.signal.aborted) return;
    teardownPlayer();
    box.innerHTML=`<p role="status" class="player-status">Playback unavailable for this video.</p>`;
  };
  if(!yid && !c.media_url){ unavailable(); return; }
  playerTimeout=setTimeout(unavailable,12000);
  if(yid){
    const mount=document.createElement("div");
    mount.className="w-full h-full";
    box.append(mount);
    ytApi().then(YT=>{
      if(request.signal.aborted) return;
      YTP=new YT.Player(mount,{
        videoId:yid,
        playerVars:{start:Math.floor(secs), autoplay:1, rel:0, playsinline:1},
        events:{
          onReady:e=>{
            if(request.signal.aborted) return;
            clearTimeout(playerTimeout);
            e.target.seekTo(secs,true);
            e.target.playVideo();
            SYNC=setInterval(()=>highlightAt(e.target.getCurrentTime()),500);
          },
          onError:unavailable,
        },
      });
    }).catch(unavailable);
  } else {
    const video=VIDEOEL=document.createElement("video");
    video.className="w-full h-full";
    video.controls=true;
    video.autoplay=true;
    video.playsInline=true;
    video.addEventListener("loadedmetadata",e=>{
      if(e.currentTarget!==VIDEOEL || request.signal.aborted) return;
      clearTimeout(playerTimeout);
      e.currentTarget.currentTime=secs;
    });
    video.addEventListener("timeupdate",e=>{
      if(e.currentTarget===VIDEOEL && !request.signal.aborted) highlightAt(e.currentTarget.currentTime);
    });
    video.addEventListener("error",unavailable);
    video.src=c.media_url;
    box.append(video);
  }
  loadTranscript(c, secs, request);
}
function closeModal(){
  const modal=$("#modal");
  if(!modal || modal.classList.contains("hidden")) return;
  teardownPlayer();
  modal.classList.add("hidden");
  document.body.style.overflow="";
  modalOpener?.focus();
  modalOpener=null;
}
function wireModal(){
  if(!$("#modal")) return;
  $("#mClose").onclick=closeModal;
  $("#modal").onclick=e=>{ if(e.target.id==="modal") closeModal(); };
  document.addEventListener("keydown",e=>{ if(e.key==="Escape") closeModal(); });
}

/* ---------- video status ---------- */
const INFLIGHT=["pending","queued","fetching","sampling","embedding"];
/* How long ingest took: added (created_at) -> ready (updated_at). Nothing
   touches the row after it's indexed, so updated_at is the finish time. */
function ingestDur(v){
  if(!v.created_at || !v.updated_at) return "";
  const s = Math.round((new Date(v.updated_at) - new Date(v.created_at))/1000);
  if(!(s > 0) || s > 86400) return "";           // guard clock skew / re-index
  return s < 60 ? `${s}s` : `${Math.floor(s/60)}m ${s%60}s`;
}
function statusBadge(v){
  const src = v.is_sample ? "sample" : (v.source==="youtube" ? "YouTube" : "upload");
  const pct = v.progress ? ` ${Math.round(v.progress*100)}%` : "";
  switch(v.status){
    case "indexed": {
      const t = ingestDur(v);
      return {icon:"✓", label:`${v.frame_count||0} frames · ${src}${t?` · indexed in ${t}`:""}`, c:"text-[#1f7a43]"};
    }
    case "pending":   return {icon:"◷", label:"waiting (fair queue)", c:"text-[#8a6d1a]"};
    case "queued":    return {icon:"◷", label:"queued",              c:"text-[#8a6d1a]"};
    case "fetching":  return {icon:"⏬", label:"fetching video…",     c:"text-[#8a6d1a]"};
    case "sampling":  return {icon:"⏳", label:"sampling"+pct,        c:"text-[#8a6d1a]"};
    case "embedding": return {icon:"⏳", label:"embedding"+pct,       c:"text-[#8a6d1a]"};
    case "failed":    return {icon:"⚠", label:"failed",              c:"text-coral2"};
    case "skipped":   return {icon:"↗", label:"already indexed",     c:"text-muted"};
    default:          return {icon:"•", label:v.status,              c:"text-muted"};
  }
}

/* SHA-256 of a file as lowercase hex — matches the server's content hash, so an
   identical re-upload can be detected BEFORE any bytes are sent (the instant
   reuse path). Needs a secure context (https / localhost); returns null if the
   Web Crypto API isn't available so the caller just falls back to a normal
   upload + server-side dedup. */
async function sha256Hex(file){
  try{
    if(!(crypto && crypto.subtle)) return null;
    const buf=await file.arrayBuffer();
    const d=await crypto.subtle.digest("SHA-256", buf);
    return [...new Uint8Array(d)].map(b=>b.toString(16).padStart(2,"0")).join("");
  }catch{ return null; }
}

/* Upload straight to the bucket with real byte progress. XHR, not fetch: fetch
   can't report upload progress. Plain request — our session headers are not
   part of what the presigned URL was signed for. */
function putWithProgress(url, headers, file, onPct){
  return new Promise((resolve,reject)=>{
    const xhr=new XMLHttpRequest();
    xhr.open("PUT", url, true);
    const target = new URL(url, location.href);
    if(target.origin === location.origin && target.pathname.startsWith("/api/") && authToken()){
      xhr.setRequestHeader("Authorization", "Bearer " + authToken());
    }
    Object.entries(headers||{}).forEach(([k,v])=>xhr.setRequestHeader(k,v));
    xhr.upload.onprogress=e=>{ if(e.lengthComputable && onPct) onPct(e.loaded/e.total); };
    xhr.onload=()=> (xhr.status>=200 && xhr.status<300)
      ? resolve() : reject(new Error(`upload failed (${xhr.status})`));
    xhr.onerror=()=>reject(new Error("upload failed: network error"));
    xhr.send(file);
  });
}


const signout = document.getElementById("signout");
if(signout && window.MS_AUTH_REQUIRED){
  signout.hidden = false;
  signout.addEventListener("click", async () => {
    await api("/api/auth/media-session", {method: "DELETE"}).catch(() => {});
    sessionStorage.removeItem(AUTH_TOKEN_KEY);
    location.replace(signInUrl());
  });
}
