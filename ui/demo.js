/* /demo — the open door: search the shared sample corpus.
 *
 * Read-only and stateless by design: no sessions, no uploads, nothing saved.
 * Anonymous callers are the default tenant, which OWNS the samples, so no
 * sign-in is needed to search them.
 *
 * The page is one screen: the video on the right of the hero, the ask box on
 * the left, and everything the server does to answer laid out as a trace of
 * pills. There is deliberately no recent-questions strip — one answer is on
 * screen at a time and asking again replaces it.
 */
let CITES=[], SAMPLE_IDS=[], SAMPLE_NAME="the video";

/* YouTube titles carry a channel/chapter tail after a pipe or dash that adds
   nothing here, and a 60-character headline in Fraunces 5xl is a wall. Trim to
   the first clause and cut on a word boundary. */
function shortName(t){
  let s=String(t||"").split(/\s+[|·—]\s+/)[0].replace(/\s*[-–]\s*YouTube$/i,"").trim();
  if(s.length>44) s=s.slice(0,44).replace(/\s+\S*$/,"")+"…";
  return s || String(t||"the video");
}

function writeTitle(name){
  $("#heroVideoName").textContent=`“${name}”`;
}

wireModal();
wireNav();   // top-right → the workspace

/* ---------- which model is answering ---------- */
(async function loadConfig(){
  try{
    const c=await apiJSON("/api/config"); const b=$("#llmBadge");
    if(c.llm_configured){
      b.textContent="LLM: "+(c.llm_model||c.llm_provider);
      b.className="ml-auto text-xs px-3 py-1 rounded-full border border-[#cfe8d6] text-[#1f7a43]";
    } else {
      b.textContent="No LLM, moments only";
      b.className="ml-auto text-xs px-3 py-1 rounded-full border border-[#e7c46a] text-[#8a6d1a] bg-[#fbf2d8]";
    }
  }catch{ $("#llmBadge").textContent="API offline"; }
})();

/* ---------- the video in the hero ----------
   The headline, the frame and the caption under it ARE the sample corpus — read
   from /api/videos. */
const ytOf = v => (v && v.id || "").startsWith("yt_") ? v.id.slice(3) : null;

/* Nothing to play until /api/videos names the sample, so the still starts inert
   and the badge only appears once there is a video behind it. */
function noPlayback(){
  $("#heroPlay").disabled=true;
  $("#heroPlayBadge").classList.add("hidden");
}
noPlayback();

/* Who made it and where it lives, said plainly and linked. We index public
   video, we don't host or own it: the creator gets their name (linked to their
   channel) and the original video is one click away. `author` comes from the
   curated corpus in src/samples.py — YouTube's own title replaces ours at
   ingest, so it's the only place the channel survives. */
const LINK="text-ink font-600 hover:text-coral2 underline decoration-line hover:decoration-coral";
function renderSource(v){
  const p=$("#heroSource");
  if(!v.url && !v.author){ p.classList.add("hidden"); return; }
  const video = v.url
    ? `<a href="${esc(v.url)}" target="_blank" rel="noopener" class="${LINK}"
         title="Open the original video">${v.source==="youtube"?"YouTube":esc(shortUrl(v.url))} ↗</a>`
    : "";
  const who = v.author
    ? (v.author_url
        ? `<a href="${esc(v.author_url)}" target="_blank" rel="noopener" class="${LINK}"
             title="${esc(v.author)} on YouTube">${esc(v.author)} ↗</a>`
        : `<span class="text-ink font-600">${esc(v.author)}</span>`)
    : "";
  // One line, no disclaimer tail: the footer strip already says nothing here is
  // saved, and a second line of small print just orphaned a word.
  p.innerHTML = who
    ? `Video by ${who}${video ? ` on ${video}` : ""}`
    : `Sourced from ${video}`;
  p.classList.remove("hidden");
}

(async function loadSample(){
  const img=$("#heroThumb"), name=$("#heroName"), sub=$("#heroSub");

  // Only the request itself may claim the API didn't answer. Wrapping the whole
  // function in one catch meant ANY later slip — a helper missing from a cached
  // common.js — printed "The API didn't answer" over a hero that had already
  // loaded fine. An error message that names the wrong culprit is worse than none.
  let videos;
  try{
    ({videos}=await apiJSON("/api/videos"));
  }catch(e){
    writeTitle("the sample");
    name.textContent="Couldn't load the sample";
    sub.textContent="The API didn't answer.";
    return;
  }

  const all = videos || [];
  const indexed = all.filter(v => v.status === "indexed");
  const v = indexed.find(v => v.is_sample) || indexed[0] || all.find(v => v.is_sample);
  if (!v) {
    writeTitle("the sample");
    name.textContent = "No indexed video yet";
    sub.textContent = "Upload a video in the workspace or enable sample seeding.";
    return;
  }

  const yid=ytOf(v);
  SAMPLE_NAME=shortName(v.title||v.id);
  writeTitle(SAMPLE_NAME);
  if(v.thumbnail || yid){
    img.src=yid ? `https://img.youtube.com/vi/${encodeURIComponent(yid)}/hqdefault.jpg` : v.thumbnail;
    img.alt=v.title||v.id;
  }
  const status=statusBadge(v);
  name.textContent=v.title||v.id;
  sub.textContent=status.label;
  renderSource(v);
  const moment=wholeVideo(v), play=$("#heroPlay");
  if(yid || moment.media_url){
    play.disabled=false;
    play.setAttribute("aria-label",`Play “${v.title||v.id}” from the start`);
    $("#heroPlayBadge").classList.remove("hidden");
    play.onclick=()=>openMoment([moment], 0);
  }else{
    sub.textContent+=" · Playback unavailable";
  }
  if(v.status==="indexed"){
    SAMPLE_IDS=[v.id];
    $("#go").disabled=false;
    renderExamples(v.example_questions?.length ? v.example_questions
      : ["What is this video about?", "What scenes are in this video?"]);
  }
})();

/* ---------- ask ---------- */
const qEl=$("#q");
function autogrow(){ qEl.style.height="auto"; qEl.style.height=Math.min(qEl.scrollHeight,260)+"px"; }
qEl.addEventListener("input",autogrow);
qEl.addEventListener("keydown",e=>{ if(e.key==="Enter"&&!e.shiftKey){ e.preventDefault(); ask(); }});
document.addEventListener("keydown",e=>{
  const tag=(document.activeElement||{}).tagName||"";
  if(e.key==="/" && $("#modal").classList.contains("hidden") && document.activeElement!==qEl && !/^(INPUT|TEXTAREA)$/.test(tag)){
    e.preventDefault(); qEl.focus();
  }
});
$("#go").onclick=ask;
autogrow();

/* ---------- the research trace ----------
   The five stages the server actually reports, in the order it reports them.
   All five are drawn up front and dimmed, so the pipeline is legible BEFORE
   you ask — the pills are a diagram first and a progress bar second. */
const TRACE=[
  {id:"embedding", label:"Reading your question"},
  {id:"searching", label:"Searching screen + speech"},
  {id:"ranking",   label:"Ranking the moments"},
  {id:"parts",     label:"Searching each part"},
  {id:"reading",   label:"Opening those moments"},
  {id:"answering", label:"Writing the answer"},
];
const TRACE_BLURB={
  embedding: "Your question is embedded into the same space as the video's frames.",
  searching: "Two branches run at once: CLIP over the frames, and the transcript.",
  ranking:   "Ranked by RRF, merged into moments by timestamp, then re-judged by a cross-encoder.",
  parts:     "A multi-part question is split and every part is searched in parallel. Single-part questions skip this.",
  reading:   "The winning frames, their transcript excerpts and the speech around them are pulled for the model.",
  answering: "A vision model writes the answer from those moments, and cites them.",
};
let STAGE_INFO={};

function resetTrace(){
  STAGE_INFO={};
  $("#trace").innerHTML=TRACE.map(m=>
    `<span class="trace-pill" data-id="${m.id}"><span>${esc(m.label)}</span></span>`).join("");
  $$("#trace .trace-pill").forEach(el=>el.onclick=openTraceDetail);
  if(!$("#trace-detail").classList.contains("hidden")) renderTraceDetail();
}
function trace(stage, status, detail, ms){
  const el=$(`#trace .trace-pill[data-id="${stage}"]`);
  if(el){ el.classList.remove("run","done"); el.classList.add(status==="running"?"run":"done"); }
  const cur=STAGE_INFO[stage]||{};
  STAGE_INFO[stage]={status, detail:detail||cur.detail, ms:(ms!=null?ms:cur.ms)};
  if(!$("#trace-detail").classList.contains("hidden")) renderTraceDetail();
}
/* Everything that finished stays "done" — a stage the server never reached
   keeps its dim default, which is the honest reading of "didn't happen". */
function traceDone(){
  $$("#trace .trace-pill.run").forEach(el=>{ el.classList.remove("run"); el.classList.add("done"); });
  Object.keys(STAGE_INFO).forEach(k=>{ if(STAGE_INFO[k].status==="running") STAGE_INFO[k].status="done"; });
  if(!$("#trace-detail").classList.contains("hidden")) renderTraceDetail();
}
function renderTraceDetail(){
  const fmtMs=ms=>ms==null?"":(ms>=1000?(ms/1000).toFixed(1)+"s":Math.round(ms)+"ms");
  const rows=TRACE.filter(m=>STAGE_INFO[m.id]);
  $("#trace-detail").innerHTML = rows.length ? rows.map(m=>{
    const info=STAGE_INFO[m.id];
    return `<div>
      <div class="flex items-center gap-2 mb-1">
        <span class="w-1.5 h-1.5 rounded-full ${info.status==="done"?"bg-[#1f7a43]":"bg-coral"}"></span>
        <span class="text-[13px] font-semibold">${esc(m.label)}</span>
        ${info.ms!=null?`<span class="text-[11px] text-muted ml-auto tabular-nums">${fmtMs(info.ms)}</span>`:""}
      </div>
      <div class="pl-3.5 text-[13px] text-muted">${esc(info.detail||TRACE_BLURB[m.id]||"")}</div>
    </div>`;
  }).join("") : `<span class="text-muted text-[13px]">No details yet.</span>`;
}
function openTraceDetail(){
  $("#trace-detail").classList.remove("hidden");
  $("#trace-chev").textContent="Hide details ▾";
  renderTraceDetail();
}
$("#trace-toggle").onclick=()=>{
  const hidden=$("#trace-detail").classList.toggle("hidden");
  $("#trace-chev").textContent = hidden ? "Show details ▸" : "Hide details ▾";
  if(!hidden) renderTraceDetail();
};

/* Ask over SSE so the trace is live. fetch + a stream reader rather than
   EventSource, because the question travels in a POST body. Falls back to plain
   /api/ask if streaming is unavailable — the answer matters more than the
   progress display, which must never be what breaks asking. */
async function askStreaming(q, signal){
  const body=JSON.stringify({question:q, video_ids:SAMPLE_IDS});
  let r=null;
  try{
    r=await api("/api/ask_stream",{method:"POST",
      headers:{"Content-Type":"application/json"}, body, signal});
  }catch(e){ if(e.name==="AbortError") throw e; r=null; }
  if(!r || !r.ok || !r.body){
    return apiJSON("/api/ask",{method:"POST",
      headers:{"Content-Type":"application/json"}, body, signal});
  }
  const reader=r.body.getReader(), dec=new TextDecoder();
  let buf="", started=0, last=null, out=null, err=null;
  for(;;){
    const {value,done}=await reader.read();
    if(done) break;
    buf+=dec.decode(value,{stream:true});
    const frames=buf.split("\n\n"); buf=frames.pop();
    for(const f of frames){
      const line=f.split("\n").find(l=>l.startsWith("data:"));
      if(!line) continue;
      let ev; try{ ev=JSON.parse(line.slice(5).trim()); }catch{ continue; }
      if(ev.type==="stage"){
        const now=performance.now();
        // The elapsed time belongs to the stage that just ENDED — the server
        // reports a stage as it begins, so its duration isn't known until the
        // next one arrives.
        if(last) trace(last,"done",null,now-started);
        started=now; last=ev.stage;
        trace(ev.stage,"running",ev.detail||"");
      }else if(ev.type==="done"){
        if(last) trace(last,"done",null,performance.now()-started);
        out=ev.result;
      }else if(ev.type==="error"){ err=ev.detail||"The server couldn't answer that."; }
    }
  }
  if(err) throw new Error(err);
  if(!out) throw new Error("The answer stream ended before an answer arrived.");
  return out;
}

let _ctl=null;
async function ask(){
  const q=qEl.value.trim(); if(!q || !SAMPLE_IDS.length) return;
  if(_ctl) _ctl.abort();
  const ctl=_ctl=new AbortController();
  $("#results").classList.remove("hidden");
  $("#trace-widget").classList.remove("hidden");
  resetTrace();
  $("#article").innerHTML=`<div class="space-y-4">
    <div class="shimmer h-9 w-3/4 rounded-lg"></div>
    <div class="shimmer h-5 w-full rounded"></div>
    <div class="shimmer h-5 w-5/6 rounded"></div></div>`;
  $("#sources-wrap").classList.remove("hidden");
  $("#sources").innerHTML=`<div class="grid sm:grid-cols-2 lg:grid-cols-3 gap-4">${skeletons(3)}</div>`;
  $("#go").disabled=true; $("#go").textContent="Thinking…"; $("#go").classList.add("busy");
  $("#results").scrollIntoView({behavior: REDUCED?"auto":"smooth", block:"start"});
  try{
    const r=await askStreaming(q, ctl.signal);
    traceDone();
    CITES=r.citations||[];
    let html="";
    if(r.answer) html+=`<div class="prose-body fade-in">${renderMarkdown(r.answer)}</div>`;
    if(r.parts && r.parts.length>1 && typeof partsLine==="function") html+=partsLine(r.parts);
    if(r.note) html+=`<p class="text-xs text-muted mt-3">${esc(r.note)}</p>`;
    if(!r.answer && !CITES.length) html=`<p class="text-muted">No matching moment in ${esc(SAMPLE_NAME)}. Try another question.</p>`;
    $("#article").innerHTML=html;
    if(CITES.length){
      $("#sources-wrap").classList.remove("hidden");
      $("#sources").innerHTML=momentGroups(CITES,r.answer,"sm:grid-cols-2 lg:grid-cols-3 gap-4");
      $$("#sources .source").forEach(el=>el.onclick=()=>openMoment(CITES,+el.dataset.n));
    } else {
      $("#sources-wrap").classList.add("hidden"); $("#sources").innerHTML="";
    }
  }catch(e){
    if(e.name==="AbortError") return;
    traceDone();
    $("#article").innerHTML=`<p class="text-coral2">Error: ${esc(e.message)}</p>`;
    $("#sources-wrap").classList.add("hidden"); $("#sources").innerHTML="";
  }finally{
    if(_ctl===ctl){ $("#go").disabled=false; $("#go").textContent="Ask →"; $("#go").classList.remove("busy"); }
  }
}
function skeletons(n){
  return Array.from({length:n},()=>`
    <div class="bg-card border border-line rounded-2xl overflow-hidden">
      <div class="shimmer aspect-video"></div>
      <div class="p-3 space-y-2"><div class="shimmer h-3 w-1/3 rounded"></div><div class="shimmer h-3 w-4/5 rounded"></div></div>
    </div>`).join("");
}
/* [n] pills in the answer open their moment */
$("#article").addEventListener("click",e=>{
  const c=e.target.closest(".cite"); if(c) openMoment(CITES,+c.dataset.n);
});

function renderExamples(questions){
  const examples=$("#examples");
  examples.replaceChildren(...questions.map(question=>{
    const button=document.createElement("button");
    button.type="button";
    button.className="chip";
    button.textContent=question;
    button.onclick=()=>{ qEl.value=question; autogrow(); ask(); };
    return button;
  }));
}
