"use strict";

const $ = selector => document.querySelector(selector);
const viewport = $("#viewport");
const input = $("#message");
const fileInput = $("#file-input");
const svgns = "http://www.w3.org/2000/svg";
const toolNames = {
  "calc":["계산기","calc"], "doc.find":["문서 검색","book"], "web.search":["웹 검색","search"],
  "web.open":["원문 읽기","book"], "wiki.search":["백과 검색","search"], "paper.search":["논문 검색","search"],
  "news.search":["뉴스 검색","search"], "clock.now":["시각 확인","clock"], "note.read":["메모 읽기","book"],
  "note.write":["메모 저장","note"], "note.list":["메모 목록","note"], "task.add":["할 일 추가","note"],
  "task.list":["할 일 목록","note"], "task.done":["할 일 완료","check"], "undo":["되돌리기","history"],
};
const stopText = {tool_error:"도구 오류로 이 단계에서 멈췄어요.",tool_limit:"이번 요청의 도구 호출 한도에 도달했어요.",
                  repeated_call:"같은 도구 호출이 반복되어 멈췄어요."};
const routes = {model:"모델이 선택", explicit_intent:"요청에서 지정", model_required:"모델이 후보 중 선택"};
let sid = sessionStorage.getItem("gyeot-session") || crypto.randomUUID();
let busy = true, epoch = 0, follow = true, frame = 0;
let filename = "", pendingFile, uncertain = null, knownSessions = [], config = null;
sessionStorage.setItem("gyeot-session",sid);

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function icon(name, cls="") {
  const node = document.createElementNS(svgns,"svg");
  node.setAttribute("class","icon " + cls);
  node.setAttribute("aria-hidden","true");
  const use = document.createElementNS(svgns,"use");
  use.setAttribute("href","#i-" + name);
  node.append(use);
  return node;
}
function scrollEnd(force=false) {
  if (force) follow = true;
  if (!follow || frame) return;
  frame = requestAnimationFrame(() => {
    if (follow) viewport.scrollTop = viewport.scrollHeight;
    frame = 0;
  });
}
viewport.addEventListener("scroll",() => { follow = viewport.scrollHeight - viewport.scrollTop - viewport.clientHeight < 72; });
function notice(text="", retry=false) {
  $("#notice").hidden = !text;
  $("#notice span").textContent = text;
  $("#reconnect").hidden = !retry;
}
function busyState(value, status="") {
  busy = value;
  $("#send").disabled = value || !input.value.trim() || !config;
  for (const id of ["#attach","#new-chat","#budget","#history-toggle","#attachment button"]) $(id).disabled = value;
  $("#live-status").textContent = status || (value ? "실행 중" : "준비됨");
}
function visibleFile() {
  return pendingFile === undefined ? filename : (pendingFile?.name || "");
}
function showFile() {
  const name = visibleFile();
  $("#attachment").hidden = !name;
  $("#attachment span").textContent = name;
}
function addTurn(run) {
  $("#welcome").hidden = true;
  const article = el("article","turn");
  const bubble = el("div","bubble",run.message);
  if (run.file) bubble.append(el("small","turn-file",run.file));
  const reply = el("div","reply");
  const lead = el("p","lead");
  const group = el("details","activity");
  group.open = true;
  const head = el("summary","group-head");
  const title = el("span","","작업 시작");
  head.append(icon("activity"),title,icon("chevron","chevron"));
  const timeline = el("div","timeline");
  group.append(head,timeline);
  const answer = el("div","final");
  const meta = el("p","meta");
  reply.append(lead,group,answer,meta);
  article.append(bubble,reply);
  $("#transcript").append(article);
  return {id:run.id, seq:0, lead, title, timeline, answer, meta, reply, parts:new Map(), latest:null, tools:0, ended:false};
}
function foldPrevious(view) {
  if (view.latest && !view.latest.dataset.chosen) view.latest.open = false;
}
function newPart(view, id, kind, title, glyph) {
  foldPrevious(view);
  const box = el("details","part " + kind);
  const head = el("summary",kind==="tool" ? "tool-head" : "part-head");
  head.addEventListener("click",() => { box.dataset.chosen = "true"; });
  const label = el("span","part-label",title);
  head.append(icon(glyph),label);
  box.append(head);
  view.timeline.append(box);
  const part = {box,head,label};
  view.parts.set(id,part);
  view.latest = kind==="snippet" ? box : null;
  return part;
}
function startSnippet(view, e) {
  const p = newPart(view,e.id,"snippet",e.title,"plan");
  p.preview = el("span","preview",e.summary);
  p.body = el("div","snippet-body");
  p.head.append(p.preview,icon("chevron","chevron"));
  const expanded = el("div","snippet-detail");
  expanded.append(el("small","draft-label","66M 모델 초안"),p.body);
  p.box.append(expanded);
  p.box.open = true;
  p.box.classList.add("pending");
  view.title.textContent = e.title + " 생성 중";
}
function startTool(view, e) {
  const [label,glyph] = toolNames[e.name] || [e.name,"activity"];
  const p = newPart(view,e.id,"tool",label,glyph);
  const args = e.arguments || {};
  p.args = args;
  p.route = e.selection;
  p.source = e.arguments_source;
  p.value = el("span","tool-value");
  const arg = Object.values(args)[0];
  p.head.append(el("span","tool-args",arg===undefined?"":String(arg)),p.value,icon("chevron","chevron"));
  p.body = el("div","tool-body");
  p.box.append(p.body);
  p.body.append(el("p","",e.name + " · 실행 중"),el("pre","",JSON.stringify(args,null,2)));
  view.title.textContent = label + " 실행 중";
  return p;
}
function finishTool(view, e) {
  const p = view.parts.get(e.id) || startTool(view,e);
  if (e.invoked) view.tools++;
  const r = e.result || {};
  const short = r.value ?? r.datetime ?? (r.results ? r.results.length+"개" : r.matches ? r.matches.length+"곳" : r.title);
  p.value.textContent = e.ok ? String(short ?? "완료") : e.invoked ? "실패" : "준비 실패";
  p.box.classList.toggle("bad",!e.ok);
  const source = [e.name, routes[p.route], p.source==="observation" ? "이전 결과 사용" : "", e.elapsed_ms+" ms"].filter(Boolean).join(" · ");
  const dl = el("dl","arg-list");
  for (const [label,data] of [["호출 인자",e.arguments],[e.ok?"반환값":"오류",e.ok?e.result:e.error]]) {
    const dd = el("dd");
    dd.append(el("pre","",typeof data==="string" ? data : JSON.stringify(data,null,2)));
    dl.append(el("dt","",label),dd);
  }
  p.body.replaceChildren(el("p","",source),dl);
  view.title.textContent = e.ok ? "도구 결과 확인" : "도구 오류";
}
function setAnswer(node, text) {
  node.replaceChildren();
  const urls = /https?:\/\/[^\s<>"']+/g;
  let from = 0;
  for (const m of text.matchAll(urls)) {
    node.append(document.createTextNode(text.slice(from,m.index)));
    const a = el("a","",m[0]);
    a.href=m[0]; a.target="_blank"; a.rel="noopener noreferrer"; node.append(a);
    from = m.index + m[0].length;
  }
  node.append(document.createTextNode(text.slice(from)));
}
function applyEvent(view, e) {
  if (e.seq <= view.seq) return;
  if (e.seq !== view.seq+1) throw Error("이벤트 순서가 끊겼어요.");
  const p = view.parts.get(e.id);
  switch (e.type) {
    case "status":
      view.title.textContent=e.text;
      if (e.summary) view.lead.textContent=e.summary;
      break;
    case "snippet.start": startSnippet(view,e); break;
    case "snippet.delta":
      p.body.append(document.createTextNode(e.text));
      break;
    case "snippet.end":
      p.box.classList.remove("pending");
      if (!p.body.textContent) p.body.textContent="모델이 문장을 생성하기 전에 종료했어요.";
      break;
    case "tool.start": startTool(view,e); break;
    case "tool.end": finishTool(view,e); break;
    case "answer.delta": view.answer.append(document.createTextNode(e.text)); break;
    case "done":
      view.ended=true;
      foldPrevious(view);
      setAnswer(view.answer,e.answer || "모델의 응답이 비어 있어요.");
      view.title.textContent="작업 과정" + (view.tools ? " · 도구 "+view.tools+"회" : "");
      if (stopText[e.stop]) view.reply.insertBefore(el("p","warning",stopText[e.stop]),view.answer);
      view.meta.textContent=(e.answer_source==="tools"?"도구 결과":"모델 답변")+" · 계획·초안 "+e.usage.thinking_tokens+"토큰";
      break;
    case "error":
      view.ended=true;
      view.title.textContent="작업 중단";
      for (const part of view.parts.values()) part.box.classList.remove("pending");
      view.reply.append(el("p","warning",e.message));
      break;
  }
  view.seq=e.seq;
}

async function jsonRequest(path, options) {
  const response=await fetch(path,options);
  const data=await response.json();
  if (!response.ok) {
    const error=Error(data.error || "요청을 처리할 수 없어요.");
    error.status=response.status;
    throw error;
  }
  return data;
}
async function readEvents(view, sidAtStart, generation) {
  let failures=0;
  while (!view.ended && generation===epoch) {
    try {
      const params=new URLSearchParams({session:sidAtStart,id:view.id,after:String(view.seq)});
      const res=await fetch("/api/events?"+params);
      if (!res.ok) throw Error((await res.json()).error);
      const reader=res.body.getReader(), decoder=new TextDecoder();
      let buffer="";
      while (!view.ended && generation===epoch) {
        const {done,value}=await reader.read();
        if (done) break;
        buffer+=decoder.decode(value,{stream:true});
        let end;
        while ((end=buffer.indexOf("\n"))>=0) {
          const line=buffer.slice(0,end); buffer=buffer.slice(end+1);
          if (line.trim()) applyEvent(view,JSON.parse(line));
        }
        scrollEnd();
      }
      if (view.ended || generation!==epoch) { await reader.cancel(); return; }
      throw Error("실행과의 연결이 끊겼어요.");
    } catch (err) {
      if (++failures>2 || generation!==epoch) throw err;
      $("#live-status").textContent="다시 연결 중";
      await new Promise(resolve=>setTimeout(resolve,350*failures));
    }
  }
}
function renderHistory() {
  const list=$("#history-list"); list.replaceChildren();
  if (!knownSessions.length) list.append(el("p","empty-history","아직 진행한 대화가 없어요."));
  for (const row of knownSessions) {
    const b=el("button","history-item");
    if (row.id===sid) b.setAttribute("aria-current","true");
    b.append(icon("history"),el("span","",row.title));
    b.addEventListener("click",()=>loadSession(row.id));
    list.append(b);
  }
}
function menu(open) {
  $("#history").hidden=!open;
  $("#history-toggle").setAttribute("aria-expanded",String(open));
  if (open) renderHistory();
}
function configure(value) {
  config=value;
  $("#runtime").textContent=(value.model_name || "G0")+" 66M · "+value.device.toUpperCase()+" · 문맥 "+value.context.toLocaleString("ko-KR");
  const select=$("#budget");
  const chosen=Number(sessionStorage.getItem("gyeot-budget") ?? value.thinking);
  const current=Number.isInteger(chosen) && chosen>=0 && chosen<value.context ? chosen : value.thinking;
  if (![...select.options].some(o=>Number(o.value)===current)) select.add(new Option("계획 "+current+"토큰",String(current)));
  for (const o of select.options) o.disabled=Number(o.value)>=value.context;
  select.value=String(current);
}
async function loadSession(id) {
  const generation=++epoch;
  sid=id; sessionStorage.setItem("gyeot-session",sid);
  uncertain=null; menu(false); busyState(true,"대화 불러오는 중"); notice();
  try {
    const state=await jsonRequest("/api/state?session="+encodeURIComponent(id));
    if (generation!==epoch) return;
    configure(state.config); knownSessions=state.sessions;
    filename=state.filename; pendingFile=undefined; showFile();
    $("#transcript").replaceChildren(); $("#welcome").hidden=!!state.runs.length;
    let running;
    for (const run of state.runs) {
      const view=addTurn(run);
      for (const event of run.events) applyEvent(view,event);
      if (!run.finished) running=view;
    }
    scrollEnd(true);
    if (running) await readEvents(running,id,generation);
    if (generation===epoch) busyState(false);
  } catch(err) {
    if (generation===epoch) { busyState(false,"연결 확인"); notice(err.message,true); }
  }
}
function resizeInput() {
  input.style.height="auto";
  input.style.height=Math.min(input.scrollHeight,145)+"px";
  $("#send").disabled=busy || !config || !input.value.trim();
}
async function submit(event) {
  event.preventDefault();
  if (busy || !config || !input.value.trim()) return;
  const message=input.value.trim(), thinking=Number($("#budget").value);
  const payload=uncertain && uncertain.message===message && uncertain.thinking===thinking && uncertain.file===pendingFile ?
    uncertain : {session:sid,id:crypto.randomUUID(),message,thinking,...(pendingFile!==undefined?{file:pendingFile}:{})};
  const generation=epoch;
  busyState(true); notice(); menu(false);
  try {
    uncertain=payload;
    await jsonRequest("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
    uncertain=null;
    filename=visibleFile(); pendingFile=undefined; showFile();
    if (!knownSessions.some(s=>s.id===sid)) knownSessions.unshift({id:sid,title:message.slice(0,60)});
    const view=addTurn({id:payload.id,message,file:filename});
    if (input.value.trim()===message) input.value="";
    resizeInput(); scrollEnd(true);
    await readEvents(view,sid,generation);
    if (generation===epoch) busyState(false);
  } catch(err) {
    if (err.status) uncertain=null;
    if (generation===epoch) { busyState(false,"실행 상태 확인"); notice(err.message,!err.status); }
  }
}

$("#composer").addEventListener("submit",submit);
input.addEventListener("input",resizeInput);
input.addEventListener("keydown",e=>{
  if (e.key==="Enter" && !e.shiftKey && !e.isComposing && e.keyCode!==229) {
    e.preventDefault();
    if (!busy) $("#composer").requestSubmit();
  }
});
$("#budget").addEventListener("change",()=>sessionStorage.setItem("gyeot-budget",$("#budget").value));
$("#history-toggle").addEventListener("click",()=>menu($("#history").hidden));
document.addEventListener("click",e=>{ if (!e.target.closest(".menu-wrap")) menu(false); });
document.addEventListener("keydown",e=>{ if (e.key==="Escape") menu(false); });
$("#new-chat").addEventListener("click",()=>{ input.value=""; resizeInput(); loadSession(crypto.randomUUID()); input.focus(); });
$("#reconnect").addEventListener("click",()=>loadSession(sid));
$(".examples").addEventListener("click",e=>{
  const button=e.target.closest("[data-prompt]");
  if (button) { input.value=button.dataset.prompt; resizeInput(); input.focus(); }
});
$("#attach").addEventListener("click",()=>fileInput.click());
fileInput.addEventListener("change",async()=>{
  const file=fileInput.files[0]; fileInput.value="";
  if (!file) return;
  const generation=epoch;
  try {
    if (file.size>2*1024*1024) throw Error("2 MiB 이하의 파일을 선택해 주세요.");
    const text=new TextDecoder("utf-8",{fatal:true}).decode(await file.arrayBuffer());
    if (generation!==epoch || busy) return;
    pendingFile={name:file.name,text}; showFile(); notice(); input.focus();
  } catch(err) { notice(err instanceof TypeError?"UTF-8 텍스트 파일을 선택해 주세요.":err.message); }
});
$("#attachment button").addEventListener("click",()=>{ pendingFile=null; showFile(); input.focus(); });
loadSession(sid);
