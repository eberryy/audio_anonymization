"use strict";
const $ = id => document.getElementById(id);
const names = {original:"Original",f3va:"F3-VA",seca:"SECA",f3va_seca:"F3-VA → SECA"};
const colors = {original:"#52667a",f3va:"#168780",seca:"#b77417",f3va_seca:"#7452a0"};
let catalog, results;
const embedded = $("demo-data");
const offline = embedded ? JSON.parse(embedded.textContent) : null;
const exampleURL = file => offline ? offline.audio[file] : "/examples/" + file;
function jsonDownload(id, value) {
  const blob = new Blob([JSON.stringify(value, null, 2)], {type:"application/json"});
  $(id).href = URL.createObjectURL(blob);
}
const escape = value => String(value).replace(/[&<>"']/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
async function request(url,options){const r=await fetch(url,options);const v=await r.json();if(!r.ok)throw Error(v.error||r.statusText);return v;}
function marked(text,edits,replaced){let result="",cursor=0;for(const e of edits){result+=escape(text.slice(cursor,e.start))+"<mark>"+escape(replaced?e.replacement:e.original)+"</mark>";cursor=e.end;}return result+escape(text.slice(cursor));}
function showEdits(element,edits,status){element.innerHTML=edits.length?edits.map(e=>`<span>${escape(e.label)} · ${escape(e.original)} → <strong>${escape(e.replacement)}</strong></span>`).join(""):escape(status||"未执行内容编辑");}
async function waveform(canvas,url){
  try{const b=await(await fetch(url)).arrayBuffer(),v=new DataView(b);let i=12,rate=24000,channels=1,bits=16,data=0,size=0;
  while(i+8<=b.byteLength){let tag=String.fromCharCode(...new Uint8Array(b,i,4)),n=v.getUint32(i+4,true);if(tag==="fmt "){channels=v.getUint16(i+10,true);rate=v.getUint32(i+12,true);bits=v.getUint16(i+22,true);}if(tag==="data"){data=i+8;size=Math.min(n,b.byteLength-data);break;}i+=8+n+(n%2);}
  if(bits!==16||!data)return;const ctx=canvas.getContext("2d"),w=canvas.width=800,h=canvas.height=100,frames=Math.floor(size/2/channels);ctx.strokeStyle="#23828a";ctx.beginPath();
  for(let x=0;x<w;x++){let peak=0;for(let j=Math.floor(x*frames/w);j<Math.floor((x+1)*frames/w);j++)peak=Math.max(peak,Math.abs(v.getInt16(data+j*channels*2,true))/32768);ctx.moveTo(x,h/2-peak*h*.47);ctx.lineTo(x,h/2+peak*h*.47);}ctx.stroke();
  }catch(e){canvas.title="波形预览不可用；音频仍可播放";}
}
function track(url, title) {
  const wrap = document.createElement("div");
  wrap.className = "track";
  wrap.innerHTML = `<button type="button" aria-label="播放 ${escape(title)}">▶</button>
    <div class="scrub"><canvas aria-hidden="true"></canvas><input aria-label="${escape(title)} 播放进度" type="range" min="0" max="1000" value="0"></div>
    <span>0:00.00</span><audio preload="metadata"></audio>`;
  const audio = wrap.querySelector("audio"), btn = wrap.querySelector("button");
  const range = wrap.querySelector("input"), label = wrap.querySelector("span");
  const time = n => {
    const ticks = Math.round(n * 100);
    return Math.floor(ticks / 6000) + ":" + ((ticks % 6000) / 100).toFixed(2).padStart(5, "0");
  };
  const update = () => {
    const length = audio.duration || 0;
    label.textContent = time(audio.currentTime || length);
    range.value = length ? Math.round(1000 * audio.currentTime / length) : 0;
    range.parentElement.style.setProperty("--pos", range.value / 10 + "%");
  };
  range.oninput = () => { if (audio.duration) audio.currentTime = audio.duration * range.value / 1000; };
  btn.onclick = () => {
    if (!audio.paused) return audio.pause();
    audio.play().catch(() => { label.textContent = "出错"; });
  };
  audio.onplay = () => { btn.textContent = "Ⅱ"; btn.setAttribute("aria-label", "暂停 " + title); };
  audio.onpause = () => { btn.textContent = "▶"; btn.setAttribute("aria-label", "播放 " + title); };
  audio.ontimeupdate = audio.onloadedmetadata = update;
  audio.onended = () => { audio.currentTime = 0; update(); };
  audio.onerror = () => { label.textContent = "出错"; };
  audio.src = url;
  waveform(wrap.querySelector("canvas"), url);
  return wrap;
}
function cards(element,conditions,text,edits,urlFor,live=false){
  element.replaceChildren();
  const roles = {original:"原始录音",f3va:"改变音色",seca:"替换实体",f3va_seca:"先改变音色，再替换实体"};
  for(const [key,item] of Object.entries(conditions)){
    const card=document.createElement("article");
    card.className="card prediction";
    card.style.setProperty("--condition",colors[key]);
    const url=urlFor(item.file),edited=["seca","f3va_seca"].includes(key);
    card.innerHTML=`<div class="row-top"><strong>${escape(key==="original"?"Original":names[key])}</strong><a href="${escape(url)}" download="${escape(item.file.split('/').pop())}">下载 WAV ↓</a></div>
      <div class="role">${escape(roles[key])}${live?" · 本次推理":""}</div>
      <p>${text?marked(text,edits,edited):"未提供参考文本"}</p>`;
    card.append(track(url,names[key]));
    if(item.asr) card.insertAdjacentHTML("beforeend",`<p class="muted"><b>Whisper 转写</b>　${escape(item.asr)}</p>`);
    element.append(card);
  }
}
function showSample(){$("sample").hidden=catalog.samples.length<2;const s=catalog.samples[Number($("sample").value)];showEdits($("edit-summary"),s.edits);cards($("sample-cards"),s.conditions,s.text,s.edits,exampleURL);$("sample-info").textContent=`${s.dataset} · ${s.id} · 每段约 ${s.conditions.original.duration_seconds.toFixed(2)} 秒。${s.selection}`;}
function table(rows,columns){return `<table><thead><tr>${columns.map(c=>`<th>${escape(c[1])}</th>`).join("")}</tr></thead><tbody>${rows.map(r=>`<tr>${columns.map(c=>`<td>${typeof r[c[0]]==="number"?r[c[0]].toFixed(c[2]??2):escape(r[c[0]]??"—")}</td>`).join("")}</tr>`).join("")}</tbody></table>`;}
function svg(inner,w=480,h=300){return `<svg role="img" viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg">${inner}</svg>`;}
function renderResults(){const task=$("task").value,privacy=$("privacy").value,data=results["table3_"+task];
  const rows=Object.entries(data).map(([k,v])=>({condition:names[k],...v}));
  const columns=task==="tts"?[["condition","训练语料"],["wer","WER ↓"],["secs","SECS ↑",4],["utmos","UTMOS ↑",4],["a_eer","A-EER ↑"],["c_eer","C-EER ↑"]]:[["condition","训练语料"],["wer_clean","WER clean ↓"],["wer_other","WER other ↓"],["a_eer","A-EER ↑"],["c_eer","C-EER ↑"]];
  $("table3").innerHTML=table(rows,columns);
  const points=Object.entries(data).map(([k,v])=>({k,x:v[task==="tts"?"wer":"wer_clean"],y:v[privacy]}));
  const lo=Math.floor(Math.min(...points.map(p=>p.x))-1),hi=Math.ceil(Math.max(...points.map(p=>p.x))+1),ymax=privacy==="a_eer"?70:40;
  const X=x=>60+(x-lo)/(hi-lo)*350,Y=y=>235-y/ymax*195;let content=`<path d="M60 35V235H425" fill="none" stroke="#8da0ae"/>`;
  for(let n=0;n<=ymax;n+=10)content+=`<line x1="60" x2="425" y1="${Y(n)}" y2="${Y(n)}" stroke="#e1e8ed"/><text x="27" y="${Y(n)+4}">${n}</text>`;
  for(let n=lo;n<=hi;n++)content+=`<text x="${X(n)}" y="255" text-anchor="middle">${n}</text>`;
  content+=`<text x="240" y="282" text-anchor="middle">下游 WER (%) ↓</text><text x="60" y="20">${privacy==="a_eer"?"A-EER":"C-EER"} (%) ↑</text>`;
  for(const p of points)content+=`<circle cx="${X(p.x)}" cy="${Y(p.y)}" r="6" fill="${colors[p.k]}"><title>${escape(names[p.k])}: WER ${p.x}%, EER ${p.y}%</title></circle>`;
  $("tradeoff").innerHTML=svg(content)+`<p class="muted">${points.map(p=>`<span style="color:${colors[p.k]}">● ${escape(names[p.k])}</span>`).join(" · ")}</p>`;
}
function renderStatic(){
  $("table4").innerHTML=table(results.table4,[["dataset","测试子集"],["a_eer","A-EER ↑"],["wer","WER ↓"],["utmos","UTMOS ↑",4],["original_utmos","原音 UTMOS",4]]);
  $("table5").innerHTML=table(results.table5,[["condition","流程"],["wer","WER ↓"],["utmos","UTMOS ↑",3],["c_eer","C-EER ↑"]]);
  const X=n=>180+(n+5)/9*260;let b=`<line x1="${X(0)}" x2="${X(0)}" y1="20" y2="235" stroke="#8da0ae" stroke-dasharray="4 3"/>`;
  results.bootstrap.pairs.forEach((p,i)=>{const y=48+i*49;b+=`<text x="5" y="${y+4}">${escape(p.label)}</text><line x1="${X(p.low)}" x2="${X(p.high)}" y1="${y}" y2="${y}" stroke="#168780" stroke-width="3"/><circle cx="${X(p.delta)}" cy="${y}" r="5" fill="#168780"/><text x="${X(p.delta)}" y="${y-11}" text-anchor="middle">${p.delta.toFixed(2)}</text>`;});
  for(let n=-5;n<=4;n++)b+=`<text x="${X(n)}" y="260" text-anchor="middle">${n}</text>`;b+='<text x="310" y="285" text-anchor="middle">WER 差值（百分点）</text>';$("bootstrap").innerHTML=svg(b);
  const d=results.zipformer_probe,xx=i=>50+i/11*620,yy=v=>220-v*1.8;let z='<path d="M50 25V220H690" fill="none" stroke="#8da0ae"/>';
  for(let n=0;n<=100;n+=20)z+=`<text x="15" y="${yy(n)+4}">${n}</text>`;
  for(const [key,color,label]of [["real_wer","#168780","正常输入"],["zero_wer","#b77417","全零输入"]])z+=`<polyline points="${d[key].map((v,i)=>xx(i)+","+yy(v)).join(" ")}" fill="none" stroke="${color}" stroke-width="3"/><text x="${key==="real_wer"?90:210}" y="20" style="fill:${color}">${label}</text>`;
  d.steps.forEach((n,i)=>{if(i%2===0||i===11)z+=`<text x="${xx(i)}" y="245" text-anchor="middle">${n/1000}k</text>`;});$("diagnostic").innerHTML=svg(z,720,265);
  $("configuration").innerHTML='<dl>'+Object.entries(results.configuration).map(([k,v])=>`<dt>${escape(k)}</dt><dd>${escape(v)}</dd>`).join("")+'</dl>';
  $("limitations").innerHTML=results.limitations.map(t=>`<li>${escape(t)}</li>`).join("");
}
document.querySelectorAll("nav button").forEach(button=>button.addEventListener("click",()=>{document.querySelectorAll("nav button,.page").forEach(e=>e.classList.remove("active"));button.classList.add("active");$(button.dataset.tab).classList.add("active");}));
if (!offline) $("run").addEventListener("click",async()=>{const button=$("run");button.disabled=true;$("error").textContent="";$("live-cards").innerHTML="";$("job-download").innerHTML="";try{
  const file=$("upload").files[0];if(!file)throw Error("请先选择 WAV 文件");if(file.size>12*1024*1024)throw Error("输入超过 12 MiB");
  $("live-edits").textContent="";
  if ($("mode").value!=="f3va" && !$("transcript").value.trim()) {
    throw Error("SECA 需要与录音对应的英文原文。只想改变音色，可将处理方式切换为 F3-VA。");
  }
  $("job-status").textContent="正在提交音频…";
  const audio=await new Promise((ok,fail)=>{const reader=new FileReader();reader.onload=()=>ok(reader.result.split(",")[1]);reader.onerror=fail;reader.readAsDataURL(file);});
  const {id}=await request('/api/infer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({audio,text:$("transcript").value,mode:$("mode").value})});
  let job;do{job=await request('/api/jobs/'+id);$("job-status").textContent=`${job.status} · ${job.stage} · ${Math.round(Date.now()/1000-job.started)} 秒`;if(job.status==='running')await new Promise(r=>setTimeout(r,1500));}while(job.status==='running');
  if(job.status!=='completed'){const a=document.createElement('a');a.href='/jobs/'+id+'/pipeline.log';a.textContent='查看失败阶段日志';$("job-download").append(a);throw Error((job.error||'推理失败')+'\n'+(job.detail||''));}
  const r=job.result;showEdits($("live-edits"),r.edits,r.edit_status);cards($("live-cards"),r.conditions,r.text,r.edits,f=>'/jobs/'+id+'/'+f,true);
  $("job-status").textContent=`已完成实际推理 · ${r.seconds.toFixed(1)} 秒 · ${r.edits.length} 处实体替换。参考文字来自输入与编辑计划，本次未运行 ASR 评分。`;
  $("job-download").innerHTML=`<a href="/jobs/${id}/result.zip" download>下载音频与结果 JSON</a>`;
  }catch(e){$("error").textContent=e.message;$("job-status").textContent='未完成；请检查配置、输入和日志。';}finally{button.disabled=false;}});
async function init() {
  const [c,r] = offline ? [offline.catalog, offline.results] :
    await Promise.all([request('/api/catalog'),request('/api/results')]);
  if (offline) {
    jsonDownload('catalog-download', c);
    jsonDownload('results-download', r);
  }
  catalog=c;results=r;$("sample").innerHTML=c.samples.map((s,i)=>`<option value="${i}">${escape(s.title)}</option>`).join("");$("sample").addEventListener('change',showSample);$("task").addEventListener('change',renderResults);$("privacy").addEventListener('change',renderResults);showSample();renderStatic();renderResults();
}
init().catch(e=>{$("error").textContent=e.message;});
