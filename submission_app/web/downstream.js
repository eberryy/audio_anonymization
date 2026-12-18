"use strict";
(() => {
  const labels = names;
  const variants = Object.keys(labels);
  const samplePath = file => exampleURL("downstream/" + file);
  const signal = document.querySelector(".signal");
  for (let i = 0; i < 88; i++) {
    const bar = document.createElement("i");
    const pulse = (center, spread) => Math.exp(-(((i - center) / spread) ** 2));
    const envelope = pulse(14, 6) * .58 + pulse(37, 11) + pulse(56, 4) * .53 + pulse(69, 9) * .32;
    bar.style.height = (3 + envelope * (65 + 32 * Math.cos(i * 1.6) + 13 * Math.sin(i * .93))) + "%";
    signal.append(bar);
  }
  document.addEventListener("play", event => {
    if (event.target.tagName === "AUDIO")
      document.querySelectorAll("audio").forEach(a => { if (a !== event.target) a.pause(); });
  }, true);
  document.querySelectorAll("nav button").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll("audio").forEach(a => a.pause());
      document.querySelectorAll("nav button").forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
    };
    btn.setAttribute("aria-pressed", String(btn.classList.contains("active")));
  });


  function diff(item) {
    if (!item.score) return escape(item.transcript || "（无识别文本）");
    return item.score.alignment.map(([kind, ref, word]) => {
      if (kind === "ok") return escape(word);
      if (kind === "ins") return `<ins>+${escape(word)}</ins>`;
      if (kind === "del") return `<del>${escape(ref)}</del>`;
      return `<span class="swap"><del>${escape(ref)}</del> <b>${escape(word)}</b></span>`;
    }).join(" ");
  }

  function renderReport(el, r, id) {
    const asr = r.task === "asr";
    const url = file => id ? "/jobs/" + id + "/" + file : samplePath(file);
    el.innerHTML = `<div class="report-head"><h3>${asr ? "四组识别文本" : "四组合成音频"}</h3>
      <span class="badge">${id ? "本次推理 · " + r.device.toUpperCase() + " · " + r.seconds.toFixed(1) + " 秒" : "已保存的模型输出"}</span></div>`;
    if (asr && r.text) el.insertAdjacentHTML("beforeend", `<div class="legend"><span><del>原词</del> <b>替换</b></span><del>漏词</del><ins>+ 插入</ins>
      <label><input type="checkbox" checked> 标出差异</label></div>`);
    for (const name of variants) {
      const row = document.createElement("article"), item = r.conditions[name];
      row.className = "prediction";
      row.style.setProperty("--condition", colors[name]);
      const score = item.score;
      row.innerHTML = `<div class="row-top"><strong>${labels[name]}</strong>
        ${asr ? (score ? `<span>${score.edits} / ${score.words} 词　<b>WER ${score.wer.toFixed(2)}%</b></span>` : "")
              : `<a href="${escape(url(item.file))}" download="${name}.wav">下载 WAV ↓</a>`}</div>`;
      if (asr) {
        const p = document.createElement("p");
        p.innerHTML = diff(item);
        row.append(p);
      } else row.append(track(url(item.file), labels[name]));
      el.append(row);
    }
    const toggle = el.querySelector(".legend input");
    if (toggle) toggle.onchange = () => el.querySelectorAll(".prediction p").forEach((p, i) => {
      const item = r.conditions[variants[i]];
      p.innerHTML = toggle.checked ? diff(item) : escape(item.transcript || "（无识别文本）");
    });
    if (id) el.insertAdjacentHTML("beforeend", `<a class="download-all" href="/jobs/${id}/result.zip" download>下载本次${asr ? "识别结果与逐词对照" : "四段音频与配置"} ↓</a>`);
  }

  function message(el, text, bad = false) {
    el.textContent = text;
    el.classList.toggle("failure", bad);
  }

  async function openTask(task, state) {
    const asr = task === "asr", page = $(task);
    const sample = offline ? offline.downstream[task] : await request("/examples/downstream/" + task + ".json");
    const live = state?.downstream_present;
    const description = asr ? "让四个 Zipformer 识别同一段英语录音。标签表示各模型的训练语料，输入录音保持一致。"
      : "给四个 F5-TTS Small 相同的提示音和目标文本，试听不同训练语料对发音和音色的影响。";
    page.innerHTML = `<div class="heading"><h2>${asr ? "同一句话，四个模型怎么听？" : "同一段文字，四个模型怎么读？"}</h2>
      <span class="spec">${asr ? "Zipformer　·　Beam 4　·　16 kHz" : "F5-TTS Small　·　200k EMA　·　24 kHz"}</span></div>
      <p class="muted">${description}</p>
      <div class="compare-grid">
        <div class="source">
          <div class="row-top"><h3>${asr ? "输入录音" : "提示音"}</h3><button type="button" class="reset">恢复示例</button></div>
          <fieldset>
            <div class="file-label"></div><div class="preview"></div>
            ${live ? `<label class="choose-file">选择本机 WAV<input type="file" accept=".wav,audio/wav"></label>
             <small>PCM16 · 单声道或双声道 · 0.5–30 秒 · 12 MiB 以内</small>` : ""}
            <label>${asr ? "参考文本（可选）" : "提示音原文"}<textarea rows="4" maxlength="600" lang="en" spellcheck="false" placeholder="${asr ? "留空时只识别，不计算 WER" : "填写提示音中说出的英文"}"></textarea></label>
            ${asr ? "" : '<label>合成目标文本<textarea rows="3" maxlength="600" lang="en" spellcheck="false"></textarea></label>'}
            ${live && !asr ? `<label class="duration-control">合成时长
              <select class="duration-scale">
                <option value="1">自动估算</option>
                <option value="1.2">延长 20%</option>
                <option value="1.4">延长 40%</option>
              </select></label>
              <small class="duration-hint"></small>` : ""}
            ${live && state.device === "cuda" ? '<label><input type="checkbox" class="cpu-only"> 仅用 CPU（本次运行，速度较慢）</label>' : ""}
          </fieldset>
          ${live ? `<button class="primary start">运行四组${asr ? "识别" : "合成"} · ${state.device.toUpperCase()}</button>` : ""}
          <p role="status" aria-live="polite" class="muted feedback"></p>
        </div>
        <div class="report"></div>
      </div>
      <details><summary>样本来源与计算方法</summary><p>示例选自 LibriSpeech test-clean，编号 ${sample.input.slice(0,-4)}。© 2014 Vassil Panayotov，<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>。原始 FLAC 转为 WAV，文本添加了大小写与标点。这里展示单条样本，完整测试集结果见「结果与分析」。</p>
      <p>${asr ? "按英文词对齐，统一大写，忽略标点并保留词内撇号。WER 为替换、删除、插入次数之和除以参考词数。实时识别用 TorchAudio 计算 80 维 Fbank，使用单句 modified beam search。" :
        "四个模型分别加载 20 万步的 EMA 权重，统一 seed 2026、32 步 Euler、CFG 2.0。根据提示音时长与文本长度估计合成长度，裁掉提示部分再用 Vocos 输出。请仅使用有权处理的提示音，分享时请标明合成来源。"}</p></details>`;
    const find = s => page.querySelector(s);
    const [text, target] = page.querySelectorAll("textarea");
    const preview = find(".preview"), feedback = find(".feedback"), report = find(".report");
    const upload = find("input[type=file]"), button = find(".start"), reset = find(".reset");
    const fields = find("fieldset"), scale = find(".duration-scale");
    function showEstimate() {
      if (!scale) return;
      const seconds = preview.querySelector("audio")?.duration;
      const length = field => field.value.trim().replace(/\s+/g, " ").length;
      const estimate = seconds * (length(target) + 1) / (length(text) + 1) * Number(scale.value);
      const prefix = estimate && length(text) && length(target) ? `预计输出约 ${estimate.toFixed(1)} 秒。` : "";
      find(".duration-hint").textContent = prefix + "只生成目标句。若句尾没读完，可延长合成时长。";
    }
    preview.addEventListener("loadedmetadata", showEstimate, true);
    const cpuOnly = find(".cpu-only");
    if (cpuOnly) cpuOnly.onchange = () => {
      button.textContent = `运行四组${asr ? "识别" : "合成"} · ${cpuOnly.checked ? "CPU" : "CUDA"}`;
    };
    let file, objectURL;
    const dirty = () => {
      showEstimate();
      report.innerHTML = '<div class="empty">输入已更改，运行后查看四组新结果。</div>';
      message(feedback, "");
    };
    const restore = () => {
      if (objectURL) URL.revokeObjectURL(objectURL);
      file = objectURL = null;
      if (upload) upload.value = "";
      text.value = sample.text;
      if (target) target.value = sample.target;
      if (scale) scale.value = "1";
      find(".file-label").textContent = "LibriSpeech · " + sample.input;
      preview.replaceChildren(track(samplePath(sample.input), "示例录音"));
      showEstimate();
      renderReport(report, sample);
      message(feedback, live ? "当前展示保存的示例。点击运行会重新加载四组权重。" :
        offline ? "离线试听 · 启动本地服务后可处理新输入。" : "当前仅可查看示例。请检查本机配置与 assets/downstream 权重。");
    };
    restore();
    if (!live) {
      reset.hidden = true;
      page.querySelectorAll("textarea").forEach(t => t.readOnly = true);
      return;
    }
    reset.onclick = restore;
    text.oninput = dirty;
    if (target) target.oninput = dirty;
    if (scale) scale.onchange = dirty;
    upload.onchange = () => {
      const next = upload.files[0];
      if (!next) return;
      if (next.size > 12 * 1024 * 1024) {
        upload.value = "";
        return message(feedback, "音频超过 12 MiB，仍保留原输入。", true);
      }
      if (objectURL) URL.revokeObjectURL(objectURL);
      file = next;
      objectURL = URL.createObjectURL(file);
      find(".file-label").textContent = file.name;
      preview.replaceChildren(track(objectURL, "上传的录音"));
      text.value = "";
      dirty();
    };
    button.onclick = async () => {
      if (!asr && (!text.value.trim() || !target.value.trim())) return message(feedback, "请填写提示音原文和合成目标。", true);
      button.disabled = fields.disabled = reset.disabled = true;
      let id;
      try {
        message(feedback, "正在提交录音…");
        const source = file || await (await fetch(samplePath(sample.input))).blob();
        const audio = await new Promise((ok, fail) => {
          const reader = new FileReader();
          reader.onload = () => ok(reader.result.split(",")[1]);
          reader.onerror = () => fail(Error("无法读取音频"));
          reader.readAsDataURL(source);
        });
        const body = JSON.stringify({mode:task, text:text.value, target:target?.value || "", audio,
                                     duration_scale: scale ? Number(scale.value) : undefined,
                                     cpu_only: Boolean(cpuOnly?.checked)});
        ({id} = await request("/api/infer", {method:"POST", headers:{"Content-Type":"application/json"}, body}));
        report.innerHTML = '<div class="empty"><progress max="4"></progress><p>正在加载模型…</p></div>';
        for (;;) {
          const job = await request("/api/jobs/" + id);
          if (job.status === "completed") {
            renderReport(report, job.result, id);
            message(feedback, job.result.attempts?.length > 1 ? "首次运行异常退出，已自动重试并完成四组推理。" : "已完成四组推理，结果可下载。");
            break;
          }
          if (job.status !== "running") throw Error(job.error || "推理失败");
          const retry = job.stage.startsWith("retry:");
          const stage = job.stage.replace(/^retry:/, "");
          const i = variants.indexOf(stage);
          if (i >= 0) {
            find("progress").value = i + .5;
            find(".empty p").textContent = `正在运行 ${labels[stage]}　${i+1} / 4`;
          } else if (retry) {
            find("progress").removeAttribute("value");
            find(".empty p").textContent = "正在重新加载模型…";
          }
          message(feedback, `${retry ? "首次运行异常退出，正在自动重试" : "推理中"} · ${Math.max(0, Math.round(Date.now()/1000-job.started))} 秒`);
          await new Promise(ok => setTimeout(ok, 750));
        }
      } catch (error) {
        message(feedback, error.message, true);
        if (id) report.innerHTML = `<div class="empty">任务未完成。<a href="/jobs/${id}/pipeline.log">查看运行日志</a></div>`;
      } finally {
        button.disabled = fields.disabled = reset.disabled = false;
      }
    };
  }
  (async () => {
    const status = offline ? null : await request("/api/status").catch(() => null);
    await Promise.all(["asr","tts"].map(task => openTask(task, status)));
  })().catch(e => { $("error").textContent = e.message; });
})();
