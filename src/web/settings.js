const byId = (id) => document.getElementById(id);

const ui = {
  connBadge: byId("conn-badge"),
  connText: byId("conn-text"),
  fpRetrieval: byId("fp-retrieval"),
  fpAnswer: byId("fp-answer"),
  toast: byId("toast"),
  readonlyBanner: byId("readonly-banner"),
  presetsGrid: byId("presets-grid"),
  capRetrieval: byId("cap-retrieval"),
  capVision: byId("cap-vision"),
  groupRetrieval: byId("group-retrieval"),
  groupAnswering: byId("group-answering"),
  groupVision: byId("group-vision"),
  groupCache: byId("group-cache"),
  cacheDbPill: byId("cache-db-pill"),
  cacheStatsGrid: byId("cache-stats-grid"),
  prewarmSummary: byId("prewarm-summary"),
  readonlyGrid: byId("readonly-grid"),
  dirtyIndicator: byId("dirty-indicator"),
  btnSave: byId("btn-save"),
  btnDiscard: byId("btn-discard"),
  btnReset: byId("btn-reset"),
  btnPrewarm: byId("btn-prewarm"),
  btnClearCurrent: byId("btn-clear-current"),
  btnClearAll: byId("btn-clear-all"),
  btnExport: byId("btn-export"),
  importFile: byId("import-file"),
};

const state = {
  serverData: null,
  draft: {},
  pollTimer: null,
};

const READONLY_LABELS = {
  backend: "Backend LLM",
  embed_backend: "Backend Embedding",
  dtype: "Kiểu dữ liệu (dtype)",
  max_model_len: "Độ dài ngữ cảnh tối đa",
  gpu_memory_utilization: "Giới hạn VRAM vLLM",
  llm_name: "Mô hình ngôn ngữ chính",
  embed_name: "Mô hình Embedding",
  rerank_name: "Mô hình Reranker",
  vlm_name: "Mô hình thị giác (VLM)",
  state_dir: "Thư mục lưu Cache & Settings",
};

function el(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function showToast(msg, isError = false) {
  if (!msg) {
    ui.toast.hidden = true;
    return;
  }
  ui.toast.textContent = msg;
  ui.toast.className = isError ? "toast is-error" : "toast";
  ui.toast.hidden = false;
}

function isDirty() {
  if (!state.serverData) return false;
  const base = state.serverData.runtime;
  return Object.keys(base).some((k) => state.draft[k] !== base[k]);
}

function updateDirtyUI() {
  const dirty = isDirty();
  const ro = Boolean(state.serverData?.readonly?.settings_readonly);
  ui.dirtyIndicator.textContent = dirty
    ? "Có thay đổi chưa lưu — bấm 'Lưu & Áp dụng ngay' để chuyển cache"
    : "Đã đồng bộ với server";
  ui.dirtyIndicator.className = dirty ? "dirty-indicator is-dirty" : "dirty-indicator";
  ui.btnDiscard.disabled = !dirty;
  ui.btnSave.disabled = ro;
  ui.btnReset.disabled = ro;
}

function impactBadgeText(impact) {
  if (impact === "retrieval") return "Đổi Retrieval Cache";
  if (impact === "answer") return "Đổi Answer Cache";
  return "Áp dụng chung";
}

function renderPresets() {
  const { presets, active_preset: activePreset, readonly } = state.serverData;
  const ro = Boolean(readonly?.settings_readonly);
  ui.presetsGrid.replaceChildren();
  for (const [key, spec] of Object.entries(presets)) {
    const card = el("button", "preset-card" + (activePreset === key ? " is-active" : ""));
    card.type = "button";
    card.disabled = ro;
    card.append(
      el("strong", "", spec.label),
      el("span", "", spec.description),
      el("span", "preset-tag", activePreset === key ? "Đang kích hoạt" : "Bấm để áp dụng ngay")
    );
    card.addEventListener("click", () => applyPreset(key));
    ui.presetsGrid.append(card);
  }
}

function renderCapabilities() {
  const caps = state.serverData.capabilities || {};
  ui.capRetrieval.replaceChildren(
    el("span", "cap-pill " + (caps.embedder_available ? "is-ok" : "is-warn"),
      caps.embedder_available ? "bge-m3: Sẵn sàng" : (caps.embed_weights_present ? "bge-m3: Chưa nạp" : "bge-m3: Chưa có weights")),
    el("span", "cap-pill " + (caps.reranker_available ? "is-ok" : "is-warn"),
      caps.reranker_available ? "Reranker: Sẵn sàng" : (caps.rerank_weights_present ? "Reranker: Chưa nạp" : "Reranker: Chưa có weights")),
    el("span", "cap-pill " + (caps.faiss_loaded ? "is-ok" : "is-warn"),
      caps.faiss_loaded ? "FAISS: Đã nạp" : "FAISS: Chưa nạp")
  );
  ui.capVision.replaceChildren(
    el("span", "cap-pill " + (caps.figure_matcher_available ? "is-ok" : "is-warn"),
      caps.figure_matcher_available ? "FigureMatcher: Sẵn sàng" : "FigureMatcher: Trống"),
    el("span", "cap-pill " + ((caps.vlm_enabled || caps.llm_supports_vision) ? "is-ok" : "is-warn"),
      caps.llm_supports_vision ? "VLM tích hợp" : (caps.vlm_enabled ? "VLM: Đang bật" : "VLM: Đang tắt"))
  );
}

function renderField(key, spec, ro) {
  const isBool = spec.type === "bool";
  const item = el("div", "field-item" + (isBool ? " is-toggle" : ""));
  const meta = el("div", "field-meta");
  const label = el("div", "field-label");
  label.append(document.createTextNode(spec.label), el("span", "impact-tag", impactBadgeText(spec.cache_impact)));
  meta.append(label, el("p", "field-desc", spec.description || ""));

  const control = el("div", "field-control");
  const curVal = state.draft[key];

  if (isBool) {
    const sw = el("label", "switch");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.checked = Boolean(curVal);
    input.disabled = ro;
    input.setAttribute("aria-label", spec.label);
    input.addEventListener("change", () => {
      state.draft[key] = input.checked;
      updateDirtyUI();
    });
    sw.append(input, el("span", "slider"));
    control.append(sw);
  } else if (spec.type === "enum") {
    const sel = document.createElement("select");
    sel.disabled = ro;
    sel.setAttribute("aria-label", spec.label);
    for (const ch of spec.choices || []) {
      const opt = document.createElement("option");
      opt.value = ch;
      opt.textContent = ch;
      sel.append(opt);
    }
    sel.value = String(curVal);
    sel.addEventListener("change", () => {
      state.draft[key] = sel.value;
      updateDirtyUI();
    });
    control.append(sel);
  } else if (spec.type === "int" || spec.type === "float") {
    const input = document.createElement("input");
    input.type = "number";
    input.disabled = ro;
    input.value = String(curVal);
    if (spec.min !== undefined) input.min = String(spec.min);
    if (spec.max !== undefined) input.max = String(spec.max);
    if (spec.step !== undefined) input.step = String(spec.step);
    input.setAttribute("aria-label", spec.label);
    input.addEventListener("input", () => {
      const parsed = spec.type === "int" ? parseInt(input.value, 10) : parseFloat(input.value);
      if (!Number.isNaN(parsed)) {
        state.draft[key] = parsed;
        updateDirtyUI();
      }
    });
    control.append(input);
  } else {
    const input = document.createElement("input");
    input.type = "text";
    input.disabled = ro;
    input.value = String(curVal ?? "");
    input.setAttribute("aria-label", spec.label);
    input.addEventListener("input", () => {
      state.draft[key] = input.value;
      updateDirtyUI();
    });
    control.append(input);
  }

  item.append(meta, control);
  return item;
}

function renderGroups() {
  const { schema, readonly } = state.serverData;
  const ro = Boolean(readonly?.settings_readonly);
  const containers = {
    retrieval: ui.groupRetrieval,
    answering: ui.groupAnswering,
    vision: ui.groupVision,
    cache: ui.groupCache,
  };
  Object.values(containers).forEach((c) => c.replaceChildren());
  for (const [key, spec] of Object.entries(schema)) {
    const target = containers[spec.group];
    if (target) target.append(renderField(key, spec, ro));
  }
}

function renderCacheAndPrewarm(cache, prewarm) {
  ui.cacheDbPill.textContent = cache.persist_enabled
    ? `SQLite: Bật (${cache.db_path || "active"})`
    : "SQLite: RAM-only";
  ui.cacheDbPill.className = "cap-pill " + (cache.persist_enabled ? "is-ok" : "is-warn");

  const L = cache.layers || {};
  const cards = [
    {
      title: "Tầng 1 · Embed Query Cache",
      main: `${L.embed?.ram ?? 0} RAM / ${L.embed?.disk ?? 0} SQLite`,
      sub: `Hits ${L.embed?.hits ?? 0} · Misses ${L.embed?.misses ?? 0} (${Math.round((L.embed?.hit_rate ?? 0) * 100)}%)`,
    },
    {
      title: "Tầng 2 · Retrieval Cache",
      main: `${L.retrieval?.ram_active ?? 0} cấu hình này / ${L.retrieval?.disk ?? 0} tổng SQLite`,
      sub: `Hits ${L.retrieval?.hits ?? 0} · Misses ${L.retrieval?.misses ?? 0} (${Math.round((L.retrieval?.hit_rate ?? 0) * 100)}%)`,
    },
    {
      title: "Tầng 3 · Answer & Chat Cache",
      main: `${L.answer?.ram_active ?? 0} cấu hình này / ${L.answer?.disk ?? 0} tổng SQLite`,
      sub: `Hits ${L.answer?.hits ?? 0} · Misses ${L.answer?.misses ?? 0} (${Math.round((L.answer?.hit_rate ?? 0) * 100)}%)`,
    },
  ];
  ui.cacheStatsGrid.replaceChildren();
  for (const c of cards) {
    const card = el("div", "cache-stat-card");
    card.append(el("h3", "", c.title), el("div", "cache-stat-nums", c.main), el("div", "cache-stat-sub", c.sub));
    ui.cacheStatsGrid.append(card);
  }

  if (prewarm?.running) {
    ui.prewarmSummary.textContent = `Đang chạy (${prewarm.completed}/${prewarm.total}, bỏ qua sẵn có ${prewarm.cached_skipped})…`;
    startPrewarmPoll();
  } else if (prewarm?.error) {
    ui.prewarmSummary.textContent = `Lỗi pre-warm: ${prewarm.error}`;
    stopPrewarmPoll();
  } else if (prewarm?.last_run_at) {
    const dt = new Date(prewarm.last_run_at * 1000).toLocaleTimeString("vi-VN");
    ui.prewarmSummary.textContent = `Hoàn tất ${prewarm.completed}/${prewarm.total} câu (bỏ qua cache sẵn ${prewarm.cached_skipped}) lúc ${dt}`;
    stopPrewarmPoll();
  } else {
    ui.prewarmSummary.textContent = "Chưa chạy trong phiên này";
    stopPrewarmPoll();
  }
  ui.btnPrewarm.disabled = Boolean(prewarm?.running);
}

function renderReadonly() {
  const ro = state.serverData.readonly || {};
  ui.readonlyGrid.replaceChildren();
  for (const [k, label] of Object.entries(READONLY_LABELS)) {
    const box = el("div", "readonly-item");
    box.append(el("span", "", label), el("strong", "", String(ro[k] ?? "-")));
    ui.readonlyGrid.append(box);
  }
  ui.readonlyBanner.hidden = !ro.settings_readonly;
}

function renderAll() {
  const data = state.serverData;
  ui.connBadge.className = "connection is-live";
  ui.connText.textContent = "Đang kết nối";
  ui.fpRetrieval.textContent = data.fingerprints?.retrieval || "-";
  ui.fpAnswer.textContent = data.fingerprints?.answer || "-";
  renderPresets();
  renderCapabilities();
  renderGroups();
  renderCacheAndPrewarm(data.cache, data.prewarm);
  renderReadonly();
  updateDirtyUI();
}

async function fetchSettings() {
  try {
    const res = await fetch("/api/settings", { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.serverData = data;
    state.draft = { ...data.runtime };
    renderAll();
  } catch (err) {
    ui.connBadge.className = "connection is-offline";
    ui.connText.textContent = "Mất kết nối";
    showToast(`Không tải được cấu hình: ${err.message}`, true);
  }
}

async function refreshCacheStats() {
  try {
    const res = await fetch("/api/cache/stats", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    ui.fpRetrieval.textContent = data.fingerprints?.retrieval || "-";
    ui.fpAnswer.textContent = data.fingerprints?.answer || "-";
    renderCacheAndPrewarm(data.cache, data.prewarm);
  } catch {
    // ignore transient poll error
  }
}

function startPrewarmPoll() {
  if (state.pollTimer) return;
  state.pollTimer = setInterval(refreshCacheStats, 1500);
}

function stopPrewarmPoll() {
  if (!state.pollTimer) return;
  clearInterval(state.pollTimer);
  state.pollTimer = null;
}

async function saveValues(payload, successPrefix = "Đã lưu & áp dụng cấu hình.") {
  try {
    const res = await fetch("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    state.serverData = data;
    state.draft = { ...data.runtime };
    renderAll();

    const trans = data.cache_transition || {};
    let note = successPrefix;
    if (trans.retrieval_reused && trans.answer_switched) {
      note += " Giữ nguyên Retrieval Cache, đã chuyển sang ngăn Answer Cache mới.";
    } else if (!trans.retrieval_reused) {
      note += " Đã chuyển sang ngăn Retrieval & Answer Cache mới (giữ nguyên Embed Cache).";
    }
    showToast(note, false);
  } catch (err) {
    showToast(`Lưu thất bại: ${err.message}`, true);
  }
}

async function applyPreset(presetKey) {
  await saveValues({ preset: presetKey, values: {} }, `Đã chuyển sang chế độ ${presetKey}.`);
}

ui.btnSave.addEventListener("click", () => saveValues({ values: state.draft }));

ui.btnDiscard.addEventListener("click", () => {
  if (!state.serverData) return;
  state.draft = { ...state.serverData.runtime };
  renderGroups();
  updateDirtyUI();
  showToast("Đã hoàn tác các thay đổi chưa lưu.");
});

ui.btnReset.addEventListener("click", async () => {
  try {
    const res = await fetch("/api/settings/reset", { method: "POST" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    state.serverData = data;
    state.draft = { ...data.runtime };
    renderAll();
    showToast("Đã khôi phục cấu hình mặc định lúc khởi động.");
  } catch (err) {
    showToast(`Khôi phục thất bại: ${err.message}`, true);
  }
});

async function clearCache(scope) {
  try {
    const res = await fetch("/api/cache/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    await refreshCacheStats();
    showToast(
      scope === "all"
        ? "Đã xóa toàn bộ Cache 3 tầng (RAM + SQLite)."
        : "Đã xóa cache thuộc cấu hình hiện tại (các preset khác vẫn được giữ)."
    );
  } catch (err) {
    showToast(`Xóa cache thất bại: ${err.message}`, true);
  }
}

ui.btnClearCurrent.addEventListener("click", () => clearCache("current"));
ui.btnClearAll.addEventListener("click", () => clearCache("all"));

ui.btnPrewarm.addEventListener("click", async () => {
  try {
    const res = await fetch("/api/cache/prewarm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ blocking: false }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    showToast("Đã kích hoạt làm ấm cache chạy nền.");
    await refreshCacheStats();
  } catch (err) {
    showToast(`Pre-warm thất bại: ${err.message}`, true);
  }
});

ui.btnExport.addEventListener("click", () => {
  if (!state.draft) return;
  const blob = new Blob([JSON.stringify(state.draft, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "ai4i-settings.json";
  a.click();
  URL.revokeObjectURL(url);
});

ui.importFile.addEventListener("change", async () => {
  const file = ui.importFile.files?.[0];
  ui.importFile.value = "";
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Tệp JSON không hợp lệ.");
    }
    const filtered = {};
    const schema = state.serverData?.schema || {};
    for (const [k, v] of Object.entries(parsed)) {
      if (k in schema) filtered[k] = v;
    }
    if (Object.keys(filtered).length === 0) {
      throw new Error("Không tìm thấy tham số cấu hình hợp lệ trong tệp.");
    }
    await saveValues({ values: filtered }, "Đã nhập và áp dụng cấu hình từ tệp JSON.");
  } catch (err) {
    showToast(`Nhập JSON thất bại: ${err.message}`, true);
  }
});

await fetchSettings();
