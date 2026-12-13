const byId = (id) => document.getElementById(id);
const ui = {
  shell: byId("shell"),
  menu: byId("open-sidebar"),
  backdrop: byId("sidebar-backdrop"),
  heading: byId("chat-heading"),
  history: byId("chat-list"),
  emptyHistory: byId("history-empty"),
  workspace: byId("workspace"),
  welcome: byId("welcome"),
  suggestions: byId("suggestions"),
  transcript: byId("transcript"),
  messages: byId("messages"),
  form: byId("composer"),
  question: byId("question"),
  type: byId("question-type"),
  upload: byId("file-input"),
  attachments: byId("attachments"),
  send: byId("send"),
  note: byId("composer-note"),
  connection: byId("connection"),
  connectionText: byId("connection-text"),
  model: byId("model-label"),
  sourceCount: byId("source-count"),
};

const examples = {
  compare: { text: "TCP và UDP khác nhau như thế nào theo giáo trình?", type: "chat" },
  choice: { text: "Chuẩn mạng nào sử dụng cáp xoắn cặp?\nA. 10BASE-T\nB. 10BASE2\nC. 10BASE5\nD. Token Ring", type: "single" },
  image: { text: "Trả lời câu hỏi trong ảnh.\nA. 0,9 µs\nB. 90 µs\nC. 18 µs\nD. 9 µs", type: "calc" },
};

const state = {
  chats: [],
  activeId: null,
  attachments: [],
  attachmentLoads: 0,
  pendingId: null,
  composerVersion: 0,
};

const storage = new Promise((resolve, reject) => {
  const request = indexedDB.open("ai4i-chat-history", 1);
  request.onupgradeneeded = () => request.result.createObjectStore("chats", { keyPath: "id" });
  request.onsuccess = () => resolve(request.result);
  request.onerror = () => reject(request.error);
});

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.classList.add("icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function iconButton(name, label) {
  const button = element("button", "icon-button");
  button.type = "button";
  button.title = label;
  button.setAttribute("aria-label", label);
  button.append(icon(name));
  return button;
}

function note(text = "") {
  ui.note.textContent = text;
  ui.note.hidden = !text;
}

async function loadHistory() {
  const database = await storage;
  state.chats = await new Promise((resolve, reject) => {
    const request = database.transaction("chats").objectStore("chats").getAll();
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  state.chats.sort((a, b) => b.updatedAt - a.updatedAt);
  state.activeId = state.chats[0]?.id ?? null;
}

async function saveChat(chat) {
  try {
    const database = await storage;
    await new Promise((resolve, reject) => {
      const transaction = database.transaction("chats", "readwrite");
      transaction.objectStore("chats").put(chat);
      transaction.oncomplete = resolve;
      transaction.onabort = () => reject(transaction.error);
    });
  } catch {
    note("Trình duyệt chưa lưu được lịch sử. Cuộc trò chuyện vẫn mở trong phiên này.");
  }
}

function activeChat() {
  return state.chats.find((chat) => chat.id === state.activeId);
}

function renderHistory() {
  state.chats.sort((a, b) => b.updatedAt - a.updatedAt);
  ui.history.replaceChildren();
  ui.emptyHistory.hidden = state.chats.length > 0;
  for (const chat of state.chats) {
    const entry = element("button", "chat-item");
    entry.type = "button";
    entry.title = chat.title;
    if (chat.id === state.activeId) entry.setAttribute("aria-current", "page");
    entry.append(icon("chat"), element("span", "", chat.title));
    entry.addEventListener("click", () => selectChat(chat.id));
    ui.history.append(entry);
  }
}

function appendInline(parent, text) {
  let offset = 0;
  for (const match of text.matchAll(/\*\*([^*]+)\*\*|\x60([^\x60\n]+)\x60/g)) {
    parent.append(text.slice(offset, match.index));
    parent.append(element(match[1] ? "strong" : "code", "", match[1] || match[2]));
    offset = match.index + match[0].length;
  }
  parent.append(text.slice(offset));
}

function renderReplyText(text) {
  const body = element("div", "message-text");
  for (const block of text.trim().split(/\n\s*\n/)) {
    const lines = block.split("\n");
    if (lines.length > 1 && lines.every((line) => /^\s*[-*]\s/.test(line))) {
      const list = element("ul");
      for (const line of lines) {
        const entry = element("li");
        appendInline(entry, line.replace(/^\s*[-*]\s+/, ""));
        list.append(entry);
      }
      body.append(list);
    } else {
      const paragraph = element("p");
      appendInline(paragraph, block.replace(/^#{1,4}\s+/gm, ""));
      body.append(paragraph);
    }
  }
  return body;
}

function renderSources(sources) {
  const details = element("details", "source-list");
  const pages = [...new Set(sources.map((item) => item.page ? "Trang " + item.page : item.chunk_id))];
  const summary = element("summary", "", "Nguồn giáo trình · " + pages.length + " trang");
  const list = element("ul");
  for (const page of pages) list.append(element("li", "", page));
  details.append(summary, list);
  return details;
}

function renderPending() {
  const row = element("div", "message assistant");
  const mark = element("span", "assistant-mark");
  mark.append(icon("mark"));
  const line = element("p", "pending");
  line.append(element("span", "pending-dot"), "Đang tra giáo trình…");
  row.append(mark, line);
  return row;
}

function renderMessage(chat, message, index) {
  const row = element("article", "message " + message.role);
  if (message.role === "user") {
    if (message.attachments.length) {
      const previews = element("div", "message-images");
      for (const attachment of message.attachments) {
        const photo = element("img");
        photo.src = attachment.data;
        photo.alt = attachment.name;
        previews.append(photo);
      }
      row.append(previews);
    }
    row.append(element("div", "user-bubble message-text", message.text));
    return row;
  }

  const mark = element("span", "assistant-mark");
  mark.append(icon("mark"));
  const body = element("div", "assistant-body");
  body.append(element("p", "reply-name", "AI4I"), renderReplyText(message.text));
  if (message.explanation) {
    const explanation = element("section", "reply-explanation");
    explanation.append(element("h3", "", "Giải thích"), renderReplyText(message.explanation));
    body.append(explanation);
  }
  if (message.lowConf) body.append(element("p", "reply-note", "Ảnh khó đọc. Hãy đối chiếu lại nội dung trong ảnh."));
  if (message.sources?.length) body.append(renderSources(message.sources));

  const actions = element("div", "reply-actions");
  if (message.error) {
    const retry = element("button", "retry", "Thử lại");
    retry.type = "button";
    retry.disabled = state.pendingId !== null;
    retry.addEventListener("click", () => {
      if (state.pendingId !== null) return;
      const question = chat.messages[index - 1];
      chat.messages.splice(index, 1);
      ask(chat, question, index);
    });
    actions.append(retry);
  } else {
    const copy = iconButton("copy", "Sao chép câu trả lời");
    copy.addEventListener("click", async () => {
      try {
        const text = message.explanation ? message.text + "\n\nGiải thích\n" + message.explanation : message.text;
        await navigator.clipboard.writeText(text);
        copy.replaceChildren(icon("check"));
        copy.setAttribute("aria-label", "Đã sao chép");
      } catch {
        note("Trình duyệt chưa cho phép sao chép. Bạn có thể chọn văn bản để sao chép.");
      }
    });
    actions.append(copy);
  }
  body.append(actions);
  row.append(mark, body);
  return row;
}

function renderConversation(scrollToEnd = false) {
  const chat = activeChat();
  const empty = !chat?.messages.length;
  ui.workspace.classList.toggle("is-empty", empty);
  ui.welcome.hidden = !empty;
  ui.suggestions.hidden = !empty;
  ui.transcript.hidden = empty;
  ui.heading.textContent = empty ? "Hỏi đáp giáo trình" : chat.title;
  ui.messages.replaceChildren();
  if (empty) return;
  chat.messages.forEach((message, index) => ui.messages.append(renderMessage(chat, message, index)));
  if (state.pendingId === chat.id) ui.messages.append(renderPending());
  if (scrollToEnd) requestAnimationFrame(() => ui.transcript.scrollTo({ top: ui.transcript.scrollHeight }));
}

function updateComposer() {
  ui.question.style.height = "auto";
  ui.question.style.height = Math.min(170, ui.question.scrollHeight) + "px";
  ui.send.disabled = state.pendingId !== null || state.attachmentLoads > 0
    || (!ui.question.value.trim() && !state.attachments.length);
}

function renderAttachments() {
  ui.attachments.hidden = state.attachments.length === 0;
  ui.attachments.replaceChildren();
  for (const attachment of state.attachments) {
    const item = element("div", "attachment");
    const preview = element("img");
    preview.src = attachment.data;
    preview.alt = "";
    const remove = iconButton("close", "Gỡ ảnh " + attachment.name);
    remove.addEventListener("click", () => {
      state.attachments = state.attachments.filter((photo) => photo.id !== attachment.id);
      renderAttachments();
    });
    item.append(preview, element("span", "", attachment.name), remove);
    ui.attachments.append(item);
  }
  updateComposer();
}

function menu(open) {
  ui.shell.classList.toggle("menu-open", open);
  ui.backdrop.hidden = !open;
  ui.menu.setAttribute("aria-expanded", String(open));
}

function clearComposer() {
  state.composerVersion++;
  state.attachments = [];
  state.attachmentLoads = 0;
  ui.question.value = "";
  ui.type.value = "";
  note();
  renderAttachments();
}

function selectChat(id) {
  if (state.activeId !== id || id === null) clearComposer();
  state.activeId = id;
  menu(false);
  renderHistory();
  renderConversation(true);
  ui.question.focus();
}

function fileToAttachment(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve({ id: crypto.randomUUID(), data: reader.result, name: file.name });
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

async function attachFiles(files) {
  const version = state.composerVersion;
  const images = [...files].filter((file) => /^image\/(png|jpeg|webp|bmp)$/.test(file.type));
  if (images.length === 0) {
    note("Chọn ảnh PNG, JPG, WebP hoặc BMP.");
    return;
  }
  state.attachmentLoads++;
  updateComposer();
  const results = await Promise.allSettled(images.map(fileToAttachment));
  if (version !== state.composerVersion) return;
  state.attachmentLoads--;
  for (const result of results) {
    if (result.status === "fulfilled") state.attachments.push(result.value);
  }
  note(results.some((result) => result.status === "rejected") ? "Một ảnh chưa được đọc. Hãy chọn lại ảnh đó." : "");
  renderAttachments();
}

function parseQuestion(text, type) {
  if (type === "chat") return { question: text, type };
  let candidates = [...text.matchAll(/^[ \t]*([A-H])[.)：:][ \t]+(?=\S)/gim)];
  if (candidates.length <= 1) {
    const inline = [...text.matchAll(/(?:^|[\s?;:])([A-H])[.)][ \t]+(?=\S)/g)];
    const seq = [];
    for (const m of inline) {
      const expected = String.fromCharCode(65 + seq.length);
      if (m[1] === expected) seq.push(m);
    }
    if (seq.length >= 2) {
      candidates = seq.map((m) => {
        const leading = m[0].length - m[0].trimStart().length;
        return Object.assign([m[0].slice(leading), m[1]], { index: m.index + leading });
      });
    }
  }
  const options = Object.fromEntries(candidates.map((match, index) => {
    const start = match.index + match[0].length;
    const end = candidates[index + 1]?.index ?? text.length;
    return [match[1].toUpperCase(), text.slice(start, end).trim()];
  }));
  const question = candidates.length ? text.slice(0, candidates[0].index).trim() : text;
  if (Object.keys(options).length > 1) return { question, options, type: type || null };
  return { question: text, type: type || null };
}

async function refreshConnection() {
  try {
    const response = await fetch("/info", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const info = await response.json();
    const isMock = info.backend_mode === "mock";
    const model = info.models?.find((item) => item.role === "llm")?.name.split("/").pop();
    ui.connection.className = "connection is-live";
    ui.connectionText.textContent = isMock ? "Chế độ thử" : "Sẵn sàng";
    ui.model.textContent = isMock ? "Mô hình thử" : model + (info.adapter_loaded ? " · LoRA" : "");
    ui.model.hidden = !model;
    ui.sourceCount.textContent = info.chunks_indexed + " đoạn giáo trình";
  } catch {
    ui.connection.className = "connection is-offline";
    ui.connectionText.textContent = "Mất kết nối";
    ui.model.hidden = true;
  }
}

async function ask(chat, user, replyIndex) {
  state.pendingId = chat.id;
  updateComposer();
  if (chat.id === state.activeId) renderConversation(true);
  const history = chat.messages.slice(0, replyIndex - 1)
    .filter((message) => !message.error)
    .slice(-4)
    .map(({ role, text }) => ({ role, text }));
  const images = user.attachments.map((photo) => ({ role: "question", base64: photo.data }));
  let reply;
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...user.payload, history, images }),
    });
    const result = await response.json().catch(() => ({}));
    if (!response.ok || !result.text) {
      throw new Error(typeof result.detail === "string" ? result.detail : "RAG chưa trả được câu trả lời. Hãy thử lại.");
    }
    reply = {
      role: "assistant",
      text: result.text,
      explanation: result.explanation,
      sources: result.sources,
      lowConf: result.low_conf,
    };
  } catch (error) {
    const message = error instanceof TypeError ? "Mất kết nối với RAG. Kiểm tra máy chủ rồi thử lại." : error.message;
    reply = { role: "assistant", text: message, error: true };
    void refreshConnection();
  }
  chat.messages.splice(replyIndex, 0, reply);
  chat.updatedAt = Date.now();
  state.pendingId = null;
  void saveChat(chat);
  renderHistory();
  renderConversation(chat.id === state.activeId);
  updateComposer();
}

ui.form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = ui.question.value.trim();
  if (state.pendingId !== null || state.attachmentLoads || (!text && !state.attachments.length)) return;
  let chat = activeChat();
  if (!chat) {
    const title = text.split("\n", 1)[0] || "Câu hỏi có ảnh";
    chat = { id: crypto.randomUUID(), title: title.slice(0, 70), messages: [], updatedAt: Date.now() };
    state.chats.push(chat);
    state.activeId = chat.id;
  }
  const user = {
    role: "user",
    text: text || "Đọc và trả lời câu hỏi trong ảnh.",
    payload: parseQuestion(text, ui.type.value),
    attachments: state.attachments,
  };
  chat.messages.push(user);
  chat.updatedAt = Date.now();
  void saveChat(chat);
  clearComposer();
  renderHistory();
  void ask(chat, user, chat.messages.length);
});

ui.question.addEventListener("input", updateComposer);
ui.question.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    ui.form.requestSubmit();
  }
});
ui.question.addEventListener("paste", (event) => {
  if (!event.clipboardData?.files.length) return;
  event.preventDefault();
  void attachFiles(event.clipboardData.files);
});
ui.form.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  ui.form.classList.add("is-dragging");
});
ui.form.addEventListener("dragleave", (event) => {
  if (!ui.form.contains(event.relatedTarget)) ui.form.classList.remove("is-dragging");
});
ui.form.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  ui.form.classList.remove("is-dragging");
  void attachFiles(event.dataTransfer.files);
});
byId("attach").addEventListener("click", () => ui.upload.click());
ui.upload.addEventListener("change", () => {
  void attachFiles(ui.upload.files);
  ui.upload.value = "";
});
byId("new-chat").addEventListener("click", () => selectChat(null));
ui.menu.addEventListener("click", () => menu(!ui.shell.classList.contains("menu-open")));
ui.backdrop.addEventListener("click", () => menu(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && ui.shell.classList.contains("menu-open")) {
    menu(false);
    ui.menu.focus();
  }
});

ui.suggestions.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-sample]");
  if (!button) return;
  const sample = examples[button.dataset.sample];
  clearComposer();
  const version = state.composerVersion;
  ui.question.value = sample.text;
  ui.type.value = sample.type;
  updateComposer();
  ui.question.focus();
  if (button.dataset.sample !== "image") return;

  state.attachmentLoads++;
  updateComposer();
  try {
    const response = await fetch("/ui/de-mau.png");
    if (!response.ok) throw new Error();
    if (version === state.composerVersion) {
      const file = new File([await response.blob()], "Đề mẫu thời gian lan truyền.png", { type: "image/png" });
      if (version === state.composerVersion) await attachFiles([file]);
    }
  } catch {
    if (version === state.composerVersion) note("Chưa tải được ảnh mẫu. Bạn có thể đính kèm ảnh từ máy.");
  } finally {
    if (version === state.composerVersion) {
      state.attachmentLoads--;
      updateComposer();
    }
  }
});

void refreshConnection();
try {
  await loadHistory();
} catch {
  note("Trình duyệt chưa mở được lịch sử. Các cuộc trò chuyện mới sẽ hoạt động trong phiên này.");
}
renderHistory();
renderConversation(true);
updateComposer();
