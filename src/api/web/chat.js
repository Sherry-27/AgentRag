"use strict";

const byId = (id) => document.getElementById(id);
const app = document.querySelector(".app");
const form = byId("composer");
const input = byId("composer-input");
const send = byId("send");
const messages = byId("messages");
const conversation = byId("conversation");
const welcome = byId("welcome");
const suggestions = byId("suggestions");
const sampleAnswer = byId("sample-answer");
const modeLabel = byId("mode");
const menu = byId("menu");
const scrim = byId("scrim");
const chatList = byId("chat-list");
const chatFilter = byId("chat-filter");
const chatOptions = byId("chat-options");
const chatActions = byId("chat-actions");
const stopAnswer = byId("stop-answer");
const token = byId("token");
const library = byId("library");
const libraryStatus = byId("library-status");
const pdfInput = byId("pdf-input");
const older = byId("older");
const windowSize = 80;
let visibleMessages = windowSize;
let personal = [];
let catalog = [];
let scope = "sample";
let storageFailed = false;
let chatMutation = false;
let showArchive = false;
let researchKey = "";
let researchDocuments = [];
const researchSession = "agentrag-research-session";

const chats = [];
let activeChat = makeChat();
let mode;
let pending;

function makeChat() {
  return { id: crypto.randomUUID(), messages: [], updated: Date.now() };
}

function setDrawer(open, returnFocus = false) {
  app.classList.toggle("drawer-open", open);
  menu.setAttribute("aria-expanded", String(open));
  scrim.hidden = !open;
  if (open) byId("new-chat").focus();
  if (returnFocus && menu.getClientRects().length) menu.focus();
}

function updateSend() {
  send.disabled = Boolean(pending) || !input.value.trim();
  send.hidden = Boolean(pending);
  stopAnswer.hidden = !pending;
  chatActions.disabled = Boolean(pending);
}

function chatTitle(chat) {
  return chat.title || chat.messages.find((message) => message.role === "user")?.text || "New chat";
}

function messageText(message) {
  return message.sources?.length ? `${message.text}\n\nSources\n${message.sources.map((source) => `- ${source}`).join("\n")}` : message.text;
}

function announce(message) {
  byId("chat-feedback").textContent = message;
}

function createMessage(message) {
  const row = document.createElement("article");
  row.className = "message " + message.role + (message.error ? " error" : "");
  if (message.role === "assistant") {
    const icon = document.createElement("span");
    icon.className = "assistant-icon";
    icon.setAttribute("aria-hidden", "true");
    row.append(icon);
  }
  row.setAttribute("aria-label", message.role === "user" ? "Your question" : "AgentRAG");
  const body = document.createElement("div");
  body.className = "message-body";
  const paragraph = document.createElement("p");
  paragraph.textContent = message.text;
  body.append(paragraph);
  if (message.answerMode === "groq" || message.answerMode === "excerpts") {
    const provenance = document.createElement("span");
    provenance.className = "answer-mode";
    provenance.textContent = message.answerMode === "groq" ? "Generated from the cited passages" : "Matched PDF excerpts";
    body.append(provenance);
  }
  if (message.sources?.length) {
    const sources = document.createElement("ul");
    sources.className = "sources";
    sources.setAttribute("aria-label", "Sources");
    for (const source of message.sources) {
      const entry = document.createElement("li");
      const reference = message.sample && /^(.+) \(p\.(\d+)\)$/.exec(source);
      const documentMatch = reference && catalog.find(({ title, pages }) => title === reference[1] && Number(reference[2]) > 0 && Number(reference[2]) <= pages);
      if (documentMatch) {
        const link = document.createElement("a");
        link.href = documentMatch.url + "#page=" + reference[2];
        link.target = "_blank";
        link.rel = "noopener";
        link.textContent = source;
        entry.append(link);
      } else entry.textContent = source;
      sources.append(entry);
    }
    body.append(sources);
  }
  if (message.role === "assistant" && (!message.error || message.retry)) {
    const actions = document.createElement("div");
    actions.className = "message-actions";
    if (!message.error) {
      const copy = document.createElement("button");
      copy.type = "button";
      copy.textContent = "Copy answer";
      copy.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(messageText(message));
          copy.textContent = "Copied";
          announce("Answer copied.");
        } catch {
          copy.textContent = "Copy unavailable";
          announce("Clipboard access was unavailable.");
        }
      });
      actions.append(copy);
    }
    if (message.retry || message.regenerate) {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.textContent = message.error ? "Try again" : "Regenerate";
      retry.addEventListener("click", () => ask(message.retry || message.regenerate, true));
      actions.append(retry);
    }
    body.append(actions);
  }
  row.append(body);
  return row;
}

function createPending() {
  const row = createMessage({ role: "assistant", text: "Looking through the documents…" });
  row.classList.add("pending");
  const body = row.querySelector(".message-body");
  body.querySelector("p").className = "sr-only";
  body.querySelector(".message-actions")?.remove();
  for (let index = 0; index < 3; index += 1) {
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.setAttribute("aria-hidden", "true");
    body.append(dot);
  }
  return row;
}

function storageError() {
  storageFailed = true;
  byId("composer-note").textContent = "Browser storage is unavailable. Changes in this chat may be lost on reload.";
}

function saveChat(chat) {
  chat.updated = Date.now();
  agentLibrary.save("chats", chat).catch(storageError);
}

function libraryMessage(message, error = false) {
  libraryStatus.textContent = message;
  libraryStatus.dataset.error = String(error);
}

function setScope(value) {
  const privateAvailable = value === "research" && researchDocuments.length;
  const personalAvailable = value === "personal" && personal.length;
  scope = privateAvailable || personalAvailable ? value : "sample";
  agentLibrary.save("settings", { id: "scope", value: scope }).catch(storageError);
  renderLibrary();
}

function pdfRow(name, details, options) {
  const row = document.createElement("li");
  const label = document.createElement("span");
  label.className = "file-label";
  label.textContent = name;
  const metadata = document.createElement("span");
  metadata.className = "file-details";
  metadata.textContent = details;
  label.append(metadata);
  const actions = document.createElement("div");
  actions.className = "file-actions";
  if (options.url) {
    const link = document.createElement("a");
    link.href = options.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = "Open PDF";
    actions.append(link);
  } else if (options.pdf) {
    const download = document.createElement("button");
    download.type = "button";
    download.textContent = "Save copy";
    download.addEventListener("click", () => {
      const url = URL.createObjectURL(options.pdf.file);
      const link = document.createElement("a");
      link.href = url;
      link.download = options.pdf.name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.setAttribute("aria-label", "Remove " + options.pdf.name);
    remove.addEventListener("click", async () => {
      try {
        await agentLibrary.remove("pdfs", options.pdf.id);
        personal = personal.filter((pdf) => pdf.id !== options.pdf.id);
        setScope(scope);
      } catch {
        libraryMessage("This PDF could not be removed.", true);
      }
    });
    actions.append(download, remove);
  }
  row.append(label);
  if (actions.childElementCount) row.append(actions);
  return row;
}

function renderLibrary() {
  byId("library-total").textContent = String(catalog.length + personal.length + researchDocuments.length);
  const researchCount = researchDocuments.length ? " · " + researchDocuments.length + " research PDFs" : "";
  byId("library-count").textContent = catalog.length + " sample PDFs · " + personal.length + " of your PDFs" + researchCount;
  byId("sample-list").replaceChildren(...catalog.map((doc) =>
    pdfRow(doc.title, doc.pages + " page", { url: doc.url })
  ));
  byId("personal-list").replaceChildren(...personal.map((pdf) =>
    pdfRow(pdf.name, pdf.pages.length + " readable page" + (pdf.pages.length === 1 ? "" : "s"), { pdf })
  ));
  if (!personal.length) {
    const empty = document.createElement("li");
    empty.textContent = "No PDFs added yet.";
    byId("personal-list").append(empty);
  }
  for (const option of library.querySelectorAll('input[name="scope"]')) {
    option.checked = option.value === scope;
    option.disabled = (option.value === "personal" && !personal.length) ||
      (option.value === "research" && !researchDocuments.length);
  }
  renderResearchList();
  displayMode();
}

function renderResearchList() {
  const filter = byId("research-filter").value.trim().toLowerCase();
  const selected = researchDocuments.filter((doc) => doc.name.toLowerCase().includes(filter));
  byId("research-access").hidden = Boolean(researchDocuments.length);
  byId("lock-research").hidden = !researchDocuments.length;
  byId("research-search").hidden = !researchDocuments.length;
  byId("research-list").replaceChildren(...selected.map((doc) =>
    pdfRow(doc.name, doc.indexed_pages + "/" + doc.pages + " pages indexed", {})
  ));
}

function updateResearchStatus(message, error = false) {
  const element = byId("research-status");
  element.textContent = message;
  element.dataset.error = String(error);
}

function researchHistory(chat) {
  return chat.messages.some((entry) => entry.scope === "research");
}

async function unlockResearch(key) {
  const button = byId("research-access").querySelector('button[type="submit"]');
  if (!key || button.disabled || researchKey) return;
  button.disabled = true;
  updateResearchStatus("Unlocking research PDFs…");
  try {
    const response = await fetch("/research/library", {
      headers: { Authorization: "Bearer " + key }, signal: AbortSignal.timeout(45000),
    });
    if (response.status === 401) {
      try { sessionStorage.removeItem(researchSession); } catch { /* tab storage can be disabled */ }
      updateResearchStatus("This access key wasn’t accepted. Check it and try again.", true);
      return;
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok || !Array.isArray(data.documents) || !data.documents.length) {
      updateResearchStatus("The research library is temporarily unavailable. Try again shortly.", true);
      return;
    }
    researchDocuments = data.documents;
    researchKey = key;
    try { sessionStorage.setItem(researchSession, key); } catch { /* tab storage can be disabled */ }
    byId("research-token").value = "";
    updateResearchStatus(researchDocuments.length + " PDFs available. Search results include original page numbers.");
    setScope("research");
    const recentResearch = chats.find(researchHistory);
    if (recentResearch || activeChat.messages.length) switchChat(recentResearch || makeChat());
    renderChats();
  } catch (error) {
    updateResearchStatus(error.name === "TimeoutError" ? "Unlocking timed out. Try again." :
      "Couldn’t connect to the research library. Try again.", true);
  } finally {
    button.disabled = false;
  }
}

function lockResearch(message = "Research PDFs locked.", error = false) {
  researchKey = "";
  researchDocuments = [];
  try { sessionStorage.removeItem(researchSession); } catch { /* tab storage can be disabled */ }
  byId("research-filter").value = "";
  byId("research-token").value = "";
  if (scope === "research") setScope("sample");
  if (researchHistory(activeChat)) switchChat(makeChat());
  updateResearchStatus(message, error);
  renderLibrary();
  renderChats();
}

function displayMode() {
  const showSample = scope === "sample" && mode === "sample";
  suggestions.hidden = !showSample;
  sampleAnswer.hidden = !showSample;
  if (scope === "research" && researchDocuments.length) {
    modeLabel.dataset.mode = "research";
    modeLabel.textContent = "Research PDFs · " + researchDocuments.length;
    input.placeholder = "Ask about the research PDFs…";
    byId("access").hidden = true;
    byId("welcome-copy").textContent = "Ask about the research collection. Answers reference the papers and pages they draw from.";
  } else if (scope === "personal" && personal.length) {
    modeLabel.dataset.mode = "personal";
    modeLabel.textContent = "My PDFs · " + personal.length;
    input.placeholder = "Ask about your PDFs…";
    byId("access").hidden = true;
    byId("welcome-copy").textContent = "Ask about the PDFs saved on this device and see which passages match.";
  } else if (mode) {
    modeLabel.dataset.mode = mode;
    modeLabel.textContent = mode === "sample" ? "Sample library" : "Document library";
    byId("access").hidden = mode !== "rag";
    input.placeholder = mode === "sample" ? "Ask about the sample PDFs" : "Ask about your documents";
    byId("welcome-copy").textContent = mode === "sample"
      ? "Get answers with references to the original pages. Try the demo or sign in to use your own PDFs."
      : "Ask a question and see which documents support the answer.";
  }
  if (!storageFailed) byId("composer-note").textContent = "Chats are saved in this browser.";
}

async function loadLibrary() {
  try {
    const response = await fetch("/library", { signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error("Library request failed");
    const data = await response.json();
    catalog = data.sample_documents;
  } catch {
    libraryMessage("The sample list could not be loaded.", true);
  }
  renderLibrary();
  if (catalog.length) renderMessages(false);
}

async function restore() {
  try {
    const [savedChats, savedPdfs, savedSettings] = await Promise.all([
      agentLibrary.all("chats"), agentLibrary.all("pdfs"), agentLibrary.all("settings"),
    ]);
    const newChats = savedChats.filter((chat) => !chats.some((existing) => existing.id === chat.id));
    chats.push(...newChats.filter((chat) => chat.messages.length));
    chats.sort((a, b) => b.updated - a.updated);
    personal = savedPdfs;
    const availableChat = chats.find((chat) => !chat.archived && (researchKey || !researchHistory(chat)));
    if (!activeChat.messages.length && availableChat) activeChat = availableChat;
    if (personal.length && savedSettings.some((setting) => setting.id === "scope" && setting.value === "personal")) {
      scope = "personal";
    }
    renderChats();
    renderMessages();
    renderLibrary();
  } catch {
    storageError();
    libraryMessage("Browser storage is unavailable.", true);
  }
}

async function addPdfs(files) {
  const add = byId("add-pdfs");
  add.disabled = true;
  let imported = 0;
  const issues = [];
  try {
    for (const file of files) {
      libraryMessage("Reading " + file.name + "…");
      try {
        if (!file.name.toLowerCase().endsWith(".pdf")) throw new Error("Choose a PDF file.");
        if (file.size > 4 * 1024 * 1024) throw new Error("PDF exceeds 4 MiB.");
        const body = new FormData();
        body.append("file", file);
        const response = await fetch("/pdf/text", {
          method: "POST", body, signal: AbortSignal.timeout(45000),
        });
        const data = await response.json();
        if (!response.ok || !data.pages?.length) {
          throw new Error(typeof data.detail === "string" ? data.detail : "Could not read the PDF.");
        }
        const pdf = { id: crypto.randomUUID(), name: file.name, file, pages: data.pages };
        await agentLibrary.save("pdfs", pdf);
        personal.push(pdf);
        imported += 1;
      } catch (error) {
        issues.push(file.name + ": " + error.message);
      }
    }
    if (imported) setScope("personal");
    const status = imported ? imported + (imported === 1 ? " PDF saved." : " PDFs saved.") : "";
    libraryMessage([status, ...issues].filter(Boolean).join(" "), issues.length > 0);
  } finally {
    add.disabled = false;
    pdfInput.value = "";
  }
}

function renderChats() {
  chatList.replaceChildren();
  const activeTitle = byId("active-chat-title");
  const currentTitle = activeChat.messages.length ? chatTitle(activeChat) : "Document chat";
  activeTitle.textContent = currentTitle;
  activeTitle.title = currentTitle;
  const available = chats.filter((chat) => chat.messages.length && Boolean(chat.archived) === showArchive && (researchKey || !researchHistory(chat)));
  const query = chatFilter.value.trim().toLowerCase();
  chatFilter.hidden = !available.length;
  let matches = 0;
  for (const chat of available) {
    const title = chatTitle(chat);
    if (query && !title.toLowerCase().includes(query) && !chat.messages.some(({ text }) => text.toLowerCase().includes(query))) continue;
    matches += 1;
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = title;
    button.title = title;
    button.setAttribute("aria-current", String(chat === activeChat));
    button.addEventListener("click", () => switchChat(chat));
    chatList.append(button);
  }
  const empty = byId("chat-empty");
  empty.hidden = matches > 0 || (!showArchive && (!query || !available.length));
  empty.textContent = query && available.length ? "No matching chats." : "No archived chats.";
}

function renderMessages(scrollToEnd = true) {
  const hasMessages = activeChat.messages.length > 0;
  chatActions.hidden = !hasMessages;
  welcome.hidden = hasMessages;
  older.hidden = activeChat.messages.length <= visibleMessages;
  const previousHeight = conversation.scrollHeight;
  const previousTop = conversation.scrollTop;
  const entries = activeChat.messages.slice(-visibleMessages);
  messages.replaceChildren(...entries.map((entry, index) => {
    const isLast = index === entries.length - 1 && !pending;
    const prior = entries[index - 1];
    const regenerate = isLast && entry.role === "assistant" && !entry.error && prior?.role === "user" ? prior.text : undefined;
    return createMessage({ ...entry, retry: isLast ? entry.retry : undefined, regenerate });
  }));
  if (pending?.chat === activeChat) messages.append(createPending());
  conversation.scrollTop = scrollToEnd
    ? (hasMessages ? conversation.scrollHeight : 0)
    : previousTop + conversation.scrollHeight - previousHeight;
  updateSend();
}

function cancelAnswer() {
  if (pending) {
    const cancelled = pending;
    cancelled.controller.abort();
    pending = undefined;
    cancelled.chat.messages.push({
      role: "assistant", text: "Answer stopped.", error: true, retry: cancelled.question,
    });
    saveChat(cancelled.chat);
  }
}

function switchChat(chat) {
  cancelAnswer();
  activeChat = chat;
  const lastQuestion = chat.messages.findLast((entry) => entry.role === "user");
  if (lastQuestion?.scope && lastQuestion.scope !== scope) setScope(lastQuestion.scope);
  visibleMessages = windowSize;
  input.value = "";
  setDrawer(false);
  renderChats();
  renderMessages();
  input.focus();
}

async function ask(question, retry = false) {
  if (pending || !question) return;
  const chat = activeChat;
  if (retry) {
    const previous = chat.messages.at(-2);
    if (previous?.role !== "user" || chat.messages.at(-1)?.role !== "assistant") return;
    if (previous.scope && previous.scope !== scope) {
      setScope(previous.scope);
      if (scope !== previous.scope) return;
    }
    chat.messages.pop();
  }
  else chat.messages.push({ role: "user", text: question, scope });
  if (!chats.includes(chat)) chats.unshift(chat);
  input.value = "";

  const controller = new AbortController();
  pending = { chat, controller, question };
  saveChat(chat);
  renderChats();
  renderMessages();
  const headers = { "Content-Type": "application/json" };
  if (mode === "rag" && token.value.trim()) {
    headers.Authorization = "Bearer " + token.value.trim();
  }

  const scopeAtSend = scope;
  const earlier = chat.messages.slice(0, -1);
  const history = earlier.filter((entry) =>
    entry.role === "user" && (!entry.scope || entry.scope === scopeAtSend)
  ).slice(-7).map((entry) => entry.text);
  if (scopeAtSend === "sample" && mode === "sample") {
    const lastSourced = earlier.findLast((entry, index) =>
      entry.role === "assistant" && entry.sources?.length &&
      earlier[index - 1]?.scope === "sample"
    );
    if (lastSourced) history.unshift(lastSourced.sources.join(" ").slice(0, 2000));
  }
  try {
    if (scopeAtSend === "personal") {
      const answer = agentLibrary.answer(question, history, personal);
      chat.messages.push({ role: "assistant", text: answer.answer, sources: answer.sources });
      return;
    }
    const endpoint = scopeAtSend === "research" ? "/research/query" : "/query";
    if (scopeAtSend === "research") headers.Authorization = "Bearer " + researchKey;
    const response = await fetch(endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify({ query: question, history }),
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(65000)]),
    });
    const data = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok || typeof data.answer !== "string") {
      if (response.status === 401 && scopeAtSend === "research") {
        lockResearch("The access key expired or changed. Unlock the research library again.", true);
        if (!library.open) library.showModal();
        byId("research-token").focus();
        return;
      } else if (response.status === 401) {
        byId("access").hidden = false;
        byId("access").open = true;
      }
      throw new Error(typeof data.detail === "string" ? data.detail : "Couldn’t get an answer. Please try again.");
    }
    chat.messages.push({
      role: "assistant", text: data.answer,
      sources: Array.isArray(data.sources) ? data.sources : [],
      sample: scopeAtSend === "sample" && mode === "sample",
      answerMode: data.answer_mode,
    });
  } catch (error) {
    if (controller.signal.aborted) return;
    const message = error.name === "TimeoutError" ? "The request took too long." :
      error instanceof TypeError || error instanceof SyntaxError
        ? "Couldn’t connect to AgentRAG. Please try again."
        : error.message;
    chat.messages.push({ role: "assistant", text: message, error: true, retry: question });
  } finally {
    if (pending?.controller === controller) {
      pending = undefined;
      saveChat(chat);
      renderMessages();
    }
  }
}

async function checkMode() {
  try {
    const response = await fetch("/health", { signal: AbortSignal.timeout(7000) });
    if (!response.ok) throw new Error("Health check failed");
    const health = await response.json();
    if (!["sample", "rag"].includes(health.mode)) throw new Error("Unknown mode");
    mode = health.mode;
    displayMode();
  } catch {
    if (scope === "personal" && personal.length) displayMode();
    else {
      modeLabel.dataset.mode = "offline";
      modeLabel.textContent = "Connection unavailable";
    }
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(input.value.trim());
});
stopAnswer.addEventListener("click", () => {
  cancelAnswer();
  renderMessages();
  input.focus();
});
chatFilter.addEventListener("input", renderChats);
function setArchiveView(archived) {
  showArchive = archived;
  const toggle = byId("show-archive");
  toggle.setAttribute("aria-pressed", String(archived));
  toggle.textContent = archived ? "Back to chats" : "Archive";
  byId("history-title").textContent = archived ? "Archived chats" : "Chats";
  chatFilter.value = "";
  renderChats();
}
byId("show-archive").addEventListener("click", () => setArchiveView(!showArchive));
chatActions.addEventListener("click", () => {
  byId("chat-name").value = chatTitle(activeChat).slice(0, 100);
  byId("confirm-delete").hidden = true;
  byId("chat-dialog-error").hidden = true;
  byId("archive-chat").textContent = activeChat.archived ? "Unarchive chat" : "Archive chat";
  chatOptions.showModal();
});
byId("rename-chat").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (chatMutation) return;
  const field = byId("chat-name");
  const title = field.value.trim();
  if (!title) { field.focus(); return; }
  const chat = activeChat;
  const oldTitle = chat.title;
  const button = event.submitter;
  chatMutation = true;
  button.disabled = true;
  chat.title = title;
  try {
    await agentLibrary.save("chats", chat);
    renderChats();
    chatOptions.close();
    announce("Chat title saved.");
  } catch {
    chat.title = oldTitle;
    chatDialogError("Could not save the title. Try again.");
  } finally {
    chatMutation = false;
    button.disabled = false;
  }
});
byId("export-chat").addEventListener("click", () => {
  const title = chatTitle(activeChat);
  const transcript = activeChat.messages.map((message) => `## ${message.role === "user" ? "You" : "AgentRAG"}\n\n${messageText(message)}`);
  const url = URL.createObjectURL(new Blob([`# ${title}\n\n${transcript.join("\n\n")}\n`], { type: "text/markdown;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = (title.replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").slice(0, 64) || "agentrag-chat") + ".md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  announce("Chat exported.");
});
byId("archive-chat").addEventListener("click", async (event) => {
  if (chatMutation) return;
  const chat = activeChat;
  const archived = !chat.archived;
  const button = event.currentTarget;
  chatMutation = true;
  button.disabled = true;
  try {
    await agentLibrary.save("chats", { ...chat, archived });
    chat.archived = archived;
    chatOptions.close();
    setArchiveView(false);
    if (archived && activeChat === chat) switchChat(makeChat());
    announce(archived ? "Chat archived." : "Chat restored.");
  } catch {
    chatDialogError("Could not update the archive. Try again.");
  } finally {
    chatMutation = false;
    button.disabled = false;
  }
});
byId("delete-chat").addEventListener("click", () => {
  byId("confirm-delete").hidden = false;
  byId("cancel-delete").focus();
});
byId("cancel-delete").addEventListener("click", () => {
  byId("confirm-delete").hidden = true;
  byId("delete-chat").focus();
});
byId("confirm-delete").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (chatMutation) return;
  const chat = activeChat;
  const button = event.submitter;
  chatMutation = true;
  button.disabled = true;
  try {
    await agentLibrary.remove("chats", chat.id);
    const index = chats.indexOf(chat);
    if (index >= 0) chats.splice(index, 1);
    chatOptions.close();
    if (activeChat === chat) switchChat(makeChat());
    else renderChats();
    announce("Chat deleted.");
  } catch {
    chatDialogError("Could not delete this chat. Try again.");
  } finally {
    chatMutation = false;
    button.disabled = false;
  }
});

function chatDialogError(message) {
  const error = byId("chat-dialog-error");
  error.textContent = message;
  error.hidden = false;
}

input.addEventListener("input", updateSend);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!send.disabled) form.requestSubmit();
  }
});
suggestions.addEventListener("click", (event) => {
  const suggestion = event.target.closest("button[data-prompt]");
  if (suggestion) ask(suggestion.dataset.prompt);
});
byId("new-chat").addEventListener("click", () => {
  setArchiveView(false);
  switchChat(makeChat());
});
menu.addEventListener("click", () => setDrawer(menu.getAttribute("aria-expanded") !== "true"));
scrim.addEventListener("click", () => setDrawer(false, true));
document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k" && !library.open && !chatOptions.open && !chatFilter.hidden) {
    event.preventDefault();
    if (menu.getClientRects().length) setDrawer(true);
    chatFilter.focus();
    chatFilter.select();
  }
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") setDrawer(false, true);
});
byId("open-library").addEventListener("click", () => {
  setDrawer(false);
  library.showModal();
  renderLibrary();
});
byId("add-pdfs").addEventListener("click", () => pdfInput.click());
pdfInput.addEventListener("change", () => addPdfs([...pdfInput.files]));
byId("library-scope").addEventListener("change", (event) => setScope(event.target.value));
older.addEventListener("click", () => {
  visibleMessages += windowSize;
  renderMessages(false);
});
byId("research-access").addEventListener("submit", (event) => {
  event.preventDefault();
  unlockResearch(byId("research-token").value.trim());
});
byId("lock-research").addEventListener("click", () => lockResearch());
byId("research-filter").addEventListener("input", renderResearchList);

restore().then(() => {
  try {
    const key = sessionStorage.getItem(researchSession);
    if (key) unlockResearch(key);
  } catch { /* tab storage can be disabled */ }
});
checkMode();
loadLibrary();
