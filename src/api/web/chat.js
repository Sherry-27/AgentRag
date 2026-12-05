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
const modeLabel = byId("mode");
const menu = byId("menu");
const scrim = byId("scrim");
const chatList = byId("chat-list");
const token = byId("token");

const chats = [];
let activeChat = makeChat();
let mode;
let pending;

function makeChat() {
  return { messages: [] };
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
}

function createMessage(message) {
  const row = document.createElement("article");
  row.className = "message " + message.role + (message.error ? " error" : "");
  if (message.role === "assistant") {
    const icon = document.createElement("span");
    icon.className = "assistant-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.textContent = "✳";
    row.append(icon);
  }
  row.setAttribute("aria-label", message.role === "user" ? "Your question" : "AgentRAG");
  const body = document.createElement("div");
  body.className = "message-body";
  const paragraph = document.createElement("p");
  paragraph.textContent = message.text;
  body.append(paragraph);
  if (message.sources?.length) {
    const sources = document.createElement("ul");
    sources.className = "sources";
    sources.setAttribute("aria-label", "Sources");
    for (const source of message.sources) {
      const entry = document.createElement("li");
      entry.textContent = source;
      sources.append(entry);
    }
    body.append(sources);
  }
  if (message.retry) {
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "retry";
    retry.textContent = "Try again";
    retry.addEventListener("click", () => ask(message.retry, true));
    body.append(retry);
  }
  row.append(body);
  return row;
}

function createPending() {
  const row = createMessage({ role: "assistant", text: "Looking through the documents…" });
  row.classList.add("pending");
  const body = row.querySelector(".message-body");
  body.querySelector("p").className = "sr-only";
  for (let index = 0; index < 3; index += 1) {
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.setAttribute("aria-hidden", "true");
    body.append(dot);
  }
  return row;
}

function renderChats() {
  chatList.replaceChildren();
  for (const chat of chats) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = chat.messages[0].text;
    button.title = chat.messages[0].text;
    button.setAttribute("aria-current", String(chat === activeChat));
    button.addEventListener("click", () => switchChat(chat));
    chatList.append(button);
  }
}

function renderMessages() {
  const hasMessages = activeChat.messages.length > 0;
  welcome.hidden = hasMessages;
  const entries = activeChat.messages;
  messages.replaceChildren(...entries.map((entry, index) =>
    createMessage(index === entries.length - 1 ? entry : { ...entry, retry: undefined })
  ));
  if (pending?.chat === activeChat) messages.append(createPending());
  conversation.scrollTop = hasMessages ? conversation.scrollHeight : 0;
  updateSend();
}

function switchChat(chat) {
  if (pending) {
    pending.controller.abort();
    pending = undefined;
  }
  activeChat = chat;
  input.value = "";
  setDrawer(false);
  renderChats();
  renderMessages();
  input.focus();
}

async function ask(question, retry = false) {
  if (pending || !question) return;
  const chat = activeChat;
  if (retry) chat.messages.pop();
  else chat.messages.push({ role: "user", text: question });
  if (!chats.includes(chat)) chats.unshift(chat);
  input.value = "";

  const controller = new AbortController();
  pending = { chat, controller };
  renderChats();
  renderMessages();
  const headers = { "Content-Type": "application/json" };
  if (mode === "rag" && token.value.trim()) {
    headers.Authorization = "Bearer " + token.value.trim();
  }

  try {
    const response = await fetch("/query", {
      method: "POST",
      headers,
      body: JSON.stringify({ query: question }),
      signal: AbortSignal.any([controller.signal, AbortSignal.timeout(65000)]),
    });
    const data = await response.json();
    if (!response.ok || typeof data.answer !== "string") {
      if (response.status === 401) {
        byId("access").hidden = false;
        byId("access").open = true;
      }
      throw new Error(typeof data.detail === "string" ? data.detail : "Couldn’t get an answer. Please try again.");
    }
    chat.messages.push({
      role: "assistant", text: data.answer,
      sources: Array.isArray(data.sources) ? data.sources : [],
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
    modeLabel.dataset.mode = mode;
    modeLabel.textContent = mode === "sample" ? "Sample library" : "Document library";
    suggestions.hidden = mode !== "sample";
    byId("access").hidden = mode !== "rag";
    if (mode === "sample") {
      byId("welcome-copy").textContent = "Explore sample policies for returns, shipping, and support. Every supported answer shows its source.";
      input.placeholder = "Ask about the sample documents…";
    }
  } catch {
    modeLabel.dataset.mode = "offline";
    modeLabel.textContent = "Connection unavailable";
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(input.value.trim());
});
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
byId("new-chat").addEventListener("click", () => switchChat(makeChat()));
menu.addEventListener("click", () => setDrawer(menu.getAttribute("aria-expanded") !== "true"));
scrim.addEventListener("click", () => setDrawer(false, true));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && menu.getAttribute("aria-expanded") === "true") setDrawer(false, true);
});
checkMode();
