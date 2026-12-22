"use strict";

const el = (id) => document.getElementById(id);
const api = "/workspace/api";
const transcripts = new Map();

async function request(path, options = {}) {
  const response = await fetch(api + path, { ...options, signal: AbortSignal.timeout(65000) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(typeof payload.detail === "string" ? payload.detail : "Request failed. Try again.");
  return payload;
}

function post(path, payload) {
  return request(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
}

function status(text) {
  el("status").textContent = text;
}

function displayDocument() {
  const id = el("document").value;
  el("ask").hidden = !id;
  el("download").hidden = !id;
  el("download").href = api + "/documents/" + id + "/file";
  const log = el("transcript");
  log.replaceChildren();
  for (const message of transcripts.get(id) || []) {
    const item = document.createElement("article");
    item.textContent = message.question ? "You: " + message.text : message.text;
    if (message.sources?.length) {
      const sources = document.createElement("small");
      sources.textContent = message.sources.join(" · ");
      item.append(sources);
    }
    log.append(item);
  }
  log.scrollTop = log.scrollHeight;
}

async function refreshDocuments(selected) {
  const { documents } = await request("/documents");
  el("document").replaceChildren(new Option("Select a PDF", ""));
  for (const document of documents) {
    el("document").add(new Option(document.name + " · " + document.chunks + " chunks", document.id));
  }
  el("document").value = selected || documents[0]?.id || "";
  displayDocument();
}

async function start() {
  const session = await request("/session");
  el("google").replaceChildren();
  el("private-area").hidden = !session.user;
  if (!session.enabled) {
    status("Google sign-in is awaiting configuration.");
    return;
  }
  if (session.user) {
    status("Signed in as " + session.user.email);
    await refreshDocuments();
    return;
  }
  status("Sign in with Google to upload and chat with your own PDFs.");
  if (!window.google?.accounts?.id) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "https://accounts.google.com/gsi/client";
      script.onload = resolve;
      script.onerror = () => reject(new Error("Could not load Google sign-in."));
      document.head.append(script);
    });
  }
  google.accounts.id.initialize({
    client_id: session.client_id, nonce: session.nonce, ux_mode: "popup",
    callback: async ({ credential }) => {
      try {
        await post("/session", { credential });
        await start();
      } catch (error) { status(error.message); }
    },
  });
  google.accounts.id.renderButton(el("google"), { theme: "outline", size: "large" });
}

el("document").addEventListener("change", displayDocument);
el("sign-out").addEventListener("click", async () => {
  try {
    await post("/sign-out", {});
    window.google?.accounts?.id?.disableAutoSelect();
    window.location.reload();
  } catch (error) { status(error.message); }
});
el("upload").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  const form = el("upload");
  const data = new FormData(form);
  button.disabled = true;
  status("Extracting text, chunking, and creating embeddings…");
  try {
    const saved = await request("/documents", { method: "POST", body: data });
    await refreshDocuments(saved.id);
    status(saved.name + " is ready. Indexed " + saved.chunks + " chunks.");
    form.reset();
  } catch (error) { status(error.message); }
  finally { button.disabled = false; }
});
el("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  const id = el("document").value;
  const input = el("question");
  const query = input.value.trim();
  if (!id || !query || button.disabled) return;
  const log = transcripts.get(id) || [];
  const history = log.filter((line) => line.question).slice(-4).map((line) => line.text);
  button.disabled = true;
  status("Searching this PDF…");
  try {
    const result = await post("/documents/" + id + "/query", { query, history });
    log.push({ question: true, text: query }, { text: result.answer, sources: result.sources });
    transcripts.set(id, log);
    if (input.value.trim() === query) input.value = "";
    displayDocument();
    status(result.answer_mode === "groq" ? "Answer by Groq" : "Matched PDF excerpts");
  } catch (error) { status(error.message); }
  finally { button.disabled = false; }
});
start().catch((error) => status(error.message));
