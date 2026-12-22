"use strict";

const el = (id) => document.getElementById(id);
const api = "/workspace/api";
const transcripts = new Map();
const maxPDFBytes = 4 * 1024 * 1024;

function requestError(status, detail) {
  if (typeof detail === "string") return detail;
  if (status === 413) return "This PDF exceeds the 4 MiB upload limit.";
  if (status === 504) return "The request timed out. Please try again.";
  return "Request failed. Please try again.";
}

async function request(path, options = {}) {
  const response = await fetch(api + path, { ...options, signal: AbortSignal.timeout(65000) });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(requestError(response.status, payload.detail));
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

function uploadStatus(text) {
  el("upload-status").hidden = false;
  el("upload-status").textContent = text;
}

function uploadPDF(data) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", api + "/documents");
    xhr.responseType = "json";
    xhr.timeout = 65000;
    xhr.upload.addEventListener("progress", ({ loaded, total, lengthComputable }) => {
      if (lengthComputable) uploadStatus("Uploading PDF… " + Math.floor(loaded / total * 100) + "%");
    });
    xhr.upload.addEventListener("load", () => uploadStatus("Processing PDF and creating embeddings…"));
    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.response?.id) resolve(xhr.response);
      else reject(new Error(requestError(xhr.status, xhr.response?.detail)));
    });
    xhr.addEventListener("error", () => reject(new Error("Upload connection lost. Try again.")));
    xhr.addEventListener("timeout", () => reject(new Error("PDF processing timed out. Try a smaller PDF.")));
    xhr.send(data);
  });
}

function selection() {
  const id = el("document").value;
  const second = el("compare").value;
  return { id, second, key: second ? id + ":" + second : id };
}

function refreshComparison() {
  const current = el("compare").value;
  const first = el("document").value;
  const available = Array.from(el("document").options).filter(({ value }) => value && value !== first);
  el("compare").replaceChildren(new Option("No comparison", ""));
  for (const option of available) el("compare").add(new Option(option.text, option.value));
  el("compare").disabled = !first || available.length === 0;
  el("compare").value = first && available.some(({ value }) => value === current) ? current : "";
  displayDocument();
}

function displayDocument() {
  const { id, second, key } = selection();
  el("ask").hidden = !id;
  el("question").placeholder = second ? "Ask how the two PDFs compare…" : "Ask a question or follow up…";
  el("download").hidden = !id;
  el("download").href = api + "/documents/" + id + "/file";
  const log = el("transcript");
  log.replaceChildren();
  for (const message of transcripts.get(key) || []) {
    const item = document.createElement("article");
    item.textContent = message.question ? "You: " + message.text : message.text;
    if (message.citations?.length) {
      const sources = document.createElement("small");
      for (const { document: id, page, label } of message.citations) {
        if (sources.childNodes.length) sources.append(" · ");
        const citation = document.createElement("a");
        citation.textContent = label;
        citation.href = `${api}/documents/${encodeURIComponent(id)}/file?view=true#page=${page}`;
        citation.target = "_blank";
        citation.rel = "noopener";
        sources.append(citation);
      }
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
  refreshComparison();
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

el("document").addEventListener("change", refreshComparison);
el("compare").addEventListener("change", displayDocument);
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
  if (data.get("file")?.size > maxPDFBytes) {
    uploadStatus(requestError(413));
    return;
  }
  button.disabled = true;
  uploadStatus("Uploading PDF…");
  try {
    const saved = await uploadPDF(data);
    await refreshDocuments(saved.id);
    uploadStatus(saved.name + " is ready. Indexed " + saved.chunks + " chunks.");
    form.reset();
  } catch (error) { uploadStatus(error.message); }
  finally { button.disabled = false; }
});
el("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = event.submitter;
  const { id, second, key } = selection();
  const input = el("question");
  const query = input.value.trim();
  if (!id || !query || button.disabled) return;
  const log = transcripts.get(key) || [];
  const history = log.filter((line) => line.question).slice(-4).map((line) => line.text);
  button.disabled = true;
  status(second ? "Comparing the selected PDFs…" : "Searching this PDF…");
  try {
    const result = second
      ? await post("/compare", { documents: [id, second], query, history })
      : await post("/documents/" + id + "/query", { query, history });
    log.push({ question: true, text: query }, { text: result.answer, citations: result.citations });
    transcripts.set(key, log);
    if (input.value.trim() === query) input.value = "";
    displayDocument();
    status(result.answer_mode === "groq" ? "Answer by Groq" : "Matched PDF excerpts");
  } catch (error) { status(error.message); }
  finally { button.disabled = false; }
});
start().catch((error) => status(error.message));
