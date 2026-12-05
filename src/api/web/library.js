"use strict";

const agentLibrary = (() => {
  const stores = ["chats", "pdfs", "settings"];
  let opening;

  function database() {
    if (!opening) {
      opening = new Promise((resolve, reject) => {
        const request = indexedDB.open("agentrag-library", 1);
        request.onupgradeneeded = () => {
          for (const store of stores) request.result.createObjectStore(store, { keyPath: "id" });
        };
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
        request.onblocked = () => reject(new Error("Close other AgentRAG tabs to open the library."));
      });
      opening.catch(() => { opening = undefined; });
    }
    return opening;
  }

  async function useStore(name, mode, operation) {
    const db = await database();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(name, mode);
      const request = operation(transaction.objectStore(name));
      transaction.oncomplete = () => resolve(request.result);
      transaction.onerror = () => reject(transaction.error || request.error);
      transaction.onabort = () => reject(transaction.error || new Error("Storage transaction was cancelled."));
    });
  }

  const all = (store) => useStore(store, "readonly", (records) => records.getAll());
  const save = (store, record) => useStore(store, "readwrite", (records) => records.put(record));
  const remove = (store, key) => useStore(store, "readwrite", (records) => records.delete(key));

  const ignored = new Set(("a an and are as at about be been but by can could did do does for from give " +
    "had has have how i in is it me more my of on or please said say should tell than that the their " +
    "them then there these they this those to us was were what when where which who why will with " +
    "would you your its information according details explain document documents pdf page says " +
    "hai hun kya kitna kitni kitne karo mujhe ka ki ke ko se mein ma bhi aur pe").split(" "));

  function terms(text) {
    return new Set((text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [])
      .filter((word) => word.length > 1 && !ignored.has(word))
      .map((word) => word.length > 4 ? word.replace(/(?:ies|s)$/u, (end) => end === "ies" ? "y" : "") : word));
  }

  function passages(text) {
    const clean = text.replace(/\s+/gu, " ").trim();
    const sentences = clean.match(/[^.!?]+(?:[.!?]+(?=\s|$)|$)|[.!?]+/gu) || [clean];
    return sentences.flatMap((sentence) =>
      sentence.trim().match(/.{1,420}(?:\s|$)|.{1,420}/gu) || []
    ).map((value) => value.trim()).filter((value) => value.length >= 8);
  }

  const passageCache = new WeakMap();
  function indexPdf(pdf) {
    if (!passageCache.has(pdf)) {
      passageCache.set(pdf, pdf.pages.flatMap((page) => passages(page.text).map((text) =>
        ({ text, page: page.number, file: pdf.name, words: terms(text) })
      )));
    }
    return passageCache.get(pdf);
  }

  function overlap(left, right) {
    let score = 0;
    for (const word of left) if (right.has(word)) score += 1;
    return score;
  }

  function answer(question, history, pdfs) {
    const query = terms(question);
    let followUp = /\b(that|this|it|they|those|again|more|matlab|kitne|kitni)\b/iu.test(question);
    const index = pdfs.flatMap(indexPdf);
    const frequencies = new Map();
    for (const entry of index) {
      for (const word of query) {
        if (entry.words.has(word)) frequencies.set(word, (frequencies.get(word) || 0) + 1);
      }
    }
    followUp ||= query.size <= 3 && !frequencies.size;
    const earlier = followUp ? history.slice().reverse().map(terms).find((previous) =>
      previous.size > 0 && index.some((entry) => overlap(previous, entry.words) > 0)
    ) : undefined;

    const ranked = index.map((entry) => {
      let score = 0;
      for (const word of query) {
        if (entry.words.has(word)) score += 1 + Math.log((index.length + 1) / ((frequencies.get(word) || 0) + 1));
      }
      if (earlier) score += 1.3 * overlap(earlier, entry.words);
      const nameScore = overlap(query, terms(entry.file.replace(/\.pdf$/iu, "")));
      return { entry, score: score + 0.6 * nameScore };
    }).filter((item) => item.score > 0).sort((a, b) => b.score - a.score);

    const selected = [];
    for (const { entry, score } of ranked) {
      if (score < ranked[0].score * 0.55 || selected.length === 3) break;
      if (!selected.some((item) => item.text === entry.text)) selected.push(entry);
    }
    if (!selected.length) {
      return {
        answer: "I couldn’t find matching text in your PDFs. Try a phrase, heading, name, or number from the document.",
        sources: [],
      };
    }
    return {
      answer: selected.map((entry) => entry.text).join("\n\n"),
      sources: [...new Set(selected.map((entry) => `${entry.file} (p.${entry.page})`))],
    };
  }

  return { all, save, remove, answer };
})();
