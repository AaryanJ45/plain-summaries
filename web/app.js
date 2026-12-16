const $ = (id) => document.getElementById(id);
const MAX_WORDS = 700;

const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const escapeRegex = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const fmt = (v, digits = 1) => (v === null || v === undefined ? "–" : Number(v).toFixed(digits));
const signed = (v, digits = 2) => (v === null || v === undefined ? "–" : (v > 0 ? "+" : "") + Number(v).toFixed(digits));

async function loadSystems() {
  const systems = await (await fetch("/api/systems")).json();
  $("systems").innerHTML = systems.map((s) => `
    <label class="check ${s.unavailable ? "disabled" : ""}" title="${escapeHtml(s.unavailable || "")}">
      <input type="checkbox" name="system" value="${s.id}" ${s.unavailable ? "disabled" : "checked"}>
      ${escapeHtml(s.label)}${s.unavailable ? ' <span class="hint">(unavailable)</span>' : ""}
    </label>`).join("");
}

function updateWordCount() {
  const words = $("text").value.trim().split(/\s+/).filter(Boolean).length;
  $("word-count").textContent = words > MAX_WORDS
    ? `${words} words. Only the first ${MAX_WORDS} are used, the same limit every system gets.`
    : `${words} words`;
}

async function loadExample() {
  const res = await fetch("/api/example");
  if (!res.ok) { $("status").textContent = (await res.json()).detail; return; }
  const ex = await res.json();
  $("text").value = ex.text;
  $("reference").value = ex.reference;
  $("reference").closest("details").open = true;
  $("status").textContent = `Loaded: ${ex.title}`;
  updateWordCount();
}

function highlight(sentence, terms) {
  let html = escapeHtml(sentence);
  if (!terms.length) return html;
  const byKey = new Map(terms.map((t) => [t.term.toLowerCase(), t]));
  const pattern = new RegExp(`(?<![A-Za-z0-9])(${terms.map((t) => escapeRegex(escapeHtml(t.term))).join("|")})(?:s|es)?(?![A-Za-z0-9])`, "gi");
  return html.replace(pattern, (match, base) => {
    const term = byKey.get(base.toLowerCase());
    const explained = term && term.explained;
    return `<mark class="term ${explained ? "explained" : ""}" title="${explained ? "Explained" : "Not explained"}">${match}</mark>`;
  });
}

function metricRow(question, name, value, cls = "") {
  return `<div class="metric"><dt><span class="q">${question}</span>${name}</dt><dd class="${cls}">${value}</dd></div>`;
}

function renderCard(r) {
  if (r.error) {
    return `<article class="card"><h2>${escapeHtml(r.label)}</h2><p class="error">${escapeHtml(r.error)}</p></article>`;
  }
  const m = r.metrics;
  const summary = r.sentences.map((s) => {
    const unsupported = s.support !== null && s.support < 0.5;
    const title = s.support === null ? "" : ` title="Support from the paper: ${fmt(s.support, 2)}"`;
    return `<span class="sentence ${unsupported ? "unsupported" : ""}"${title}>${highlight(s.sentence, r.terms)}</span>`;
  }).join(" ");

  const rows = [];
  if (m.rouge1 !== undefined) {
    rows.push(metricRow("Q1", "ROUGE-1 / 2 / Lsum", `${fmt(m.rouge1)} / ${fmt(m.rouge2)} / ${fmt(m.rougeLsum)}`));
  }
  rows.push(metricRow("Q2", "Reading grade (paper)", `${fmt(m.fk_grade)} (${fmt(m.source_fk_grade)})`,
    m.grade_drop > 0 ? "good" : "bad"));
  const explained = m.jargon_terms ? `${m.jargon_explained}/${m.jargon_terms} (${Math.round(m.jargon_explained_rate * 100)}%)` : "no jargon used";
  rows.push(metricRow("Q3", "Jargon explained", explained,
    m.jargon_terms === 0 || m.jargon_explained_rate >= 0.5 ? "good" : "bad"));
  rows.push(metricRow("Q4", "Hype shift vs. paper", signed(m.hype_shift),
    Math.abs(m.hype_shift) <= 1 ? "good" : "bad"));
  if (m.certainty_shift !== undefined) {
    rows.push(metricRow("Q4", "Certainty shift vs. paper", signed(m.certainty_shift),
      Math.abs(m.certainty_shift) <= 0.3 ? "good" : "bad"));
  }
  if (m.factual_support !== undefined && m.factual_support !== null) {
    rows.push(metricRow("Q5", "Supported sentences", `${Math.round(m.supported_sentence_rate * 100)}% (score ${fmt(m.factual_support, 2)})`,
      m.supported_sentence_rate >= 0.8 ? "good" : "bad"));
  }
  rows.push(metricRow("Q5", "Numbers not in paper", `${m.unsupported_numbers} of ${m.numbers}`,
    m.unsupported_numbers === 0 ? "good" : "bad"));
  rows.push(metricRow("", "Length", `${m.words} words`));

  return `<article class="card">
    <h2>${escapeHtml(r.label)} <span class="hint">${r.seconds}s</span></h2>
    <p class="summary">${summary}</p>
    <dl class="metrics">${rows.join("")}</dl>
  </article>`;
}

async function summarize(event) {
  event.preventDefault();
  const systems = [...document.querySelectorAll('input[name="system"]:checked')].map((el) => el.value);
  if (!systems.length) { $("status").textContent = "Pick at least one system."; return; }
  $("submit").disabled = true;
  $("status").textContent = "Summarizing... the first run loads the models, which takes a minute.";
  try {
    const res = await fetch("/api/summarize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text: $("text").value,
        systems,
        reference: $("reference").value.trim() || null,
        buzzwords: $("buzzwords").value.split(",").map((s) => s.trim()).filter(Boolean),
        fact_check: $("fact-check").checked,
        certainty: $("certainty").checked,
      }),
    });
    const body = await res.json();
    if (!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail));
    const note = body.truncated ? `<p class="source-note">Every system read the first ${MAX_WORDS} of ${body.source_words} words.</p>` : "";
    $("results").innerHTML = note + body.results.map(renderCard).join("");
    $("legend").hidden = false;
    $("status").textContent = "";
  } catch (err) {
    $("status").textContent = `Error: ${err.message}`;
  } finally {
    $("submit").disabled = false;
  }
}

$("form").addEventListener("submit", summarize);
$("example").addEventListener("click", loadExample);
$("text").addEventListener("input", updateWordCount);
loadSystems();
