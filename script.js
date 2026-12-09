// =============================================================
// FRONTEND LOGIC
// The page talks to the backend (server.py) through 3 addresses:
//   /api/options  -> fills the dropdowns
//   /api/stats    -> numbers for the KPIs and charts
//   /api/predict  -> sends the form, gets back the risk level
// =============================================================

// If server.py opened the page this is "" (same address).
// If you open index.html another way (e.g. VS Code Live Server), it points to the backend.
const API = location.port === "5000" ? "" : "http://127.0.0.1:5000";

const COLORS = { Low: "#8CD9B3", Medium: "#E8590C", High: "#0B6B4F", teal: "#12937F", blue: "#3A7CA5" };
// ---------- 0. Sidebar navigation (show one page at a time) ----------
function showPage(name) {
  document.querySelectorAll(".page").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".nav-item").forEach(a => a.classList.remove("active"));
  document.getElementById(`page-${name}`).classList.add("active");
  const link = document.querySelector(`.nav-item[data-page="${name}"]`);
  link.classList.add("active");
  document.getElementById("crumb").textContent = link.textContent.trim();
  window.scrollTo(0, 0);
}
document.querySelectorAll("[data-page]").forEach(a => a.addEventListener("click", () => showPage(a.dataset.page)));
document.querySelectorAll("[data-go]").forEach(b => b.addEventListener("click", () => showPage(b.dataset.go)));

// ---------- Helpers ----------
function fillSelect(id, items, selected) {
  const select = document.getElementById(id);
  select.innerHTML = "";
  items.forEach(item => {
    const opt = document.createElement("option");
    opt.value = typeof item === "object" ? item.code : item;          // items can be text or {code, name}
    opt.textContent = typeof item === "object" ? `${item.name} (${item.code})` : item;
    if (opt.value == selected) opt.selected = true;
    select.appendChild(opt);
  });
}

function setStatus(ok) {
  document.getElementById("status-dot").className = ok ? "on" : "off";
  document.getElementById("status-text").textContent = ok ? "Model online" : "Backend offline";
}

function showError(message) {
  const box = document.getElementById("result-empty");
  box.innerHTML = `<div class="glance-icon big">⚠️</div><p>${message}</p>`;
  box.classList.remove("hidden");
  document.getElementById("result").classList.add("hidden");
}

// ---------- 1. Fill the form dropdowns ----------
async function loadOptions() {
  const o = await (await fetch(`${API}/api/options`)).json();
  fillSelect("age_group", o.age_group, "25-29 years");
  fillSelect("sex", o.sex, "Male");
  fillSelect("race", o.race, "White");
  fillSelect("stage", o.stage, "II");
  fillSelect("site", o.site, "Lymph nodes");
  fillSelect("histology", o.histology, 9663);
  fillSelect("chemo", o.chemo, "Yes");
  fillSelect("radiation", o.radiation, "None/Unknown");
  const year = document.getElementById("year");
  year.min = o.year_min; year.max = o.year_max; year.value = o.year_max - 5;
}

// ---------- 2. Send the form, show the prediction ----------
document.getElementById("predict-form").addEventListener("submit", async (event) => {
  event.preventDefault();                                  // stop the page from reloading
  const button = document.getElementById("predict-btn");
  button.disabled = true; button.textContent = "Predicting…";

  const patient = Object.fromEntries(new FormData(event.target).entries());
  patient.b_symptoms = document.getElementById("b_symptoms").checked;

  try {
    const res = await fetch(`${API}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patient),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed");
    showResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    button.disabled = false; button.textContent = "Predict risk";
  }
});

function showResult(data) {
  document.getElementById("result-empty").classList.add("hidden");
  document.getElementById("result").classList.remove("hidden");

  const badge = document.getElementById("risk-badge");
  badge.textContent = `${data.risk} risk`;
  badge.className = `risk risk-${data.risk}`;

  const bars = document.getElementById("prob-bars");
  bars.innerHTML = ["Low", "Medium", "High"].map(level => {
    const pct = data.probabilities[level] ?? 0;
    return `<div class="bar-row">
        <div class="bar-top"><span>${level}</span><span>${pct}%</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:0;background:${COLORS[level]}" data-w="${pct}"></div></div>
      </div>`;
  }).join("");
  setTimeout(() => document.querySelectorAll(".bar-fill").forEach(b => b.style.width = b.dataset.w + "%"), 50);

  document.getElementById("risk-text").textContent = {
    Low: "Patients with a similar profile mostly survived 60+ months without dying of Hodgkin lymphoma.",
    Medium: "Mixed outcomes for similar patients: shorter follow-up or uncertain cause of death.",
    High: "Similar patients in the registry more often died of Hodgkin lymphoma.",
  }[data.risk];
}

// ---------- 3. KPIs, checklist and charts ----------
async function loadStats() {
  const s = await (await fetch(`${API}/api/stats`)).json();
  const pct = (a, b) => (a / b * 100).toFixed(1) + "%";
  const highCount = s.risk.values[s.risk.labels.indexOf("High")];

  document.getElementById("kpi-total").textContent = s.total.toLocaleString();
  document.getElementById("kpi-alive").textContent = s.alive.toLocaleString();
  document.getElementById("kpi-alive-pct").textContent = `${pct(s.alive, s.total)} of all patients`;
  document.getElementById("kpi-high").textContent = highCount.toLocaleString();
  document.getElementById("kpi-survival").textContent = `${s.avg_survival} mo`;
  document.getElementById("glance-text").textContent =
    `${s.total.toLocaleString()} patient records, diagnosed ${s.year.labels[0]}–${s.year.labels.at(-1)}.`;

  document.getElementById("chk-data").textContent = "Connected";
  document.getElementById("chk-model").textContent = "Loaded";
  if (s.model_metrics) {
    const m = s.model_metrics;
    document.getElementById("chk-acc").textContent = pct(m.accuracy, 1);
    document.getElementById("chk-recall").textContent = pct(m.high_recall, 1);
    document.getElementById("chk-bal").textContent = pct(m.balanced_accuracy, 1);
  }

  // shared chart style
  Chart.defaults.font.family = "Inter";
  Chart.defaults.color = "#6B7F7C";
  Chart.defaults.plugins.legend.display = false;
  const grid = { scales: { x: { grid: { display: false } }, y: { beginAtZero: true, grid: { color: "#E9F0EE" }, border: { display: false } } } };

  // area chart with a soft teal fade (like the example dashboard)
  const ctx = document.getElementById("chart-year").getContext("2d");
  const fade = ctx.createLinearGradient(0, 0, 0, 260);
  fade.addColorStop(0, "rgba(18,147,127,0.25)"); fade.addColorStop(1, "rgba(58,124,165,0)");
  new Chart(ctx, {
    type: "line",
    data: { labels: s.year.labels, datasets: [{ data: s.year.values, borderColor: COLORS.teal, backgroundColor: fade,
            fill: true, tension: 0.35, pointRadius: 0, borderWidth: 2.5 }] },
    options: { scales: { ...grid.scales, y: { ...grid.scales.y, beginAtZero: false } } },
  });

  new Chart("chart-risk", {
    type: "doughnut",
    data: { labels: s.risk.labels, datasets: [{ data: s.risk.values, backgroundColor: s.risk.labels.map(l => COLORS[l]), borderWidth: 0 }] },
    options: { cutout: "70%", maintainAspectRatio: false, plugins: { legend: { display: true, position: "right" } } },
  });
  new Chart("chart-stage", {
    type: "bar",
    data: { labels: s.stage.labels, datasets: [{ data: s.stage.values, backgroundColor: COLORS.teal, borderRadius: 8, barThickness: 38 }] },
    options: { ...grid, maintainAspectRatio: false },
  });
  new Chart("chart-age", {
    type: "bar",
    data: { labels: s.age.labels.map(a => a.replace(" years", "")),
            datasets: [{ data: s.age.values, backgroundColor: COLORS.blue, borderRadius: 6 }] },
    options: grid,
  });
  new Chart("chart-highrisk", {
    type: "line",
    data: { labels: s.high_risk_by_age.labels.map(a => a.replace(" years", "")),
            datasets: [{ data: s.high_risk_by_age.values, borderColor: COLORS.High, backgroundColor: "rgba(201,42,42,0.08)",
                         fill: true, tension: 0.35, pointRadius: 3 }] },
    options: { scales: { ...grid.scales, y: { ...grid.scales.y, ticks: { callback: v => v + "%" } } } },
  });
}

// ---------- Start ----------
Promise.all([loadOptions(), loadStats()])
  .then(() => setStatus(true))
  .catch(() => { setStatus(false); showError("Can't reach the backend. Is <b>python server.py</b> running?"); });

// ---------- 4. Data Story ----------
let storyLoaded = false;
document.querySelector('.nav-item[data-page="story"]').addEventListener("click", loadStory);

async function loadStory() {
  if (storyLoaded) return;
  storyLoaded = true;
  const body = document.getElementById("story-body");
  try {
    const res = await fetch(`${API}/api/story`);
    if (!res.ok) throw new Error(`/api/story returned ${res.status}`);
    const d = await res.json();
    document.getElementById("st-total").textContent = d.total.toLocaleString();
    const chapters = [...new Set(d.questions.map(q => q.chapter))];
    body.innerHTML = chapters.map((c, n) => `
      <div class="chapter" id="chapter-${n}">
        <p class="eyebrow">Chapter ${n + 1}</p><h2>${c}</h2>
        ${d.questions.map((q, i) => q.chapter !== c ? "" : `
          <article class="card qa">
            <div><h3>${q.question}</h3><p class="answer">${q.answer}</p><p class="note">${q.note}</p></div>
            <div><p class="label">${q.unit}</p><div class="story-chart"><canvas id="q${i}"></canvas></div></div>
          </article>`).join("")}
      </div>`).join("");

    const nav = document.getElementById("story-nav");
    nav.innerHTML = chapters.map((c, n) => `<button class="btn-ghost" data-ch="${n}">${n + 1}. ${c}</button>`).join("");
    nav.querySelectorAll("button").forEach(b => b.addEventListener("click", () =>
      document.getElementById(`chapter-${b.dataset.ch}`).scrollIntoView({ behavior: "smooth" })));

    const palette = [COLORS.teal, COLORS.blue, "#CBD5E1"];
    d.questions.forEach((q, i) => {
      const two = q.labels.length === 2;
      const round = two || q.type === "doughnut";
      const long = q.labels.some(l => l.length > 14);
      const colors = q.labels[0] === "Low" ? q.labels.map(l => COLORS[l]) : round ? palette
        : q.unit === "% High risk" ? COLORS.High : COLORS.teal;
      new Chart(`q${i}`, {
        type: two ? "pie" : q.type,
        data: { labels: two ? q.labels.map((l, j) => `${l}: ${q.values[j]}%`) : q.labels,
        datasets: [{ label: q.unit, data: q.values, backgroundColor: colors, borderWidth: 0 }] },
        options: { maintainAspectRatio: false, indexAxis: long && !round ? "y" : "x",
                   plugins: { legend: { display: round, position: "bottom" } } },
      });
    });
  } catch (err) {
    storyLoaded = false;
    body.innerHTML = `<p class="warning">Could not load the story (${err.message}). Restart python server.py and click Data Story again.</p>`;
  }
}
// ---------- 5. Chatbot ----------
const SUGGESTIONS = ["How many patients?", "Male vs female?", "Risk by stage?", "Who got chemo?", "What are B symptoms?"];

document.body.insertAdjacentHTML("beforeend", `
  <button id="chat-toggle">💬</button>
  <div id="chat-box" class="hidden">
    <div class="chat-head">RiskSense Assistant</div>
    <div id="chat-log"><div class="msg bot">Hi! Ask me about the data, in English or Arabic.</div></div>
    <div id="chat-questions">${SUGGESTIONS.map(q => `<button type="button">${q}</button>`).join("")}</div>
    <form id="chat-form"><input id="chat-input" placeholder="Type your question…" autocomplete="off" maxlength="300"><button>Send</button></form>
  </div>`);

function addMessage(text, who) {
  const log = document.getElementById("chat-log");
  const div = document.createElement("div");
  div.className = `msg ${who}`;
  div.dir = "auto";
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

async function ask(question) {
  addMessage(question, "user");
  try {
    const res = await fetch(`${API}/api/chat`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message: question }),
    });
    if (!res.ok) throw new Error();
    addMessage((await res.json()).answer, "bot");
  } catch {
    addMessage("I can't reach the server. Is python server.py running?", "bot");
  }
}

document.getElementById("chat-toggle").addEventListener("click", () =>
  document.getElementById("chat-box").classList.toggle("hidden"));
document.getElementById("chat-questions").addEventListener("click", e => {
  if (e.target.tagName === "BUTTON") ask(e.target.textContent);
});
document.getElementById("chat-form").addEventListener("submit", e => {
  e.preventDefault();
  const input = document.getElementById("chat-input");
  if (input.value.trim()) ask(input.value.trim());
  input.value = "";
});