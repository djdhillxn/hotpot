// Local viewer for the quiz export (schema v1) written by export_quiz_data.py.
// Loads quiz_data.json when present, otherwise the bundled sample.
let examples = [];

document.addEventListener("DOMContentLoaded", () => {
  fetch("quiz_data.json")
    .then((res) => (res.ok ? res.json() : Promise.reject(new Error(res.statusText))))
    .catch(() => fetch("sample_quiz_data.json").then((res) => res.json()))
    .then((data) => {
      examples = data.examples || [];
      renderSidebar();
      if (examples.length > 0) {
        selectQuestion(0);
      }
    })
    .catch((err) => {
      console.error("Could not load quiz data:", err);
    });
});

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function renderSidebar() {
  const listEl = document.getElementById("questionList");
  listEl.replaceChildren();

  examples.forEach((item, index) => {
    const li = el("li", "question-item");
    if (index === 0) li.classList.add("active");

    const exact = item.scores && item.scores.answer_em;
    const title = el("div");
    title.appendChild(el("strong", "", item.question));
    li.appendChild(title);
    li.appendChild(el("span", `badge ${exact ? "badge-pass" : "badge-fail"}`, exact ? "EM Match" : "Miss"));

    li.addEventListener("click", () => {
      document.querySelectorAll(".question-item").forEach((node) => node.classList.remove("active"));
      li.classList.add("active");
      selectQuestion(index);
    });

    listEl.appendChild(li);
  });
}

function selectQuestion(index) {
  const q = examples[index];
  if (!q) return;

  const jointF1 = q.scores ? q.scores.joint_f1 : null;
  document.getElementById("targetQuestion").textContent = q.question;
  document.getElementById("predictedAnswer").textContent = q.agent_answer;
  document.getElementById("groundTruth").textContent = q.gold_answer;
  document.getElementById("jointF1").textContent = jointF1 === null || jointF1 === undefined ? "-" : jointF1.toFixed(2);
  document.getElementById("totalSteps").textContent = q.tool_steps;

  const stepsContainer = document.getElementById("stepsContainer");
  stepsContainer.replaceChildren();

  (q.steps || []).forEach((s) => {
    const card = el("div", "step-card");
    card.appendChild(el("div", "step-header", `Step ${s.n}: ${s.action}`));

    const thought = el("div", "thought-box");
    thought.appendChild(el("strong", "", "Thought: "));
    thought.appendChild(document.createTextNode(s.thought));
    card.appendChild(thought);

    const action = el("div", "action-box");
    action.appendChild(el("strong", "", "Action: "));
    action.appendChild(document.createTextNode(s.action));
    card.appendChild(action);

    if (s.observation) {
      const obs = el("div", "obs-box");
      obs.appendChild(el("strong", "", "Observation:"));
      obs.appendChild(el("pre", "", s.observation));
      card.appendChild(obs);
    }

    stepsContainer.appendChild(card);
  });
}
