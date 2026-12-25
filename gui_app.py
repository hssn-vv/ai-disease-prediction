"""
gui_app.py

Browser-based GUI for the AI-Based Disease Prediction System.

Run:
python3 gui_app.py

Then open:
http://127.0.0.1:8000
"""

import json
import os
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


PROJECT_DIR = Path(__file__).resolve().parent
VENV_PYTHON = PROJECT_DIR / ".venv" / "bin" / "python"
VENV_DIR = PROJECT_DIR / ".venv"

if (VENV_PYTHON.exists() or VENV_PYTHON.is_symlink()) and Path(sys.prefix).resolve() != VENV_DIR.resolve():
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), *sys.argv])

from model_backend import DiseasePredictionSystem, display_text


HOST = "127.0.0.1"
DEFAULT_PORT = 8000


SYSTEM = DiseasePredictionSystem()


def find_available_port(start_port):
    """Find a local port so the GUI can start even if 8000 is busy."""
    port = start_port

    while port < start_port + 50:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind((HOST, port))
                return port
            except OSError:
                port += 1

    raise RuntimeError("No available local port found.")


def json_response(handler, data, status=200):
    body = json.dumps(data).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def html_response(handler, html):
    body = html.encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def bad_request(handler, message):
    json_response(handler, {"error": message}, status=400)


class GUIRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/":
            html_response(self, INDEX_HTML)
            return

        if path == "/api/bootstrap":
            summary = SYSTEM.get_dataset_summary()
            symptoms = [
                {"id": symptom, "name": display_text(symptom)}
                for symptom in SYSTEM.all_symptoms
            ]
            json_response(
                self,
                {
                    "summary": summary,
                    "symptoms": symptoms,
                    "accuracy": {
                        "decision_tree": SYSTEM.dt_accuracy,
                        "knn": SYSTEM.knn_accuracy,
                    },
                },
            )
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        path = urlparse(self.path).path

        if path != "/api/predict":
            self.send_error(404, "Not found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            bad_request(self, "Invalid JSON payload.")
            return

        selected = payload.get("symptoms", [])

        if not isinstance(selected, list):
            bad_request(self, "Symptoms must be a list.")
            return

        selected_symptoms = {
            symptom for symptom in selected
            if symptom in SYSTEM.all_symptoms
        }

        if not selected_symptoms:
            bad_request(self, "Please select at least one valid symptom.")
            return

        result = SYSTEM.predict(selected_symptoms)
        final_disease = result["final_disease"]

        response = {
            "decision_tree": result["decision_tree"],
            "decision_tree_confidence": result["decision_tree_confidence"],
            "knn": result["knn"],
            "knn_confidence": result["knn_confidence"],
            "dataset_match": {
                "disease": result["dataset_match"]["disease"],
                "score": result["dataset_match"]["score"],
                "matched_symptoms": [
                    display_text(symptom)
                    for symptom in result["dataset_match"]["matched_symptoms"]
                ],
                "total_symptoms": result["dataset_match"]["total_symptoms"],
            },
            "severity": {
                "score": result["severity"]["score"],
                "level": result["severity"]["level"],
                "weights": {
                    display_text(symptom): weight
                    for symptom, weight in result["severity"]["weights"].items()
                },
            },
            "selected_model": result["selected_model"],
            "prediction_confidence": result["prediction_confidence"],
            "final_disease": final_disease,
            "final_reason": result["final_reason"],
            "description": SYSTEM.get_description(final_disease),
            "precautions": SYSTEM.get_precautions(final_disease),
        }

        json_response(self, response)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>AI Disease Prediction System</title>
  <style>
    :root {
      --bg: #f4f7f8;
      --panel: #ffffff;
      --ink: #17202a;
      --muted: #64707d;
      --line: #dbe4e8;
      --brand: #0f766e;
      --brand-dark: #115e59;
      --accent: #d97706;
      --danger: #b42318;
      --soft: #e7f5f3;
      --shadow: 0 16px 40px rgba(23, 32, 42, 0.08);
    }

    * {
      box-sizing: border-box;
    }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--ink);
      font-family: Arial, Helvetica, sans-serif;
    }

    button,
    input {
      font: inherit;
    }

    button {
      border: 0;
      cursor: pointer;
    }

    .app {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }

    header {
      background: #102a2c;
      color: #ffffff;
      padding: 22px 28px;
      border-bottom: 5px solid var(--brand);
    }

    .header-inner {
      max-width: 1180px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      gap: 18px;
      align-items: center;
    }

    h1 {
      margin: 0 0 5px;
      font-size: 28px;
      letter-spacing: 0;
    }

    .subtitle {
      color: #c9d8da;
      margin: 0;
      font-size: 14px;
    }

    .summary {
      display: grid;
      grid-template-columns: repeat(3, minmax(86px, 1fr));
      gap: 8px;
      min-width: 320px;
    }

    .summary-item {
      border: 1px solid rgba(255, 255, 255, 0.18);
      padding: 10px 12px;
      background: rgba(255, 255, 255, 0.06);
      border-radius: 8px;
    }

    .summary-value {
      display: block;
      font-size: 20px;
      font-weight: 700;
    }

    .summary-label {
      display: block;
      color: #c9d8da;
      font-size: 12px;
      margin-top: 2px;
    }

    main {
      max-width: 1180px;
      width: 100%;
      margin: 0 auto;
      padding: 24px 28px 34px;
      display: grid;
      grid-template-columns: minmax(300px, 380px) 1fr;
      gap: 22px;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      min-width: 0;
    }

    .panel-header {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
      display: flex;
      justify-content: space-between;
      gap: 12px;
      align-items: center;
    }

    h2 {
      margin: 0;
      font-size: 18px;
      letter-spacing: 0;
    }

    .count {
      color: var(--muted);
      font-size: 13px;
      white-space: nowrap;
    }

    .search-area {
      padding: 16px 18px;
      border-bottom: 1px solid var(--line);
    }

    .search-area input {
      width: 100%;
      border: 1px solid #bccbd1;
      border-radius: 8px;
      padding: 12px 13px;
      color: var(--ink);
      background: #ffffff;
      outline: none;
    }

    .search-area input:focus {
      border-color: var(--brand);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, 0.15);
    }

    .symptom-list {
      height: 430px;
      overflow: auto;
      padding: 8px;
    }

    .symptom-button {
      width: 100%;
      text-align: left;
      padding: 10px 11px;
      background: transparent;
      color: var(--ink);
      border-radius: 7px;
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
    }

    .symptom-button:hover {
      background: #edf4f5;
    }

    .symptom-button.selected {
      background: var(--soft);
      color: var(--brand-dark);
      font-weight: 700;
    }

    .plus {
      color: var(--brand);
      font-weight: 700;
    }

    .workspace {
      display: grid;
      gap: 18px;
      align-content: start;
      min-width: 0;
    }

    .selected-area {
      padding: 16px 18px 18px;
    }

    .chips {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      min-height: 42px;
    }

    .chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border-radius: 999px;
      background: #eef7f6;
      color: var(--brand-dark);
      border: 1px solid #b8dfda;
      padding: 7px 10px;
      font-size: 13px;
      max-width: 100%;
    }

    .chip button {
      width: 18px;
      height: 18px;
      border-radius: 999px;
      background: var(--brand);
      color: #ffffff;
      line-height: 18px;
      padding: 0;
      flex: 0 0 auto;
    }

    .empty {
      color: var(--muted);
      padding-top: 10px;
      font-size: 14px;
    }

    .actions {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      margin-top: 16px;
    }

    .primary,
    .secondary {
      border-radius: 8px;
      padding: 11px 15px;
      min-height: 42px;
    }

    .primary {
      background: var(--brand);
      color: #ffffff;
      font-weight: 700;
    }

    .primary:hover {
      background: var(--brand-dark);
    }

    .primary:disabled {
      background: #8bb6b2;
      cursor: not-allowed;
    }

    .secondary {
      background: #edf1f3;
      color: #2d3a42;
    }

    .result {
      padding: 18px;
    }

    .notice {
      padding: 12px 13px;
      border-radius: 8px;
      margin-bottom: 16px;
      background: #fff8e8;
      color: #6c4700;
      border: 1px solid #f3d39a;
      font-size: 14px;
    }

    .error {
      background: #fff1f0;
      color: var(--danger);
      border-color: #f2bbb6;
    }

    .prediction-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }

    .metric {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 13px;
      background: #fbfdfd;
      min-width: 0;
    }

    .metric-label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 5px;
    }

    .metric-value {
      font-weight: 700;
      font-size: 17px;
      word-break: break-word;
    }

    .final {
      border-left: 5px solid var(--brand);
      background: #f3fbfa;
    }

    .result-section {
      border-top: 1px solid var(--line);
      padding-top: 15px;
      margin-top: 15px;
    }

    .result-section h3 {
      margin: 0 0 8px;
      font-size: 16px;
      letter-spacing: 0;
    }

    .result-section p {
      margin: 0;
      color: #2e3b44;
      line-height: 1.5;
    }

    .precautions {
      margin: 0;
      padding-left: 20px;
      color: #2e3b44;
      line-height: 1.6;
    }

    .accuracy {
      padding: 16px 18px;
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
    }

    .bar {
      height: 9px;
      border-radius: 999px;
      background: #e0e8eb;
      overflow: hidden;
      margin-top: 9px;
    }

    .bar span {
      display: block;
      height: 100%;
      width: 0;
      background: var(--accent);
    }

    @media (max-width: 900px) {
      .header-inner,
      main {
        display: block;
      }

      .summary {
        margin-top: 16px;
        min-width: 0;
      }

      main {
        padding: 18px;
      }

      .workspace {
        margin-top: 18px;
      }

      .prediction-grid {
        grid-template-columns: 1fr;
      }
    }
  </style>
</head>
<body>
  <div class="app">
    <header>
      <div class="header-inner">
        <div>
          <h1>AI Disease Prediction System</h1>
          <p class="subtitle">Decision Tree, k-NN, dataset matching, and symptom severity scoring</p>
        </div>
        <div class="summary">
          <div class="summary-item">
            <span class="summary-value" id="records">-</span>
            <span class="summary-label">Records</span>
          </div>
          <div class="summary-item">
            <span class="summary-value" id="diseases">-</span>
            <span class="summary-label">Diseases</span>
          </div>
          <div class="summary-item">
            <span class="summary-value" id="symptom-total">-</span>
            <span class="summary-label">Symptoms</span>
          </div>
        </div>
      </div>
    </header>

    <main>
      <section class="panel">
        <div class="panel-header">
          <h2>Symptoms</h2>
          <span class="count" id="visible-count">Loading</span>
        </div>
        <div class="search-area">
          <input id="search" type="search" placeholder="Search fever, cough, pain..." autocomplete="off">
        </div>
        <div class="symptom-list" id="symptom-list"></div>
      </section>

      <section class="workspace">
        <div class="panel">
          <div class="panel-header">
            <h2>Selected Symptoms</h2>
            <span class="count" id="selected-count">0 selected</span>
          </div>
          <div class="selected-area">
            <div class="chips" id="chips"></div>
            <div class="empty" id="empty-state">Select symptoms from the list to begin.</div>
            <div class="actions">
              <button class="primary" id="predict" disabled>Predict Disease</button>
              <button class="secondary" id="clear">Clear</button>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2>Model Test Accuracy</h2>
          </div>
          <div class="accuracy">
            <div class="metric">
              <span class="metric-label">Decision Tree</span>
              <span class="metric-value" id="dt-accuracy">-</span>
              <div class="bar"><span id="dt-bar"></span></div>
            </div>
            <div class="metric">
              <span class="metric-label">k-NN</span>
              <span class="metric-value" id="knn-accuracy">-</span>
              <div class="bar"><span id="knn-bar"></span></div>
            </div>
          </div>
        </div>

        <div class="panel">
          <div class="panel-header">
            <h2>Prediction Results</h2>
          </div>
          <div class="result" id="result">
            <div class="notice">This educational project is not a real medical diagnosis system.</div>
            <div class="empty">Prediction results will appear here.</div>
          </div>
        </div>
      </section>
    </main>

  </div>

  <script>
    const state = {
      symptoms: [],
      selected: new Set(),
      query: ""
    };

    const els = {
      records: document.getElementById("records"),
      diseases: document.getElementById("diseases"),
      symptomTotal: document.getElementById("symptom-total"),
      visibleCount: document.getElementById("visible-count"),
      selectedCount: document.getElementById("selected-count"),
      search: document.getElementById("search"),
      symptomList: document.getElementById("symptom-list"),
      chips: document.getElementById("chips"),
      emptyState: document.getElementById("empty-state"),
      predict: document.getElementById("predict"),
      clear: document.getElementById("clear"),
      result: document.getElementById("result"),
      dtAccuracy: document.getElementById("dt-accuracy"),
      knnAccuracy: document.getElementById("knn-accuracy"),
      dtBar: document.getElementById("dt-bar"),
      knnBar: document.getElementById("knn-bar")
    };

    function formatPercent(value) {
      return `${(value * 100).toFixed(2)}%`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    function filteredSymptoms() {
      const query = state.query.trim().toLowerCase();

      if (!query) {
        return state.symptoms;
      }

      return state.symptoms.filter((symptom) => (
        symptom.name.toLowerCase().includes(query) ||
        symptom.id.toLowerCase().includes(query)
      ));
    }

    function renderSymptoms() {
      const visible = filteredSymptoms();
      els.visibleCount.textContent = `${visible.length} shown`;
      els.symptomList.innerHTML = "";

      visible.forEach((symptom) => {
        const button = document.createElement("button");
        button.className = "symptom-button";
        if (state.selected.has(symptom.id)) {
          button.classList.add("selected");
        }
        button.type = "button";
        button.innerHTML = `<span>${escapeHtml(symptom.name)}</span><span class="plus">${state.selected.has(symptom.id) ? "✓" : "+"}</span>`;
        button.addEventListener("click", () => toggleSymptom(symptom.id));
        els.symptomList.appendChild(button);
      });
    }

    function renderSelected() {
      els.chips.innerHTML = "";
      const selectedSymptoms = state.symptoms.filter((symptom) => state.selected.has(symptom.id));

      selectedSymptoms.forEach((symptom) => {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.innerHTML = `<span>${escapeHtml(symptom.name)}</span>`;

        const remove = document.createElement("button");
        remove.type = "button";
        remove.textContent = "×";
        remove.setAttribute("aria-label", `Remove ${symptom.name}`);
        remove.addEventListener("click", () => toggleSymptom(symptom.id));

        chip.appendChild(remove);
        els.chips.appendChild(chip);
      });

      els.selectedCount.textContent = `${selectedSymptoms.length} selected`;
      els.emptyState.style.display = selectedSymptoms.length ? "none" : "block";
      els.predict.disabled = selectedSymptoms.length === 0;
    }

    function toggleSymptom(id) {
      if (state.selected.has(id)) {
        state.selected.delete(id);
      } else {
        state.selected.add(id);
      }

      renderSymptoms();
      renderSelected();
    }

    function renderResult(data) {
      const matched = data.dataset_match.matched_symptoms.length
        ? data.dataset_match.matched_symptoms.map(escapeHtml).join(", ")
        : "No matched symptoms listed";

      const precautions = data.precautions
        .map((item) => `<li>${escapeHtml(item)}</li>`)
        .join("");

      els.result.innerHTML = `
        <div class="notice">This educational project is not a real medical diagnosis system.</div>
        <div class="prediction-grid">
          <div class="metric final">
            <span class="metric-label">Final Disease Result</span>
            <span class="metric-value">${escapeHtml(data.final_disease)}</span>
          </div>
          <div class="metric">
            <span class="metric-label">Selected Model</span>
            <span class="metric-value">${escapeHtml(data.selected_model)}</span>
          </div>
          <div class="metric">
            <span class="metric-label">Prediction Confidence</span>
            <span class="metric-value">${formatPercent(data.prediction_confidence)}</span>
          </div>
        </div>
        <div class="prediction-grid">
          <div class="metric">
            <span class="metric-label">Decision Tree</span>
            <span class="metric-value">${escapeHtml(data.decision_tree)} (${formatPercent(data.decision_tree_confidence)})</span>
          </div>
          <div class="metric">
            <span class="metric-label">k-NN</span>
            <span class="metric-value">${escapeHtml(data.knn)} (${formatPercent(data.knn_confidence)})</span>
          </div>
          <div class="metric">
            <span class="metric-label">Dataset Match</span>
            <span class="metric-value">${escapeHtml(data.dataset_match.disease)}</span>
          </div>
        </div>
        <div class="prediction-grid">
          <div class="metric">
            <span class="metric-label">Dataset Match Score</span>
            <span class="metric-value">${formatPercent(data.dataset_match.score)}</span>
          </div>
          <div class="metric">
            <span class="metric-label">Severity</span>
            <span class="metric-value">${escapeHtml(data.severity.level)} (${data.severity.score})</span>
          </div>
          <div class="metric">
            <span class="metric-label">Matched Symptoms</span>
            <span class="metric-value">${data.dataset_match.matched_symptoms.length}/${data.dataset_match.total_symptoms}</span>
          </div>
        </div>
        <div class="result-section">
          <h3>Reason</h3>
          <p>${escapeHtml(data.final_reason)}</p>
        </div>
        <div class="result-section">
          <h3>Disease Description</h3>
          <p>${escapeHtml(data.description)}</p>
        </div>
        <div class="result-section">
          <h3>Matched Symptoms</h3>
          <p>${matched}</p>
        </div>
        <div class="result-section">
          <h3>Precautions</h3>
          <ol class="precautions">${precautions}</ol>
        </div>
      `;
    }

    function renderError(message) {
      els.result.innerHTML = `
        <div class="notice error">${escapeHtml(message)}</div>
        <div class="empty">Please adjust the selected symptoms and try again.</div>
      `;
    }

    async function predict() {
      els.predict.disabled = true;
      els.predict.textContent = "Predicting...";

      try {
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ symptoms: Array.from(state.selected) })
        });
        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.error || "Prediction failed.");
        }

        renderResult(data);
      } catch (error) {
        renderError(error.message);
      } finally {
        els.predict.textContent = "Predict Disease";
        els.predict.disabled = state.selected.size === 0;
      }
    }

    async function bootstrap() {
      try {
        const response = await fetch("/api/bootstrap");
        const data = await response.json();

        state.symptoms = data.symptoms;
        els.records.textContent = data.summary.records;
        els.diseases.textContent = data.summary.diseases;
        els.symptomTotal.textContent = data.summary.symptoms;
        els.dtAccuracy.textContent = formatPercent(data.accuracy.decision_tree);
        els.knnAccuracy.textContent = formatPercent(data.accuracy.knn);
        els.dtBar.style.width = formatPercent(data.accuracy.decision_tree);
        els.knnBar.style.width = formatPercent(data.accuracy.knn);

        renderSymptoms();
        renderSelected();
      } catch (error) {
        renderError("Could not load project data. Check that dependencies and CSV files are available.");
      }
    }

    els.search.addEventListener("input", (event) => {
      state.query = event.target.value;
      renderSymptoms();
    });

    els.predict.addEventListener("click", predict);

    els.clear.addEventListener("click", () => {
      state.selected.clear();
      renderSymptoms();
      renderSelected();
    });

    bootstrap();
  </script>
</body>
</html>
"""


def main():
    port = find_available_port(DEFAULT_PORT)
    server = ThreadingHTTPServer((HOST, port), GUIRequestHandler)
    url = f"http://{HOST}:{port}"

    print("\nAI Disease Prediction GUI is running.", flush=True)
    print(f"Open this URL: {url}", flush=True)
    print("Press Ctrl+C to stop the server.\n", flush=True)

    threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GUI server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
