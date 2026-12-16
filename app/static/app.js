let rewardChart = null;
let sensorsChart = null;

// Gestión de pestañas
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-content").forEach((c) => c.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// Actualizar valor visual del slider de pasos
const stepsInput = document.getElementById("steps-input");
const stepsVal = document.getElementById("steps-val");
stepsInput.addEventListener("input", () => {
  stepsVal.textContent = stepsInput.value;
});

function renderCharts(trazas) {
  const ctxRew = document.getElementById("reward-chart").getContext("2d");
  const ctxSen = document.getElementById("sensors-chart").getContext("2d");

  if (rewardChart) rewardChart.destroy();
  if (sensorsChart) sensorsChart.destroy();

  rewardChart = new Chart(ctxRew, {
    type: "line",
    data: {
      labels: trazas.pasos,
      datasets: [{
        label: "Retorno Acumulado",
        data: trazas.retorno,
        borderColor: "#38bdf8",
        backgroundColor: "rgba(56, 189, 248, 0.15)",
        fill: true,
        tension: 0.2,
        pointRadius: 0
      }]
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: "#f1f5f9" } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } }
      }
    }
  });

  sensorsChart = new Chart(ctxSen, {
    type: "line",
    data: {
      labels: trazas.pasos,
      datasets: [
        { label: "Ángulo Torso (rad)", data: trazas.hull_angle, borderColor: "#f59e0b", pointRadius: 0 },
        { label: "Velocidad X", data: trazas.vel_x, borderColor: "#22c55e", pointRadius: 0 },
        { label: "Par Cadera 1", data: trazas.hip_1, borderColor: "#a855f7", pointRadius: 0 }
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: "#f1f5f9" } } },
      scales: {
        x: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } },
        y: { ticks: { color: "#94a3b8" }, grid: { color: "#334155" } }
      }
    }
  });
}

// Ejecutar simulación en vivo
document.getElementById("run-btn").addEventListener("click", async () => {
  const btn = document.getElementById("run-btn");
  const statusBox = document.getElementById("status-box");
  const payload = {
    agent: document.getElementById("agent-select").value,
    env_id: document.getElementById("env-select").value,
    seed: parseInt(document.getElementById("seed-input").value, 10),
    max_steps: parseInt(stepsInput.value, 10)
  };

  btn.disabled = true;
  statusBox.className = "status loading";
  statusBox.textContent = `⏳ Simulando episodio en ${payload.env_id} (seed=${payload.seed})...`;

  try {
    const resp = await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || "Error en el servidor");

    document.getElementById("kpi-reward").textContent = `${data.retorno_total} pts`;
    document.getElementById("kpi-steps").textContent = `${data.pasos} pasos`;
    const kpiState = document.getElementById("kpi-state");
    kpiState.textContent = data.cayo ? "💥 Caída (-100)" : "✅ En pie / Completado";
    kpiState.style.color = data.cayo ? "#ef4444" : "#22c55e";

    document.getElementById("video-placeholder").classList.add("hidden");
    const img = document.getElementById("replay-gif");
    img.src = data.gif_base64;
    img.classList.remove("hidden");

    renderCharts(data.trazas);
    statusBox.className = "status hidden";
  } catch (err) {
    statusBox.className = "status error";
    statusBox.textContent = `❌ ${err.message}`;
  } finally {
    btn.disabled = false;
  }
});

// Cargar métricas oficiales de M3 al iniciar
async function cargarMetricasM3() {
  try {
    const resp = await fetch("/api/metrics");
    if (!resp.ok) return;
    const data = await resp.json();

    const tbody = document.querySelector("#test-table tbody");
    tbody.innerHTML = data.evaluacion_test.map((r) => `
      <tr>
        <td><strong>${r.modelo}</strong></td>
        <td>${r.retorno_medio}</td>
        <td>± ${r.retorno_std}</td>
        <td>${r.retorno_min} / ${r.retorno_max}</td>
        <td>${r.supervivencia_pct}%</td>
        <td>${r.longitud_media}</td>
      </tr>
    `).join("");

    const fallosGrid = document.getElementById("fallos-grid");
    fallosGrid.innerHTML = data.tres_fallos_reales.map((f) => `
      <div class="fallo-card">
        <strong>Fallo #${f.fallo_num} · Seed ${f.seed}</strong>
        <p style="font-size:0.85rem; color:#94a3b8;">
          Retorno: ${f.retorno} pts · Paso: ${f.pasos_hasta_fallo} · Torso: ${f.hull_angle_final_rad} rad
        </p>
        <img src="/${f.gif}" alt="Fallo ${f.fallo_num}" />
      </div>
    `).join("");
  } catch (e) {
    console.warn("No se pudieron cargar las métricas M3:", e);
  }
}

cargarMetricasM3();
