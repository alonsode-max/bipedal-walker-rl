# BipedalWalker-v3 — Sistema Completo de Deep Reinforcement Learning

Proyecto final de **Inteligencia Artificial I (Curso 2026)**. Entrenamiento, interpretabilidad (XAI), visualización interactiva y automatización reproducible de un agente bípedo de control continuo sobre `BipedalWalker-v3` (Gymnasium / Box2D).

## 1. Requisitos de Sistema y Arranque Reproducible (`uv`)

La simulación física en Box2D y la exportación de replays requieren `swig`, compilador C++ y `ffmpeg`:

* **Fedora / Nobara:** `sudo dnf install -y swig gcc-c++ python3-devel ffmpeg`
* **Ubuntu / Debian:** `sudo apt-get install -y swig build-essential python3-dev ffmpeg`

Instalación del entorno aislado con `uv`:

```bash
uv python install 3.11
uv sync
```

## 2. Runbook de Evaluación Rápida (< 2 minutos)

1. **Lanzar la interfaz visual interactiva (Módulo 4):**
   ```bash
   uv run uvicorn app.server:app --host 0.0.0.0 --port 8000
   ```
   Abre **`http://localhost:8000`** en el navegador para simular en vivo los modelos entrenados sobre cualquier semilla o en `BipedalWalkerHardcore-v3`, inspeccionar trazas físicas y revisar los 3 fallos reales con GIF.

2. **Ejecutar el pipeline completo de extremo a extremo (Módulo 5):**
   ```bash
   uv run python -m src.pipeline --quick
   ```

3. **Ejecutar Linter y Tests de No-Regresión (CI):**
   ```bash
   uv run ruff check src/ app/ tests/ && uv run pytest -v
   ```

## 3. Resultados Principales en Test Intocable (`seeds 1000..1049`, $N=50$)

| Modelo | Retorno Medio | Supervivencia | Observación |
| :--- | :--- | :--- | :--- |
| Baseline Aleatoria | $-103.44 \pm 18.20$ | $28.0\%$ | Caída temprana sin control |
| Baseline Heurística | $-111.58 \pm 0.05$ | $0.0\%$ | Oscilación sin retroalimentación |
| SAC (`seed 42`) | $-37.25 \pm 19.05$ | $100.0\%$ | Conservador (no avanza por `VecNormalize` off-policy) |
| **PPO Best (`seed 123`)** | **$275.87 \pm 51.39$** | **$92.0\%$** | Máximo de **294.77 pts**; marcha arrodillada rápida |

## 4. Estructura del Repositorio

* `docs/`: Informes técnicos (`M1_informe_eleccion.md`, `M1_auditoria_entorno.md`, `M2_arquitectura.md`, `M3_analisis_errores.md`) y gráficas comparativas.
* `src/`: Código modular (`audit_env.py`, `preprocess_study.py`, `baseline.py`, `train.py`, `evaluate_xai.py`, `pipeline.py`).
* `app/`: Aplicación web interactiva en HTML/CSS/JS (`app/static/`) servida vía FastAPI (`app/server.py`).
* `artifacts/`: Modelos entrenados (`ppo_seed123`, `sac_seed42`), registro `runs.csv`, evaluación `M3_evaluacion_test.json` y GIFs de fallos.
* `tests/` & `.github/workflows/`: Suite `pytest` (smoke test + no-regresión) e integración continua.