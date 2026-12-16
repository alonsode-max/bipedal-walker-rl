"""Smoke tests y tests de no-regresión de métricas (Módulo 5)."""

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.server import app
from src.audit_env import auditar_entorno
from src.pipeline import ejecutar_pipeline


def test_auditoria_sin_nans():
    res = auditar_entorno(n_episodios=5, seed_base=1000)
    assert res["valores_nan_inf"] == 0
    assert list(res["espacio_observacion"]["shape"]) == [24]
    assert list(res["espacio_accion"]["shape"]) == [4]


def test_smoke_pipeline_y_web_html():
    ejecutar_pipeline(quick=True)
    assert Path("artifacts/runs.csv").exists()
    assert Path("app/static/index.html").exists()
    assert Path("app/static/styles.css").exists()
    assert Path("app/static/app.js").exists()

    client = TestClient(app)
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert "BipedalWalker-v3" in resp_home.text


def test_no_regresion_metricas():
    m3_json = Path("artifacts/M3_evaluacion_test.json")
    if m3_json.exists():
        data = json.loads(m3_json.read_text(encoding="utf-8"))
        scores = {row["modelo"]: row["retorno_medio"] for row in data["evaluacion_test"]}
        assert scores["PPO Best (seed 123)"] > scores["Baseline Aleatoria"] + 200.0
        assert scores["PPO Best (seed 123)"] >= 250.0
