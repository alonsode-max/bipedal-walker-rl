"""Pipeline automatizado de extremo a extremo (Módulo 5)."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

from src.audit_env import auditar_entorno
from src.baseline import evaluar_baseline
from src.train import entrenar_agente, graficar_comparativa_curvas


def seleccionar_mejor_artefacto():
    runs_csv = Path("artifacts/runs.csv")
    if not runs_csv.exists():
        return
    df = pd.read_csv(runs_csv)
    mejor = df.sort_values("val_reward_max", ascending=False).iloc[0]
    run_dir = Path("artifacts") / str(mejor["run_id"])
    if (run_dir / "best_model.zip").exists():
        shutil.copy2(run_dir / "best_model.zip", "artifacts/best_model.zip")
        shutil.copy2(run_dir / "vec_normalize.pkl", "artifacts/best_vec_normalize.pkl")
        print(f"[Pipeline] Mejor artefacto seleccionado: {mejor['run_id']} (Val Max: {mejor['val_reward_max']})")


def ejecutar_pipeline(quick: bool = True):
    print("=== 1/4 Auditoría del entorno (M1) ===")
    n_ep_audit = 10 if quick else 100
    res_audit = auditar_entorno(n_episodios=n_ep_audit)
    Path("docs").mkdir(exist_ok=True)
    Path("docs/M1_auditoria_raw.json").write_text(
        json.dumps(res_audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== 2/4 Evaluación de Baselines (M2) ===")
    evaluar_baseline("aleatoria", n_episodios=5 if quick else 20)

    print("=== 3/4 Entrenamiento y Registro en runs.csv (M2/M5) ===")
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    entrenar_agente("ppo", cfg, seed=42, quick=quick)
    graficar_comparativa_curvas()

    print("=== 4/4 Selección automática de artefacto para Demo (M4/M5) ===")
    seleccionar_mejor_artefacto()
    print("=== Pipeline completado con éxito ===")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Ejecución rápida para CI y verificación")
    args = parser.parse_args()
    ejecutar_pipeline(quick=args.quick)
