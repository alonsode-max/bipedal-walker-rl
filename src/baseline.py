"""Evaluación de políticas baseline (Aleatoria y Heurística) - Módulo 2 Mínimo 2."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np


def politica_heuristica(paso: int) -> np.ndarray:
    """Controlador sinusoidal en lazo abierto que alterna caderas y rodillas."""
    fase = paso * 0.15
    cadera_1 = 0.6 * np.sin(fase)
    rodilla_1 = -0.5 * np.cos(fase)
    cadera_2 = 0.6 * np.sin(fase + np.pi)
    rodilla_2 = -0.5 * np.cos(fase + np.pi)
    return np.array([cadera_1, rodilla_1, cadera_2, rodilla_2], dtype=np.float32)


def evaluar_baseline(tipo: str, n_episodios: int = 20, seed_base: int = 2000) -> dict:
    env = gym.make("BipedalWalker-v3")
    retornos, longitudes, caidas = [], [], 0

    for i in range(n_episodios):
        _obs, _ = env.reset(seed=seed_base + i)
        env.action_space.seed(seed_base + i)
        done = False
        retorno_ep = 0.0
        pasos = 0

        while not done:
            if tipo == "aleatoria":
                accion = env.action_space.sample()
            elif tipo == "heuristica":
                accion = politica_heuristica(pasos)
            else:
                raise ValueError(f"Tipo de baseline desconocido: {tipo}")

            _obs, rew, terminated, truncated, _ = env.step(accion)
            retorno_ep += float(rew)
            pasos += 1
            done = terminated or truncated
            if terminated and rew <= -100.0:
                caidas += 1

        retornos.append(retorno_ep)
        longitudes.append(pasos)

    env.close()
    return {
        "modelo": f"baseline_{tipo}",
        "episodios": n_episodios,
        "semillas": f"{seed_base}..{seed_base + n_episodios - 1}",
        "retorno_medio": round(float(np.mean(retornos)), 2),
        "retorno_std": round(float(np.std(retornos)), 2),
        "supervivencia_pct": round(100.0 * (1.0 - caidas / n_episodios), 1),
        "longitud_media": round(float(np.mean(longitudes)), 1),
    }


if __name__ == "__main__":
    res_aleatoria = evaluar_baseline("aleatoria")
    res_heuristica = evaluar_baseline("heuristica")
    resultados = {"aleatoria": res_aleatoria, "heuristica": res_heuristica}
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/baselines_val.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
