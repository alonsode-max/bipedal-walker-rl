
"""Auditoría inicial del entorno BipedalWalker-v3 (Módulo 1)."""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np


def auditar_entorno(env_id: str = "BipedalWalker-v3", n_episodios: int = 100, seed_base: int = 1000) -> dict:
    """Ejecuta n_episodios con política aleatoria y extrae estadísticas de calidad y espacios."""
    env = gym.make(env_id)

    obs_space = {
        "shape": env.observation_space.shape,
        "dtype": str(env.observation_space.dtype),
        "low_sample": env.observation_space.low[:4].tolist(),
        "high_sample": env.observation_space.high[:4].tolist(),
    }
    act_space = {
        "shape": env.action_space.shape,
        "dtype": str(env.action_space.dtype),
        "low": env.action_space.low.tolist(),
        "high": env.action_space.high.tolist(),
    }

    retornos = []
    longitudes = []
    caidas = 0
    nan_detectados = 0
    observaciones_muestra = []

    for i in range(n_episodios):
        obs, _ = env.reset(seed=seed_base + i)
        env.action_space.seed(seed_base + i)
        done = False
        retorno_ep = 0.0
        pasos = 0

        while not done:
            if np.isnan(obs).any() or np.isinf(obs).any():
                nan_detectados += 1
            if pasos == 0:
                observaciones_muestra.append(obs)

            accion = env.action_space.sample()
            obs, recompensa, terminated, truncated, _ = env.step(accion)
            retorno_ep += float(recompensa)
            pasos += 1
            done = terminated or truncated

            if terminated and recompensa <= -100.0:
                caidas += 1

        retornos.append(retorno_ep)
        longitudes.append(pasos)

    env.close()

    matriz_obs = np.array(observaciones_muestra)
    resumen = {
        "entorno": env_id,
        "episodios_auditados": n_episodios,
        "rango_semillas_test": f"{seed_base}..{seed_base + n_episodios - 1}",
        "espacio_observacion": obs_space,
        "espacio_accion": act_space,
        "retorno_medio": round(float(np.mean(retornos)), 2),
        "retorno_std": round(float(np.std(retornos)), 2),
        "retorno_min": round(float(np.min(retornos)), 2),
        "retorno_max": round(float(np.max(retornos)), 2),
        "longitud_media_pasos": round(float(np.mean(longitudes)), 1),
        "tasa_caidas_pct": round((caidas / n_episodios) * 100.0, 1),
        "valores_nan_inf": nan_detectados,
        "rango_obs_inicial_min": round(float(matriz_obs.min()), 3),
        "rango_obs_inicial_max": round(float(matriz_obs.max()), 3),
    }
    return resumen


if __name__ == "__main__":
    resultado = auditar_entorno()
    print(json.dumps(resultado, indent=2, ensure_ascii=False))
    Path("docs").mkdir(exist_ok=True)
    Path("docs/M1_auditoria_raw.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8"
    )