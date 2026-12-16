"""Backend FastAPI para la interfaz web HTML/CSS/JS (Módulo 4)."""

import base64
import json
import sys
import tempfile
from pathlib import Path
from typing import Literal

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))
from src.baseline import politica_heuristica

app = FastAPI(title="BipedalWalker-v3 RL Studio API")

# Servir archivos estáticos (CSS, JS) y artefactos (GIFs de fallos, gráficas docs)
app.mount("/static", StaticFiles(directory=ROOT_DIR / "app" / "static"), name="static")
if (ROOT_DIR / "artifacts").exists():
    app.mount("/artifacts", StaticFiles(directory=ROOT_DIR / "artifacts"), name="artifacts")
if (ROOT_DIR / "docs").exists():
    app.mount("/docs", StaticFiles(directory=ROOT_DIR / "docs"), name="docs")

_MODEL_CACHE: dict = {}


class SimulationRequest(BaseModel):
    agent: Literal["ppo_123", "ppo_42", "sac_42", "heuristica", "aleatoria"] = "ppo_123"
    env_id: Literal["BipedalWalker-v3", "BipedalWalkerHardcore-v3"] = "BipedalWalker-v3"
    seed: int = Field(default=1000, ge=0, le=99999)
    max_steps: int = Field(default=1200, ge=100, le=1600)


def obtener_modelo(agent: str):
    if agent in _MODEL_CACHE:
        return _MODEL_CACHE[agent]

    rutas = {
        "ppo_123": (PPO, ROOT_DIR / "artifacts/ppo_seed123"),
        "ppo_42": (PPO, ROOT_DIR / "artifacts/ppo_seed42"),
        "sac_42": (SAC, ROOT_DIR / "artifacts/sac_seed42"),
    }
    if agent not in rutas:
        return None, None

    cls, carpeta = rutas[agent]
    model_file = carpeta / "best_model.zip"
    vec_file = carpeta / "vec_normalize.pkl"
    if not model_file.exists():
        raise FileNotFoundError(f"No se encontró el modelo entrenado en {model_file}")

    modelo = cls.load(model_file, device="cpu")
    _MODEL_CACHE[agent] = (modelo, vec_file)
    return modelo, vec_file


@app.get("/")
def servir_index():
    from fastapi.responses import FileResponse
    return FileResponse(ROOT_DIR / "app" / "static" / "index.html")


@app.get("/api/metrics")
def obtener_metricas_m3():
    m3_file = ROOT_DIR / "artifacts" / "M3_evaluacion_test.json"
    if not m3_file.exists():
        raise HTTPException(status_code=404, detail="No se encontró M3_evaluacion_test.json")
    return json.loads(m3_file.read_text(encoding="utf-8"))


@app.post("/api/simulate")
def ejecutar_simulacion(req: SimulationRequest):
    try:
        modelo, vec_path = obtener_modelo(req.agent)

        def _init():
            env = gym.make(req.env_id, render_mode="rgb_array")
            env.reset(seed=req.seed)
            return env

        venv = DummyVecEnv([_init])
        if vec_path and vec_path.exists():
            venv = VecNormalize.load(str(vec_path), venv)
            venv.training = False
            venv.norm_reward = False

        obs = venv.reset()
        frames = []
        hist_rew, hist_hull, hist_velx, hist_hip1 = [], [], [], []
        retorno_acum = 0.0
        cayo = False

        for paso in range(req.max_steps):
            if paso % 3 == 0:
                frames.append(venv.envs[0].render())

            obs_raw = venv.get_original_obs()[0] if isinstance(venv, VecNormalize) else obs[0]
            hist_hull.append(round(float(obs_raw[0]), 3))
            hist_velx.append(round(float(obs_raw[2]), 3))

            if modelo is not None:
                accion, _ = modelo.predict(obs, deterministic=True)
            elif req.agent == "heuristica":
                accion = np.array([politica_heuristica(paso)])
            else:
                venv.action_space.seed(req.seed + paso)
                accion = np.array([venv.action_space.sample()])

            hist_hip1.append(round(float(accion[0][0]), 3))
            obs, rew, dones, _ = venv.step(accion)
            r_raw = float(venv.get_original_reward()[0]) if isinstance(venv, VecNormalize) else float(rew[0])
            retorno_acum += r_raw
            hist_rew.append(round(retorno_acum, 2))

            if bool(dones[0]):
                if r_raw <= -50.0:
                    cayo = True
                break

        venv.close()

        with tempfile.NamedTemporaryFile(suffix=".gif", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        imageio.mimsave(tmp_path, frames, fps=22)
        gif_b64 = base64.b64encode(tmp_path.read_bytes()).decode("utf-8")
        tmp_path.unlink(missing_ok=True)

        # Submuestrear trazas a max 200 puntos para respuesta ágil en el navegador
        step_sub = max(1, len(hist_rew) // 200)
        indices = list(range(0, len(hist_rew), step_sub))

        return {
            "retorno_total": round(retorno_acum, 2),
            "pasos": len(hist_rew),
            "cayo": cayo,
            "gif_base64": f"data:image/gif;base64,{gif_b64}",
            "trazas": {
                "pasos": indices,
                "retorno": [hist_rew[i] for i in indices],
                "hull_angle": [hist_hull[i] for i in indices],
                "vel_x": [hist_velx[i] for i in indices],
                "hip_1": [hist_hip1[i] for i in indices],
            },
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Error en simulación: {exc}") from exc
