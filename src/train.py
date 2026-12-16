"""Entrenamiento de agentes PPO y SAC para BipedalWalker-v3 (Módulo 2)."""

import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import yaml
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from torch import nn


def crear_entorno_vectorizado(env_id: str, n_envs: int, seed_base: int, training: bool = True):
    def make_env(rank: int):
        def _init():
            env = gym.make(env_id)
            env = Monitor(env)
            env.reset(seed=seed_base + rank)
            return env
        return _init

    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    vec_env = vec_cls([make_env(i) for i in range(n_envs)])
    vec_env = VecNormalize(
        vec_env,
        norm_obs=True,
        norm_reward=training,
        clip_obs=10.0,
        clip_reward=10.0,
        training=training,
    )
    return vec_env


def registrar_run(fila: dict, ruta_csv: Path = Path("artifacts/runs.csv")):
    ruta_csv.parent.mkdir(parents=True, exist_ok=True)
    existe = ruta_csv.exists()
    with ruta_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fila.keys()))
        if not existe:
            writer.writeheader()
        writer.writerow(fila)


def entrenar_agente(algo: str, cfg: dict, seed: int = 42, quick: bool = False):
    inicio = time.time()
    env_id = cfg["env_id"]
    n_envs = 2 if quick else cfg["n_envs"]

    train_env = crear_entorno_vectorizado(env_id, n_envs=n_envs, seed_base=seed, training=True)
    eval_env = crear_entorno_vectorizado(env_id, n_envs=1, seed_base=cfg["val_seeds_start"], training=False)

    run_id = f"{algo}_seed{seed}"
    run_dir = Path("artifacts") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    eval_freq = 2000 if quick else max(10000 // n_envs, 2000)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(run_dir),
        log_path=str(run_dir),
        eval_freq=eval_freq,
        n_eval_episodes=5 if quick else cfg["val_episodes"],
        deterministic=True,
        verbose=0,
    )

    if algo == "ppo":
        p = cfg["ppo"]
        timesteps = 10000 if quick else p["total_timesteps"]
        act_fn = nn.Tanh if p["activation"] == "tanh" else nn.ReLU
        modelo = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=p["learning_rate"],
            n_steps=256 if quick else p["n_steps"],
            batch_size=p["batch_size"],
            n_epochs=p["n_epochs"],
            gamma=p["gamma"],
            gae_lambda=p["gae_lambda"],
            clip_range=p["clip_range"],
            ent_coef=p["ent_coef"],
            policy_kwargs={"net_arch": p["net_arch"], "activation_fn": act_fn},
            seed=seed,
            device="cpu",  # MLP pequeño en Box2D es más rápido en CPU vectorizado que transfiriendo a GPU
            verbose=1,
        )
    elif algo == "sac":
        s = cfg["sac"]
        timesteps = 10000 if quick else s["total_timesteps"]
        act_fn = nn.ReLU if s["activation"] == "relu" else nn.Tanh
        modelo = SAC(
            "MlpPolicy",
            train_env,
            learning_rate=s["learning_rate"],
            buffer_size=10000 if quick else s["buffer_size"],
            batch_size=s["batch_size"],
            tau=s["tau"],
            gamma=s["gamma"],
            ent_coef=s["ent_coef"],
            policy_kwargs={"net_arch": s["net_arch"], "activation_fn": act_fn},
            seed=seed,
            device="auto",
            verbose=1,
        )
    else:
        raise ValueError(f"Algoritmo no soportado: {algo}")

    modelo.learn(total_timesteps=timesteps, callback=eval_callback)

    # Guardar modelo final y estadísticas de normalización
    modelo.save(run_dir / "final_model.zip")
    train_env.save(run_dir / "vec_normalize.pkl")

    # Leer métricas de evaluación registradas
    eval_npz = np.load(run_dir / "evaluations.npz")
    mean_rewards = eval_npz["results"].mean(axis=1)
    mejor_retorno = float(np.max(mean_rewards))
    ultimo_retorno = float(mean_rewards[-1])

    duracion = round(time.time() - inicio, 1)
    registrar_run({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "algoritmo": algo.upper(),
        "seed": seed,
        "timesteps": timesteps,
        "val_reward_max": round(mejor_retorno, 2),
        "val_reward_last": round(ultimo_retorno, 2),
        "duracion_seg": duracion,
        "modo": "quick" if quick else "full",
    })

    train_env.close()
    eval_env.close()
    print(f"[{run_id}] Finalizado en {duracion}s | Mejor retorno val: {mejor_retorno:.2f}")
    return run_dir


def graficar_comparativa_curvas():
    _fig, ax = plt.subplots(figsize=(10, 5))
    colores = {"ppo": "#1f77b4", "sac": "#ff7f0e"}
    encontrado = False

    for algo in ["ppo", "sac"]:
        archivos = sorted(Path("artifacts").glob(f"{algo}_seed*/evaluations.npz"))
        if not archivos:
            continue
        encontrado = True
        series = []
        pasos_ref = None
        for f in archivos:
            data = np.load(f)
            pasos_ref = data["timesteps"]
            series.append(data["results"].mean(axis=1))

        min_len = min(len(s) for s in series)
        matriz = np.array([s[:min_len] for s in series])
        pasos = pasos_ref[:min_len]
        media = matriz.mean(axis=0)
        std = matriz.std(axis=0)

        ax.plot(pasos, media, label=f"{algo.upper()} (n={len(series)} seeds)", color=colores[algo], linewidth=2)
        if len(series) > 1:
            ax.fill_between(pasos, media - std, media + std, color=colores[algo], alpha=0.2)

    if encontrado:
        ax.axhline(300, color="green", linestyle="--", linewidth=1.2, label="Umbral resolución (300 pts)")
        ax.axhline(-101.15, color="red", linestyle=":", linewidth=1.2, label="Baseline aleatoria (-101.15 pts)")
        ax.set_title("Módulo 2: Curva de Aprendizaje en Validación (PPO vs. SAC)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Pasos de interacción (Timesteps)")
        ax.set_ylabel("Retorno medio episódico")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        Path("docs").mkdir(exist_ok=True)
        plt.savefig("docs/M2_curvas_entrenamiento.png", dpi=150)
        print("Curva comparativa guardada en docs/M2_curvas_entrenamiento.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["ppo", "sac", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--quick", action="store_true", help="Ejecución rápida de verificación")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    algos = ["ppo", "sac"] if args.algo == "both" else [args.algo]

    for a in algos:
        for s in args.seeds:
            entrenar_agente(a, cfg, seed=s, quick=args.quick)

    graficar_comparativa_curvas()
