"""Hugging Face Hub helpers for Stable-Baselines3 models.

Drop-in replacements for ``huggingface_sb3.load_from_hub`` and
``huggingface_sb3.package_to_hub``, written against the current
``huggingface_hub`` API (``huggingface_sb3`` relies on ``HfFolder`` and
``Repository``, which were removed in huggingface_hub 1.0).
"""

from __future__ import annotations

import json
import shutil
import tempfile
import warnings
from datetime import datetime, timezone
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
from huggingface_hub import (
    create_repo,
    hf_hub_download,
    metadata_eval_result,
    metadata_save,
    upload_folder,
)
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.evaluation import evaluate_policy

__all__ = ["load_from_hub", "package_to_hub"]


def load_from_hub(repo_id: str, filename: str) -> str:
    """Download a file (usually a model ``.zip``) from the Hub.

    Returns the local path, ready for e.g. ``PPO.load(path)``.
    """
    return hf_hub_download(repo_id=repo_id, filename=filename)


def package_to_hub(
    model: BaseAlgorithm,
    model_name: str,
    model_architecture: str,
    env_id: str,
    eval_env,
    repo_id: str,
    commit_message: str = "Upload model",
    is_deterministic: bool = True,
    n_eval_episodes: int = 10,
    token: str | None = None,
    video_length: int = 1000,
    logs: str | Path | None = None,
) -> str:
    """Evaluate ``model``, record a replay, write a model card and push it all.

    Mirrors ``huggingface_sb3.package_to_hub``: the repo gets the saved model
    (``{model_name}.zip``), ``results.json``, ``replay.mp4`` and a ``README.md``
    whose metadata holds the mean reward the course leaderboard reads.

    Returns the URL of the Hub repository.
    """
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _prepare_repo_folder(
            folder,
            model=model,
            model_name=model_name,
            model_architecture=model_architecture,
            env_id=env_id,
            eval_env=eval_env,
            repo_id=repo_id,
            is_deterministic=is_deterministic,
            n_eval_episodes=n_eval_episodes,
            video_length=video_length,
            logs=logs,
        )
        repo_url = create_repo(repo_id, token=token, exist_ok=True)
        upload_folder(
            repo_id=repo_id,
            folder_path=folder,
            commit_message=commit_message,
            token=token,
        )
    print(f"Model pushed to {repo_url}")
    return str(repo_url)


def _prepare_repo_folder(
    folder: Path,
    *,
    model: BaseAlgorithm,
    model_name: str,
    model_architecture: str,
    env_id: str,
    eval_env,
    repo_id: str,
    is_deterministic: bool,
    n_eval_episodes: int,
    video_length: int,
    logs: str | Path | None,
) -> None:
    """Write everything that gets uploaded into ``folder`` (no network)."""
    model.save(folder / model_name)

    mean_reward, std_reward = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=n_eval_episodes,
        deterministic=is_deterministic,
    )
    results = {
        "env_id": env_id,
        "mean_reward": float(mean_reward),
        "std_reward": float(std_reward),
        "n_evaluation_episodes": n_eval_episodes,
        "is_deterministic": is_deterministic,
        "eval_datetime": datetime.now(timezone.utc).isoformat(),
    }
    (folder / "results.json").write_text(json.dumps(results, indent=2))

    try:
        _record_video(model, env_id, folder / "replay.mp4", video_length, is_deterministic)
    except Exception as exc:  # a missing video shouldn't block the upload
        warnings.warn(f"Could not record replay video: {exc}", stacklevel=2)

    if logs is not None:
        shutil.copytree(logs, folder / "logs", dirs_exist_ok=True)

    _write_model_card(
        folder / "README.md",
        model_name=model_name,
        model_architecture=model_architecture,
        env_id=env_id,
        repo_id=repo_id,
        mean_reward=mean_reward,
        std_reward=std_reward,
    )


def _record_video(
    model: BaseAlgorithm,
    env_id: str,
    path: Path,
    video_length: int,
    deterministic: bool,
) -> None:
    """Roll the policy out in a fresh ``rgb_array`` env and save an mp4."""
    env = gym.make(env_id, render_mode="rgb_array")
    fps = env.metadata.get("render_fps", 30)
    frames: list[np.ndarray] = []
    try:
        obs, _ = env.reset()
        frames.append(env.render())
        for _ in range(video_length):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, terminated, truncated, _ = env.step(action)
            frames.append(env.render())
            if terminated or truncated:
                obs, _ = env.reset()
    finally:
        env.close()
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


def _write_model_card(
    path: Path,
    *,
    model_name: str,
    model_architecture: str,
    env_id: str,
    repo_id: str,
    mean_reward: float,
    std_reward: float,
) -> None:
    algo = model_architecture.upper()
    path.write_text(
        f"""# **{algo}** Agent playing **{env_id}**

This is a trained model of a **{algo}** agent playing **{env_id}**
using the [stable-baselines3 library](https://github.com/DLR-RM/stable-baselines3).

## Usage

```python
from stable_baselines3 import {algo}
from huggingfacerl.hub import load_from_hub

checkpoint = load_from_hub("{repo_id}", "{model_name}.zip")
model = {algo}.load(checkpoint)
```
"""
    )
    metadata = {
        "library_name": "stable-baselines3",
        "tags": [
            env_id,
            "deep-reinforcement-learning",
            "reinforcement-learning",
            "stable-baselines3",
        ],
        **metadata_eval_result(
            model_pretty_name=algo,
            task_pretty_name="reinforcement-learning",
            task_id="reinforcement-learning",
            metrics_pretty_name="mean_reward",
            metrics_id="mean_reward",
            metrics_value=f"{mean_reward:.2f} +/- {std_reward:.2f}",
            dataset_pretty_name=env_id,
            dataset_id=env_id,
        ),
    }
    metadata_save(path, metadata)
