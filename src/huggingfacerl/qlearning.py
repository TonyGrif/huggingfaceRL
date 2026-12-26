"""Hugging Face Hub helpers for the course's tabular Q-learning agents (Unit 2).

Reimplements the Unit 2 notebook's ``push_to_hub``, ``record_video`` and
``load_from_hub`` with the same signatures and the same results: the env name in
the model card (e.g. ``FrozenLake-v1-4x4-no_slippery``), the metadata the
leaderboard reads, and the uploaded files (``q-learning.pkl``, ``results.json``,
``README.md``, ``replay.mp4``).

Differences from the course code, none of which change the reported results:

* Files are staged in a temporary folder instead of a ``snapshot_download``
  of the repo, so nothing is written into the Hugging Face cache.
* ``record_video`` stops at truncation as well as termination. The course's
  ``while not terminated or truncated`` keeps stepping after a time-limit
  truncation, which can loop forever if the greedy policy never terminates.
"""

from __future__ import annotations

import datetime
import json
import pickle
import random
import tempfile
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError
from huggingface_hub.repocard import metadata_eval_result, metadata_save

__all__ = ["evaluate_agent", "load_from_hub", "push_to_hub", "record_video"]


def evaluate_agent(env, max_steps, n_eval_episodes, Q, seed):
    """Evaluate a Q-table greedily; identical to the course's ``evaluate_agent``.

    ``seed`` is a list with one reset seed per episode, or empty for unseeded resets.
    Returns ``(mean_reward, std_reward)``.
    """
    episode_rewards = []
    for episode in range(n_eval_episodes):
        if seed:
            state, info = env.reset(seed=seed[episode])
        else:
            state, info = env.reset()
        total_rewards_ep = 0
        for _ in range(max_steps):
            action = np.argmax(Q[state][:])
            new_state, reward, terminated, truncated, info = env.step(action)
            total_rewards_ep += reward
            if terminated or truncated:
                break
            state = new_state
        episode_rewards.append(total_rewards_ep)
    return np.mean(episode_rewards), np.std(episode_rewards)


def record_video(env, Qtable, out_directory, fps=1):
    """Record one greedy episode to an mp4 (``env`` needs ``render_mode="rgb_array"``)."""
    images = []
    state, info = env.reset(seed=random.randint(0, 500))
    images.append(env.render())
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.argmax(Qtable[state][:])
        state, reward, terminated, truncated, info = env.step(action)
        images.append(env.render())
    imageio.mimsave(out_directory, [np.array(img) for img in images], fps=fps, macro_block_size=1)


def load_from_hub(repo_id: str, filename: str) -> dict:
    """Download and unpickle a Q-learning model dict (e.g. ``q-learning.pkl``) from the Hub."""
    path = hf_hub_download(repo_id=repo_id, filename=filename)
    with open(path, "rb") as f:
        return pickle.load(f)


def _env_name(model: dict, env: gym.Env) -> str:
    """Leaderboard env name, built exactly like the course: e.g. FrozenLake-v1-4x4-no_slippery."""
    env_name = model["env_id"]
    if env.spec.kwargs.get("map_name"):
        env_name += "-" + env.spec.kwargs.get("map_name")
    if env.spec.kwargs.get("is_slippery", "") == False:  # noqa: E712 (missing key must not match)
        env_name += "-" + "no_slippery"
    return env_name


def push_to_hub(
    repo_id,
    model,
    env,
    video_fps=1,
    local_repo_path="hub",  # unused, kept for signature compatibility with the course
    commit_message="Upload Q-Learning agent",
    token=None,
):
    """Evaluate the agent, record a replay, write a model card and push it all to the Hub.

    ``model`` is the course's model dict (env_id, max_steps, n_training_episodes,
    n_eval_episodes, eval_seed, learning_rate, gamma, max_epsilon, min_epsilon,
    decay_rate, qtable). ``env`` must be created with the same arguments used for
    training (e.g. ``map_name="4x4", is_slippery=False``) and ``render_mode="rgb_array"``.
    Returns the repo URL.
    """
    _, repo_name = repo_id.split("/")
    api = HfApi(token=token)
    repo_url = api.create_repo(repo_id=repo_id, exist_ok=True)

    # Like the course, record the env settings in the model dict
    if env.spec.kwargs.get("map_name"):
        model["map_name"] = env.spec.kwargs.get("map_name")
    if env.spec.kwargs.get("is_slippery", "") == False:  # noqa: E712
        model["slippery"] = False
    env_name = _env_name(model, env)

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)

        with open(folder / "q-learning.pkl", "wb") as f:
            pickle.dump(model, f)

        mean_reward, std_reward = evaluate_agent(
            env, model["max_steps"], model["n_eval_episodes"], model["qtable"], model["eval_seed"]
        )
        evaluate_data = {
            "env_id": model["env_id"],
            "mean_reward": mean_reward,
            "n_eval_episodes": model["n_eval_episodes"],
            "eval_datetime": datetime.datetime.now().isoformat(),
        }
        with open(folder / "results.json", "w") as f:
            json.dump(evaluate_data, f)

        metadata = {
            "tags": [env_name, "q-learning", "reinforcement-learning", "custom-implementation"],
            **metadata_eval_result(
                model_pretty_name=repo_name,
                task_pretty_name="reinforcement-learning",
                task_id="reinforcement-learning",
                metrics_pretty_name="mean_reward",
                metrics_id="mean_reward",
                metrics_value=f"{mean_reward:.2f} +/- {std_reward:.2f}",
                dataset_pretty_name=env_name,
                dataset_id=env_name,
            ),
        }

        # Like the course, keep an existing README's text and only refresh its metadata
        readme_path = folder / "README.md"
        try:
            readme = Path(hf_hub_download(repo_id=repo_id, filename="README.md", token=token)).read_text()
        except (EntryNotFoundError, RepositoryNotFoundError):
            readme = _model_card(model["env_id"], repo_id)
        readme_path.write_text(readme, encoding="utf-8")
        metadata_save(readme_path, metadata)

        record_video(env, model["qtable"], folder / "replay.mp4", video_fps)

        api.upload_folder(
            repo_id=repo_id, folder_path=folder, path_in_repo=".", commit_message=commit_message
        )

    print("Your model is pushed to the Hub. You can view your model here: ", repo_url)
    return str(repo_url)


def _model_card(env_id: str, repo_id: str) -> str:
    return f"""# **Q-Learning** Agent playing **{env_id}**

This is a trained model of a **Q-Learning** agent playing **{env_id}**.

## Usage

```python
import gymnasium as gym
from huggingfacerl.qlearning import load_from_hub

model = load_from_hub(repo_id="{repo_id}", filename="q-learning.pkl")

# Don't forget to check if you need to add additional attributes (is_slippery=False etc)
env = gym.make(model["env_id"])
```
"""
