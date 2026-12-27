"""Run ``rl_zoo3.push_to_hub`` with a fix for an upstream incompatibility.

Use exactly like the course's command, with ``huggingfacerl.rl_zoo_push_to_hub``
in place of ``rl_zoo3.push_to_hub``::

    python -m huggingfacerl.rl_zoo_push_to_hub --algo dqn --env SpaceInvadersNoFrameskip-v4 \
        --repo-name dqn-SpaceInvadersNoFrameskip-v4 -orga <username> -f logs/

rl_zoo3 2.9.2 imports ``generate_metadata`` from ``huggingface_sb3.push_to_hub`` and
passes its result to ``huggingface_hub.repocard.metadata_save`` as a dict. Its
dependency sb3-team-hf-integration 3.2 (which provides ``huggingface_sb3``) renamed
that function to ``_generate_metadata`` and made it return a ``ModelCardData``. This
adds ``generate_metadata`` back with the old behaviour, then runs rl_zoo3's script.
Once a fixed release of either package is out, this wrapper can be dropped.
"""

import importlib
import runpy

# Not `import huggingface_sb3.push_to_hub as ...`: the package also exports a *function*
# named push_to_hub, which that form would return instead of the submodule
_sb3_push = importlib.import_module("huggingface_sb3.push_to_hub")


def generate_metadata(model_name: str, env_id: str, mean_reward: float, std_reward: float) -> dict:
    """Model-card metadata as a plain dict, as rl_zoo3 expects."""
    return _sb3_push._generate_metadata(model_name, env_id, mean_reward, std_reward).to_dict()


def main() -> None:
    if not hasattr(_sb3_push, "generate_metadata"):
        _sb3_push.generate_metadata = generate_metadata
    # Runs rl_zoo3's command-line script with our command-line arguments
    runpy.run_module("rl_zoo3.push_to_hub", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
