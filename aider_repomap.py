from __future__ import annotations

import json
import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("aider_repomap")


@dataclass(frozen=True)
class AiderRepoMapResult:
    repo_identity: str
    commit_sha: str
    aider_version: str
    source_file_count: int
    token_budget: int
    estimated_tokens: int
    map_text: str
    markdown_path: str
    json_path: str
    tags_cache_dir: str


def _aider_python_path(
    explicit_path: str | Path | None = None,
) -> Path:

    if explicit_path:
        return Path(explicit_path).expanduser().resolve()

    env_path = os.environ.get("AIDER_PYTHON")

    if env_path:
        return Path(env_path).expanduser().resolve()

    project_root = Path(__file__).resolve().parent

    if os.name == "nt":
        return project_root / ".venv" / "Scripts" / "python.exe"

    return project_root / ".venv" / "bin" / "python"


def build_aider_repo_map(
    snapshot: dict[str, Any],
    output_dir: str | Path,
    *,
    map_tokens: int = 2048,
    force_refresh: bool = False,
    verbose: bool = False,
    aider_python: str | Path | None = None,
) -> AiderRepoMapResult:

    """Run Aider RepoMap in its isolated environment."""

    if not isinstance(snapshot, dict):
        raise TypeError(
            "snapshot must be the dictionary returned by prepare_repository()."
        )

    repo_dir_value = snapshot.get("repo_dir")
    commit_sha = snapshot.get("commit_sha")

    if not repo_dir_value or not commit_sha:
        raise ValueError(
            "snapshot must contain 'repo_dir' and 'commit_sha'."
        )

    if not isinstance(map_tokens, int) or map_tokens < 1:
        raise ValueError("map_tokens must be a positive integer.")

    repo_dir = Path(repo_dir_value).expanduser().resolve()

    if not repo_dir.is_dir():
        raise FileNotFoundError(
            f"Repository snapshot directory does not exist: {repo_dir}"
        )

    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    repo_identity = snapshot.get("repo_identity") or (
        f"{snapshot.get('owner', 'unknown')}/{snapshot.get('repo', repo_dir.name)}"
    )

    python_path = _aider_python_path(aider_python)

    worker_path = (
        Path(__file__).resolve().with_name("aider_map_worker.py")
    )

    if not python_path.is_file():
        raise FileNotFoundError(
            f"Aider Python interpreter not found: {python_path}. "
            "Create the dedicated .venv and install aider-chat==0.86.2."
        )

    if not worker_path.is_file():
        raise FileNotFoundError(
            f"Aider worker script not found: {worker_path}"
        )

    command = [
        str(python_path),
        str(worker_path),
        "--repo-dir",
        str(repo_dir),
        "--output-dir",
        str(output_path),
        "--repo-identity",
        str(repo_identity),
        "--commit-sha",
        str(commit_sha),
        "--map-tokens",
        str(map_tokens),
    ]

    if force_refresh:
        command.append("--force-refresh")

    if verbose:
        command.append("--verbose")

    try:
        completed = subprocess.run(
            command,
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1800,
            check=False,
        )

    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            "Aider RepoMap worker timed out after 30 minutes."
        ) from exc

    if completed.returncode != 0:

        details = (
            completed.stderr.strip()
            or completed.stdout.strip()
        )

        raise RuntimeError(
            f"Aider RepoMap worker failed "
            f"(exit {completed.returncode}):\n{details}"
        )

    json_path = output_path / "repository_map.json"

    if not json_path.is_file():
        raise RuntimeError(
            "Aider worker exited successfully but did not create "
            "repository_map.json.\n"
            f"Worker output: {completed.stdout.strip()}"
        )

    metadata = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    return AiderRepoMapResult(
        repo_identity=metadata["repo_identity"],
        commit_sha=metadata["commit_sha"],
        aider_version=metadata["aider_chat_version"],
        source_file_count=metadata["tracked_file_count"],
        token_budget=metadata["map_tokens"],
        estimated_tokens=metadata["estimated_map_tokens"],
        map_text=metadata["map_text"],
        markdown_path=metadata["markdown_path"],
        json_path=str(json_path),
        tags_cache_dir=metadata["tags_cache_dir"],
    )

