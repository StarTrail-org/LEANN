from __future__ import annotations

import argparse
import errno
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from workspace_storage import INDEX_SUFFIXES

IGNORED_SOURCE_DIRECTORIES = {
    ".git",
    ".leann",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "site-packages",
    "target",
    "third_party",
    "venv",
}

COMMON_CONNECTOR_ARGUMENTS = {
    "ast_chunk_overlap",
    "ast_chunk_size",
    "backend_name",
    "build_complexity",
    "code_file_extensions",
    "embedding_api_base",
    "embedding_api_key",
    "embedding_host",
    "embedding_mode",
    "embedding_model",
    "force_rebuild",
    "graph_degree",
    "index_dir",
    "llm",
    "llm_api_base",
    "llm_api_key",
    "llm_host",
    "llm_model",
    "max_items",
    "no_compact",
    "no_recompute",
    "query",
    "search_complexity",
    "thinking_budget",
    "top_k",
    "use_ast_chunking",
    "ast_fallback_traditional",
}


@dataclass(frozen=True)
class ConnectorSpec:
    key: str
    label: str
    module: str
    class_name: str


CONNECTORS = (
    ConnectorSpec("documents", "Documents and PDFs", "apps.document_rag", "DocumentRAG"),
    ConnectorSpec("code", "Code repositories", "apps.code_rag", "CodeRAG"),
    ConnectorSpec("browser", "Chrome history", "apps.browser_rag", "BrowserRAG"),
    ConnectorSpec("email", "Apple Mail", "apps.email_rag", "EmailRAG"),
    ConnectorSpec("chatgpt", "ChatGPT export", "apps.chatgpt_rag", "ChatGPTRAG"),
    ConnectorSpec("claude", "Claude export", "apps.claude_rag", "ClaudeRAG"),
    ConnectorSpec("gemini", "Gemini history", "apps.gemini_rag", "GeminiRAG"),
    ConnectorSpec("qwen", "Qwen history", "apps.qwen_rag", "QwenRAG"),
    ConnectorSpec("imessage", "iMessage", "apps.imessage_rag", "IMessageRAG"),
    ConnectorSpec("wechat", "WeChat", "apps.wechat_rag", "WeChatRAG"),
    ConnectorSpec("slack", "Slack via MCP", "apps.slack_rag", "SlackMCPRAG"),
    ConnectorSpec("twitter", "Twitter bookmarks via MCP", "apps.twitter_rag", "TwitterMCPRAG"),
    ConnectorSpec("outcrawl", "Outcrawl web search", "apps.outcrawl_rag", "OutcrawlWebRAG"),
    ConnectorSpec("parallel", "Parallel web search", "apps.parallel_rag", "ParallelWebRAG"),
    ConnectorSpec("specstream", "SpecStream web search", "apps.specstream_rag", "SpecStreamWebRAG"),
)


@dataclass(frozen=True)
class LocalIndex:
    name: str
    path: Path
    backend: str
    embedding_model: str
    passage_count: int | None


def normalize_index_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip()).strip("-_").lower()
    if not slug:
        raise ValueError("Enter an index name containing at least one letter or number.")
    return slug


def find_source_files(path: Path, supported_extensions: set[str]) -> list[Path]:
    path = path.expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Source path does not exist: {path}")
    if path.is_symlink():
        raise ValueError("Symbolic links are not followed when indexing local files.")

    extensions = {extension.lower() for extension in supported_extensions}
    if path.is_file():
        if path.suffix.lower() not in extensions:
            raise ValueError(f"Unsupported file type: {path.suffix or '(no extension)'}")
        return [path.resolve()]
    if not path.is_dir():
        raise ValueError(f"Source path is not a file or directory: {path}")

    files = []

    def raise_walk_error(error: OSError) -> None:
        raise error

    for directory, subdirectories, filenames in os.walk(
        path, topdown=True, followlinks=False, onerror=raise_walk_error
    ):
        subdirectories[:] = [
            name
            for name in subdirectories
            if name not in IGNORED_SOURCE_DIRECTORIES
            and not name.startswith(".")
            and not (Path(directory) / name).is_symlink()
        ]
        for filename in filenames:
            file_path = Path(directory) / filename
            if file_path.is_symlink() or file_path.suffix.lower() not in extensions:
                continue
            files.append(file_path.resolve())
    return sorted(files)


def discover_indexes(index_root: Path) -> tuple[list[LocalIndex], list[str]]:
    if not index_root.exists():
        return [], []
    if not index_root.is_dir():
        raise NotADirectoryError(f"Index storage path is not a directory: {index_root}")

    indexes = []
    errors = []
    metadata_suffix = ".meta.json"
    for metadata_path in sorted(index_root.rglob(f"*{metadata_suffix}")):
        if not metadata_path.is_file():
            continue
        index_path = Path(str(metadata_path)[: -len(metadata_suffix)])
        if not Path(f"{index_path}.index").is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{metadata_path}: {exc}")
            continue
        if not isinstance(metadata, dict):
            errors.append(f"{metadata_path}: expected a JSON object.")
            continue

        passage_count = metadata.get("passage_count")
        if not isinstance(passage_count, int) or passage_count < 0:
            passage_count = None
        label = index_path.parent.name if index_path.parent != index_root else index_path.name
        indexes.append(
            LocalIndex(
                name=label,
                path=index_path,
                backend=str(metadata.get("backend_name", "unknown")),
                embedding_model=str(metadata.get("embedding_model", "unknown")),
                passage_count=passage_count,
            )
        )
    return indexes, errors


def delete_index_artifacts(index_root: Path, index_path: Path) -> list[Path]:
    root = index_root.resolve()
    index_path = index_path.resolve()
    if root not in index_path.parents:
        raise ValueError("Refusing to delete an index outside the configured index directory.")

    deleted = []
    for suffix in INDEX_SUFFIXES:
        artifact = Path(f"{index_path}{suffix}")
        if artifact.is_file():
            artifact.unlink()
            deleted.append(artifact)
    directory = index_path.parent
    while directory != root:
        if not directory.is_dir() or any(directory.iterdir()):
            break
        try:
            directory.rmdir()
        except OSError as exc:
            if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
                break
            raise
        directory = directory.parent
    return deleted


def index_artifacts_exist(index_path: Path) -> bool:
    return any(Path(f"{index_path}{suffix}").exists() for suffix in INDEX_SUFFIXES)


def connector_argument_values_to_argv(
    parser: argparse.ArgumentParser,
    values: dict[str, Any],
) -> list[str]:
    actions_by_dest: dict[str, list[argparse.Action]] = {}
    for action in parser._actions:
        if action.option_strings and action.dest in values:
            actions_by_dest.setdefault(action.dest, []).append(action)

    argv = []
    for dest, value in values.items():
        actions = actions_by_dest.get(dest, [])
        if not actions or dest in COMMON_CONNECTOR_ARGUMENTS or value is None:
            continue

        if any(action.nargs == 0 for action in actions):
            default = actions[0].default
            if value == default:
                continue
            action = next((item for item in actions if item.const == value), None)
            if action is None:
                raise ValueError(f"No command-line option represents {dest}={value!r}.")
            argv.append(action.option_strings[0])
            continue

        if isinstance(value, str) and not value.strip():
            continue
        option = actions[0].option_strings[0]
        argv.append(option)
        if isinstance(value, (list, tuple)):
            argv.extend(str(item) for item in value)
        else:
            argv.append(str(value))
    return argv


def missing_required_connector_arguments(
    parser: argparse.ArgumentParser,
    values: dict[str, Any],
) -> list[str]:
    missing = []
    for action in parser._actions:
        if not action.required or action.dest in COMMON_CONNECTOR_ARGUMENTS:
            continue
        value = values.get(action.dest)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(action.option_strings[0] if action.option_strings else action.dest)
    return missing
