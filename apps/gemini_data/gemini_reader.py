import json
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class GeminiReader:
    """Reader for Gemini CLI history files."""

    def __init__(self):
        pass

    def load_data(self, history_dir: str, max_count: int = -1) -> list[dict[str, Any]]:
        """
        Load data from Gemini history directory.

        Args:
            history_dir: Path to .gemini directory
            max_count: Max number of conversations to load

        Returns:
            List of dictionaries with 'text' and 'metadata' keys
        """
        history_path = Path(history_dir).expanduser()
        if not history_path.exists():
            print(f"Gemini history directory not found: {history_path}")
            return []

        documents = []

        # 1. Load Memory (GEMINI.md)
        memory_file = history_path / "GEMINI.md"
        if memory_file.exists():
            try:
                text = memory_file.read_text(encoding="utf-8")
                if text.strip():
                    documents.append(
                        {
                            "text": f"Gemini Memory:\n{text}",
                            "metadata": {"source": str(memory_file), "type": "memory"},
                        }
                    )
            except Exception as e:
                print(f"Error reading memory file: {e}")

        # 2. Find Session Files
        session_files = []
        # Gemini CLI writes them to tmp/<project>/chats
        for folder in ("", "tmp/*/chats/"):
            session_files.extend(history_path.glob(f"{folder}session-*.jsonl"))
            # Resuming a legacy JSON session copies it to a JSONL file of the same name
            session_files.extend(
                path
                for path in history_path.glob(f"{folder}session-*.json")
                if not path.with_suffix(".jsonl").exists()
            )
        # Checkpoints
        session_files.extend(list(history_path.glob("checkpoint-*.json")))

        # Sort by modification time (newest first)
        session_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)

        print(f"Found {len(session_files)} session files.")

        count = 0
        for file_path in session_files:
            if max_count > 0 and count >= max_count:
                break

            try:
                content = ""
                if file_path.suffix == ".jsonl":
                    content = self._parse_jsonl_session(file_path)
                elif file_path.suffix == ".json":
                    content = self._parse_json_session(file_path)

                if content:
                    documents.append(
                        {
                            "text": content,
                            "metadata": {
                                "source": str(file_path),
                                "type": "session",
                                "filename": file_path.name,
                            },
                        }
                    )
                    count += 1
            except Exception as e:
                print(f"Error reading {file_path.name}: {e}")

        print(f"Successfully loaded {len(documents)} items from Gemini history.")
        return documents

    def _parse_json_session(self, file_path: Path) -> str:
        """Parse legacy JSON session file."""
        data = json.loads(file_path.read_text(encoding="utf-8"))

        # Handle dict format (standard session)
        messages = []
        if isinstance(data, dict):
            # Check for 'messages' key (standard format)
            if "messages" in data:
                messages = self._format_messages(data["messages"])
            # Check for 'parts' key (checkpoint format sometimes)
            elif "parts" in data:
                messages.append(f"Saved Session Content: {data['parts']}")

        # Handle list format (some older array-based sessions)
        elif isinstance(data, list):
            messages = self._format_messages(data)

        if not messages:
            return ""

        return f"File: {file_path.name}\n\n" + "\n\n".join(messages)

    def _parse_jsonl_session(self, file_path: Path) -> str:
        """Parse JSONL session file."""
        # Gemini CLI only appends to the file. A message that changes is written again under
        # the same id. Records that drop messages (rewind, compression) are ignored, because
        # what was said stays worth finding.
        messages: dict[Any, dict[str, Any]] = {}
        with open(file_path, encoding="utf-8", errors="replace") as f:
            for number, line in enumerate(f):
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                # Older versions also saved the whole conversation in one record
                for msg in (record.get("$set") or record).get("messages") or [record]:
                    if isinstance(msg, dict):
                        messages[msg.get("id", number)] = msg

        formatted = self._format_messages(messages.values())
        if not formatted:
            return ""

        return f"File: {file_path.name}\n\n" + "\n\n".join(formatted)

    def _format_messages(self, messages: Iterable[Any]) -> list[str]:
        """Format the messages of the user and the model as 'ROLE: text'."""
        formatted = []
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role") or msg.get("type") or "unknown"
            text = self._extract_text(msg.get("content") or msg.get("parts"))
            if role in ("info", "warning", "error") or not text.strip():
                continue
            # Context that the CLI adds to the conversation, not something the user wrote
            if text.lstrip().startswith(("<session_context>", "<hook_context>")):
                continue
            formatted.append(f"{role.upper()}: {text}")
        return formatted

    def _extract_text(self, content: Any) -> str:
        """Return the text of a string, a part, or a list of them."""
        if isinstance(content, list):
            return "".join(self._extract_text(part) for part in content)
        if isinstance(content, dict):
            content = content.get("text")
        return content if isinstance(content, str) else ""
