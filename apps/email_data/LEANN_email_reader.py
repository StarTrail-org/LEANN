import email
import os
from email import policy
from pathlib import Path
from typing import Any

from llama_index.core import Document
from llama_index.core.readers.base import BaseReader


def find_all_messages_directories(root: str | None = None) -> list[Path]:
    """
    Recursively find all 'Messages' directories under the given root.
    Returns a list of Path objects.
    """
    if root is None:
        # Auto-detect user's mail path
        home_dir = os.path.expanduser("~")
        root = os.path.join(home_dir, "Library", "Mail")

    messages_dirs = []
    for dirpath, _dirnames, _filenames in os.walk(root):
        if os.path.basename(dirpath) == "Messages":
            messages_dirs.append(Path(dirpath))
    return messages_dirs


class EmlxReader(BaseReader):
    """
    Apple Mail .emlx file reader with embedded metadata.

    Reads individual .emlx files from Apple Mail's storage format.
    """

    def __init__(self, include_html: bool = False) -> None:
        """
        Initialize.

        Args:
            include_html: Whether to include HTML content in the email body (default: False)
        """
        self.include_html = include_html

    @staticmethod
    def _emlx_message_bytes(raw: bytes) -> bytes:
        """Return the RFC 822 message from an .emlx file.

        The file is a decimal byte count, a newline, that many message bytes,
        then an Apple Mail plist. The count is what keeps the plist out of the
        indexed body. Decoding the file as text first would drop the bytes a
        declared charset (iso-8859-1, gbk, ...) still needs.
        """
        first_line, separator, rest = raw.partition(b"\n")
        if not separator:
            return raw
        try:
            length = int(first_line.strip())
        except ValueError:
            return rest
        if length < 0:
            return rest
        return rest[:length]

    @staticmethod
    def _header_text(msg: email.message.EmailMessage, name: str, default: str) -> str:
        """Header text, or the raw value when policy.default cannot parse it.

        Address headers such as ``From: a@[`` or a display-name that decodes
        to a newline make ``msg.get`` raise. compat32 still indexed those
        messages; keeping the raw line is better than dropping the mail.
        """
        try:
            value = msg.get(name)
        except Exception:
            value = None
            wanted = name.lower()
            try:
                for key, raw in msg.raw_items():
                    if key.lower() == wanted and raw:
                        value = raw.strip()
                        break
            except Exception:
                value = None
            if not value:
                return default
            return str(value)
        if value is None:
            return default
        return str(value)

    def _payload_to_text(self, payload: object, charset: str | None = None) -> str:
        """Decode one body part.

        Try the declared charset strictly, then strict UTF-8, then that
        charset with replacement characters. Mail often labels gb2312 text
        that contains gbk-only bytes; falling back to UTF-8 with
        ``errors="ignore"`` drops the CJK text. With no charset, or one
        Python does not know, decode as UTF-8 and drop only the bad bytes.
        """
        if isinstance(payload, str):
            return payload
        if not isinstance(payload, bytes):
            return ""
        if charset:
            try:
                return payload.decode(charset)
            except UnicodeDecodeError:
                try:
                    return payload.decode("utf-8")
                except UnicodeDecodeError:
                    return payload.decode(charset, errors="replace")
            except LookupError:
                pass
        return payload.decode("utf-8", errors="ignore")

    def load_data(self, input_dir: str, **load_kwargs: Any) -> list[Document]:
        """
        Load data from the input directory containing .emlx files.

        Args:
            input_dir: Directory containing .emlx files
            **load_kwargs:
                max_count (int): Maximum amount of messages to read.
        """
        docs: list[Document] = []
        max_count = load_kwargs.get("max_count", 1000)
        count = 0
        total_files = 0
        successful_files = 0
        failed_files = 0

        print(f"Starting to process directory: {input_dir}")

        # Walk through the directory recursively
        for dirpath, dirnames, filenames in os.walk(input_dir):
            # Skip hidden directories
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]

            for filename in filenames:
                # Check if we've reached the max count (skip if max_count == -1)
                if max_count > 0 and count >= max_count:
                    break

                if filename.endswith(".emlx"):
                    total_files += 1
                    filepath = os.path.join(dirpath, filename)
                    try:
                        # Bytes, not text: the length prefix counts message bytes,
                        # and each part's charset is applied only after its
                        # transfer encoding has been decoded.
                        with open(filepath, "rb") as f:
                            raw = f.read()

                        try:
                            # policy.default decodes RFC 2047 encoded-words.
                            # compat32 leaves them as "=?utf-8?q?...?=".
                            msg = email.message_from_bytes(
                                self._emlx_message_bytes(raw), policy=policy.default
                            )

                            # Extract email metadata. A bad address header must not
                            # discard the message: main indexed those mails.
                            subject = self._header_text(msg, "Subject", "No Subject")
                            from_addr = self._header_text(msg, "From", "Unknown")
                            to_addr = self._header_text(msg, "To", "Unknown")
                            date = self._header_text(msg, "Date", "Unknown")

                            # Extract email body
                            body = ""
                            if msg.is_multipart():
                                for part in msg.walk():
                                    if (
                                        part.get_content_type() == "text/plain"
                                        or part.get_content_type() == "text/html"
                                    ):
                                        if (
                                            part.get_content_type() == "text/html"
                                            and not self.include_html
                                        ):
                                            continue
                                        try:
                                            payload = part.get_payload(decode=True)
                                            if payload:
                                                body += self._payload_to_text(
                                                    payload, part.get_content_charset()
                                                )
                                        except Exception as e:
                                            print(f"Error decoding payload: {e}")
                                            continue
                            else:
                                try:
                                    payload = msg.get_payload(decode=True)
                                    if payload:
                                        body = self._payload_to_text(
                                            payload, msg.get_content_charset()
                                        )
                                except Exception as e:
                                    print(f"Error decoding single part payload: {e}")
                                    body = ""

                            # Only create document if we have some content
                            if body.strip() or subject != "No Subject":
                                # Create document content with metadata embedded in text
                                doc_content = f"""
[File]: {filename}
[From]: {from_addr}
[To]: {to_addr}
[Subject]: {subject}
[Date]: {date}
[EMAIL BODY Start]:
{body}
"""

                                # No separate metadata - everything is in the text
                                doc = Document(text=doc_content, metadata={})
                                docs.append(doc)
                                count += 1
                                successful_files += 1

                                # Print first few successful files for debugging
                                if successful_files <= 3:
                                    print(
                                        f"Successfully loaded: {filename} - Subject: {subject[:50]}..."
                                    )

                        except Exception as e:
                            failed_files += 1
                            if failed_files <= 5:  # Only print first few errors
                                print(f"Error parsing email from {filepath}: {e}")
                            continue

                    except Exception as e:
                        failed_files += 1
                        if failed_files <= 5:  # Only print first few errors
                            print(f"Error reading file {filepath}: {e}")
                        continue

        print("Processing summary:")
        print(f"  Total .emlx files found: {total_files}")
        print(f"  Successfully loaded: {successful_files}")
        print(f"  Failed to load: {failed_files}")
        print(f"  Final documents: {len(docs)}")

        return docs
