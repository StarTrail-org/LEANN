from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

logger = logging.getLogger(__name__)

INDEX_STEM = "workspace-index"
INDEX_SUFFIXES = (
    ".index",
    ".meta.json",
    ".passages.jsonl",
    ".passages.idx",
    ".ids.txt",
    ".bm25.sqlite",
)
INDEX_ARTIFACTS = frozenset(f"{INDEX_STEM}{suffix}" for suffix in INDEX_SUFFIXES)
REQUIRED_INDEX_ARTIFACTS = frozenset(
    {
        f"{INDEX_STEM}.index",
        f"{INDEX_STEM}.meta.json",
        f"{INDEX_STEM}.passages.jsonl",
        f"{INDEX_STEM}.passages.idx",
    }
)


class S3Client(Protocol):
    def get_object(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def put_object(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def list_objects_v2(self, **kwargs: Any) -> Mapping[str, Any]: ...

    def delete_objects(self, **kwargs: Any) -> Mapping[str, Any]: ...


class WorkspaceStorageError(RuntimeError):
    pass


@dataclass(frozen=True)
class S3StorageConfig:
    bucket: str
    region: str
    access_key_id: str | None = None
    secret_access_key: str | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> S3StorageConfig | None:
        bucket = values.get("bucket")
        region = values.get("region")
        if not bucket or not region:
            return None

        access_key_id = values.get("access_key_id")
        secret_access_key = values.get("secret_access_key")
        if bool(access_key_id) != bool(secret_access_key):
            raise ValueError("Configure both access_key_id and secret_access_key, or neither.")

        return cls(
            bucket=str(bucket),
            region=str(region),
            access_key_id=str(access_key_id) if access_key_id else None,
            secret_access_key=str(secret_access_key) if secret_access_key else None,
        )


def create_s3_client(config: S3StorageConfig) -> S3Client:
    try:
        import boto3
    except ImportError as exc:
        raise RuntimeError(
            "Persistent workspaces require boto3. Install the Streamlit demo requirements."
        ) from exc

    client_options: dict[str, str] = {"region_name": config.region}
    if config.access_key_id and config.secret_access_key:
        client_options["aws_access_key_id"] = config.access_key_id
        client_options["aws_secret_access_key"] = config.secret_access_key
    return boto3.client("s3", **client_options)


class S3WorkspaceStore:
    def __init__(self, client: S3Client, bucket: str, issuer: str, subject: str):
        if not issuer.strip() or not subject.strip():
            raise ValueError("An authenticated OIDC issuer and subject are required.")
        self.client = client
        self.bucket = bucket
        identity = f"{issuer.strip()}\0{subject.strip()}".encode()
        self.user_prefix = f"leann-evaluator/v1/users/{hashlib.sha256(identity).hexdigest()}"

    @property
    def manifest_key(self) -> str:
        return f"{self.user_prefix}/manifest.json"

    def load_manifest(self) -> dict[str, Any] | None:
        try:
            response = self.client.get_object(Bucket=self.bucket, Key=self.manifest_key)
        except Exception as exc:
            error = getattr(exc, "response", {}).get("Error", {})
            if error.get("Code") in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

        manifest = json.loads(response["Body"].read())
        self._validate_manifest(manifest)
        return manifest

    def load_index(self, index_dir: Path) -> dict[str, Any] | None:
        manifest = self.load_manifest()
        if manifest is None:
            return None

        version_prefix = self._version_prefix(manifest["version"])
        index_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in manifest["artifacts"]:
            if name not in INDEX_ARTIFACTS:
                raise WorkspaceStorageError(f"Unexpected index artifact in workspace: {name!r}")
            response = self.client.get_object(
                Bucket=self.bucket,
                Key=f"{version_prefix}/index/{name}",
            )
            (index_dir / name).write_bytes(response["Body"].read())
        return manifest

    def load_sources(self) -> list[tuple[str, bytes]]:
        manifest = self.load_manifest()
        if manifest is None:
            return []

        version_prefix = self._version_prefix(manifest["version"])
        sources = []
        for source in manifest["sources"]:
            source_id = self._validate_uuid(source["id"])
            response = self.client.get_object(
                Bucket=self.bucket,
                Key=f"{version_prefix}/sources/{source_id}",
            )
            content = response["Body"].read()
            if len(content) != source["byte_size"]:
                raise WorkspaceStorageError(
                    f"Stored source {source['name']!r} has an unexpected size."
                )
            if hashlib.sha256(content).hexdigest() != source["sha256"]:
                raise WorkspaceStorageError(
                    f"Stored source {source['name']!r} failed its integrity check."
                )
            sources.append((source["name"], content))
        return sources

    def save_workspace(
        self,
        source_files: list[tuple[str, bytes]],
        index_dir: Path,
        metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        artifacts = sorted(name for name in INDEX_ARTIFACTS if (index_dir / name).is_file())
        missing_artifacts = REQUIRED_INDEX_ARTIFACTS.difference(artifacts)
        if missing_artifacts:
            raise WorkspaceStorageError(
                "The completed index is missing required files: "
                + ", ".join(sorted(missing_artifacts))
            )

        previous_manifest = self.load_manifest()
        version = uuid.uuid4().hex
        version_prefix = self._version_prefix(version)
        source_records = []
        try:
            for name, content in source_files:
                source_id = uuid.uuid4().hex
                self._put(
                    f"{version_prefix}/sources/{source_id}",
                    content,
                    "application/octet-stream",
                )
                source_records.append(
                    {
                        "id": source_id,
                        "name": self._display_name(name),
                        "byte_size": len(content),
                        "sha256": hashlib.sha256(content).hexdigest(),
                    }
                )

            for name in artifacts:
                self._put(
                    f"{version_prefix}/index/{name}",
                    (index_dir / name).read_bytes(),
                    "application/octet-stream",
                )

            manifest = {
                "schema_version": 1,
                "version": version,
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "sources": source_records,
                "artifacts": artifacts,
                "metadata": dict(metadata),
            }
            encoded_manifest = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
            self._put(self.manifest_key, encoded_manifest, "application/json")
        except Exception:
            self._delete_prefix(version_prefix)
            raise

        cleanup_warning = None
        if previous_manifest is not None:
            try:
                self._delete_prefix(self._version_prefix(previous_manifest["version"]))
            except Exception as exc:
                cleanup_warning = (
                    "The new workspace is saved, but its previous revision could not be removed: "
                    f"{exc}"
                )
                logger.exception("Saved workspace; prior-version cleanup failed")
        if cleanup_warning:
            manifest["cleanup_warning"] = cleanup_warning
        return manifest

    def delete_workspace(self) -> None:
        self._delete_prefix(f"{self.user_prefix}/")

    def _put(self, key: str, body: bytes, content_type: str) -> None:
        self.client.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
            ServerSideEncryption="AES256",
        )

    def _delete_prefix(self, prefix: str) -> None:
        response = self.client.list_objects_v2(Bucket=self.bucket, Prefix=prefix)
        objects = [{"Key": item["Key"]} for item in response.get("Contents", [])]
        if not objects:
            return
        result = self.client.delete_objects(
            Bucket=self.bucket,
            Delete={"Objects": objects, "Quiet": True},
        )
        errors = result.get("Errors", [])
        if errors:
            raise WorkspaceStorageError(
                f"Could not delete {len(errors)} object(s) from the private workspace."
            )

    def _version_prefix(self, version: str) -> str:
        return f"{self.user_prefix}/versions/{self._validate_uuid(version)}"

    @staticmethod
    def _validate_uuid(value: str) -> str:
        try:
            return uuid.UUID(hex=value).hex
        except (ValueError, TypeError, AttributeError) as exc:
            raise WorkspaceStorageError(
                "The workspace contains an invalid object identifier."
            ) from exc

    @staticmethod
    def _display_name(name: str) -> str:
        return name.replace("\\", "/").rsplit("/", 1)[-1]

    @staticmethod
    def _validate_manifest(manifest: Any) -> None:
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
            raise WorkspaceStorageError("The saved workspace manifest has an unsupported format.")
        S3WorkspaceStore._validate_uuid(manifest.get("version"))
        sources = manifest.get("sources")
        artifacts = manifest.get("artifacts")
        if not isinstance(sources, list) or not isinstance(artifacts, list):
            raise WorkspaceStorageError("The saved workspace manifest is incomplete.")
        for source in sources:
            if not isinstance(source, dict):
                raise WorkspaceStorageError("The saved workspace has invalid source metadata.")
            S3WorkspaceStore._validate_uuid(source.get("id"))
            if (
                not isinstance(source.get("name"), str)
                or not isinstance(source.get("byte_size"), int)
                or not isinstance(source.get("sha256"), str)
            ):
                raise WorkspaceStorageError("The saved workspace has invalid source metadata.")
        if not REQUIRED_INDEX_ARTIFACTS.issubset(artifacts):
            raise WorkspaceStorageError("The saved workspace is missing required index artifacts.")
        if any(name not in INDEX_ARTIFACTS for name in artifacts):
            raise WorkspaceStorageError("The saved workspace references an unknown index artifact.")
