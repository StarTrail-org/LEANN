import io
import json

import pytest

from apps.streamlit_demo.workspace_storage import (
    INDEX_ARTIFACTS,
    INDEX_STEM,
    S3StorageConfig,
    S3WorkspaceStore,
    WorkspaceStorageError,
)


class MissingObjectError(Exception):
    response = {"Error": {"Code": "NoSuchKey"}}


class MemoryS3:
    def __init__(self):
        self.objects = {}
        self.put_options = []

    def get_object(self, **kwargs):
        bucket = kwargs["Bucket"]
        key = kwargs["Key"]
        try:
            return {"Body": io.BytesIO(self.objects[(bucket, key)])}
        except KeyError as exc:
            raise MissingObjectError from exc

    def put_object(self, **kwargs):
        self.objects[(kwargs["Bucket"], kwargs["Key"])] = kwargs["Body"]
        self.put_options.append(kwargs)
        return {}

    def list_objects_v2(self, **kwargs):
        bucket = kwargs["Bucket"]
        prefix = kwargs["Prefix"]
        contents = [
            {"Key": key}
            for object_bucket, key in self.objects
            if object_bucket == bucket and key.startswith(prefix)
        ]
        return {"Contents": contents}

    def delete_objects(self, **kwargs):
        bucket = kwargs["Bucket"]
        deletion = kwargs["Delete"]
        for item in deletion["Objects"]:
            self.objects.pop((bucket, item["Key"]), None)
        return {"Deleted": deletion["Objects"]}


def write_index(index_dir):
    index_dir.mkdir()
    for name in INDEX_ARTIFACTS:
        (index_dir / name).write_bytes(name.encode("utf-8"))
    return index_dir


def test_workspace_round_trips_sources_and_index_artifacts(tmp_path):
    client = MemoryS3()
    store = S3WorkspaceStore(client, "private-bucket", "https://issuer", "user-1")
    index_dir = write_index(tmp_path / "build")

    manifest = store.save_workspace(
        [("folder\\notes.txt", b"private source")],
        index_dir,
        {"passage_count": 1},
    )

    assert manifest["sources"][0]["name"] == "notes.txt"
    assert store.load_sources() == [("notes.txt", b"private source")]
    restored_dir = tmp_path / "restored"
    restored = store.load_index(restored_dir)
    assert restored["version"] == manifest["version"]
    assert {path.name for path in restored_dir.iterdir()} == INDEX_ARTIFACTS
    assert all(option["ServerSideEncryption"] == "AES256" for option in client.put_options)


def test_user_prefixes_and_delete_are_isolated(tmp_path):
    client = MemoryS3()
    first = S3WorkspaceStore(client, "private-bucket", "https://issuer", "user-1")
    second = S3WorkspaceStore(client, "private-bucket", "https://issuer", "user-2")

    first.save_workspace(
        [("first.txt", b"first")],
        write_index(tmp_path / "first"),
        {"passage_count": 1},
    )
    second.save_workspace(
        [("second.txt", b"second")],
        write_index(tmp_path / "second"),
        {"passage_count": 1},
    )
    first.delete_workspace()

    assert first.load_manifest() is None
    assert second.load_sources() == [("second.txt", b"second")]


def test_saved_source_integrity_is_checked():
    client = MemoryS3()
    store = S3WorkspaceStore(client, "private-bucket", "https://issuer", "user-1")
    manifest = {
        "schema_version": 1,
        "version": "1" * 32,
        "saved_at": "2026-01-01T00:00:00+00:00",
        "sources": [
            {
                "id": "2" * 32,
                "name": "source.txt",
                "byte_size": 3,
                "sha256": "0" * 64,
            }
        ],
        "artifacts": sorted(
            {
                f"{INDEX_STEM}.index",
                f"{INDEX_STEM}.meta.json",
                f"{INDEX_STEM}.passages.jsonl",
                f"{INDEX_STEM}.passages.idx",
            }
        ),
        "metadata": {},
    }
    client.put_object(
        Bucket="private-bucket",
        Key=store.manifest_key,
        Body=json.dumps(manifest).encode("utf-8"),
    )
    client.put_object(
        Bucket="private-bucket",
        Key=f"{store.user_prefix}/versions/{manifest['version']}/sources/{'2' * 32}",
        Body=b"bad",
    )

    with pytest.raises(WorkspaceStorageError, match="integrity check"):
        store.load_sources()


def test_storage_config_requires_complete_credentials():
    with pytest.raises(ValueError, match="both access_key_id"):
        S3StorageConfig.from_mapping(
            {
                "bucket": "private-bucket",
                "region": "us-east-1",
                "access_key_id": "key",
            }
        )
