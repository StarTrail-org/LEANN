
import asyncio

import pytest
from leann.cli import LeannCLI


@pytest.mark.parametrize(
    "filters",
    ["not-json", "[1, 2, 3]"],
)
def test_json_search_invalid_metadata_filters(tmp_path, monkeypatch, capsys, filters):
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    parser = cli.create_parser()

    # Mock index resolution to avoid loading a real index.
    monkeypatch.setattr(
        cli,
        "_resolve_index_path",
        lambda *args, **kwargs: "mock.leann",
    )

    # Simulate a search with invalid metadata filters.
    args = parser.parse_args(
        [
            "search",
            "my-docs",
            "test query",
            "--json",
            "--metadata-filters",
            filters,
        ]
    )

    # Verify that invalid input returns exit code 2.
    with pytest.raises(SystemExit) as exc:
        asyncio.run(cli.search_documents(args))

    assert exc.value.code == 2

    # Verify that errors do not contaminate stdout.
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Error:" in captured.err
    assert "--metadata-filters" in captured.err
