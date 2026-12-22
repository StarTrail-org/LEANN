"""Regression tests for Apple Mail .emlx indexing of non-ASCII messages."""

from __future__ import annotations

import base64
from pathlib import Path

from apps.email_data.LEANN_email_reader import EmlxReader


def _write_emlx(path: Path, message: bytes) -> None:
    """Write an .emlx file: byte-length prefix, raw message, then a plist."""
    plist = (
        b'<?xml version="1.0" encoding="UTF-8"?>'
        b'<plist version="1.0"><dict><key>SECRET_PLIST</key></dict></plist>'
    )
    path.write_bytes(f"{len(message)}\n".encode() + message + plist)


def test_emlx_reader_decodes_rfc2047_headers_and_iso8859_body_and_drops_plist(tmp_path):
    message = (
        b"From: =?utf-8?q?Jos=C3=A9_Mu=C3=B1oz?= <jose@example.com>\n"
        b"To: team@example.com\n"
        b"Subject: =?utf-8?q?Reuni=C3=B3n_de_prensa?=\n"
        b"Date: Mon, 01 Jan 2024 10:00:00 +0000\n"
        b"Content-Type: text/plain; charset=iso-8859-1\n"
        b"Content-Transfer-Encoding: 8bit\n"
        b"\n"
        b"Informaci\xf3n de la reuni\xf3n: caf\xe9 ma\xf1ana\n"
    )
    _write_emlx(tmp_path / "1.emlx", message)

    docs = EmlxReader().load_data(str(tmp_path))

    assert len(docs) == 1
    text = docs[0].text
    assert "Reunión de prensa" in text
    assert "José Muñoz <jose@example.com>" in text
    assert "Información de la reunión: café mañana" in text
    assert "=?utf-8" not in text
    assert "<plist" not in text
    assert "SECRET_PLIST" not in text


def test_emlx_reader_decodes_each_part_charset_and_skips_html_unless_asked(tmp_path):
    plain = base64.b64encode("会议纪要:下周讨论预算。".encode("gbk"))
    html = base64.b64encode(b"<p>HTML_ONLY_MARKER</p>")
    subject = base64.b64encode("会议纪要".encode("gbk"))
    message = (
        b"From: =?utf-8?q?Ana_Mar=C3=ADa?= <ana@example.com>\n"
        b"To: team@example.com\n"
        b"Subject: =?gbk?B?" + subject + b"?=\n"
        b"Date: Mon, 01 Jan 2024 10:00:00 +0000\n"
        b"MIME-Version: 1.0\n"
        b'Content-Type: multipart/mixed; boundary="BOUNDARY"\n'
        b"\n"
        b"--BOUNDARY\n"
        b"Content-Type: text/plain; charset=gbk\n"
        b"Content-Transfer-Encoding: base64\n"
        b"\n" + plain + b"\n"
        b"--BOUNDARY\n"
        b"Content-Type: text/html; charset=utf-8\n"
        b"Content-Transfer-Encoding: base64\n"
        b"\n" + html + b"\n"
        b"--BOUNDARY--\n"
    )
    _write_emlx(tmp_path / "2.emlx", message)

    docs = EmlxReader().load_data(str(tmp_path))

    assert len(docs) == 1
    text = docs[0].text
    assert "会议纪要" in text
    assert "会议纪要:下周讨论预算。" in text
    assert "Ana María <ana@example.com>" in text
    assert "HTML_ONLY_MARKER" not in text
    assert "=?gbk" not in text
    assert "<plist" not in text
    assert "SECRET_PLIST" not in text

    with_html = EmlxReader(include_html=True).load_data(str(tmp_path))
    assert "HTML_ONLY_MARKER" in with_html[0].text
    assert "会议纪要:下周讨论预算。" in with_html[0].text
