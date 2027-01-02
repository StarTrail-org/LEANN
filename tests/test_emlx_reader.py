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


def test_emlx_reader_keeps_mail_when_address_header_cannot_be_parsed(tmp_path):
    # policy.default raises on these From values; the message is still indexed.
    body = b"presupuesto del trimestre\n"
    headers = {
        "newline.emlx": b"From: =?utf-8?q?a=0Ab?= <a@x.com>\n",
        "domain.emlx": b"From: a@[\n",
        "rawaddr.emlx": b"From: \xbb\xe1\xd2\xe9 <a@[1.2.3.4>\n",
    }
    for name, from_header in headers.items():
        message = (
            from_header
            + b"To: team@example.com\n"
            + b"Subject: Informe\n"
            + b"Date: Mon, 01 Jan 2024 10:00:00 +0000\n"
            + b"Content-Type: text/plain; charset=utf-8\n"
            + b"\n"
            + body
        )
        _write_emlx(tmp_path / name, message)

    docs = EmlxReader().load_data(str(tmp_path))

    assert len(docs) == 3
    assert all("presupuesto del trimestre" in doc.text for doc in docs)
    for doc in docs:
        doc.text.encode("utf-8")


def test_emlx_reader_keeps_cjk_when_gb2312_body_contains_gbk_bytes(tmp_path):
    # 镕 is gbk but not gb2312. One bad character must not wipe the part.
    # \uff0c is the fullwidth comma. Written as an escape so ruff RUF001
    # does not treat it as an ambiguous ASCII comma; the bytes are the same.
    body = "请朱镕基参加会议\uff0c讨论预算".encode("gbk")
    message = (
        b"From: li@example.com\n"
        b"To: team@example.com\n"
        b"Subject: Informe\n"
        b"Date: Mon, 01 Jan 2024 10:00:00 +0000\n"
        b"Content-Type: text/plain; charset=gb2312\n"
        b"Content-Transfer-Encoding: 8bit\n"
        b"\n" + body
    )
    _write_emlx(tmp_path / "3.emlx", message)

    docs = EmlxReader().load_data(str(tmp_path))

    assert len(docs) == 1
    assert "参加会议" in docs[0].text


def test_emlx_reader_respects_include_html_for_single_part_mail(tmp_path):
    html = "<p>Résumé for next week</p>"
    message = (
        b"Content-Type: text/html; charset=iso-8859-1\n"
        b"Content-Transfer-Encoding: base64\n"
        b"\n" + base64.b64encode(html.encode("iso-8859-1")) + b"\n"
    )
    _write_emlx(tmp_path / "newsletter.emlx", b"Subject: Weekly news\n" + message)
    _write_emlx(tmp_path / "untitled.emlx", message)

    docs = EmlxReader().load_data(str(tmp_path))

    assert len(docs) == 1
    assert "[Subject]: Weekly news" in docs[0].text
    assert html not in docs[0].text

    with_html = EmlxReader(include_html=True).load_data(str(tmp_path))
    assert len(with_html) == 2
    assert all(html in doc.text for doc in with_html)
