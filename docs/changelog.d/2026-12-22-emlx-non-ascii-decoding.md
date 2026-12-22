## 2026-12-22: Decode non-ASCII Apple Mail messages when indexing

- `leann index-email` read each `.emlx` file as UTF-8 text and dropped every byte
  that was not valid UTF-8, then parsed what remained with the compat32 email
  policy. A subject or sender written as an RFC 2047 encoded-word stayed in that
  raw form (`=?utf-8?q?Reuni=C3=B3n...?=`), a body declared as iso-8859-1 or gbk
  lost its accented and CJK characters (`Información` became `Informacin`), and
  the Apple Mail plist that follows the message was indexed as part of the body.
- The reader now reads the file as bytes, keeps only the message counted by the
  length prefix, parses it with the default email policy so encoded-word headers
  are decoded, and decodes each body part with the charset that part declares.
  HTML is still included only when `include_html` is set.
