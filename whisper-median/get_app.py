"""Fetch only the upstream faster-whisper Python modules used in this test."""
import json
import hashlib
from pathlib import Path
import urllib.request

REV = "6cb639e70786aea42b9233006ae60eaf07190bdb"
HERE = Path(__file__).resolve().parent
TARGET = HERE / ".external/fw-current/faster_whisper"
TARGET.mkdir(parents=True, exist_ok=True)
for name, checksum in json.loads((HERE / "faster-sources.json").read_text()).items():
    target = TARGET / name
    if target.exists():
        payload = target.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/SYSTRAN/faster-whisper/{REV}/faster_whisper/{name}"
        with urllib.request.urlopen(url, timeout=45) as r:
            payload = r.read()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise RuntimeError("Unexpected digest for " + name)
    if not target.exists():
        target.write_bytes(payload)
    print(name, checksum)
