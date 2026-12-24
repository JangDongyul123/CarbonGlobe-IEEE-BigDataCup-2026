from pathlib import Path
import json, hashlib

root = Path(__file__).parent
manifest = json.loads((root / "PACKAGE_MANIFEST.json").read_text())
for row in manifest:
    p = root / row["path"]
    assert p.is_file(), row["path"]
    assert p.stat().st_size == row["bytes"], row["path"]
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"], row["path"]
print("PASS:", len(manifest), "packaged files verified")
