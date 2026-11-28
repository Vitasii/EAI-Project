"""Download the public course data without touching doc/."""
from pathlib import Path
import requests, zipfile, hashlib, json, time

root = Path(__file__).resolve().parents[1]
dest = root / "data/official"
dest.mkdir(parents=True, exist_ok=True)
url = "https://cloud.tsinghua.edu.cn/d/9f0b20575828433dacf2/files/?p=%2Fdataset.zip&dl=1"
path = dest / "dataset.zip"
if not path.exists() or path.stat().st_size != 870304280:
    part = path.with_suffix(".part")
    response = requests.get(url, stream=True, timeout=(30, 120))
    response.raise_for_status()
    t = time.monotonic()
    with part.open("wb") as f:
        for chunk in response.iter_content(2**20):
            f.write(chunk)
            if time.monotonic() - t > 15:
                print(f"Downloaded {f.tell()/1e6:.0f} MB", flush=True)
                t = time.monotonic()
    part.replace(path)
z = zipfile.ZipFile(path)
inventory = [{"name":x.filename,"bytes":x.file_size} for x in z.infolist()]
(dest / "inventory.json").write_text(json.dumps(inventory,indent=2))
(dest / "provenance.json").write_text(json.dumps({"source":url,"bytes":path.stat().st_size,"sha256":hashlib.file_digest(path.open('rb'),'sha256').hexdigest()},indent=2))
print(f"{len(inventory)} entries, {sum(x['bytes'] for x in inventory)/1e9:.2f} GB unpacked",flush=True)
# All entries checked to remain within the intended directory.
target = (dest / "unpacked").resolve()
for entry in z.infolist():
    if not (target / entry.filename).resolve().is_relative_to(target):
        raise ValueError("Unsafe ZIP member")
z.extractall(target)
print("Extracted data",flush=True)
