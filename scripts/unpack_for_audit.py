from pathlib import Path
import sys,zipfile,json,hashlib
source=Path(sys.argv[1]).resolve();target=Path(sys.argv[2]).resolve()
target.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(source) as z:
    for entry in z.infolist():
        if not (target/entry.filename).resolve().is_relative_to(target):raise ValueError('Unsafe ZIP path')
    z.extractall(target)
    manifest=json.loads(z.read('package_manifest.json'))
    for name,row in manifest.items():
        p=target/name
        assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],name
print('Unpacked and hash-checked',len(manifest),'files into',target)
