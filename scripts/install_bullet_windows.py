"""Install pinned conda-forge Bullet binaries inside the project venv.

Run with a Python that supplies requests and zstandard (the host base Python).
No global environment is modified. Package origins and SHA-256 are recorded.
"""
from pathlib import Path
import requests, zipfile, io, tarfile, zstandard, hashlib, json, argparse
root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--prefix',default=str(root/'.simvenv'));parser.add_argument('--manifest',default=str(root/'artifacts/bullet_packages.json'))
args=parser.parse_args();prefix=Path(args.prefix).resolve()
if not (prefix/'pyvenv.cfg').is_file():raise ValueError('Target must be an existing virtual environment, not a global Python prefix')
cache=root/'work/packages'
cache.mkdir(parents=True,exist_ok=True)
records=[]
packages={
    'pybullet-3.25-py311h42043a9_4.conda':'dbdda7744222f565ea291c48ec4529a59bd36e281ea4988b4dd3baec953f24ca',
    'bullet-cpp-3.25-hcf9f919_4.conda':'f4df9c7966c873878714e846731a9f196089207705cafcaa47ec56a0aa91ef53',
    'libzlib-1.3.1-h2466b09_2.conda':'ba945c6493449bed0e6e29883c4943817f7c79cbff52b83360f7b341277c6402',
}
for package,expected in packages.items():
    url='https://mirrors.nju.edu.cn/anaconda/cloud/conda-forge/win-64/'+package
    path=cache/package
    if not path.exists():
        r=requests.get(url,timeout=120);r.raise_for_status();path.write_bytes(r.content)
    z=zipfile.ZipFile(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Package hash mismatch: '+package)
    payload=next(n for n in z.namelist() if n.startswith('pkg-'))
    raw=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(z.read(payload)))
    with tarfile.open(fileobj=raw,mode='r|') as tar:
        for member in tar:
            target=(prefix/member.name).resolve()
            if not target.is_relative_to(prefix.resolve()):raise ValueError(member.name)
            tar.extract(member,prefix)
    records.append({'url':url,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
Path(args.manifest).write_text(json.dumps({'prefix':str(prefix),'packages':records},indent=2))
print('Installed Bullet into',prefix)

