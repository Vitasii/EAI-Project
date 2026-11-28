"""Package a truthful offline review snapshot; never uploads anything."""
from pathlib import Path
import zipfile,json,hashlib,argparse

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--include-official-data',action='store_true');args=p.parse_args()
audit=json.loads((root/'artifacts/artifact_audit.json').read_text())
assert json.loads((root/'artifacts/doc_integrity.json').read_text())['identical']
assert (root/'artifacts/final_metrics.json').exists()
portable_path=root/'artifacts/audit/portable_package.json'
if portable_path.exists():
    portable=json.loads(portable_path.read_text())
    for name,digest in portable['runtime_model_config_asset_hashes'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,('Changed since isolated package probe',name)
for report in ['midterm','technical_report']:assert (root/f'reports/{report}.pdf').exists()
dest=root/'submission';dest.mkdir(exist_ok=True)
target=dest/('eai_track1_review_with_data.zip' if args.include_official_data else 'eai_track1_review.zip')
files=[]
for name in ['eai','scripts','configs','assets','reports']:
    files.extend(p for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.log','.aux','.out','.toc'] and 'rendered' not in p.parts)
for name in ['collection','eval_rgb','custom_baseline','custom_safe_baseline','custom_method','real_bc','stress_calibration','native_camera_check','offline_fixtures','evaluated_source','audit']:
    files.extend(p for p in (root/'artifacts'/name).rglob('*') if p.is_file())
files.extend(p for p in (root/'artifacts').iterdir() if p.is_file())
for name in ['README.md','PROGRESS.md','pyproject.toml','environment-windows.yml','.gitignore']:files.append(root/name)
for name in ['provenance.json','inventory.json']:
    if (root/'data/official'/name).exists():files.append(root/'data/official'/name)
if args.include_official_data:files.append(root/'data/official/dataset.zip')
# Keep one authentic development failure without the many tuning runs.
for name in ['run_config.json','episodes.jsonl','seed_1.mp4']:
    path=root/'artifacts/dev_rgb_v1/stack'/name
    if path.exists():files.append(path)
manifest={str(f.relative_to(root)).replace('\\','/'):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(set(files))}
(dest/'package_manifest.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for f in sorted(set(files)):z.write(f,str(f.relative_to(root)))
    z.write(dest/'package_manifest.json','package_manifest.json')
with zipfile.ZipFile(target) as z:assert z.testzip() is None
sha=hashlib.sha256(target.read_bytes()).hexdigest()
(dest/(target.name+'.sha256')).write_text(sha+'  '+target.name+'\n')
print(json.dumps({'path':str(target),'bytes':target.stat().st_size,'files':len(manifest),'sha256':sha,'uploaded':False},indent=2))
