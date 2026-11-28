from pathlib import Path
import json,hashlib,subprocess
ROOT=Path(__file__).resolve().parents[1];target=ROOT/'work/package_audit/v2';out=ROOT/'artifacts/audit'
clean=json.loads((out/'portable_clean_probe.json').read_text());torch=json.loads((out/'portable_torch_probe.json').read_text())
assert clean['system_site_packages_enabled'] is False
prefix=(ROOT/'work/package_audit/clean_runtime').resolve()
assert all(Path(p).resolve().is_relative_to(prefix) for p in clean['dependency_paths'].values())
assert all(r['reset_and_three_physics_steps'] for r in clean['checks'].values())
assert torch['native_rgb_checkpoints']=='all three inferred outside package cwd'
integration=json.loads((target/'artifacts/audit/deployment_integration.json').read_text())
assert integration['actual_robot_trials']==0 and integration['trial_recording']['real_started']==0
assert all(integration[t]['shape']==[16,12 if t=='sort' else 6] for t in ('lift','stack','sort'))
audit=json.loads((target/'artifacts/artifact_audit.json').read_text())
assert audit['doc_integrity'].startswith('Original doc directory intentionally not in compact ZIP')
session=target/integration['trial_recording']['offline_session']
cli_out=out/'portable_cli_trial_summary.json'
result=subprocess.run([str(prefix/'Scripts/python.exe'),'-I',str(target/'scripts/onsite_eval.py'),'summary',
                       '--directories',str(session),'--output',str(cli_out)],cwd=ROOT/'work/package_audit/foreign_cwd',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
assert result.returncode==0,result.stdout
cli=json.loads(cli_out.read_text());assert cli['totals_by_mode']['real']=={'started':0,'completed':0,'pending':0}
paths=[]
for name in ['eai','configs','assets']:paths += [p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
paths += list((ROOT/'artifacts/real_bc').glob('*/best.pt'))
paths += [ROOT/'scripts/onsite_eval.py',ROOT/'scripts/check_offline_deployment.py',ROOT/'scripts/check_audit_integration.py']
hashes={}
for p in paths:
    relative=p.relative_to(ROOT);digest=hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest==hashlib.sha256((target/relative).read_bytes()).hexdigest(),str(relative)
    hashes[relative.as_posix()]=digest
report={'tested_candidate_zip_sha256':hashlib.sha256((ROOT/'submission/eai_track1_review.zip').read_bytes()).hexdigest(),
        'extracted_root':str(target),'foreign_cwd':str(ROOT/'work/package_audit/foreign_cwd'),
        'manifest_verified_files':len(json.loads((target/'package_manifest.json').read_text())),
        'clean_dependency_runtime':clean,'explicit_torch_dependency_runtime':torch,
        'packaged_native_fixture_model_and_recorder_checks':'passed','portable_artifact_audit':'passed; original doc absent, live comparison explicitly skipped',
        'onsite_cli_summary_with_clean_core_runtime':'passed; actual real counts zero',
        'real_robot_trials':0,'runtime_model_config_asset_hashes':hashes,
        'scope':'Project files/resources and core dependencies tested in isolation. Torch models tested using the explicitly named existing Torch runtime; not a clean Torch installation or a different physical machine.',
        'release_note':'Final ZIP adds audit evidence and documentation; runtime/model/config/asset hashes must remain identical to this tested candidate.'}
(out/'portable_package.json').write_text(json.dumps(report,indent=2))
print('Portable release verified:',len(hashes),'runtime/model/config/asset files; real trials zero')
