from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
lines=['# Track 1 execution status','', '2026-11-28, Asia/Shanghai. Original checkout; no sub-agents or worktrees.','',
       '## Measured runs (only completed episodes counted)','', '| Run | Task | Successes / completed attempts |','|---|---|---:|']
for folder in ['collection','eval_rgb','custom_baseline','custom_safe_baseline','custom_method']:
    path=root/'artifacts'/folder/'summary.json'
    if path.exists():
        for task,s in json.loads(path.read_text()).items():lines.append(f"| {folder} | {task} | {s['successes']} / {s['episodes']} |")
if not (root/'artifacts/eval_rgb/sort/episodes.jsonl').exists():
    for path in sorted((root/'artifacts/eval_rgb_sort_batches').glob('*/summary.json')):
        for task,s in json.loads(path.read_text()).items():lines.append(f"| RGB Sort {path.parent.name} | {task} | {s['successes']} / {s['episodes']} |")
status='All planned physical rollouts are complete.' if (root/'artifacts/final_metrics.json').exists() else 'Runs below the planned denominators are in progress.'
lines+=['','Main benchmark targets: collection 20 episodes per task; held-out RGB 30 per task. Custom comparisons: 20 paired seeds each. '+status,'',
        '- Three true-physics benchmarks and the ordered barrier task implemented. No object teleportation/attachment during rollout.',
        '- Gymnasium, deterministic reset pixels, idle-negative success and policy-boundary checks passed.',
        '- All 250 real demonstrations downloaded, checked and used for episode-disjoint training/validation. Three CNN chunk BC checkpoints saved.',
        '- Real-data checkpoints passed offline shape/latency/guard checks; real-robot trials = 0.',
        '- Real robot units/calibration and live interface must be verified at the actual course test. No physical score claimed.',
        '- `doc/` is read-only; initial SHA-256 manifest in artifacts/doc_manifest_before.json. Final comparison will be recorded.',
        '- Literature review, scene specification, onsite guide and report drafts are under reports/. Member identities remain explicit placeholders.',
        '- Midterm due Dec 2 at 23:59 Beijing; presentation Dec 30; final report Jan 6, 2027. No course upload or external messages sent.']
(root/'PROGRESS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
