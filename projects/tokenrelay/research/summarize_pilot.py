"""Print elapsed time and paired change over fresh development blocks."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
files = [root / 'pilot.jsonl', *sorted(root.glob('pilot-repeat-*.jsonl'))]
groups = defaultdict(list)
for path in files:
    records = [json.loads(line) for line in path.read_text().splitlines()][1:]
    for name in ('tiny', 'shuffled', 'clustered'):
        rows = [r for r in records if r['distribution'] == name]
        if [r['arm'] for r in rows] != list('ABBA') or not all(r['exact'] for r in rows):
            raise ValueError(f'Incomplete or mismatched block: {path}, {name}')
        a, b = (median(r['elapsed_s'] for r in rows if r['arm'] == arm) for arm in 'AB')
        groups[name].append((a, b, 100 * (b / a - 1)))
print('distribution,blocks,static_ms,balanced_ms,paired_elapsed_change_pct,balanced_faster_blocks')
for name, values in groups.items():
    a, b, changes = zip(*values)
    print(f'{name},{len(values)},{1000*median(a):.2f},{1000*median(b):.2f},'
          f'{median(changes):+.1f},{sum(change < 0 for change in changes)}')
