import collections,json
from pathlib import Path
d=json.loads(Path('strict_main_rescreen/audit.json').read_text())
rows=[v[2]['winter'] for v in d.values() if len(v)>2 and v[1] in ['no_winter','unresolved_winter']]
print(collections.Counter((bool(r['AWS_candidates']),bool(r['PC_candidates'])) for r in rows))
print(collections.Counter(x.split(':')[0] for r in rows for x in r['PC_errors']))
print([r for r in rows if r['AWS_errors'] or r['PC_errors']][:4])
