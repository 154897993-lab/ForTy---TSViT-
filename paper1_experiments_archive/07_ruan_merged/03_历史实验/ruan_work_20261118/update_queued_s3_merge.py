from pathlib import Path
import sys,base64,ast
sys.path.insert(0,str(Path(__file__).parent));import s3_server_gateway as s
p=Path(__file__).parent/'merge_supplement17_remote.py';ast.parse(p.read_text(encoding='utf-8'));encoded=base64.b64encode(p.read_bytes()).decode()
code=f'''from pathlib import Path
import base64,json
t=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1')
assert not (t/'merge_progress.json').exists(),'Do not change a running/published calculation'
p=t/'merge_supplement17.py';(t/'merge_supplement17_draft_original.py').write_bytes(p.read_bytes());p.write_bytes(base64.b64decode({encoded!r}))
print(json.dumps({{'updated':'readable conclusions and copyable handoff messages; all numerical rules unchanged'}}))
'''
r=s.run('/root/miniconda3/bin/python -',code.encode(),False);print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
