from pathlib import Path
import sys,base64
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as s
base=Path(__file__).parent
content=base64.b64encode((base/'contracts_p2_native.py').read_bytes()).decode()
payload=f"from pathlib import Path\nimport base64\nPath('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/contracts_p2_native_20261118.py').write_bytes(base64.b64decode({content!r}))\n"+(base/'prepare_native_p2_remote.py').read_text(encoding='utf-8')
r=s.run('/root/miniconda3/bin/python -',payload.encode(),check=False)
out=base/'34_P2正式评估_20261118_v1'
(out/'native_prepare.stdout').write_bytes(r.stdout);(out/'native_prepare.stderr').write_bytes(r.stderr)
print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
