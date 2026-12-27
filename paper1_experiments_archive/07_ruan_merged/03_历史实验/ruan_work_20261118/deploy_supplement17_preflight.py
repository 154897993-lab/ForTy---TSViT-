from pathlib import Path
import base64,sys
sys.path.insert(0,str(Path(__file__).parent))
import s3_server_gateway as s
root=Path(__file__).parent
archive=Path(r'C:\Users\86187\xwechat_files\wxid_vnvk5uuagjwi22_644b\msg\file\2026-11\给阮_S3完成与17项补评交付包_20261118_v1.zip')
encoded=base64.b64encode(archive.read_bytes()).decode()
code=f"from pathlib import Path\nimport base64\np=Path('/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/s3_supplement17_20261118_v1/incoming_original.zip')\np.parent.mkdir(parents=True,exist_ok=True)\nassert not p.exists(),'Never replace original incoming package'\np.write_bytes(base64.b64decode({encoded!r}))\n"+(root/'supplement17_preflight_remote.py').read_text(encoding='utf-8')
r=s.run('/root/miniconda3/bin/python -',code.encode(),False)
out=root/'35_高辉S3接收与17项补评_20261118_v1';(out/'live_preflight.stdout').write_bytes(r.stdout);(out/'live_preflight.stderr').write_bytes(r.stderr)
print(r.stdout.decode());print(r.stderr.decode());raise SystemExit(r.returncode)
