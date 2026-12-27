from collect_adaptive10 import *
b=io.BytesIO()
with tarfile.open(fileobj=b,mode="w:gz") as f:
 for k in ['purity_meta.json','purity.py']: f.add(k)
cmd="""cd ~/flair-direct-seed13 && tar xzf - && tmux new-session -d -s purity '(.venv/bin/python -m pip install --target ./pillow_local pillow && PYTHONPATH=pillow_local .venv/bin/python -u purity.py) >purity.log 2>&1'"""
for i in range(3):
 if not subprocess.run(SSH+[cmd],input=b.getvalue(),timeout=75).returncode:break
