from collect_adaptive10 import *
import sys
name=sys.argv[1]
src=Path(f'flair_{name}.py').read_bytes()
cmd=f"""cd ~/flair-direct-seed13 && cat > flair_{name}.tmp && echo '{hashlib.sha256(src).hexdigest()}  flair_{name}.tmp' | sha256sum -c - && mv flair_{name}.tmp flair_{name}.py && .venv/bin/python -m py_compile flair_{name}.py && tmux new-session -d -s {name} 'while tmux has-session -t restore10 2>/dev/null; do sleep 4; done; for n in 1 2 3; do OPENBLAS_NUM_THREADS=1 .venv/bin/python -u flair_{name}.py >>{name}.log 2>&1 && break; sleep 8; done' && tmux ls"""
subprocess.run(SSH+[cmd],input=src,check=True,timeout=45)
