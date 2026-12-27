exec(open('eu_push.py',encoding='utf-8-sig').read().split('for n in sys.argv')[0])
data=pathlib.Path('audit6336_gpu.py').read_bytes()
cmd[cmd.index('ConnectTimeout=12')]='ConnectTimeout=7'
script="""cd eu18 && cat >audit6336_gpu.py.upload && mv audit6336_gpu.py.upload audit6336_gpu.py.ready && tail -14 a6336src.log && (nohup flock -n diag6336.lock env PYTHONPATH=/home/ubuntu/eu18/sdk OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /home/ubuntu/flair-direct-seed13/.venv/bin/python -u audit6336_gpu.py.ready >a6336gpu.log 2>&1 </dev/null &)"""
for i in range(10):
 r=subprocess.run(cmd+[script],input=data)
 if r.returncode!=255:sys.exit(r.returncode)
sys.exit(1)
