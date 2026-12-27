exec(open('eu_push.py',encoding='utf-8-sig').read().split('for n in sys.argv')[0])
for i in range(6):
 try:
  a=subprocess.run(cmd+[sys.argv[1]],timeout=32)
  if a.returncode!=255:sys.exit(a.returncode)
 except subprocess.TimeoutExpired:pass
sys.exit(1)
