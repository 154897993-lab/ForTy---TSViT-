exec(open('eu_push.py',encoding='utf-8-sig').read().split('for n in sys.argv')[0])
cmd[cmd.index('ConnectTimeout=12')]='ConnectTimeout=8'
for i in range(12):
 r=subprocess.run(cmd+[sys.argv[1]],input=pathlib.Path(sys.argv[2]).read_bytes() if len(sys.argv)>2 else b'')
 if r.returncode!=255:sys.exit(r.returncode)
sys.exit(1)
