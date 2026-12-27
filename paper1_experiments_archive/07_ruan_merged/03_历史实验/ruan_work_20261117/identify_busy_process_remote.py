from pathlib import Path
import json
out=[]
for pid in [1400,1401]:
 p=Path('/proc')/str(pid)
 if not p.exists():continue
 args=(p/'cmdline').read_bytes().decode(errors='replace').split('\0');safe=[]
 for i,arg in enumerate(args):
  if i and args[i-1] in ['-c','--command']:safe.append('[inline program omitted]')
  elif len(arg)<300 and (arg.startswith('/') or arg.startswith('-') or i==0):safe.append(arg)
 out.append({'pid':pid,'program_arguments_paths_only':safe,'cwd':str((p/'cwd').resolve()),'stdout':str((p/'fd/1').resolve()),'stderr':str((p/'fd/2').resolve())})
print(json.dumps(out))
