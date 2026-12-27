from pathlib import Path
import json,os,subprocess
p=Path('/root/autodl-tmp/paper1_forty_unet/data_preparation/ruan_p2_candidate_20261116')
pid=int((p/'04_logs/job.pid').read_text())
print(json.dumps({'load':os.getloadavg(),'cpu_count':os.cpu_count(),'process':subprocess.run(['ps','-p',str(pid),'-o','pid,etimes,pcpu,pmem,nlwp,rss,args'],capture_output=True,text=True).stdout,'disk':subprocess.run(['df','-h',str(p)],capture_output=True,text=True).stdout,'memory':Path('/proc/meminfo').read_text().splitlines()[:4]},ensure_ascii=False))
