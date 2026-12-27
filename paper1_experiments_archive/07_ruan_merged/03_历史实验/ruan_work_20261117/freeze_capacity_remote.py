from pathlib import Path
import json,shutil
def number(p):
 p=Path(p)
 if not p.exists():return None
 v=p.read_text().strip()
 return None if v=='max' else int(v)
limit=number('/sys/fs/cgroup/memory.max');used=number('/sys/fs/cgroup/memory.current')
mem={s.split(':')[0]:int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemTotal:','MemAvailable:'))}
disk=shutil.disk_usage('/root/autodl-tmp')
print(json.dumps({'memory_limit_GiB':round(limit/2**30,2) if limit else None,'memory_current_GiB':round(used/2**30,2) if used is not None else None,'container_remaining_GiB':round((limit-used)/2**30,2) if limit and used is not None else None,'host_mem_available_GiB':round(mem['MemAvailable']/2**30,2),'data_disk_total_GiB':round(disk.total/2**30,2),'data_disk_free_GiB':round(disk.free/2**30,2),'note':'host memory is not a guarantee of this instance allocation; use cgroup limit where present'}))
