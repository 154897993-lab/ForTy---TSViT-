from pathlib import Path
import sys,subprocess,json
sys.path.insert(0,str(Path(__file__).parent));import s3_server_gateway as s
r=subprocess.run([s.original.SSH,'-G','-p',s.PORT,*s.options(),s.HOST],capture_output=True,text=True)
d={}
for line in r.stdout.splitlines():
 parts=line.split(' ',1)
 if len(parts)==2:d[parts[0]]=parts[1]
keep={k:d.get(k) for k in ['hostname','port','addressfamily','bindaddress','canonicalizehostname','connecttimeout']}
keep.update(proxycommand_present=d.get('proxycommand','none')!='none',proxyjump_present=d.get('proxyjump','none')!='none',exit_code=r.returncode)
print(json.dumps(keep))
