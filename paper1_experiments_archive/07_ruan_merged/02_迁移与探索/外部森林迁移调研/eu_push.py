import subprocess,sys,pathlib,hashlib
h=pathlib.Path.home()/'.ssh'
cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(h/'paper1-spot-00f6c4b5-known_hosts'),'-i',str(h/'paper1-v72-east-forest-key.pem'),'ubuntu@54.242.117.128']
for n in sys.argv[1:]:
 data=pathlib.Path(n).read_bytes()
 for i in range(4):
  try:
   r=subprocess.run(cmd+['cd eu18 && cat > '+n+'.upload && echo "'+hashlib.sha256(data).hexdigest()+'  '+n+'.upload" | sha256sum -c && mv '+n+'.upload '+n+'.ready'],input=data,timeout=150)
   if not r.returncode:break
  except subprocess.TimeoutExpired:pass
 else:raise RuntimeError(n)
