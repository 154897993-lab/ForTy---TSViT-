from pathlib import Path
import sys,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'server_data_17128'))
import server_access as original
HOST='root@connect.westb.seetacloud.com';PORT='22291'
KNOWN=Path(__file__).parent/'server_22291_known_hosts'
def options():
 bridge=Path(__file__).parent/'ssh_socket_bridge.py'
 proxy='D:/anaconda/python.exe -I -B "'+str(bridge).replace('\\','/')+'" %h %p'
 return ['-i',str(original.KEY),'-o','BatchMode=yes','-o','ConnectTimeout=25','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-o','UserKnownHostsFile='+str(KNOWN).replace('\\','/'),'-o','StrictHostKeyChecking=accept-new','-o','ProxyCommand='+proxy]
def run(command,payload=None,check=True):
 return subprocess.run([original.SSH,'-p',PORT,*options(),HOST,command],input=payload,capture_output=True,check=check)
def download(source,dest):
 return subprocess.run([original.SCP,'-P',PORT,*options(),HOST+':'+source,str(dest)],check=True)
if __name__=='__main__':
 p=Path(sys.argv[1]);r=run('/root/miniconda3/bin/python -',p.read_bytes(),False)
 root=Path(__file__).parent/'35_高辉S3接收与17项补评_20261118_v1';root.mkdir(exist_ok=True)
 (root/(p.stem+'.stdout')).write_bytes(r.stdout);(root/(p.stem+'.stderr')).write_bytes(r.stderr)
 print(r.stdout.decode('utf-8','replace'));print(r.stderr.decode('utf-8','replace'));raise SystemExit(r.returncode)
