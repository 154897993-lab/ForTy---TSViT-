from pathlib import Path
import subprocess

HOST = 'root@connect.weste.seetacloud.com'
PORT = '17128'
ROOT = Path(__file__).resolve().parent
SSH = r'C:\Windows\System32\OpenSSH\ssh.exe'
SCP = r'C:\Windows\System32\OpenSSH\scp.exe'
KEY = Path(r'C:\Users\86187\.ssh\paper1_deploy_ed25519')
if not KEY.exists():
    KEY = Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115\paper1_deploy_ed25519')
KNOWN = ROOT.parent / 'server_17128_known_hosts'

def options():
    return ['-i', str(KEY), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3',
            '-o', 'UserKnownHostsFile=' + str(KNOWN).replace('\\', '/')]

def run(command, payload=None, check=True):
    return subprocess.run([SSH, '-p', PORT, *options(), HOST, command],
                          input=payload, capture_output=True, check=check)

def python(script):
    return run('/root/miniconda3/bin/python -', Path(script).read_bytes())

def upload(source, dest):
    subprocess.run([SCP, '-P', PORT, *options(), str(source), HOST + ':' + dest], check=True)

def download(source, dest):
    subprocess.run([SCP, '-P', PORT, *options(), HOST + ':' + source, str(dest)], check=True)

if __name__ == '__main__':
    import sys
    result = python(sys.argv[1])
    sys.stdout.buffer.write(result.stdout)
    sys.stderr.buffer.write(result.stderr)
