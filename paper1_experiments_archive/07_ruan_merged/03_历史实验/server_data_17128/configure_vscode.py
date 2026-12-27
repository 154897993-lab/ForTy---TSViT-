from pathlib import Path
import datetime, json, shutil, subprocess
ROOT=Path(__file__).resolve().parent
HOME=Path(r'C:\Users\86187')
ssh_dir=HOME/'.ssh'
ssh_dir.mkdir(exist_ok=True)
src=Path(r'C:\Users\86187\AppData\Local\Temp\paper1_server_auth_20261115\paper1_deploy_ed25519')
key=ssh_dir/'paper1_deploy_ed25519'
if key.exists() and key.read_bytes()!=src.read_bytes():
    raise RuntimeError('Existing persistent key differs; do not overwrite')
if not key.exists(): shutil.copy2(src,key)
sid=subprocess.check_output(['whoami','/user','/fo','csv','/nh'],text=True).strip().split(',')[-1].strip('"')
subprocess.run(['icacls',str(key),'/inheritance:r','/grant:r','*'+sid+':F'],check=True,capture_output=True)
config=ssh_dir/'config'
old=config.read_text(encoding='utf-8-sig') if config.exists() else ''
alias='paper1-data-17128'
block='\nHost '+alias+'\n    HostName connect.weste.seetacloud.com\n    Port 17128\n    User root\n    IdentityFile '+key.as_posix()+'\n    IdentitiesOnly yes\n    UserKnownHostsFile '+(ROOT.parent/'server_17128_known_hosts').as_posix()+'\n    ServerAliveInterval 30\n    ServerAliveCountMax 3\n'
if 'Host '+alias not in old:
    if config.exists(): shutil.copy2(config,ssh_dir/('config.backup_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')))
    config.write_text(block+'\n'+old,encoding='utf-8')
g=Path(r'G:\第一篇论文\14_P2数据准备与审计_20261116')
g.mkdir(parents=True,exist_ok=True)
workspace={'folders':[{'name':'论文一服务器项目','uri':'vscode-remote://ssh-remote+'+alias+'/root/autodl-tmp/paper1_forty_unet'}],
           'settings':{'remote.SSH.remotePlatform':{alias:'linux'}}}
(g/'论文一_新服务器17128.code-workspace').write_text(json.dumps(workspace,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'ssh_alias':alias,'ssh_config':str(config),'workspace':str(g/'论文一_新服务器17128.code-workspace'),'password_saved':False},ensure_ascii=False))
