import subprocess,sys,json,shlex
code="""import boto3,json
from botocore.config import Config
s=boto3.client('s3',region_name='us-west-2',config=Config(signature_version='s3v4'))
p='external-forest/ssl4eo-eu-forest-2018-v1/parallel_replay/seoul/'
b='paper1-forty-20261125-7a4c'
print(json.dumps([s.generate_presigned_url(fn,Params=dict(Bucket=b,Key=p+key),ExpiresIn=7200) for fn,key in [('get_object','inputs.tgz'),('put_object','zero_v1/results.zip')]]))"""
r=subprocess.run([sys.executable,'eu_ssh.py','cd eu18 && PYTHONPATH=$PWD/sdk python3 -c '+shlex.quote(code)],capture_output=True,text=True)
if r.returncode:sys.exit('Could not sign the two replay objects')
src,dst=json.loads(r.stdout)
job="""set -eu
umask 077
mkdir -p ~/eu18
cd ~
if [ ! -f eu18/seoul-inputs.done ]; then
 curl --fail --silent --retry 3 -o eu18/seoul-inputs.tgz %s
 tar xzf eu18/seoul-inputs.tgz
 touch eu18/seoul-inputs.done
fi
printf '%%s\n' %s >eu18/seoul-upload.url
cd eu18
for n in $(seq 1 150); do
 if ~/eu-venv/bin/python -c 'import torch,boto3;assert torch.cuda.is_available()' 2>/dev/null; then break; fi
 sleep 8
done
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ~/eu-venv/bin/python -u eu_seoul_run.py
rm -f seoul-upload.url
""" % (shlex.quote(src),shlex.quote(dst))
command='umask 077; mkdir -p ~/eu18; cat > ~/eu18/seoul-replay.sh; (nohup flock -n ~/eu18/seoul-replay.lock bash ~/eu18/seoul-replay.sh > ~/eu18/seoul_replay.log 2>&1 </dev/null &)'
r=subprocess.run([sys.executable,'eu_seoul_ssh.py',command],input=job,text=True)
sys.exit(r.returncode)
