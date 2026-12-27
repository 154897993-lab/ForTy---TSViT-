from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'server_data_17128'))
from server_access import upload
remote='/root/autodl-tmp/paper1_forty_unet/ruan_delivery_20261117/p2_assets_job_remote_20261118_v1.py'
upload(HERE/'p2_assets_job_remote.py',remote)
print(remote)
