from pathlib import Path
import subprocess,sys,time
import launch_flair_long100 as m
for _ in range(350):
    try:
        lines=m.hosts.ssh(0,"cd /opt/dlami/nvme/flair-hub-main-v1 && tail -5 region100.log").decode()
        if "ZIP_VERIFIED" in lines:
            subprocess.run([sys.executable,"fetch_flair_regions.py"],check=True)
        if Path("FLAIR-HUB_5组_云区分档配对与置信区间.sha256.txt").is_file():
            m.hosts.ssh(0,"cd /opt/dlami/nvme/flair-hub-main-v1 && touch region100_download_verified")
            print("LOCAL_VERIFIED",flush=True)
            break
    except Exception as exc:
        print(type(exc).__name__,flush=True)
    time.sleep(50)
