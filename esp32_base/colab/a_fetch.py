import os, subprocess
os.makedirs('/content/duet/pop909', exist_ok=True)
log = open('/content/duet/pop909/fetch.log', 'w')
if not os.path.isdir('/content/duet/pop909/repo/POP909'):
    subprocess.Popen("nice -n 15 git clone --depth 1 https://github.com/music-x-lab/POP909-Dataset.git /content/duet/pop909/repo && echo CLONED",
                     shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print("started clone")
else:
    print("already there")
