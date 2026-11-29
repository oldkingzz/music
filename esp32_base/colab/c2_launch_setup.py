import subprocess, os
os.makedirs('/content/duet/logs', exist_ok=True)
open('/content/duet/c2_setup_env.sh','w').write(open('/content/duet/c2_setup_env.sh.up').read()) if os.path.exists('/content/duet/c2_setup_env.sh.up') else None
p = subprocess.Popen('nohup bash /content/duet/c2_setup_env.sh > /content/duet/logs/setup_env.log 2>&1 &', shell=True)
print('launched')
