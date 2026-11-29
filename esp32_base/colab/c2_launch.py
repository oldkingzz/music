import subprocess, os, sys
# usage: exec with --env C2_CMD="<script args>" C2_LOG=<name>
cmd = os.environ['C2_CMD']; log = os.environ.get('C2_LOG', 'job')
subprocess.Popen(f'cd /content/duet/seed-vc && nohup /content/duet/svenv/bin/python {cmd} > /content/duet/logs/{log}.log 2>&1 &', shell=True)
print('launched', cmd)
