# Agent A restart on duet3 (nothing imported into the shared kernel): checks no driver is alive, installs the fixed
# driver, runs the loop test, moves the premature report aside, resets the heartbeats, starts one niced driver.
import json, os, shutil, subprocess, sys, time
W = '/content/duet/pop909'; CODE = W + '/code'; R = '/content/drive/MyDrive/duet_colab_run'; ST = R + '/status/night'
alive = [l for l in subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout.split("\n")
         if "pop909/code/a_driver.py" in l and "python" in l]
print('alive drivers', alive)
assert not alive, 'a driver is still running'
ck = R + '/pop909/models/seq_bigru.pt'
print('checkpoint', os.path.isfile(ck), os.path.getsize(ck) if os.path.isfile(ck) else None)
idx = json.load(open(R + '/pop909/index.json'))
print('index songs', len(idx['songs']), 'skipped_or_failed', len(idx['skipped_or_failed']))
lk = W + '/driver.lock'
print('lock file', os.path.isfile(lk), os.path.getsize(lk) if os.path.isfile(lk) else None,
      '(flock is released when its process dies; a leftover file does not block)')
os.replace(CODE + '/a_driver.py', CODE + '/a_driver.py.old_%d' % int(time.time()))
os.replace(CODE + '/a_driver.py.new', CODE + '/a_driver.py')
env = dict(os.environ, A_CODE=CODE, A_POP=W + '/repo/POP909', A_LOCAL=W, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           PYTHONPATH=CODE)
t = subprocess.run([sys.executable, CODE + '/a_test_loop.py'], capture_output=True, text=True, env=env, cwd=W)
print('loop test:', t.stderr.strip().split('\n')[-1])
assert t.returncode == 0
rp = ST + '/a_report.md'
if os.path.isfile(rp):
    os.replace(rp, ST + '/a_report_premature_0336.md')
    print('moved a_report.md -> a_report_premature_0336.md')
for w in ('a_pop909', 'a_train'):
    L = {"heartbeat": int(time.time()), "state": "running", "done": 0, "queued": 0, "failed": 0,
         "note": "restarting after the loop fix"}
    json.dump(L, open(ST + '/' + w + '.json.tmp', 'w'))
    os.replace(ST + '/' + w + '.json.tmp', ST + '/' + w + '.json')
shutil.copyfile(CODE + '/a_driver.py', R + '/scripts/a_pop909/a_driver.py')
log = open(W + '/driver.log', 'a')
log.write('\n==== restart %s (loop fix) ====\n' % time.strftime('%H:%M:%S'))
log.flush()
p = subprocess.Popen(['nice', '-n', '19', sys.executable, CODE + '/a_driver.py'], stdout=log, stderr=subprocess.STDOUT,
                     env=env, start_new_session=True, cwd=W)
print('driver pid', p.pid)
