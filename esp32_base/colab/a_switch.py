# Agent A on duet3: stop a_driver.py (its sequence model is done; only renders were left), install the updated
# verify_render.py + product_bundle.py, start a_driver2.py (one process, nice 19). Nothing imported into the kernel.
import os, shutil, signal, subprocess, sys, time
W = '/content/duet/pop909'; CODE = W + '/code'; R = '/content/drive/MyDrive/duet_colab_run'
pids = [int(l.split()[0]) for l in subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout.split("\n")
        if "pop909/code/a_driver" in l and "python" in l]
print('stopping', pids)
for p in pids:
    os.kill(p, signal.SIGTERM)
for _ in range(20):
    if not any(os.path.exists('/proc/%d' % p) for p in pids):
        break
    time.sleep(0.5)
print('still alive', [p for p in pids if os.path.exists('/proc/%d' % p)])
for f in ('verify_render.py', 'product_bundle.py'):
    d = CODE + '/duet_host/' + f
    if os.path.isfile(d):
        os.replace(d, d + '.old_%d' % int(time.time()))
    os.replace(d + '.new', d)
for f in ('a_gru.py', 'a_driver2.py'):
    shutil.copyfile(CODE + '/' + f, R + '/scripts/a_pop909/' + f)
shutil.copyfile(CODE + '/duet_host/verify_render.py', R + '/scripts/a_pop909/verify_render.py')
env = dict(os.environ, A_CODE=CODE, A_POP=W + '/repo/POP909', A_LOCAL=W, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           PYTHONPATH=CODE)
log = open(W + '/driver2.log', 'a')
log.write('\n==== start %s ====\n' % time.strftime('%H:%M:%S')); log.flush()
p = subprocess.Popen(['nice', '-n', '19', sys.executable, CODE + '/a_driver2.py'], stdout=log, stderr=subprocess.STDOUT,
                     env=env, start_new_session=True, cwd=W)
print('driver2 pid', p.pid)
