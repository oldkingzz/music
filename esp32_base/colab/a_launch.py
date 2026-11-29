# Agent A launcher on duet3. The kernel is shared with C3: nothing of A's is imported here; the check and the driver
# run as subprocesses. Unpack code, check the VM's POP909 against the Mac's index, copy the note bank to local disk,
# keep a copy of the code on Drive (R/scripts/a_pop909/), start the driver detached at nice 19.
import os, shutil, subprocess, sys, tarfile, time
W = '/content/duet/pop909'; CODE = W + '/code'; R = '/content/drive/MyDrive/duet_colab_run'
while CODE in sys.path:
    sys.path.remove(CODE)                     # undo the previous attempt's change to the shared kernel
os.environ.pop('A_CODE', None)
assert os.path.isdir('/content/drive/MyDrive'), 'Drive not mounted'
os.makedirs(CODE, exist_ok=True)
with tarfile.open(W + '/a_code.tar') as t:
    t.extractall(CODE, filter='data')
env = dict(os.environ, A_CODE=CODE, A_POP=W + '/repo/POP909', A_LOCAL=W, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           PYTHONPATH=CODE)
chk = ("import sys; sys.path.insert(0, %r)\nfrom duet_host import verify_render as vr\n"
       "idx = vr.pop909_index(%r)\nr = [x for x in idx if x['song_id'] == '501']\nprint(len(idx), r)\n"
       "assert len(idx) == 909 and r and r[0]['name'] == '明月天涯'\n") % (CODE, W + '/repo/POP909')
out = subprocess.run([sys.executable, '-c', chk], capture_output=True, text=True, cwd=W, env=env)
print('index check:', out.stdout.strip(), out.stderr[-300:])
assert out.returncode == 0
if not os.path.isfile(W + '/notebank/notebank.json'):
    tmp = W + '/notebank.part'
    if os.path.isdir(tmp):
        os.rename(tmp, tmp + str(int(time.time())))
    shutil.copytree(R + '/export_for_mac/notebank', tmp)
    os.rename(tmp, W + '/notebank')
print('notebank piano files', len(os.listdir(W + '/notebank/piano')))
dst = R + '/scripts/a_pop909'
os.makedirs(dst, exist_ok=True)
for f in ('a_lib.py', 'a_driver.py'):
    shutil.copyfile(CODE + '/' + f, dst + '/' + f)
shutil.copyfile(W + '/a_code.tar', dst + '/a_code.tar')
os.makedirs(R + '/status/night', exist_ok=True)
open(R + '/status/night/a_on_duet3.txt', 'w').write(
    'Agent A runs ONE extra process on duet3 (duet5 has no Drive): nice 19, 1 thread, folders /content/duet/pop909/ '
    'and R/pop909/; it never imports into the shared kernel. Restart: cd /content/duet/pop909 && A_CODE=code '
    'A_POP=repo/POP909 A_LOCAL=/content/duet/pop909 nohup nice -n 19 python code/a_driver.py >> driver.log 2>&1 & '
    '(a lock file keeps it to one instance; it resumes from Drive).\n')
log = open(W + '/driver.log', 'a')
p = subprocess.Popen(['nice', '-n', '19', sys.executable, CODE + '/a_driver.py'], stdout=log, stderr=subprocess.STDOUT,
                     env=env, start_new_session=True, cwd=W)
print('driver pid', p.pid)
