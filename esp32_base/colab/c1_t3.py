import subprocess; print(subprocess.run('tail -c 600 /content/duet/logs/c1_refs3.log; ls -la /content/drive/MyDrive/duet_colab_run/refs',shell=True,capture_output=True,text=True).stdout)
