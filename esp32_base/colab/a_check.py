import os, subprocess
print(open('/content/duet/pop909/fetch.log').read()[-400:])
p='/content/duet/pop909/repo'
print(os.listdir(p) if os.path.isdir(p) else 'no repo')
print(subprocess.run("du -sh /content/duet/pop909/repo 2>/dev/null; ls /content/duet/pop909/repo/POP909 2>/dev/null | head -3; ls /content/duet/pop909/repo/POP909 2>/dev/null | wc -l", shell=True, capture_output=True, text=True).stdout)
