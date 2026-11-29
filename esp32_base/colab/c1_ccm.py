import json, subprocess
def get(u):
    r=subprocess.run(['curl','-s','-D','/tmp/h.txt','--max-time','40',u],capture_output=True,text=True)
    return r.stdout
u='http://ccmixter.org/api/query?f=json&tags=acappella&limit=3&sort=rank'
s=get(u); print(len(s)); print(s[:3000]); print(open('/tmp/h.txt').read()[:600])
