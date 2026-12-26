import json,sys
o=json.load(open(__file__.rsplit("/", 1)[0] + "/slots.json")); a,b,n3,n0=map(int,sys.argv[1:])
e=[int(k) for k,v in o.items() if a<=int(k)<b]
s3=[i for i in e if o[str(i)]["slot"]==3][:n3]; s0=[i for i in e if o[str(i)]["slot"]==0][:n0]
print(*sorted(s3+s0))
