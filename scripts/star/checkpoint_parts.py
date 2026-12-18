"""Lossless packaging for Drive. Reassemble with python checkpoint_parts.py join epoch_01.json."""
from pathlib import Path
import hashlib,json,sys,os
def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as x:
        for b in iter(lambda:x.read(2**20),b""):h.update(b)
    return h.hexdigest()
def split(p, valfile):
    v=json.loads(valfile.read_bytes())
    assert p.name==f"epoch_{v['epoch']:02}.pth" and p.stat().st_size==v['bytes'] and sha(p)==v['sha256']
    d=p.parent/"parts";d.mkdir(exist_ok=True)
    data={k:v[k] for k in ["epoch","commit","dataset","sha256","bytes","config_sha256"]}
    data.update(file=p.name,parts=[],kind="CRA state_dict, no optimizer, original tensor dtypes")
    n=0
    with p.open("rb") as src:
        for buffer in iter(lambda:src.read(96*1024**2),b""):
            n+=1
            f=d/(p.name+f".{n:03}")
            f.write_bytes(buffer)
            data["parts"].append({"file":f.name,"bytes":len(buffer),"sha256":sha(f)})
    (d/(p.stem+".json")).write_text(json.dumps(data,indent=2))
    print(json.dumps(data))
def join(p):
    info=json.loads(p.read_bytes())
    dest=p.parent/info["file"]
    if dest.name!=info["file"] or dest.name!=f"epoch_{info['epoch']:02}.pth":raise ValueError("filename")
    if dest.exists():
        if sha(dest)!=info["sha256"]:raise FileExistsError(dest)
        print('Already verified',dest);return
    tmp=dest.with_suffix(".assembling")
    with tmp.open("xb") as w:
        for i,part in enumerate(info["parts"],1):
            f=p.parent/(dest.name+f".{i:03}")
            if f.name!=part["file"] or f.stat().st_size!=part["bytes"] or sha(f)!=part["sha256"]:raise ValueError(f)
            w.write(f.read_bytes())
    if sha(tmp)!=info["sha256"] or tmp.stat().st_size!=info["bytes"]:raise ValueError("Checkpoint hash")
    tmp.replace(dest)
    print("Verified",dest)
if __name__=="__main__":
    if sys.argv[1]=="split":split(Path(sys.argv[2]),Path(sys.argv[3]))
    elif sys.argv[1]=="join":join(Path(sys.argv[2]))
    else:raise SystemExit("python checkpoint_parts.py join epoch_01.json")
