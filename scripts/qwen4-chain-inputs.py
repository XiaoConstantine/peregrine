"""Pack the exact 24 paid chain trajectories independently of any verifier output."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import struct

def require(ok, why):
    if not ok:
        raise ValueError(why)

def make(source, dest):
    dest.mkdir(exist_ok=True)
    registered = {s[66:]:s[:64] for s in (source/"SHA256SUMS").read_text().splitlines()}
    def read(name):
        data = (source/name).read_bytes()
        require(hashlib.sha256(data).hexdigest()==registered[name], name)
        return data
    def write(name,data):
        out = dest/name
        if out.exists():
            require(out.read_bytes() == data, name)
        else:
            out.write_bytes(data)
    labels=[]
    totals=collections.Counter()
    for c in json.loads(read("fixtures/inputs.json"))["cases"]:
        cat=c["category"]
        if cat not in ("code","table"):
            continue
        label=c["label"]
        labels.append(label)
        run=json.loads(read(f"fixtures/runs/chain-auto/{label}.json"))
        target=json.loads(read(f"fixtures/target/{label}.json"))
        ref=read(f"routes/mlx/{label}.bin")
        require(run["label"]==target["label"]==label and run["policy"]=="chain-auto","label")
        truth=target["greedy"]
        require(len(truth)==775 and target["first_output_context"]==len(c["ids"]),"input")
        require(target["control_sha256"]==c["control_sha256"],"target")
        job={"label":label,"prompt":c["ids"],"proposals":[]}
        offset=0
        def prediction(i):
            return struct.unpack_from("<I",ref,356*i+352)[0]
        require(prediction(0)==truth[0],"seed")
        paid=1
        for r in run["rounds"]:
            guess=[tok for parent,tok in r["tree"]]
            require([j for j,tok in r["tree"]]==list(range(len(guess))),"tree")
            require(1<=len(guess)<=7 and offset==r["at"]<767,"offset")
            require(all(0<=tok<248320 for tok in guess),"id")
            n=1
            while n<=len(guess) and guess[n-1]==prediction(paid+n-1):
                n+=1
            require(r["path"]==list(range(1,n)),"match")
            require(truth[offset+1:offset+1+n]==[prediction(i) for i in range(paid,paid+n)],"correction")
            offset+=n
            paid+=1+len(guess)
            job["proposals"].append(guess)
        require(767<=offset<=774 and (paid+774-offset)*356==len(ref),"termination")
        for i in range(offset+1,len(truth)):
            require(truth[i]==prediction(paid+i-offset-1),"tail")
        write(label+".json",(json.dumps(job,separators=(",",":"))+"\n").encode())
        # Only the next ID and a hash of every BF16 logit are exported.
        # No expert IDs or reference acceptance lengths enter the replay.
        write(label+".ref",b"".join(ref[356*i+320:356*(i+1)] for i in range(paid)))
        totals[cat,"rounds"]+=len(job["proposals"])
        totals[cat,"rows"]+=paid-1
        totals[cat,"discarded"]+=paid-1-offset
        totals[cat,"clipped"]+=offset-767
    require(len(labels)==len(set(labels))==24,"coverage")
    for cat, rounds, rows in (("code",2387,11349),("table",2694,11634)):
        require(totals[cat,"rounds"]==rounds and totals[cat,"rows"]==rows,cat)
        print(cat,rounds,rows,"discarded",totals[cat,"discarded"],"clipped",totals[cat,"clipped"])
    write("order",("\n".join(labels)+"\n").encode())
    for name in ("summary.csv","g0-per-request.csv","prices.csv"):
        write(name,read("fixtures/"+name))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("g2",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    make(args.g2,args.dest)
