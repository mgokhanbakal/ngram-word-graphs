"""Item 6: time and peak memory, each step in a fresh process, 3 repeats, 6 threads, idle machine."""
import sys,subprocess,json,time,os
if len(sys.argv)>1:
    import psutil,numpy as np,graphs,numba; from models import *; c,step,code,t=sys.argv[1:5]; t=int(t); numba.set_num_threads(6); t0=time.time(); r={}
    if step=="w2v": train(f"runs/tmp_{c}_w2v.txt",1,6,int(code=="sg")); r["t_train"]=time.time()-t0
    elif step=="ngrams": subprocess; raise SystemExit
    else:
        z,v=graphs.load(c); t0=time.time(); a,b,w=graphs.build(c,code,t,False,z,v); nodes,M=csr(a,b,w,False); r=dict(nodes=len(nodes),edges=len(a),t_graph=time.time()-t0)
        if step=="simrank":
            simrank(M[:50][:,:50]); t0=time.time(); r["iters"]=simrank(M)[1]; r["t_simrank"]=time.time()-t0
        if step=="n2v":
            node2vec(M[:50][:,:50]+__import__("scipy.sparse").sparse.identity(50,format="csr"),1,1,f"runs/tmp_cost.txt"); r["t_walk"],r["t_train"]=node2vec(M,1,6,"runs/tmp_cost.txt")[1:]
    r["peak_MB"]=psutil.Process().memory_info().peak_wset/2**20; print(json.dumps(r)); raise SystemExit
os.makedirs("results",exist_ok=True)
with open("results/cost.jsonl","a") as f:
    for rep in (1,2,3):
        for c in ("bladder_cancer","leukemia"):
            J=[(s,g,t) for g,T in (("G3",(250,100,50,20,10)),("G5",(50,20,10))) for t in T for s in ("graph","simrank","n2v")]+[("w2v","cbow",0),("w2v","sg",0)]
            for s,g,t in J:
                o=subprocess.run([sys.executable,"cost.py",c,s,g,str(t)],capture_output=True,text=True); l=o.stdout.strip().split("\n")[-1]
                d=dict(rep=rep,corpus=c,step=s,system=g,t=t); d.update(json.loads(l) if l.startswith("{") else dict(error=o.stderr[-300:])); f.write(json.dumps(d)+"\n"); f.flush(); print(d,flush=True)
