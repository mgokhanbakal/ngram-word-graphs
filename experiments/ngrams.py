"""Exact n-gram counts (n=1..5) within sentences. Saves n-grams with count >= 10 and Table 3 totals."""
import sys,time,json,numpy as np
c=sys.argv[1]; t0=time.time(); z=np.load(f"corpus/{c}/tokens.npz"); tok=z["tokens"].astype(np.int64); sent=z["sent"]; N=len(tok); V=int(tok.max())+1
end=np.repeat(sent[1:],np.diff(sent)); stats={"1":[N,V]}; out={"uni":np.bincount(tok,minlength=V)}
pos=np.arange(N); gid=tok.copy()                       # gid[i] = id of the (n-1)-gram starting at pos[i]
for n in range(2,6):
    ok=pos+n-1<end[pos]; pos=pos[ok]; key=gid[ok]*V+tok[pos+n-1]
    u,first,inv,cnt=np.unique(key,return_index=True,return_inverse=True,return_counts=True); gid=inv.astype(np.int64)
    stats[str(n)]=[int(len(pos)),int(len(u))]; k=cnt>=10; p=pos[first[k]]
    out[f"g{n}"]=np.stack([tok[p+j] for j in range(n)],1).astype(np.int32); out[f"c{n}"]=cnt[k]
    print(c,n,"total",len(pos),"distinct",len(u),"count>=10:",int(k.sum()),"%.0fs"%(time.time()-t0),flush=True); del u,first,inv,cnt,key
np.savez(f"corpus/{c}/ngrams.npz",**out); json.dump(stats,open(f"corpus/{c}/ngram_stats.json","w"))
