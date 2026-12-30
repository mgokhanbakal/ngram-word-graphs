import sys,gzip,json,glob
c=sys.argv[1]; want=open(f"corpus/{c}/pmids.txt").read().split(); got={}; dup=noabs=0
for f in sorted(glob.glob(f"corpus/{c}/part_*.jsonl.gz")):
    for l in gzip.open(f,"rt",encoding="utf-8"):
        d=json.loads(l); dup+=d["pmid"] in got; got[d["pmid"]]=1; noabs+=not d["abstract"]
miss=[p for p in want if p not in got]
print(c,"wanted",len(want),"got",len(got),"missing",len(miss),miss[:5],"unexpected",len(set(got)-set(want)),"dup",dup,"no abstract",noabs)
open(f"corpus/{c}/missing_pmids.txt","w").write("\n".join(miss))
