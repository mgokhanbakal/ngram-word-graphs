"""One timed run of the n-gram counting step without writing its output. usage: cost_ngrams.py corpus"""
import sys,time,psutil,numpy as np,json
s=open("ngrams.py",encoding="utf-8").read().split("np.savez")[0]; t=time.time(); exec(s); print(json.dumps(dict(corpus=c,step="ngram_counting",seconds=time.time()-t,peak_MB=psutil.Process().memory_info().peak_wset/2**20)))
