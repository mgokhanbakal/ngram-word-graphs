"""Download both corpora from PubMed (NCBI E-utilities). Resumable: finished batches are skipped.
Outputs corpus/<c>/pmids.txt, query.json and part_XXXX.jsonl.gz (pmid, year, title, abstract, mesh)."""
import datetime as dt, gzip, json, os, threading, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
END = dt.date(2022, 3, 31)
Q = {"bladder_cancer": "bladder cancer AND hasabstract AND english[la] NOT (leukemia)",
     "leukemia": "leukemia AND hasabstract AND english[la] NOT (bladder cancer)"}
BATCH = 500; lock = threading.Lock(); nxt = [0.0]
def call(ep, **p):
    err = None
    for k in range(8):
        with lock:
            t = max(time.time(), nxt[0]); nxt[0] = t + 0.5      # at most 2 requests/s in total
        time.sleep(max(0, t - time.time()))
        try:
            r = urllib.request.urlopen(BASE + ep, urllib.parse.urlencode(p).encode(), timeout=120).read()
            if ep == "esearch.fcgi":
                j = json.loads(r, strict=False)["esearchresult"]
                if "count" not in j or "ERROR" in j: raise ValueError(str(j)[:200])
                return j
            return ET.fromstring(r)
        except Exception as e:
            err = e; print("retry", ep, repr(e)[:120], flush=True); time.sleep(min(60, 3 * 2 ** k))
    raise RuntimeError(f"{ep} failed: {err!r}")
def ids(q, a, b):
    """All PMIDs with entry date in [a, b]; splits the range because ESearch returns at most 9,999 ids."""
    j = call("esearch.fcgi", db="pubmed", retmode="json", retmax=9999, term=f"{q} AND {a:%Y/%m/%d}:{b:%Y/%m/%d}[edat]")
    n = int(j["count"])
    if n <= 9999:
        assert len(j["idlist"]) == n, (a, b, n, len(j["idlist"])); return j["idlist"]
    m = a + (b - a) // 2
    return ids(q, a, m) + ids(q, m + dt.timedelta(days=1), b)
def fetch(c, k, chunk):
    fn = f"corpus/{c}/part_{k:04d}.jsonl.gz"
    if os.path.exists(fn): return
    root = call("efetch.fcgi", db="pubmed", id=",".join(chunk), retmode="xml"); rows = []
    for art in root.iter("PubmedArticle"):
        m = art.find("MedlineCitation"); A = m.find("Article")
        ab = " ".join("".join(e.itertext()) for e in A.findall("Abstract/AbstractText")).strip()
        y = A.findtext("Journal/JournalIssue/PubDate/Year") or (A.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        ti = A.find("ArticleTitle")
        rows.append(dict(pmid=m.findtext("PMID"), year=y, title="".join(ti.itertext()) if ti is not None else "", abstract=ab,
                         mesh=[d.text for d in m.findall("MeshHeadingList/MeshHeading/DescriptorName")]))
    books = sum(1 for _ in root.iter("PubmedBookArticle"))
    if len(rows) + books < 0.99 * len(chunk): raise RuntimeError(f"{fn}: {len(rows)} articles + {books} books of {len(chunk)}")
    with gzip.open(fn + ".tmp", "wt", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(fn + ".tmp", fn)
    if k % 20 == 0: print(time.strftime("%H:%M:%S"), c, "batch", k, flush=True)
for c, q in Q.items():
    os.makedirs(f"corpus/{c}", exist_ok=True); pf = f"corpus/{c}/pmids.txt"
    if not os.path.exists(pf):
        tot = int(call("esearch.fcgi", db="pubmed", retmode="json", retmax=0, term=f"{q} AND 1800/01/01:{END:%Y/%m/%d}[edat]")["count"])
        L = sorted(set(ids(q, dt.date(1800, 1, 1), dt.date(1975, 12, 31)) + ids(q, dt.date(1976, 1, 1), END)), key=int)
        json.dump(dict(query=q, entry_date_end=str(END), retrieved=time.strftime("%Y-%m-%d %H:%M:%S"), esearch_count=tot, pmids=len(L)), open(f"corpus/{c}/query.json", "w"), indent=1)
        print(c, "esearch count", tot, "PMIDs collected", len(L), flush=True)
        if abs(tot - len(L)) > 20: raise SystemExit("PMID count mismatch")
        open(pf, "w").write("\n".join(L))
    L = open(pf).read().split(); ch = [L[i:i+BATCH] for i in range(0, len(L), BATCH)]
    print(c, "PMIDs", len(L), "batches", len(ch), flush=True)
    failed = []
    with ThreadPoolExecutor(3) as ex:
        fs = {ex.submit(fetch, c, k, x): k for k, x in enumerate(ch)}
        for f, k in fs.items():
            try: f.result()
            except Exception as e: failed.append(k); print("FAILED", c, k, repr(e)[:200], flush=True)
    print(c, "done; failed batches:", failed, flush=True)
print("ALL DONE", flush=True)
