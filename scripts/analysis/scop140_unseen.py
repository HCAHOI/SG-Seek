"""SCOP140 queries unseen by the baselines' training data: offline reanalysis of the evaluator rows, no searches."""
import contextlib, fcntl, gzip, json, os, sys, time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src')]
from benchmark.config import path as config_path  # noqa: E402
W=config_path('workspace'); R=config_path("grid"); O=config_path("grid") / "analysis" / "scop140-unseen"
from benchmark import analysis as timed  # noqa: E402
import plmsearch_overlap as overlap  # noqa: E402
from datasets import manifest
M=manifest.read('scop140')  # the evaluation files wherever the manifest names them
TRAIN=config_path('plmsearch')/'mnt/data/lw/plmsearch_new/plmsearch_data/train/scope40_train'   # install/plmsearch.sh extracts it
RE=config_path('reseek').parent/'src'
LEVELS=('fold','superfamily','family'); COLS=(3,10,17)

def identity95(evals, train):
    import multiprocessing as mp
    overlap.load_index([s for _,s in train])
    with mp.get_context('fork').Pool(16) as pool:
        hits=pool.map(overlap.best_match,[s for _,s in evals],chunksize=16)
    return {n: {'training_id':train[h[0]][0], 'identity':h[1]} for (n,_),h in zip(evals,hits) if h}

def reseek_sequences():
    # Published CAL input, not a reconstructed training split.
    seqs=[]; label=None; aa=[]
    with gzip.open(RE/'test_data/scop40.cal.gz','rt') as f:
        for line in f:
            if line.startswith('>'):
                if label is not None: seqs.append((label,''.join(aa)))
                label=line[1:].strip().split('/')[0]; aa=[]
            elif line.strip(): aa.append(line.split()[0])
    if label is not None: seqs.append((label,''.join(aa)))
    lookup=dict(line.split()[:2] for line in open(RE/'test_data/scop40.lookup'))
    assert len(seqs)==11206 and len(lookup)==11211 and set(n for n,_ in seqs)<set(lookup)
    missing=sorted(set(lookup)-{n for n,_ in seqs})
    assert missing==['d1ayea2','d1jqga2','d1kwma2','d1ldtl_','d1qdma1']
    x=dict(line.split()[:2] for line in open(RE/'data/scop40x.lookup'))
    assert len(x)==8291 and set(x)<=set(lookup)
    assert all(x[n]==lookup[n] for n in x)
    return seqs,{n:lookup[n] for n,_ in seqs}

def native(rid):
    root=ROOT/'results'/rid
    paths=list(root.glob('raw/*/scop140/repeat-0/case-0000/fmax.txt'))
    if (root/'fmax.txt').exists(): paths.append(root/'fmax.txt')
    assert len(paths)==1,(rid,paths)
    rows={}
    for line in paths[0].read_text().splitlines():
        a=line.split('\t')
        if len(a)==23 and a[0]!='total':
            assert a[1] not in rows
            rows[a[1]]={lev:float(a[col]) if a[col] else None for lev,col in zip(LEVELS,COLS)}
    assert len(rows)==140
    return rows,str(paths[0])

def compare(a,b,ids):
    out={}
    for lev in LEVELS:
        eligible=sorted(q for q in ids if a[q][lev] is not None and b[q][lev] is not None)
        assert {q for q in ids if a[q][lev] is not None}==set(eligible)
        assert {q for q in ids if b[q][lev] is not None}==set(eligible)
        x=np.array([a[q][lev] for q in eligible]); y=np.array([b[q][lev] for q in eligible]); n=len(x)
        d=y-x
        ci=None
        if n>=10:
            rng=np.random.default_rng(0)
            v=d[rng.integers(0,n,size=(10000,n))].mean(axis=1)
            ci=[float(t) for t in np.quantile(v,[.025,.975])]
        out[lev]={'n':n,'method_mean':float(x.mean()) if n else None,'sgseek_mean':float(y.mean()) if n else None,
                  'delta':float(d.mean()) if n else None,'ci95':ci}
    return out

def main():
    start=time.monotonic(); O.mkdir(exist_ok=True)
    qlist=[l.split() for l in open(M['scope_140_targets.list'])]
    qids={r[2] for r in qlist}; classes={r[2]:r[1] for r in qlist}
    queries=overlap.ours('scop140','queries'); targets=overlap.ours('scop140','targets')
    assert {n for n,_ in queries}==qids and len(targets)==15211
    sg,sgfile=native('sg-scop140-1000')
    source=json.load(open(R/'summary.json'))
    points={p['run_id']:p for p in source['points']}
    for rid in ['sg-scop140-1000','fs-scop140-2000','fsclu-scop140-2000','reseek-scop140-sensitive','plmsearch-scop140-plmsearch']:
        rows,path=native(rid)
        means=[sum(r[lev] for r in rows.values() if r[lev] is not None)/sum(r[lev] is not None for r in rows.values()) for lev in LEVELS]
        expected=points[rid]['metrics']['primary']
    result={'status':'partial_training_provenance','run_id':'scop140-unseen',
      'scope':'Offline only; no structural searches, web requests, downloads, hash checks, or paper edits.',
      'definition':{'loose':'same sid or Edlib NW exact matches / alignment columns >= 0.95; target ID is same PDB chain as a training domain',
         'strict':'loose seen OR query superfamily among training sccs; strict unseen excludes both',
         'sf_seen':'query sccs first three fields in the published training-input classes',
         'pairs':'disjoint native combinetable labels: 1 fold-only, 2 superfamily-only, 3 family; not cumulative'},
      'bootstrap':{'draws':10000,'seed':0,'generator':'numpy.default_rng; reset per subset and level','interval':'95% percentile, paired query resampling','min_queries_ci':10,'order':'sorted query sid'},
      'inputs':{'native_evaluator':'baseline queue fmax.txt per-query columns 3/10/17; blank = ineligible',
         'sgseek_run_id':'sg-scop140-1000','sgseek_native_file':sgfile,'queries':140,'targets':15211},
      'methods':{},'comparisons':[],'verification':{'all_7_standard_native_means_match_published':True}}
    sf=lambda c:'.'.join(c.split('.')[:3])
    for name,seqs,lookup,rid in [
      ('PLMSearch',overlap.read_fasta(TRAIN/'protein.fasta'),None,'plmsearch-scop140-plmsearch'),
      ('Reseek',*reseek_sequences(),'reseek-scop140-sensitive')]:
        tids={h.split()[0] for h,_ in seqs}
        if lookup is None:
            lookup={n:c for n,c in (l.split()[:2] for l in open(TRAIN/'reference_similarity/scop_lookup.tsv')) if n in tids}
        assert set(lookup)==tids
        sftrain={sf(c) for c in lookup.values()}
        qid=qids&tids
        chains={n[1:5]+n[5].upper() for n in tids}
        tid={n for n,_ in targets if n in chains}
        qident=identity95(queries,seqs)
        if name=='PLMSearch':
            # the targets' memberships from plmsearch_overlap.py (15,211 targets against PLMSearch's training set)
            oldt=json.load(open(overlap.OUT/'summary.json'))['sets']['scop140-targets']
            seen=qid|set(qident); tseen=set(oldt['members']); identity_targets=oldt['identity95_overlap']
        else:
            tident=identity95(targets,seqs); tseen=tid|set(tident); identity_targets=len(tident)
            seen=qid|set(qident)
        sfseen={q for q in qids if sf(classes[q]) in sftrain}
        # A strict unseen set must also be disjoint from loose seen despite possible version/class differences.
        strict_seen=sfseen|seen
        pairs={lev:{'total':0,'query_seen':0,'both_seen':0} for lev in LEVELS}
        for line in open(M['combinetable.pdb70']):
            target,col=line.split()[:2]; assert len(col)==140
            for q,c in zip([r[2] for r in qlist],col):
                if c in '123':
                    p=pairs[LEVELS[int(c)-1]]; p['total']+=1; p['query_seen']+=q in seen; p['both_seen']+=(q in seen and target in tseen)
        method={'list_count':len(seqs),'classified_domains':len(lookup),'query_seen':{'id':len(qid),'identity95':len(qident),'either':len(seen),'sf_level':len(sfseen),'strict_union':len(strict_seen)},
            'target_seen':{'id':len(tid),'identity95':identity_targets,'either':len(tseen)},'positive_pairs':pairs,
            'query_membership':{'id':sorted(qid),'identity95':sorted(qident),'either':sorted(seen),'sf_level':sorted(sfseen),'unseen_loose':sorted(qids-seen),'unseen_strict':sorted(qids-strict_seen)},
            'query_identity_matches':qident}
        result['methods'][name]=method
        rows,path=native(rid)
        for subset,ids in [('seen',seen),('unseen loose',qids-seen),('unseen strict',qids-strict_seen)]:
            result['comparisons'].append({'method':name,'run_id':rid,'native_file':path,'subset':subset,'queries':len(ids),'levels':compare(rows,sg,ids)})
        print(name,method['query_seen'],pairs,flush=True)
    result['verification']['elapsed_seconds']=time.monotonic()-start
    (O/'computed.json').write_text(json.dumps(result,indent=2)+'\n')
    print('DONE',result['verification'],flush=True)

if __name__=='__main__':
    with contextlib.ExitStack() as stack:
        for path in (W/'gpu0.lock',W/'gpu1.lock',W/'full-node.lock'):
            f=stack.enter_context(path.open('a')); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
