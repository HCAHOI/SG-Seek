"""Per-query Top-K structural quality, including every returned target."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

from algorithms import structure_id
from benchmark.config import path
from algorithms.sgseek.index.alphabet_eval import read_structures
from . import hit_table, load, manifest_name, pairs, read_ca, structure_files, workload  # noqa: F401
from .tmalign import all_cores, batch_binary, rescore, usable_cpus


def select_hits(path: Path, queries: set[str], depth: int):
    """Deduplicate by native score, then select each query's prefix before decoding alignments."""
    grouped={q:{} for q in queries}
    reported=self_hits=duplicates=0
    with path.open(newline='') as f:
        for serial,row in enumerate(csv.reader(f,delimiter='\t')):
            if len(row)<6:raise ValueError('Malformed alignment row')
            q,t=map(structure_id,row[:2]);score=float(row[2])
            if q not in grouped:raise ValueError('Unknown query: '+q)
            if not math.isfinite(score):raise ValueError('Nonfinite native score')
            reported+=1
            if q==t:self_hits+=1;continue
            record=(q,t,score,int(row[3]),int(row[4]),row[5],serial)
            old=grouped[q].get(t)
            if old is not None:duplicates+=1
            if old is None or score>old[2]:grouped[q][t]=record
    selected=[]
    for q in sorted(grouped):
        rows=sorted(grouped[q].values(),key=lambda r:(-r[2],r[6]))[:depth]
        for row in rows:
            qi,ti=pairs(row[3],row[4],row[5])
            selected.append((*row[:3],qi,ti))
    return selected,{'reported':reported,'self_hits_removed':self_hits,'duplicate_pairs_removed':duplicates}


def native_hits(artifact_dir: Path, queries: set[str], depth: int):
    """SSAlign's hits, which carry no residue correspondences: each query's first `depth` targets in the tool's own
    order (ssalign_scores.tsv, native_rank), self-hits and repeats removed."""
    grouped={q:{} for q in queries}
    reported=self_hits=duplicates=0
    with (artifact_dir/'ssalign_scores.tsv').open(newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            q,t=r['query'],r['target']
            if q not in grouped:raise ValueError('Unknown query: '+q)
            reported+=1
            if q==t:self_hits+=1;continue
            if t in grouped[q]:duplicates+=1;continue
            grouped[q][t]=int(r['native_rank'])
    selected=[(q,t,-rank) for q in sorted(grouped) for t,rank in sorted(grouped[q].items(),key=lambda x:x[1])[:depth]]
    return selected,{'reported':reported,'self_hits_removed':self_hits,'duplicate_pairs_removed':duplicates}


def unconstrained_qtm(hits, queries: dict[str, Path], targets: dict[str, Path], cli: str, cache: Path) -> dict:
    """qTM of (query, target) aligned by TM-align without -I (its own alignment: an upper bound on what the ranking
    holds), as PDB20 scores SSAlign (tmalign.unconstrained); the scores are kept in `cache`, one line per pair, so the
    settings of one tool share them."""
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    scores={}
    if cache.exists():
        for line in cache.read_text().splitlines():
            q,t,a,b=line.split('\t');scores[(q,t)]=(float(a),float(b))
    todo=sorted({(q,t) for q,t,_ in hits}-scores.keys())
    binary=batch_binary(cli);chunks=[todo[i:i+8] for i in range(0,len(todo),8)]
    def run(chunk):
        with tempfile.NamedTemporaryFile('w',suffix='.tsv',dir=cache.parent,delete=False) as task:
            task.write(''.join(f'{queries[q]}\t{targets[t]}\n' for q,t in chunk))
        try:
            out=subprocess.run([str(binary),'--search',task.name],capture_output=True,text=True,check=True,
                               preexec_fn=all_cores).stdout.splitlines()
        finally:Path(task.name).unlink()
        if len(out)!=len(chunk):raise ValueError(f'tmalign_batch gave {len(out)} lines for {len(chunk)} pairs')
        return [(q,t,*map(float,line.split('\t')[:2])) for (q,t),line in zip(chunk,out)]
    with ThreadPoolExecutor(usable_cpus()) as pool, cache.open('a') as f:
        for rows in pool.map(run,chunks):
            f.writelines(f'{q}\t{t}\t{a}\t{b}\n' for q,t,a,b in rows);f.flush()
            scores.update({(q,t):(a,b) for q,t,a,b in rows})
    return scores


def export_targets(prefix: Path, wanted: set[str], cache: Path):
    """C-alpha geometry for the independent scorer, from the exact searched coordinate database."""
    cache.mkdir(parents=True,exist_ok=True)
    stamps=[(str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in
            (Path(str(prefix)+'.index'),Path(str(prefix)+'_ca.index'),
             Path(str(prefix)+'_ca'),Path(str(prefix)+'.lookup'))]
    stamp=hashlib.sha256(json.dumps(stamps).encode()).hexdigest()
    marker=cache/'source.json'
    if marker.exists():
        if json.loads(marker.read_text())['stamp']!=stamp:raise ValueError('Geometry cache source changed')
    else:marker.write_text(json.dumps({'database':str(prefix),'stamp':stamp},indent=2)+'\n')
    targets={name:cache/(name+'.pdb') for name in wanted}
    missing={name for name,p in targets.items() if not p.exists()}
    if missing:
        raw={}
        with Path(str(prefix)+'.lookup').open() as f:
            for line in f:
                name=line.split('\t')[1];normal=structure_id(name)
                if normal in missing:
                    if normal in raw:raise ValueError('Ambiguous normalized target: '+normal)
                    raw[normal]=name
        if raw.keys()!=missing:raise ValueError(f'{len(missing-raw.keys())} hits outside target database')
        found=set()
        for _,name,coords,_ in read_structures(str(prefix),wanted=set(raw.values()),fast=True):
            normal=structure_id(name);path=targets[normal];temp=path.with_suffix('.pdb.part')
            with temp.open('w') as f:
                for i,(x,y,z) in enumerate(coords,1):
                    # Residue identity is unused by TMalign -I: the fixed correspondence is supplied separately.
                    f.write(f'ATOM  {i%100000:5d}  CA  ALA A{(i-1)%9999+1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n')
                f.write('END\n')
            temp.replace(path);found.add(normal)
        if found!=missing:raise ValueError('Coordinate export missed selected targets')
    return targets


def summarize(queries: set[str], selected, scores: dict[tuple[str,str],float], depth: int):
    values={q:[] for q in queries}
    for q,t,*_ in selected:
        value=scores.get((q,t),0.0)
        if not math.isfinite(value) or not 0<=value<=1.00001:raise ValueError('Invalid external qTM')
        values[q].append(min(1.0,value))
    if any(len(v)>depth for v in values.values()):raise ValueError('More than K hits selected')
    matrix=np.zeros((len(queries),depth),np.float64)
    per_query={}
    for i,q in enumerate(sorted(queries)):
        v=values[q];matrix[i,:len(v)]=v
        # P@10: hits with qTM >= 0.5 among the first ten, in the method's own order (select_hits keeps that order)
        per_query[q]={'p_at_10':sum(x>=0.5 for x in v[:10])/10,'sum_qtm':float(sum(v)),'count_qtm_ge_0_5':sum(x>=0.5 for x in v),
                      'reported_topk':len(v),'missing_hits':depth-len(v)}
    cumulative=np.cumsum(matrix,axis=1).mean(axis=0)
    return {'queries':len(queries),'depth':depth,'missing_hits_are_zero':True,
            'mean_p_at_10':float(np.mean([d['p_at_10'] for d in per_query.values()])),
            'mean_sum_qtm':float(cumulative[-1]),'mean_qtm':float(cumulative[-1]/depth),
            'mean_count_qtm_ge_0_5':float((matrix>=0.5).sum(axis=1).mean()),
            'queries_below_k':sum(len(v)<depth for v in values.values()),
            'mean_cumulative_qtm':cumulative.tolist(),'per_query':per_query}


def geometry_cache_length(path: Path) -> int:
    # export_targets writes exactly one ATOM/CA line per residue, then one END line.
    data=path.read_bytes()
    if not data.startswith(b'ATOM  ') or not data.endswith(b'END\n'):
        raise ValueError('Invalid generated coordinate cache: '+str(path))
    return data.count(b'\n')-1


def evaluate(item,metrics,artifact_dir,algorithm):
    began=time.perf_counter();meta=item.metadata
    queries=structure_files(item.query_dir)
    if len(queries)!=meta['query_count']:raise ValueError('Query count mismatch')
    # the scorer's decoded targets: a build of the grid beside the dataset's other target builds
    cache=path('grid')/'indexes'/'afdb590k-top1000'/'target-geometry'
    if 'alignments' not in metrics and (artifact_dir/'ssalign_scores.tsv').exists():
        selected,counts=native_hits(artifact_dir,set(queries),int(meta['hits_per_query']))
        targets=export_targets(Path(meta['packed_structure_db']),{t for _,t,_ in selected},cache)
        tms=unconstrained_qtm(selected,queries,targets,meta['TMalign'],cache.parent/'ssalign-tmalign-pairs.tsv')
        with (artifact_dir/'tmalign_scores.tsv').open('w') as f:
            f.write('query\ttarget\tscore\tqtm\tttm\n')
            f.writelines(f'{q}\t{t}\t{s!r}\t{tms[(q,t)][0]}\t{tms[(q,t)][1]}\n' for q,t,s in selected)
        report=summarize(set(queries),selected,{k:v[0] for k,v in tms.items()},int(meta['hits_per_query']))
        report.update(algorithm=algorithm,selection=counts,scorer='TM-align without -I (upper bound)',
                      reference_scoring_seconds=time.perf_counter()-began,
                      scorer_sha256=hashlib.sha256(Path(meta['TMalign']).read_bytes()).hexdigest())
        return finish(report,metrics,artifact_dir,algorithm)
    selected,counts=select_hits(hit_table(metrics),set(queries),int(meta['hits_per_query']))
    valid=[h for h in selected if len(h[3])>=3]
    targets=export_targets(Path(meta['packed_structure_db']),{h[1] for h in valid},cache)
    lengths={q:len(read_ca(path)[0]) for q,path in queries.items()}
    lengths.update({t:geometry_cache_length(path) for t,path in targets.items()})
    with tempfile.TemporaryDirectory(prefix='qtm-',dir=artifact_dir) as scratch:
        rows=rescore(valid,queries,targets,meta['TMalign'],usable_cpus(),Path(scratch),lengths=lengths)
    scores={(q,t):qtm for q,t,_,qtm,_ in rows}
    with (artifact_dir/'tmalign_scores.tsv').open('w') as f:
        f.write('query\ttarget\tscore\tqtm\tttm\n')
        f.writelines(f'{q}\t{t}\t{s!r}\t{qtm}\t{ttm}\n' for q,t,s,qtm,ttm in rows)
    report=summarize(set(queries),selected,scores,int(meta['hits_per_query']))
    report.update(algorithm=algorithm,selection=counts,dropped_under_3_pairs=len(selected)-len(valid),
                  reference_scoring_seconds=time.perf_counter()-began,
                  scorer_sha256=hashlib.sha256(Path(meta['TMalign']).read_bytes()).hexdigest())
    return finish(report,metrics,artifact_dir,algorithm)


def finish(report,metrics,artifact_dir,algorithm):
    (artifact_dir/'topk_qtm.json').write_text(json.dumps(report,indent=2)+'\n')
    metrics.update(primary=report['mean_p_at_10'],mean_sum_qtm=report['mean_sum_qtm'],
                   mean_count_qtm_ge_0_5=report['mean_count_qtm_ge_0_5'],per_query=report['per_query'])
    print(algorithm,'P@10',report['mean_p_at_10'],'mean Top-K sum qTM',report['mean_sum_qtm'],'count >=0.5',report['mean_count_qtm_ge_0_5'],flush=True)
    return metrics
