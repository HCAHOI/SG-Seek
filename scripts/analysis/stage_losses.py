"""Stage classifier of Foldseek runs on TED-G3D (the text's losses): each true positive found, ranked low, aligned and
dropped, or cut by the prefilter. Reads the grid's Foldseek cells on TED-G3D 1M at their standard settings, each with a
ledger of the Foldseek stages' candidate databases (source_command, input, pairs) read from the cell's kept tmp
directory (the grid runs Foldseek with --remove-tmp-files 0).

    python scripts/analysis/stage_losses.py [--runs fs-ted-g3d-2000]
"""
import argparse,collections,csv,gzip,json,re,shlex,time
from pathlib import Path
import numpy as np
from benchmark import analysis as v
from algorithms import structure_id
from datasets import ted_g3d as ev
CLASSES=('found','ranked_low','aligned_dropped','prefilter_cut')
def candidate_keys(payload):
 return np.fromiter((int(x) for x in re.findall(rb'(?m)^([0-9]+)(?=\t|\n|$)',payload.rstrip(b'\0'))),dtype=np.int64)
def expanded_input(prefix):
 data=Path(str(prefix)+'.dbtype').read_bytes();assert len(data)==4
 return bool(((int.from_bytes(data,'little')>>16)&0x7FFE)&2)

class NativeDB:
 def __init__(self,prefix):
  self.prefix=Path(prefix);files=[self.prefix] if self.prefix.is_file() else sorted([p for p in self.prefix.parent.glob(self.prefix.name+'.[0-9]*') if p.name.rsplit('.',1)[1].isdigit()],key=lambda p:int(p.name.rsplit('.',1)[1]))
  assert files,prefix;self.files=files;self.sizes=np.array([p.stat().st_size for p in files]);self.ends=np.cumsum(self.sizes);self.starts=np.r_[0,self.ends[:-1]];self.handles=[p.open('rb') for p in files]
 def entry(self,offset,size):
  out=[]
  while size:
   i=int(np.searchsorted(self.ends,offset,side='right'));n=min(size,int(self.ends[i]-offset));f=self.handles[i];f.seek(offset-int(self.starts[i]));out.append(f.read(n));offset+=n;size-=n
  return b''.join(out)
 def rows(self):
  for line in Path(str(self.prefix)+'.index').open():
   k,o,n=map(int,line.split());yield k,self.entry(o,n)
 def close(self):
  for f in self.handles:f.close()
def lookup(prefix):
 p=Path(str(prefix)+'.lookup')
 if p.exists():return {int(f[0]):structure_id(f[1]) for f in csv.reader(p.open(),delimiter='\t')}
 db=NativeDB(str(prefix)+'_h')
 try:return {k:structure_id(b.rstrip(b'\0\n').decode().split()[0]) for k,b in db.rows()}
 finally:db.close()
def cut_at(symbols,total,symbol,conservative):
 if not total:return None,-1
 sym=np.asarray(symbols);keep=(sym==symbol)|(sym=='-')|((sym=='?')&conservative);positions=np.flatnonzero(keep);tp=sym[keep]==symbol
 if not np.any(tp):return 0.,-1
 n=np.arange(1,len(tp)+1);count=np.cumsum(tp);precision=count/n;recall=count/total
 with np.errstate(divide='ignore',invalid='ignore'):f=np.where(tp,2*precision*recall/(precision+recall),-1.)
 best=f.max();at=np.flatnonzero(f>=best)[-1];return float(best),int(positions[at])
def prepared():
 meta=v.dataset('ted-g3d');truth=ev.read_truth(meta['truth']);names=list(truth);index={n:i for i,n in enumerate(names)};groups=collections.defaultdict(list);top=collections.defaultdict(list)
 for n,code in truth.items():
  if code is not None:groups[code[:4]].append(index[n]);top[code[:3]].append(index[n])
 return meta,truth,names,index,{k:np.asarray(x,dtype=np.int64) for k,x in groups.items()},{k:np.asarray(x,dtype=np.int64) for k,x in top.items()}
def fs_inputs(row,index):
 case=Path(row['case']);qnames=lookup(case/'foldseek.tsv.query');result={q:[] for q in qnames.values()};sources=[]
 ledger=v.read(row['source_counts'])
 for stage in ledger['stages']:
  cmd=shlex.split(stage['source_command']);target=cmd[2];target=target[:-4] if target.endswith('.idx') else target
  if expanded_input(stage['input']):target+='_seq'
  names=lookup(target);mapping=np.full(max(names)+1,-1,np.int64)
  for k,n in names.items():mapping[k]=index[n]
  db=NativeDB(stage['input']);rows=0
  try:
   for qkey,payload in db.rows():
    keys=candidate_keys(payload)
    assert not len(keys) or (max(keys)<len(mapping) and min(mapping[keys])>=0)
    result[qnames[qkey]].append(mapping[keys]);rows+=len(keys)
  finally:db.close()
  assert rows==stage['pairs'],(stage,rows);sources.append({'command':stage['source_command'],'input':stage['input'],'candidate_rows':rows,'lookup':target})
 return {q:np.unique(np.concatenate(parts)) if parts else np.zeros(0,np.int64) for q,parts in result.items()},sources
def analyze_one(row,shared,limit_seconds=None):
 saved=OUT/'analysis/methods'/(row['run_id']+'.json')
 if saved.exists():return v.read(saved)
 meta,truth,names,index,groups,top=shared;began=time.monotonic();rankings=ev.ranked_hits(row['source_hits'] if 'source_hits' in row else Path(row['case'])/'normalized_hits.tsv',meta['query_aliases'],truth);quality=v.read(row['source_quality']);excluded=v.read(meta['identity_pairs'])['pairs'];assert row['arm']!='C0','Foldseek rows only'
 aligned,sources=fs_inputs(row,index)
 prep_seconds=time.monotonic()-began;queryids=sorted(rankings);per={};audit=OUT/'analysis/targets'/(row['run_id']+'-'+v.REV[:8]+'.tsv.gz');audit.parent.mkdir(parents=True,exist_ok=True)
 def query(q,writer=None):
  code=tuple(meta['query_codes'][q].split('.'));r=rankings[q];ridx=np.array([index[n] for n in r],np.int64);pos=np.full(len(names),-1,np.int32);pos[ridx]=np.arange(len(ridx));symbols=[ev.relationship(code,truth[n]) for n in r];qout={};removed={index[n] for n in excluded.get(q,[])}
  for level,symbol in [('topology','1'),('superfamily','2')]:
   same=groups.get(code[:4],np.zeros(0,np.int64));tp=np.setdiff1d(top.get(code[:3],np.zeros(0,np.int64)),same) if level=='topology' else same
   assert len(tp)==quality['all'][q]['positives'][level]
   present=pos[tp]>=0
   upstream=np.isin(tp,aligned.get(q,np.zeros(0,np.int64)));upstream_name='prefilter_cut'
   qout[level]={};states={}
   for policy in ('optimistic','conservative'):
    value,cut=cut_at(symbols,len(tp),symbol,policy=='conservative');official=quality['all'][q][policy][level]
    assert value is None and official is None or abs(value-official)<=1e-12,(q,level,policy,value,official)
    state=np.where(present,np.where(pos[tp]<=cut,0,1),np.where(upstream,2,3));counts=np.bincount(state,minlength=4);assert sum(counts)==len(tp)
    qout[level][policy]={'positives':len(tp),'fmax':value,'cut_returned_rank':cut+1,'counts':dict(zip(('found','ranked_low','aligned_dropped',upstream_name),map(int,counts)))};states[policy]=state
   qout[level]['identity_excluded']={}
   filtered=[(n,s) for n,s in zip(r,symbols) if index[n] not in removed];filtered_pos=np.full(len(names),-1,np.int32)
   if filtered:filtered_pos[[index[n] for n,s in filtered]]=np.arange(len(filtered))
   surviving=np.array([i not in removed for i in tp],dtype=bool);tp2=tp[surviving];present2=filtered_pos[tp2]>=0;upstream2=upstream[surviving]
   assert len(tp2)==quality['exclude_identity95'][q]['positives'][level]
   for policy in ('optimistic','conservative'):
    value,cut=cut_at([s for n,s in filtered],len(tp2),symbol,policy=='conservative');official=quality['exclude_identity95'][q][policy][level]
    assert value is None and official is None or abs(value-official)<=1e-12
    states2=np.where(present2,np.where(filtered_pos[tp2]<=cut,0,1),np.where(upstream2,2,3));counts=np.bincount(states2,minlength=4)
    qout[level]['identity_excluded'][policy]={'positives':len(tp2),'fmax':value,'counts':dict(zip(('found','ranked_low','aligned_dropped',upstream_name),map(int,counts)))}
   if writer:
    classes=('found','ranked_low','aligned_dropped',upstream_name)
    for i,n in enumerate(tp):writer.write(f'{q}\t{names[n]}\t{level}\t{classes[states["optimistic"][i]]}\t{classes[states["conservative"][i]]}\t{int(n in removed)}\t\n')
  return qout
  
 profile_start=time.monotonic()
 for q in queryids[:5]:query(q)
 profile_seconds=time.monotonic()-profile_start;v.save(OUT/'analysis/profiles'/(row['run_id']+'.json'),{'queries':queryids[:5],'seconds':profile_seconds,'projected_classification_seconds':profile_seconds*len(queryids)/5,'preparation_seconds':prep_seconds,'selection':'first5 sorted frozen queryIDs','revision':v.REV})
 if limit_seconds is not None and prep_seconds+profile_seconds*len(queryids)/5>limit_seconds:
  result={'run_id':row['run_id'],'status':'skipped_profile_gate','projected_seconds':prep_seconds+profile_seconds*len(queryids)/5,'limit_seconds':limit_seconds,'revision':v.REV};v.save(saved,result);return result
 with gzip.open(audit,'wt',compresslevel=1) as writer:
  writer.write('query\ttarget\tlevel\toptimistic_stage\tconservative_stage\tidentity95_excluded\taligned_drop_subcause\n')
  for q in queryids:per[q]=query(q,writer)
 summary={}
 for level in ('topology','superfamily'):
  summary[level]={}
  for scope in ('all','exclude_identity95'):
   summary[level][scope]={}
   for policy in ('optimistic','conservative'):
    records=[per[q][level][policy] if scope=='all' else per[q][level]['identity_excluded'][policy] for q in queryids];records=[r for r in records if r['positives']>0];classes=records[0]['counts'] if records else ('found','ranked_low','aligned_dropped','prefilter_cut')
    total=sum(r['positives'] for r in records);summary[level][scope][policy]={'queries':len(records),'positives':total,'pooled_counts':{c:sum(r['counts'][c] for r in records) for c in classes},'mean_query_fractions':{c:float(np.mean([r['counts'][c]/r['positives'] for r in records])) for c in classes}}
 result={'run_id':row['run_id'],'row':row,'summary':summary,'per_query':per,'evidence_sources':sources,'source_quality':row['source_quality'],'source_hits':str(Path(row['case'])/'normalized_hits.tsv'),'target_classification':str(audit),'seconds':time.monotonic()-began,'profile_seconds':profile_seconds,'all_evaluator_Fmax_match':True,'all_partitions_exact':True}
 v.save(saved,result);v.log('Q2 METHOD COMPLETE '+row['run_id']);return result
OUT=v.R/'stage-losses'
RUNS=('fs-ted-g3d-2000',)
PREFILTERS=('ungappedprefilter','prefilter')


def ledger(case):
    """The Foldseek stages of a grid cell kept with --remove-tmp-files 0: each prefilter command its search printed,
    the candidate database it wrote and that database's candidate rows (written beside the case as stage-ledger.json)."""
    stages=[]
    for line in (case/'foldseek-search'/'stdout.txt').read_text().splitlines():
        cmd=line.split()
        if cmd and cmd[0] in PREFILTERS and len(cmd)>3 and Path(cmd[3]+'.index').exists():
            db=NativeDB(cmd[3])
            try:pairs=sum(len(candidate_keys(payload)) for _,payload in db.rows())
            finally:db.close()
            stages.append({'source_command':line,'input':cmd[3],'pairs':int(pairs)})
    if not stages:raise SystemExit(f'{case}: no prefilter database kept (run the cell with --remove-tmp-files 0)')
    out=case/'stage-ledger.json';v.save(out,{'stages':stages});return str(out)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',default=list(RUNS),help='grid run ids of Foldseek cells on TED-G3D 1M');args=p.parse_args()
 shared=prepared()
 for rid in args.runs:
  row=v.read(v.R/'rows'/(rid+'.json'));case=Path(row['case'])
  row.update(arm='foldseek-'+rid,source_quality=str(case/'ted-g3d.json'),source_counts=ledger(case))
  analyze_one(row,shared)
if __name__=='__main__':main()
