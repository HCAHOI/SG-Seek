"""TED domains of the AFDB Swiss-Prot chains: the TED source table read once (inventory), and the domains whose
boundaries and sequence MD5 match the chain cut into a Foldseek-format database (cut_database)."""
import collections, contextlib, csv, hashlib, re, shutil, subprocess, time
from pathlib import Path
import numpy as np
from . import common as c

URL = "https://zenodo.org/records/13908086/files/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz"
COLUMNS=['ted_id','md5_domain','consensus_level','chopping','nres_domain','num_segments','plddt','num_helix_strand_turn','num_helix','num_strand','num_helix_strand','num_turn','proteome_id','cath_label','cath_assignment_level','cath_assignment_method','packing_density','norm_rg','tax_common_name','tax_scientific_name','tax_lineage']
MODEL=re.compile(rb'^(AF-.+-F\d+)-model_v\d+(?:_TED\d+)?$')
def chain_id(name):
 m=MODEL.match(name);return m[1] if m else None
def indices(chopping):
 parts=[tuple(map(int,p.split('-'))) for p in chopping.split('_')]
 if any(a<1 or b<a for a,b in parts):raise ValueError('Invalid TED boundaries '+chopping)
 idx=np.concatenate([np.arange(a-1,b,dtype=np.int64) for a,b in parts])
 if len(set(idx.tolist()))!=len(idx):raise ValueError('Overlapping TED boundaries '+chopping)
 return idx
def target_sequences():
 db=c.SWISSPROT;rows={int(r.split(b'\t')[0]):r.split(b'\t')[1] for r in Path(str(db)+'.lookup').read_bytes().splitlines()};out={}
 with db.open('rb') as f:
  for r in Path(str(db)+'.index').read_text().splitlines():
   key,offset,size=map(int,r.split());name=rows[key];cid=chain_id(name);assert cid is not None,name
   f.seek(offset);seq=f.read(size).rstrip(b'\x00\n').upper();assert cid not in out
   out[cid]=(key,name.decode(),seq)
 assert len(out)==590183;return out
def inventory():
 saved=c.PREPARED/'ted/inventory.json'
 if saved.exists():return c.read(saved)
 targets=target_sequences();source=c.TED_SOURCE;matched=set();sources=collections.Counter();superfamilies=collections.Counter();consensus=collections.Counter();checks=collections.Counter();total=observed=0;first=[]
 began=time.perf_counter();output=c.PREPARED/'ted/swissprot-domains.tsv';valid=c.PREPARED/'ted/sequence-verified-domains.tsv';strict=c.PREPARED/'ted/independent-H-domains.tsv'
 with output.open('w') as allf,valid.open('w') as vf,strict.open('w') as hf:
  for f in (allf,vf,hf):f.write('\t'.join(COLUMNS)+'\ttarget_name\n')
  # pigz only uses multiple threads for its read/check/write pipeline on ordinary gzip.
  process=subprocess.Popen(['pigz','-dc','-p','4',str(source)],stdout=subprocess.PIPE)
  for line in process.stdout:
   total+=1;tedid,_,_=line.partition(b'\t');cid=chain_id(tedid)
   if total%1000000==0:
    elapsed=time.perf_counter()-began;c.save(c.PREPARED/'ted/scan-progress.json',{'source_rows_scanned':total,'matched_domains':observed,'elapsed_seconds':elapsed,'source_rows_per_second':total/elapsed,'rough_projection_seconds_for_365million':elapsed*365000000/total})
    if total%10000000==0:c.log(f'TED inventory scanned={total} matched_domains={observed}')
   if cid not in targets:continue
   r=line.rstrip(b'\n').decode().split('\t');assert len(r)==len(COLUMNS),(tedid,len(r))
   if not first:first=r
   key,name,seq=targets[cid];observed+=1;matched.add(cid);sources[(r[14],r[15])]+=1;consensus[r[2]]+=1
   allf.write('\t'.join(r+[name])+'\n')
   independent=r[14]=='H' and r[15] not in ('foldseek','-','')
   if independent:superfamilies[r[13]]+=1;hf.write('\t'.join(r+[name])+'\n')
   try:idx=indices(r[3])
   except ValueError:checks['invalid_boundaries']+=1;continue
   if len(idx)!=int(r[4]) or max(idx)>=len(seq):checks['length_or_bounds_mismatch']+=1;continue
   piece=bytes(seq[i] for i in idx)
   if hashlib.md5(piece).hexdigest()!=r[1]:checks['domain_sequence_md5_mismatch']+=1;continue
   if len(idx)<=3:checks['domain_too_short']+=1;continue
   checks['sequence_verified_domains']+=1;vf.write('\t'.join(r+[name])+'\n')
   if observed%100000==0:c.log(f'TED scan lines={total} matched_domains={observed}')
  assert process.wait()==0
 counts=dict(checks);hist=collections.Counter(superfamilies.values());result={'status':'complete','source':str(source),'source_sha256':c.digest(source),'source_record':'https://zenodo.org/records/13908086','columns':COLUMNS,'source_rows_scanned':total,'target_chains':590183,'matched_chains':len(matched),'unmatched_chains':590183-len(matched),'domains':observed,'label_source_counts':{f'{level}:{method}':n for (level,method),n in sources.items()},'consensus_counts':dict(consensus),'unlabelled_domains':sum(n for (level,method),n in sources.items() if level=='-'),'per_domain_HMM_confirmation_available':False,'HMM_field_evidence':'headerless21-column domain summary schema at Zenodo13908086; no HMM evidence field, absence treated unknown','strict_H_domains':sum(superfamilies.values()),'strict_H_superfamilies':len(superfamilies),'strict_H_superfamily_domain_counts':dict(superfamilies),'strict_H_superfamily_size_histogram':{str(k):n for k,n in sorted(hist.items())},'sequence_validation':counts,'target_version':'Swiss-Prot v6; TED model_v4 domain sequence MD5 must match before cutting','matched_domains_path':str(output),'verified_domains_path':str(valid),'strict_H_domains_path':str(strict),'unmatched_chains_path':str(c.PREPARED/'ted/unmatched-chains.list'),'elapsed_seconds':time.perf_counter()-began}
 (c.PREPARED/'ted/unmatched-chains.list').write_text(''.join(k.decode()+'\n' for k in sorted(set(targets)-matched)));c.save(saved,result);return result
def cut_database():
 saved=c.PREPARED/'ted/domain-database.json'
 if saved.exists():return c.read(saved)
 db=c.SWISSPROT;dest=c.DOMAINS;dest.parent.mkdir(parents=True,exist_ok=True);assert not dest.exists(),'Inspect partial TED domain database'
 rows=collections.defaultdict(list)
 with (c.PREPARED/'ted/sequence-verified-domains.tsv').open() as f:
  for r in csv.DictReader(f,delimiter='\t'):rows[r['target_name']].append((r['ted_id'],r['chopping'],r['md5_domain']))
 names={int(r.split('\t')[0]):r.split('\t')[1] for r in Path(str(db)+'.lookup').read_text().splitlines()};offsets={int(r.split()[0]):tuple(map(int,r.split()[1:])) for r in Path(str(db)+'.index').read_text().splitlines()};coff={int(r.split()[0]):tuple(map(int,r.split()[1:])) for r in Path(str(db)+'_ca.index').read_text().splitlines()}
 from algorithms.sgseek.index.alphabet_eval import decode_ca_fast,read_structures
 began=time.perf_counter();count=0;expected=[]
 # Same uncompressed amino-acid/header/CA layout as native StructureDB.cpp;
 # CA is axis-major float32 (read_structures detects it by entry length).
 with contextlib.ExitStack() as stack:
  aa=stack.enter_context(db.open('rb'));ca=stack.enter_context(Path(str(db)+'_ca').open('rb'))
  data={s:stack.enter_context(Path(str(dest)+s).open('wb')) for s in ('','_h','_ca')};index={s:stack.enter_context(Path(str(dest)+s+'.index').open('w')) for s in data};lookup=stack.enter_context(Path(str(dest)+'.lookup').open('w'));mapping=stack.enter_context((c.PREPARED/'ted/domain-map.tsv').open('w'));mapping.write('domain_id\tchain\tboundaries\tsequence_md5\n')
  for key in sorted(names):
   name=names[key]
   if name not in rows:continue
   offset,size=offsets[key];aa.seek(offset);seq=aa.read(size).rstrip(b'\x00\n').upper();offset,size=coff[key];ca.seek(offset);coords=decode_ca_fast(ca.read(size),len(seq))
   for tedid,chopping,md5 in rows[name]:
    idx=indices(chopping);piece=bytes(seq[i] for i in idx);assert hashlib.md5(piece).hexdigest()==md5
    xyz=np.asarray(coords[idx].T,dtype='<f4');payloads={'':piece+b'\n\0','_h':tedid.encode()+b'\n\0','_ca':xyz.tobytes()+b'\0'}
    for suffix,payload in payloads.items():
     f=data[suffix];index[suffix].write(f'{count}\t{f.tell()}\t{len(payload)}\n');f.write(payload)
    lookup.write(f'{count}\t{tedid}\t0\n');mapping.write(f'{tedid}\t{name}\t{chopping}\t{md5}\n')
    if len(expected)<16:expected.append((tedid,np.asarray(xyz.T,dtype=np.float64)))
    count+=1
 for suffix in ('','_h','_ca'):shutil.copyfile(str(db)+suffix+'.dbtype',str(dest)+suffix+'.dbtype')
 assert count==c.read(c.PREPARED/'ted/inventory.json')['sequence_validation']['sequence_verified_domains']
 for (_,name,coords,_),(expected_name,expected_coords) in zip(read_structures(str(dest),wanted={x[0] for x in expected},fast=True),expected):
  assert name==expected_name and np.array_equal(coords,expected_coords)
 result={'source':str(c.PREPARED/'ted/sequence-verified-domains.tsv'),'database':str(dest),'domains':count,'cut_seconds':time.perf_counter()-began,'file_bytes':sum(p.stat().st_size for p in dest.parent.glob('*') if p.is_file()),'map':str(c.PREPARED/'ted/domain-map.tsv'),'validation':'all domain sequence MD5 and count verified; first16 coordinate payloads independently decoded exactly'};c.save(saved,result);return result


def build():
    c.download(URL, c.TED_SOURCE)
    inventory()
    return cut_database()
