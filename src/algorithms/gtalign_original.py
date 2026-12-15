"""Stock GTalign directory search and conversion of its native JSON alignments."""
from dataclasses import replace
from itertools import groupby
import csv
import json
from pathlib import Path

from .base import Adapter,SearchBatch,structure_id,structure_paths

def cigar(query,reference):
    if len(query)!=len(reference):raise ValueError('GTalign alignment row lengths differ')
    ops=[]
    for q,t in zip(query,reference):
        if q=='-' and t=='-':raise ValueError('GTalign alignment contains a double-gap column')
        ops.append('D' if q=='-' else 'I' if t=='-' else 'M')
    return ''.join(str(sum(1 for _ in group))+op for op,group in groupby(ops))

class GTalignOriginalAdapter(Adapter):
    def build_index(self,item,directory):
        """Stock GTalign reads the target directory itself; there is no target-only asset to build."""
        return False

    def prepare_search(self,item,directory):
        (directory/'gtalign').mkdir(parents=True,exist_ok=True)

    def command(self,item,artifact_dir):
        if not isinstance(item,SearchBatch):raise ValueError('Stock GTalign adapter supports directory search')
        target=item.target_dir if item.target_dir.is_dir() else Path(item.metadata.get('structure_dir',item.target_dir))
        if not target.is_dir():raise ValueError('Stock GTalign needs a directory of coordinate files')
        return [self.executable,*self.arguments(replace(item,target_dir=target),artifact_dir)]

    def parse(self,item,artifact_dir):
        files=sorted((artifact_dir/'gtalign').glob('*.json'))
        expected=structure_paths(item.query_dir);seen=set();accepted=set()
        hits=artifact_dir/'normalized_hits.tsv';alignments=artifact_dir/'alignments.tsv'
        with hits.open('w',newline='') as hp,alignments.open('w',newline='') as ap:
            hw=csv.writer(hp,delimiter='\t');aw=csv.writer(ap,delimiter='\t')
            for file in files:
                payload=json.loads(file.read_text());payload=payload.get('gtalign_search',payload)
                q=structure_id(payload['query']['description'].split()[0])
                if q not in expected or q in seen:raise ValueError('Unexpected or duplicate GTalign query '+q)
                seen.add(q)
                count=payload.get('database',{}).get('number_of_structures')
                if count is not None:accepted.add(int(count))
                summary=payload.get('search_summary',[]);results=payload.get('search_results',[])
                if len(summary)!=len(results):raise ValueError('GTalign hit/alignment counts differ; require equal nhits/nalns')
                for s,a in zip(summary,results):
                    s=s.get('summary_entry',s);a=a.get('hit_record',a)
                    description=s['description'];complete=a['reference_description']
                    same_id=structure_id(description.split()[0])==structure_id(complete.split()[0])
                    if description!=complete and not same_id and not (description.startswith('...') and complete.endswith(description[3:])):
                        raise ValueError('GTalign summary/alignment target mismatch')
                    target=structure_id(complete.split()[0])
                    # The author's PDB20 query-TM curve ranks by GTalign's query-normalized score.
                    score=float(s['tmscore_query'])
                    if self.config.get('ranking','qtm')=='max_tm':score=max(score,float(s['tmscore_refn']))
                    if self.config.get('ranking','qtm')=='avg_tm':score=(score+float(s['tmscore_refn']))/2
                    aln=a['alignment'];c=cigar(aln['query_aln'],aln['refrn_aln'])
                    hw.writerow((q,target,score))
                    aw.writerow((q,target,score,int(aln['query_from']),int(aln['refn_from']),c))
        if seen!=set(expected):raise ValueError(f'GTalign returned {len(seen)} of {len(expected)} queries')
        return {'normalized_hits':str(hits),'alignments':str(alignments),'query_outputs':len(seen),
                'accepted_targets':next(iter(accepted)) if len(accepted)==1 else sorted(accepted)}
