import json
from pathlib import Path
import pytest
from algorithms import SearchBatch
from algorithms.gtalign_original import GTalignOriginalAdapter,cigar
from datasets.reference_free import read_alignments

def adapter():
    return GTalignOriginalAdapter('stock',{'variant':'gpu','version':'1.0.1','workloads':['search'],
        'executable':'/bin/true','cpu_threads':30,'args':['--qrs={query}','--rfs={target}','--outfmt=1']},Path('/'))

def test_stock_command_uses_coordinate_directory(tmp_path):
    q=tmp_path/'q';q.mkdir();t=tmp_path/'structures';t.mkdir()
    item=SearchBatch(q,tmp_path/'packed-db',{'structure_dir':str(t)})
    command=adapter().command(item,tmp_path/'out')
    assert command==['/bin/true',f'--qrs={q}',f'--rfs={t}','--outfmt=1']

def test_explicit_coordinate_target_overrides_scorer_geometry_cache(tmp_path):
    actual=tmp_path/'actual';actual.mkdir()
    item=SearchBatch(tmp_path,actual,{'structure_dir':str(tmp_path/'scorer-cache')})
    assert f'--rfs={actual}' in adapter().command(item,tmp_path/'out')

def test_stock_json_preserves_correspondence_and_empty_queries(tmp_path):
    q=tmp_path/'q';q.mkdir()
    for name in ('q1','q2'):(q/(name+'.pdb')).touch()
    out=tmp_path/'out';(out/'gtalign').mkdir(parents=True)
    hit={'description':'target.pdb','tmscore_query':.6,'tmscore_refn':.8}
    result={'reference_description':'target.pdb','alignment':{'query_from':3,'refn_from':5,'query_aln':'AC-DE','refrn_aln':'A-CDE'}}
    for name in ('q1','q2'):
        payload={'query':{'description':name+'.pdb'},'database':{'number_of_structures':1},
                 'search_summary':[{'summary_entry':hit}] if name=='q1' else [],
                 'search_results':[{'hit_record':result}] if name=='q1' else []}
        (out/'gtalign'/(name+'.json')).write_text(json.dumps({'gtalign_search':payload}))
    metrics=adapter().parse(SearchBatch(q,tmp_path,{'query_count':2}),out)
    assert metrics['query_outputs']==2 and metrics['accepted_targets']==1
    assert read_alignments(Path(metrics['alignments']))==[('q1','target',.6,[2,4,5],[4,6,7])]
    stock=adapter();stock.config['ranking']='max_tm'
    metrics=stock.parse(SearchBatch(q,tmp_path,{'query_count':2}),out)
    assert read_alignments(Path(metrics['alignments']))[0][2]==.8

def test_double_gap_is_rejected():
    with pytest.raises(ValueError):cigar('A--','AB-')

def test_summary_with_five_dot_prefix_keeps_original_identity_check(tmp_path):
    q=tmp_path/'q';q.mkdir();(q/'q.pdb').touch()
    out=tmp_path/'out';(out/'gtalign').mkdir(parents=True)
    full='/srv/data/raw/pdb20/targets/6ZK7_AAAA.pdb Chn:A'
    payload={'query':{'description':'q.pdb'},
             'search_summary':[{'description':'.....pdb20/targets/6ZK7_AAAA.pdb Chn:A','tmscore_query':.6}],
             'search_results':[{'reference_description':full,'alignment':{'query_from':1,'refn_from':1,'query_aln':'AAA','refrn_aln':'AAA'}}]}
    (out/'gtalign/q.json').write_text(json.dumps(payload))
    metrics=adapter().parse(SearchBatch(q,tmp_path,{}),out)
    assert read_alignments(Path(metrics['alignments']))[0][:3]==('q','6ZK7_AAAA',.6)

def test_truncated_summary_uses_complete_alignment_identity(tmp_path):
    q=tmp_path/'q';q.mkdir();(q/'q.pdb').touch()
    out=tmp_path/'out';(out/'gtalign').mkdir(parents=True)
    full='/input/AF-Q9QWY8-2-F1-model_v6.cif Chn:v6 (M:1)'
    record={'reference_description':full,'alignment':{'query_from':1,'refn_from':1,'query_aln':'AAA','refrn_aln':'AAA'}}
    payload={'query':{'description':'q.pdb'},'search_summary':[{'description':'...Q9QWY8-2-F1-model_v6.cif Chn:v6 (M:1)','tmscore_query':.9,'tmscore_refn':.1}],
             'search_results':[record]}
    (out/'gtalign/q.json').write_text(json.dumps(payload))
    metrics=adapter().parse(SearchBatch(q,tmp_path,{}),out)
    assert read_alignments(Path(metrics['alignments']))[0][1]=='AFQ9QWY82F1model_v6'
    payload['search_summary'][0]['description']='...DIFFERENT.cif Chn:v6 (M:1)'
    (out/'gtalign/q.json').write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='target mismatch'):adapter().parse(SearchBatch(q,tmp_path,{}),out)
