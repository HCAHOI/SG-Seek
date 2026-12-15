from pathlib import Path

import numpy as np
import pytest

from algorithms import structure_id
from datasets.reference_free import read_ca
from datasets.reference_free.tmalign import TM
from datasets.reference_free.topk import export_targets, geometry_cache_length, select_hits, summarize


def test_original_tmalign_output_styles_keep_the_query_and_target_normalizations():
    for label,prefix in [('Chain','if '),('Structure','')]:
        text=(f'TM-score= 1.00000 ({prefix}normalized by length of {label}_1: L=20)\n'
              f'TM-score= 0.50000 ({prefix}normalized by length of {label}_2: L=40)\n')
        assert {chain:float(score) for score,chain in TM.findall(text)}=={'1':1.0,'2':0.5}


def test_topk_preserves_native_ranking_deduplicates_and_removes_self(tmp_path: Path):
    path=tmp_path/'alignments.tsv'
    path.write_text('q\tq\t100\t1\t1\t3M\nq\ta\t9\t1\t1\t3M\n'
                    'q\ta\t8\t1\t1\t4M\nq\tb\t7\t1\t1\t3M\nq\tc\t6\t1\t1\t3M\n')
    selected,counts=select_hits(path,{'q','empty'},2)
    assert [h[1] for h in selected]==['a','b']
    assert counts=={'reported':5,'self_hits_removed':1,'duplicate_pairs_removed':1}
    report=summarize({'q','empty'},selected,{('q','a'):0.2,('q','b'):0.9},2)
    # The external score does not reorder b ahead of a. The empty query stays in the denominator.
    assert report['mean_cumulative_qtm']==pytest.approx([0.1,0.55])
    assert report['mean_count_qtm_ge_0_5']==0.5
    assert report['per_query']['empty']['missing_hits']==2


def test_short_alignment_keeps_its_rank_as_zero_and_does_not_promote_next_hit(tmp_path: Path):
    path=tmp_path/'alignments.tsv'
    path.write_text('q\ta\t9\t1\t1\t2M\nq\tb\t8\t1\t1\t3M\n')
    selected,_=select_hits(path,{'q'},1)
    report=summarize({'q'},selected,{},1)
    assert report['mean_sum_qtm']==0 and report['per_query']['q']['reported_topk']==1


def test_querywise_average_does_not_pool_native_score_scales_or_drop_missing_queries():
    selected=[('q1','a',100,[],[]),('q2','b',0.001,[],[])]
    report=summarize({'q1','q2','q3'},selected,{('q1','a'):0.9,('q2','b'):0.3},2)
    assert report['mean_sum_qtm']==pytest.approx(0.4)
    assert report['mean_qtm']==pytest.approx(0.2)
    assert report['queries_below_k']==3
    assert np.allclose(report['mean_cumulative_qtm'],[0.4,0.4])


def test_packed_coordinate_export_preserves_residue_order(tmp_path):
    prefix=tmp_path/'target'
    name='AF-X-F1-model_v6'
    coords=np.array([[1.125,2.25,3.5],[9.75,-2.5,4.125],[7,8,9]],np.float32)
    prefix.write_bytes(b'ACD\n\0')
    Path(str(prefix)+'.index').write_text('7\t0\t5\n')
    Path(str(prefix)+'.lookup').write_text(f'7\t{name}\t0\n')
    Path(str(prefix)+'_ca').write_bytes(coords.T.copy().tobytes())
    Path(str(prefix)+'_ca.index').write_text('7\t0\t36\n')
    normalized=structure_id(name)
    files=export_targets(prefix,{normalized},tmp_path/'cache')
    actual,_=read_ca(files[normalized])
    assert np.allclose(actual,coords,atol=0.0005)
    assert geometry_cache_length(files[normalized])==len(actual)


