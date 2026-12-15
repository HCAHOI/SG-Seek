"""Explicit scorer pin avoids automatic binary replacement and honors CPU ownership."""
from datasets.reference_free import tmalign as tm
def test_pinned_batch_is_used_without_building(tmp_path,monkeypatch):
 seen=[]
 monkeypatch.setattr(tm,'batch_binary',lambda _:(_ for _ in ()).throw(AssertionError('must not rebuild pinned scorer')))
 monkeypatch.setattr(tm,'rescore_batched',lambda tasks,binary,workers,scratch:(seen.append(binary) or []))
 assert tm.rescore([],{}, {},'cli',1,tmp_path,pinned_batch=str(tmp_path/'pinned'))==[]
 assert seen==[tmp_path/'pinned']
def test_preserve_parent_affinity(monkeypatch):
 monkeypatch.setenv('BENCHMARK_SCORE_KEEP_AFFINITY','1')
 monkeypatch.setattr(tm.os,'sched_getaffinity',lambda _:set(range(8)))
 monkeypatch.setattr(tm.os,'sched_setaffinity',lambda *_:(_ for _ in ()).throw(AssertionError('must keep affinity')))
 tm.all_cores();assert tm.usable_cpus()==8
