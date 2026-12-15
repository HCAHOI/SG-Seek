import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_framework_routes_singleton_threshold(tmp_path,monkeypatch):
 from benchmark import __main__ as b
 args=b.parser().parse_args(['index-build','--db','targets','--out',str(tmp_path/'index'),'--run-id','one','--cluster-tm','1.01'])
 monkeypatch.setattr(b,'ROOT',tmp_path)
 captured=[]
 def run(cmd,*args,**kw):captured.extend(cmd);return SimpleNamespace(status='ok',artifact_dir=tmp_path/'run')
 monkeypatch.setattr(b,'run_command',run)
 assert b.command_index_build(args)==0
 assert captured[captured.index('--cluster-tm')+1]=='1.01'


def test_pinned_usalign_structure_labels_and_original_chain_labels():
 from datasets.reference_free.tmalign import TM
 text='TM-score= 1.00000 (normalized by length of Structure_1: L=20)\nTM-score= 0.50000 (if normalized by length of Chain_2: L=40)'
 assert TM.findall(text)==[('1.00000','1'),('0.50000','2')]


