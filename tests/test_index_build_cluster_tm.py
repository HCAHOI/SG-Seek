

def test_cluster_threshold_is_forwarded_by_framework(tmp_path,monkeypatch):
    import types
    import benchmark.__main__ as benchmark
    captured=[]
    monkeypatch.setattr(benchmark,'run_command',lambda command,*a,**kw:(captured.append(command) or types.SimpleNamespace(status='ok',artifact_dir=tmp_path)))
    args=benchmark.parser().parse_args(['index-build','--run-id','toy','--db','db','--out',str(tmp_path/'idx'),'--cluster-tm','1.01'])
    monkeypatch.setattr(benchmark,'ROOT',tmp_path)
    assert benchmark.command_index_build(args)==0
    command=captured[0];assert command[command.index('--cluster-tm')+1]=='1.01'
