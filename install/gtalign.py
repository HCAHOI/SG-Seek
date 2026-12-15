#!/usr/bin/env python3
"""Build the unmodified GTalign v1.0.1 release, the baseline, from its public repository at a pinned commit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
COMMIT='e72b928a0dc099af917bd0f9dcff44fb5d4bde0c'
UPSTREAM='https://github.com/minmarg/gtalign_alpha.git'
sys.path.insert(0,str(ROOT/'src'))
from benchmark.config import revision

def call(*cmd):subprocess.run(list(map(str,cmd)),cwd=ROOT,check=True)
def output(*cmd):return subprocess.check_output(list(map(str,cmd)),cwd=ROOT,text=True).strip()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda-arch',default='70',help='CMAKE_CUDA_ARCHITECTURES (default 70: V100, as the paper\'s binary)')
    parser.add_argument('--upstream',default=UPSTREAM,help=f'GTalign repository: URL or local path (default {UPSTREAM})')
    args=parser.parse_args()
    work=ROOT/'build/third_party/gtalign-upstream';work.mkdir(parents=True,exist_ok=True)
    repository=work/'repository';source=work/'source';build=ROOT/'build/third_party/gtalign-original-gpu'
    if not (repository/'.git').exists():call('git','clone','--filter=blob:none','--no-checkout',args.upstream,repository)
    call('git','-C',repository,'fetch','--depth','1','origin',COMMIT)
    if not source.exists():call('git','-C',repository,'worktree','add','--detach',source,COMMIT)
    assert output('git','-C',source,'rev-parse','HEAD')==COMMIT
    assert not output('git','-C',source,'status','--porcelain','--untracked-files=all')
    assert (source/'VERSION').read_text().strip()=='1.0.1'
    build.mkdir(parents=True,exist_ok=True)
    (build/'source-provenance.json').write_text(json.dumps({'upstream_commit':COMMIT,
        'upstream_tree':output('git','-C',source,'rev-parse','HEAD^{tree}'),'source':str(source),
        'project_revision':revision(),'unmodified':True,'upstream':args.upstream,
        'cuda_architectures':args.cuda_arch},indent=2)+'\n')
    call('cmake','-S',source/'src','-B',build,'-G','Ninja','-DGPUINUSE=ON',f'-DCMAKE_CUDA_ARCHITECTURES={args.cuda_arch}',
         '-DCMAKE_C_FLAGS=-UTARGET_OS_MAC -DHAVE_UNISTD_H',f'-DCMAKE_INSTALL_PREFIX={build}/stage')

if __name__=='__main__':main()
