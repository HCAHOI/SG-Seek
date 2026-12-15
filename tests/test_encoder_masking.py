import json
import numpy as np
import pytest

from algorithms.sgseek.index import learned_letters as ll


def test_chain_and_residue_mask_rates_without_mutation():
    seq = [np.full(23+i%11,i%21,np.uint8) for i in range(4096)]
    for mode in ("chain","residue"):
        a = ll.masked_amino(seq,mode,np.random.default_rng(20261016))
        b = ll.masked_amino(seq,mode,np.random.default_rng(20261016))
        assert all(np.array_equal(x,y) for x,y in zip(a,b))
        assert not any((x==ll.AA_MASK).any() for x in seq)
        total = np.concatenate(a)
        assert .48 < (total==ll.AA_MASK).mean() < .52
        if mode=="chain":
            assert all((x==ll.AA_MASK).all() or (x==ll.AA_MASK).sum()==0 for x in a)
            assert .48 < np.mean([(x==ll.AA_MASK).all() for x in a]) < .52
        else:
            assert np.mean([(x==ll.AA_MASK).any() and (x!=ll.AA_MASK).any() for x in a]) > .99


def test_learned_mask_keeps_base_initial_weights_and_noaa_hides_sequence():
    torch = pytest.importorskip("torch")
    config = {"hidden":8,"sizes":[5,6],"neighbours":0,"amino_dim":4}
    torch.manual_seed(20261015)
    base = ll.build_model(config)
    torch.manual_seed(20261015)
    model = ll.build_model(dict(config,amino_mask_token=True))
    for name,x in base.state_dict().items():
        assert torch.equal(x,model.state_dict()[name])
    a,b = [[ll.amino_codes(s)] for s in (b"AAAAAXAAAA",b"YYYYYYYYYY")]
    assert a[0][5]==20 and ll.AA_MASK==21
    xyz = np.random.default_rng(0).normal(size=(10,3)).astype(np.float32)
    x,valid = ll.pad([xyz],[0],"cpu")
    def encode(codes):
        return ll.encode(model,x,valid,amino=ll.pad_amino(codes,[0],10,"cpu"))
    assert not torch.equal(encode(a)[0],encode(b)[0])
    ma,mb = [encode(ll.masked_amino(seq,"all")) for seq in (a,b)]
    for x,y in zip(ma,mb):
        torch.testing.assert_close(x,y,rtol=0,atol=0)
    ma[0].square().sum().backward()
    assert model.amino_mask.grad.abs().sum()>0
    assert model.amino.weight.grad.abs().sum()==0


def test_training_mask_counts_serialize():
    codes = [np.array([0,20,ll.AA_MASK],np.uint8),np.full(2,ll.AA_MASK,np.uint8)]
    counts = ll.amino_mask_counts(codes)
    assert json.loads(json.dumps(counts)) == dict(residues=5,masked_residues=3,chains=2,fully_masked_chains=1)
