import numpy as np
import pytest

from algorithms.sgseek.index import learned_letters as ll


def test_amino_path_uses_residues_in_structure_order():
    torch = pytest.importorskip("torch")
    model = ll.build_model({"hidden": 8, "sizes": [5, 6], "neighbours": 0, "amino_dim": 4}).eval()
    coords = [np.arange(30, dtype=np.float32).reshape(10, 3),
              np.arange(21, dtype=np.float32).reshape(7, 3)]
    seq = [ll.amino_codes(b"AAAAAXaaAa"), ll.amino_codes(b"WYAC*GY")]
    assert seq[0].tolist() == [0, 0, 0, 0, 0, 20, 0, 0, 0, 0]
    x, mask = ll.pad(coords, [1, 0], "cpu")
    aa = ll.pad_amino(seq, [1, 0], x.shape[1], "cpu")
    assert aa[0, :7].tolist() == seq[1].tolist() and aa[0, 7:].tolist() == [20] * 3
    with pytest.raises(ValueError, match="Amino-acid input"):
        ll.encode(model, x, mask)
    ref = ll.encode(model, x, mask, amino=aa)
    change = aa.clone()
    change[0, 2] = 17
    changed = ll.encode(model, x, mask, amino=change)
    assert not torch.equal(ref[0][0, 2], changed[0][0, 2])
    torch.testing.assert_close(ref[0][1], changed[0][1])
    assert not ll.engine_reads(model.config)


def test_local_attention_matches_dense_window_and_handles_padding():
    torch = pytest.importorskip("torch")
    torch.manual_seed(4)
    model = ll.build_model({"hidden": 8, "sizes": [5, 6], "sequence_radius": 3})
    block = model.block
    z = torch.randn(2, 11, 8, requires_grad=True)
    mask = torch.arange(11)[None, :] < torch.tensor([[11], [4]])
    observed = block(z, mask)
    q, k, v = block.qkv(block.norm1(z)).reshape(2, 11, 3, 4, 2).permute(2, 0, 3, 1, 4)
    at = torch.arange(11)
    sep = at[None, :] - at[:, None]
    bucket = torch.sign(sep) * torch.bucketize(sep.abs(), torch.as_tensor(ll.CHAIN_EDGES), right=True) + len(ll.CHAIN_EDGES)
    bias = block.bias(bucket).permute(2, 0, 1)[None]
    bias = bias.masked_fill(~((sep.abs() <= 3) & mask[:, None, None, :]), -torch.inf)
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    expected = z + block.out(expected.transpose(1, 2).reshape(2, 11, 8))
    expected = expected + block.ffn(block.norm2(expected))
    torch.testing.assert_close(observed[mask], expected[mask])
    assert torch.isfinite(observed).all()
    observed[mask].sum().backward()
    assert torch.isfinite(z.grad).all()
