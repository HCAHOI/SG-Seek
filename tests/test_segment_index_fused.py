"""segment_index.Embedder's fused edge kernels (Triton) give the unfused tensor operations' embeddings: random
weights of Progres's shapes, random chains, the same structures embedded both ways."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_the_fused_edge_mlp_embeds_as_the_unfused(tmp_path, precision):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    import algorithms.sgseek.segment_index as le
    if not le.FUSED:
        pytest.skip("no Triton")
    g = torch.Generator().manual_seed(3)
    shapes = {"node_enc": (128, 68), "node_dec.0": (128, 128), "node_dec.3": (128, 128), "graph_dec.0": (128, 128),
              "graph_dec.4": (128, 128)}
    for k in range(le.LAYERS):
        shapes.update({f"layers.{k}.edge_mlp.0": (256, 257), f"layers.{k}.edge_mlp.3": (64, 256),
                       f"layers.{k}.node_mlp.0": (256, 192), f"layers.{k}.node_mlp.3": (128, 256)})
    model = {}
    for name, (o, i) in shapes.items():
        model[name + ".weight"] = torch.randn(o, i, generator=g) / i ** 0.5
        model[name + ".bias"] = torch.randn(o, generator=g) * 0.1
    weights = tmp_path / "w.pt"
    torch.save({"model": model}, weights)
    rng = np.random.default_rng(5)
    # chains of CA 3.8 A apart on a random walk, so contacts exist; lengths across a batch boundary
    cas = []
    for n in rng.integers(40, 300, 60):
        steps = rng.normal(size=(n, 3))
        cas.append((np.cumsum(3.8 * steps / np.linalg.norm(steps, axis=1, keepdims=True), axis=0)).astype(np.float32))
    cas.sort(key=len)
    fused = le.Embedder(str(weights), precision, 4096)
    plain = le.Embedder(str(weights), precision, 4096)
    plain.fused = False
    a, b = fused.embed_all(cas), plain.embed_all(cas)
    tolerance = 1e-3 if precision == "fp32" else 5e-3
    assert ((a * b).sum(1).min().item() > 1 - tolerance ** 2 * 10)
    assert (a - b).abs().max().item() < tolerance


@pytest.mark.parametrize("radius,root,exclude", [(8., False, 3), (10., True, 0)])
def test_fused_contacts_match_tensor_distances_at_cutoff(radius, root, exclude):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    import algorithms.sgseek.segment_index as le
    if not le.FUSED:
        pytest.skip("no Triton")
    c = torch.randn(3, 97, 3, device="cuda") * 8
    lengths = torch.tensor([97, 51, 4], device="cuda")
    c[:, 0] = 0
    r = torch.tensor(radius, device="cuda")
    c[:, 4:7] = 0
    c[:, 4, 0] = r
    c[:, 5, 0] = torch.nextafter(r, r + 1)
    c[:, 6, 0] = torch.nextafter(r, r - 1)
    actual = le.contacts(c, lengths, radius, root=root, exclude=exclude)
    d = ((c[:, :, None, :] - c[:, None, :, :]) ** 2).sum(-1)
    close = d.sqrt() <= radius if root else d <= radius ** 2
    ar = torch.arange(97, device="cuda")
    valid = ar[None, :] < lengths[:, None]
    expected = close & valid[:, :, None] & valid[:, None, :] & ((ar[:, None] - ar[None, :]).abs() >= exclude)[None]
    assert torch.equal(actual, expected)


def test_prefetch_keeps_order_and_propagates_reader_error():
    pytest.importorskip("torch")
    import algorithms.sgseek.segment_index as le
    assert list(le.prefetched(iter([[1, 2], [3], []]))) == [[1, 2], [3], []]

    def broken():
        yield [1]
        raise ValueError("decode failed")

    source = le.prefetched(broken())
    assert next(source) == [1]
    with pytest.raises(ValueError, match="decode failed"):
        next(source)


def test_write_rows_is_the_saved_reordered_concatenation(tmp_path):
    pytest.importorskip("torch")
    from algorithms.sgseek import segment_index
    rng = np.random.default_rng(3)
    parts = [rng.standard_normal((n, 7)).astype(np.float16) for n in (5, 0, 13, 2)]
    order = rng.permutation(20)
    np.save(tmp_path / "saved.npy", np.concatenate(parts)[order])
    segment_index.write_rows(tmp_path / "written.npy", parts, order, chunk=3)
    assert (tmp_path / "written.npy").read_bytes() == (tmp_path / "saved.npy").read_bytes()


def test_spilled_rows_read_back_as_appended(tmp_path):
    pytest.importorskip("torch")
    from algorithms.sgseek import segment_index
    rng = np.random.default_rng(4)
    parts = [rng.standard_normal((n, 5)).astype(np.float16) for n in (3, 0, 8)]
    spill = segment_index.SpilledRows(tmp_path / "emb.partial")
    for part in parts:
        spill.append(part)
    order = rng.permutation(11)
    segment_index.write_rows(tmp_path / "written.npy", [spill.rows()], order, chunk=4)
    spill.remove()
    np.save(tmp_path / "saved.npy", np.concatenate(parts)[order])
    assert (tmp_path / "written.npy").read_bytes() == (tmp_path / "saved.npy").read_bytes()
    assert not (tmp_path / "emb.partial").exists()
    mixed = segment_index.SpilledRows(tmp_path / "mixed.partial")
    mixed.append(np.zeros((1, 5), np.float16))
    with pytest.raises(ValueError):
        mixed.append(np.zeros((1, 4), np.float16))
