"""The engine's vector head (sgseek_segment_vectors) against algorithms.sgseek.train.vector_head's pooling head on the torch trunk in
float32, and the NVH1 file's layout. The engine test needs a GPU and a built libsgseek.so (SGSEEK_LIBRARY or the
default build); skipped otherwise."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
LIBRARY = Path(os.environ.get("SGSEEK_LIBRARY", ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"))


def system_model(torch, path, device, **form):
    """A random trunk with standardised states and running statistics away from 0 / 1, and a random vector head."""
    from algorithms.sgseek.index import learned_letters as ll
    from algorithms.sgseek.train import vector_head as sv
    model = ll.model_class()(state_norm=True, **form).to(device).eval()
    with torch.no_grad():
        model.state_mean.normal_()
        model.state_var.uniform_(0.5, 2.0)
    head = sv.head_class()(hidden=model.config["hidden"]).to(device).eval()
    torch.save({"config": model.config, "state": model.state_dict(),
                "vector_head": {"config": head.config, "state": head.state_dict()}}, path)
    return model, head


def clashes(c, close=1.0):
    """Whether two residues at least 3 apart lie within `close` A."""
    d = np.linalg.norm(c[:, None] - c[None], axis=-1)
    i = np.arange(len(c))
    return bool((d[np.abs(i[:, None] - i[None]) >= 3] < close).any())


def test_vector_head_file_layout(tmp_path):
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(1)
    system_model(torch, tmp_path / "m.pt", "cpu", hidden=64, sizes=(18, 18), letter_dim=8, spatial2=True)
    ll.export_vector_head(tmp_path / "m.pt", tmp_path / "h.bin")
    raw = (tmp_path / "h.bin").read_bytes()
    assert raw[:4] == b"NVH1"
    hidden, width, heads, out = np.frombuffer(raw[4:20], np.int32)
    assert (hidden, width, heads, out) == (64, 192, 4, 128)
    floats = sum(o * i + o for o, i in ((width, hidden), (width, width), (heads, width), (out, heads * width)))
    assert len(raw) == 20 + 4 * 8 + 4 * floats
    # pre.0 reads the raw states: W' x + b' = W standardise(x) + b
    blob = ll.model_blob(tmp_path / "m.pt")
    w = np.frombuffer(raw[28:28 + 4 * width * hidden], np.float32).reshape(width, hidden)
    b = np.frombuffer(raw[28 + 4 * width * hidden:28 + 4 * (width * hidden + width)], np.float32)
    x = np.random.default_rng(0).normal(size=(5, hidden))
    st = blob["state"]
    xs = (x - st["state_mean"].numpy()) / np.sqrt(st["state_var"].numpy() + 1e-5)
    hs = blob["vector_head"]["state"]
    want = xs @ hs["pre.0.weight"].numpy().T + hs["pre.0.bias"].numpy()
    assert np.allclose(x @ w.T + b, want, atol=1e-4)


@pytest.mark.parametrize("form", [dict(hidden=96, sizes=(76, 76), letter_dim=16, spatial2=True),
                                  dict(hidden=64, sizes=(18, 18, 18), letter_dim=16, spatial2=True),
                                  dict(hidden=96, sizes=(40,), neighbours=4)],
                         ids=["spatial2-96", "spatial2-64", "neighbour-96"])
def test_native_vectors_equal_torch_float32(tmp_path, form):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not LIBRARY.exists():
        pytest.skip("no CUDA device or no built libsgseek.so")
    from algorithms.sgseek.index import learned_letters as ll
    from algorithms.sgseek.train import vector_head as sv
    from test_learned_letters_native import chains
    torch.manual_seed(11)
    path = tmp_path / "m.pt"
    model, head = system_model(torch, path, "cuda", **form)
    ll.export_native(path, tmp_path / "m.bin")
    ll.export_vector_head(path, tmp_path / "h.bin")
    # no clashes: two residues at a hair's distance tie neighbours, and an untrained head's softmax magnifies the tie
    cas = [c for c in chains(np.random.default_rng(6), 200) if len(c) >= 2 and not clashes(c)]
    lens = np.array([len(c) for c in cas], np.int64)
    rng = np.random.default_rng(2)
    # whole chains and random spans, unsorted owners
    owner = np.r_[np.arange(len(cas)), rng.integers(0, len(cas), 300)]
    start = np.r_[np.zeros(len(cas), np.int64), [rng.integers(0, lens[o] - 1) for o in owner[len(cas):]]]
    end = np.r_[lens, [rng.integers(s + 1, lens[o] + 1) for s, o in zip(start[len(cas):], owner[len(cas):])]]
    got = ll.native_vectors(LIBRARY, tmp_path / "m.bin", tmp_path / "h.bin", cas, owner, start, end, 128)
    Z, offs = sv.chain_states(model, cas, bf16=False)
    want = sv.set_vectors(Z, offs, owner, start, end, lambda x, s, n: head(x, s, n), half=False).cpu().numpy()
    cos = (got * want).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(want, axis=1)
    assert np.allclose(np.linalg.norm(got, axis=1), 1, atol=1e-5)
    assert cos.min() > 0.9999, cos.min()
