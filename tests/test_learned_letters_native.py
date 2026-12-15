"""The engine's learned-letters encoder (sgseek_learned_letters) against learned_letters.py's torch encoder in
float32. Needs a GPU and a built libsgseek.so (SGSEEK_LIBRARY or the default build); skipped otherwise."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = Path(os.environ.get("SGSEEK_LIBRARY", ROOT / "build/method/sgseek-gpu/stage/lib/libsgseek.so"))


def chains(rng, n):
    """Chains of 1..400 residues: helices, strands and coil (3.8 A steps), folded back on themselves now and then."""
    out = []
    for length in rng.integers(1, 400, n):
        x = np.zeros((int(length), 3), np.float32)
        d = rng.normal(size=3)
        for i in range(1, len(x)):
            d = d + rng.normal(scale=0.6, size=3)
            if i % 37 == 0:
                d = -d
            x[i] = x[i - 1] + 3.8 * d / np.linalg.norm(d)
        out.append(x)
    return out


@pytest.mark.parametrize("neighbours", [16, 1, 0])
def test_native_letters_equal_torch_float32(tmp_path, neighbours):
    """Neighbour counts 16, 1 and 0: NLL1 at 16, NLL2 below."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not LIBRARY.exists():
        pytest.skip("no CUDA device or no built libsgseek.so")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(5)
    model = ll.model_class()(neighbours=neighbours).cuda().eval()
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    cas = chains(np.random.default_rng(3), 300)
    want, lens = ll.letters_flat(ll.load_model(path), cas, bf16=False)
    got, glens = ll.native_letters(LIBRARY, tmp_path / "m.bin", cas)
    assert np.array_equal(lens, glens)
    for w, g in zip(want, got):
        assert (w == g).mean() > 0.995, (w == g).mean()


# product codes: two and three factors of up to 255 letters, widths 96 and 64, with and without letter vectors;
# the second spatial layer at widths 96 (fused) and 64, with standardised states, and in ll1n's two-factor form
GENERAL = [dict(hidden=96, sizes=(76, 76), letter_dim=16), dict(hidden=96, sizes=(18, 18, 18), letter_dim=16),
           dict(hidden=64, sizes=(255, 7)), dict(hidden=96, sizes=(40,), neighbours=4),
           dict(hidden=96, sizes=(76, 76), letter_dim=16, spatial2=True, state_norm=True),
           dict(hidden=64, sizes=(18, 18, 18), letter_dim=16, spatial2=True), dict(hidden=96, sizes=(20, 15), spatial2=True),
           dict(hidden=96, sizes=(40,), neighbours=4, spatial2=True)]


@pytest.mark.parametrize("form", GENERAL, ids=lambda f: "-".join(f"{k}{v}" for k, v in f.items()))
def test_native_letters_of_product_codes_equal_torch_float32(tmp_path, form):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not LIBRARY.exists():
        pytest.skip("no CUDA device or no built libsgseek.so")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(7)
    model = ll.model_class()(**form).cuda().eval()
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    legacy = len(form["sizes"]) == 2 and "letter_dim" not in form and "spatial2" not in form
    assert (tmp_path / "m.bin").read_bytes()[:4] == (b"NLL1" if legacy else b"NLL4" if "spatial2" in form else b"NLL3")
    assert ll.native_factors(tmp_path / "m.bin") == len(form["sizes"])
    cas = chains(np.random.default_rng(4), 300)
    want, lens = ll.letters_flat(ll.load_model(path), cas, bf16=False)
    got, glens = ll.native_letters(LIBRARY, tmp_path / "m.bin", cas)
    assert np.array_equal(lens, glens) and len(got) == len(form["sizes"])
    for w, g in zip(want, got):
        assert (w == g).mean() > 0.995, (w == g).mean()


def test_layerwise_path_equals_the_fused_one(tmp_path):
    """CULETTERS_LAYERWISE=1 (the general path) gives the fused path's letters, the second spatial layer included."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not LIBRARY.exists():
        pytest.skip("no CUDA device or no built libsgseek.so")
    import subprocess
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(9)
    model = ll.model_class()(sizes=(76, 76), letter_dim=16, spatial2=True)
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    cas = chains(np.random.default_rng(6), 200)
    np.save(tmp_path / "ca.npy", np.concatenate(cas))
    np.save(tmp_path / "lens.npy", np.array([len(c) for c in cas]))
    code = ("import sys, numpy as np; from algorithms.sgseek.index import learned_letters as ll; d = sys.argv[3]; "
            "flat, lens = np.load(d + '/ca.npy'), np.load(d + '/lens.npy'); cas = np.split(flat, np.cumsum(lens)[:-1]); "
            "got, _ = ll.native_letters(sys.argv[2], d + '/m.bin', cas, flat); np.save(d + '/' + sys.argv[4], np.stack(got))")
    for name, env in (("fused.npy", {}), ("layerwise.npy", {"CULETTERS_LAYERWISE": "1"})):
        subprocess.run([sys.executable, "-c", code, str(ROOT / "src"), str(LIBRARY), str(tmp_path), name],
                       env={**os.environ, **env}, check=True)
    assert np.array_equal(np.load(tmp_path / "fused.npy"), np.load(tmp_path / "layerwise.npy"))


def test_nll3_layout(tmp_path):
    """NLL3: the header, the sizes, the layers as NLL1's, then the letter vectors and the scan's scale and bias."""
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    model = ll.model_class()(hidden=32, sizes=(5, 6, 7), letter_dim=4, neighbours=8)
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    data = (tmp_path / "m.bin").read_bytes()
    h = 32
    assert data[:4] == b"NLL3" and list(np.frombuffer(data[4:36], np.int32)) == [h, 3, 0, 8, 4, 5, 6, 7]
    layers = [(h, ll.LOCAL_FEATURES), (h, h), (h, ll.NB_FEATURES), (h, h), (h, h), (1, h), (2 * h, 3 * h), (h, 2 * h),
              (5, h), (6, h), (7, h)]
    at = 36 + sum(8 + 4 * (o * i + o) for o, i in layers)
    vectors = np.frombuffer(data[at:at + 4 * 4 * 18], np.float32)
    want = np.concatenate([model.letters[f].weight.detach().numpy().ravel() for f in range(3)])
    assert np.array_equal(vectors, want)
    tail = np.frombuffer(data[at + 4 * 4 * 18:], np.float32)
    assert len(tail) == 2 and np.allclose(tail, [model.scan_scale.item(), model.scan_bias.item()])


def test_nll4_layout(tmp_path):
    """NLL4: NLL3's header with the second spatial layer's field, its five layers after the first eight, then the heads
    and the letter vectors as NLL3's; the same model without the layer is still NLL3."""
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    model = ll.model_class()(hidden=32, sizes=(5, 6), letter_dim=4, neighbours=8, spatial2=True)
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    data = (tmp_path / "m.bin").read_bytes()
    h = 32
    assert data[:4] == b"NLL4" and list(np.frombuffer(data[4:36], np.int32)) == [h, 2, 0, 8, 4, 1, 5, 6]
    assert ll.native_factors(tmp_path / "m.bin") == 2
    first = [(h, ll.LOCAL_FEATURES), (h, h), (h, ll.NB_FEATURES), (h, h), (h, h), (1, h), (2 * h, 3 * h), (h, 2 * h)]
    at = 36 + sum(8 + 4 * (o * i + o) for o, i in first)
    for name, (o, i) in zip(ll.SPATIAL2_LAYERS, [(h, 2 * h), (h, h), (1, h), (2 * h, 3 * h), (h, 2 * h)]):
        assert list(np.frombuffer(data[at:at + 8], np.int32)) == [o, i]
        w = np.frombuffer(data[at + 8:at + 8 + 4 * o * i], np.float32)
        assert np.array_equal(w, model.state_dict()[f"{name}.weight"].numpy().ravel())
        at += 8 + 4 * (o * i + o)
    at += sum(8 + 4 * (o * i + o) for o, i in [(5, h), (6, h)])
    assert len(data) == at + 4 * 4 * 11 + 8
    plain = ll.model_class()(hidden=32, sizes=(5, 6), letter_dim=4, neighbours=8)
    torch.save({"config": plain.config, "state": plain.state_dict()}, tmp_path / "p.pt")
    ll.export_native(tmp_path / "p.pt", tmp_path / "p.bin")
    assert (tmp_path / "p.bin").read_bytes()[:4] == b"NLL3"


def test_the_default_form_keeps_its_file(tmp_path):
    """ll1n's form (two factors, the neighbour layer, no letter vectors) is still written as NLL1, layer by layer."""
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    model = ll.model_class()()
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    data = (tmp_path / "m.bin").read_bytes()
    h, a, b = 96, *ll.SIZES
    layers = [(h, ll.LOCAL_FEATURES), (h, h), (h, ll.NB_FEATURES), (h, h), (h, h), (1, h), (2 * h, 3 * h), (h, 2 * h),
              (a, h), (b, h)]
    assert data[:4] == b"NLL1" and len(data) == 16 + sum(8 + 4 * (o * i + o) for o, i in layers)
    assert ll.native_factors(tmp_path / "m.bin") == 2


def test_letter_vector_matrices_are_the_scan_logit_in_quarter_bits():
    """track_matrices of a letter-vector model: factor f's entry round(4 / ln 2 (exp(scale) <v_x, v_y> + bias / F)), so
    a pair's summed matrices are the scan term's logit in quarter bits to within F / 2."""
    torch = pytest.importorskip("torch")
    import math

    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(3)
    model = ll.model_class()(sizes=(7, 5, 6), letter_dim=8)
    m = ll.track_matrices({"config": model.config, "state": model.state_dict()})
    assert list(m) == ["learned_a", "learned_b", "learned_c"] and [x.shape for x in m.values()] == [(7, 7), (5, 5), (6, 6)]
    tables = ll.letter_tables(model)
    x, y = (1, 4, 2), (3, 0, 5)
    v = lambda c: torch.cat([t[i] for t, i in zip(tables, c)])
    logit = float(torch.exp(model.scan_scale) * (v(x) @ v(y)) + model.scan_bias)
    summed = sum(int(mat[i, j]) for mat, i, j in zip(m.values(), x, y))
    assert abs(summed - 4 / math.log(2) * logit) <= 1.5
