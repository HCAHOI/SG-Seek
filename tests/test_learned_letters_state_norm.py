"""learned_letters.py's state_norm: the heads read the states standardised by the step's residues in training and by
the running statistics otherwise; the export folds the running standardisation into the heads. Models saved without
it read the states as they are. CPU only, except the engine check; skipped without torch."""
import sys
from pathlib import Path

import numpy as np
import pytest



def test_codes_standardise_by_batch_then_running_statistics():
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(0)
    model = ll.model_class()(hidden=32, sizes=(7, 5), state_norm=True)
    z = 3.0 + 0.1 * torch.randn(500, 32)   # states sharing one direction, as at initialisation
    codes = ll.Codes(model, z, 1.0)
    assert torch.allclose(codes.z.mean(0), torch.zeros(32), atol=1e-4)
    assert torch.allclose(codes.z.std(0, unbiased=False), torch.ones(32), atol=1e-3)
    # the first step's statistics are copied into the running ones, so inference reads the same logits
    assert torch.allclose(model.state_mean, z.mean(0))
    for a, b in zip(model.codes(z), model.head_logits(codes.z)):
        assert torch.allclose(a, b, atol=1e-4)
    for h, lg in zip(codes.hard, model.head_logits(codes.z)):
        assert torch.equal(h, lg.argmax(-1))
    # a shift shared by every state does not move the training codes
    shifted = ll.Codes(model, z + 5.0, 1.0)
    for a, b in zip(shifted.soft(shifted.z), codes.soft(codes.z)):
        assert torch.allclose(a, b, atol=1e-4)
    assert int(model.state_steps) == 2


def test_layer_weights_fold_the_standardisation():
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(1)
    model = ll.model_class()(hidden=32, sizes=(7, 5), state_norm=True)
    ll.Codes(model, 2.0 + torch.randn(400, 32), 1.0)
    model.eval()
    z = torch.randn(50, 32)
    state = model.state_dict()
    for i, lg in enumerate(model.codes(z)):
        w, b = ll.layer_weights(state, model.config, f"heads.{i}")
        assert np.allclose(z.double().numpy() @ w.T + b, lg.detach().double().numpy(), atol=1e-4)
    w, b = ll.layer_weights(state, model.config, "mix.2")
    assert np.array_equal(w, state["mix.2.weight"].double().numpy())


def test_model_saved_without_state_norm_reads_states_as_they_are():
    torch = pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    model = ll.build_model({"hidden": 32, "sizes": [7, 5], "neighbours": 16})
    assert "state_norm" not in model.config
    assert not any(k.startswith("state_") for k in model.state_dict())
    z = torch.randn(40, 32)
    assert torch.equal(ll.Codes(model, z, 1.0).z, z)


def test_scan_bias_starts_at_zero():
    pytest.importorskip("torch")
    from algorithms.sgseek.index import learned_letters as ll
    model = ll.model_class()(hidden=32, sizes=(7, 5), letter_dim=8, state_norm=True)
    assert float(model.scan_bias) == 0.0


def test_native_letters_of_a_state_norm_model(tmp_path):
    """The engine reads a state_norm model's export (the standardisation folded into the heads) as torch does. Needs a
    GPU and a built libsgseek.so; skipped otherwise."""
    torch = pytest.importorskip("torch")
    from test_learned_letters_native import LIBRARY, chains
    if not torch.cuda.is_available() or not LIBRARY.exists():
        pytest.skip("no CUDA device or no built libsgseek.so")
    from algorithms.sgseek.index import learned_letters as ll
    torch.manual_seed(5)
    model = ll.model_class()(state_norm=True).cuda().eval()
    with torch.no_grad():
        model.state_mean.normal_()
        model.state_var.uniform_(0.01, 0.2)
    path = tmp_path / "m.pt"
    torch.save({"config": model.config, "state": model.state_dict()}, path)
    ll.export_native(path, tmp_path / "m.bin")
    cas = chains(np.random.default_rng(3), 300)
    want, lens = ll.letters_flat(ll.load_model(path), cas, bf16=False)
    got, glens = ll.native_letters(LIBRARY, tmp_path / "m.bin", cas)
    assert np.array_equal(lens, glens)
    for w, g in zip(want, got):
        assert (w == g).mean() > 0.995, (w == g).mean()
