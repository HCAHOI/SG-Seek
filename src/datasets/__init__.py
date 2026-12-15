from pathlib import Path

from benchmark.config import load_config

from . import ted_g3d
from .reference_free import tmalign, topk
from .reference_free import homstrad as homstrad_pairs
from .scop140 import adapter as scop140

ADAPTERS = {"scop140": scop140, "tmalign-rescore": tmalign, "topk-qtm": topk, "ted-g3d": ted_g3d, "homstrad": homstrad_pairs}


def configured_adapters(root: Path) -> dict:
    return {name: ADAPTERS[config["adapter"]] for name, config in load_config(root / "configs/datasets.toml").items()}
