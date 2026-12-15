import hashlib
from pathlib import Path
from typing import Any, Mapping

from .base import (
    Adapter, NoAlignmentError, PairCase, SearchBatch, UnsupportedInputError,
    alignment_rows, structure_id,
)
from .dalilite import DaliLiteAdapter
from .foldseek import FoldseekAdapter
from .sgseek import SGSeekAdapter
from .gtalign_original import GTalignOriginalAdapter
from .plmsearch.adapter import PLMSearchAdapter
from .reseek import ReseekAdapter
from .ssalign import SSAlignAdapter
from .tmalign import TMalignAdapter
from .tmvec import TMVecAdapter


ADAPTERS = {
    "dalilite": DaliLiteAdapter,
    "foldseek": FoldseekAdapter,
    "sgseek": SGSeekAdapter,
    "gtalign_original": GTalignOriginalAdapter,
    "plmsearch": PLMSearchAdapter,
    "reseek": ReseekAdapter,
    "ssalign": SSAlignAdapter,
    "tmalign": TMalignAdapter,
    "tmvec": TMVecAdapter,
}


# The row name is a directory name too (results/<run>/raw/<row>), so it must fit a filesystem's 255 bytes with the
# dataset and case levels beside it
ROW_NAME_LIMIT = 200


def fit_row_name(name: str) -> str:
    if len(name.encode()) <= ROW_NAME_LIMIT:
        return name
    digest = hashlib.sha1(name.encode()).hexdigest()[:8]
    return f"{name[:120]}-{digest}-{name[-(ROW_NAME_LIMIT - 130):]}"


def make_adapter(name: str, config: Mapping[str, Any], root: Path) -> Adapter:
    adapter_name = str(config["adapter"])
    try:
        adapter_type = ADAPTERS[adapter_name]
    except KeyError as error:
        raise ValueError(f"unknown adapter type: {adapter_name}") from error
    adapter = adapter_type(name, config, root)
    adapter.name = fit_row_name(adapter.name)
    return adapter


__all__ = [
    "Adapter", "FoldseekAdapter", "NoAlignmentError", "PairCase",
    "SearchBatch", "SGSeekAdapter",
    "UnsupportedInputError", "alignment_rows", "fit_row_name", "make_adapter", "structure_id",
]
