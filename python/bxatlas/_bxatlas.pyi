# Type stub for the compiled `_bxatlas` extension. Mirrors src/lib.rs.

from pathlib import Path
from typing import Any

import numpy as np

__version__: str

Parts = tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]

class Experiment:
    def __init__(self, url: str) -> None: ...
    @property
    def n_cells(self) -> int: ...
    @property
    def n_genes(self) -> int: ...
    def manifest_json(self) -> str: ...
    def read_table(self, name: str) -> bytes: ...
    def io_stats(self) -> tuple[int, int]: ...
    def read_cells(self, cells: np.ndarray) -> Parts: ...

class Atlas:
    def __init__(
        self,
        urls: list[str],
        n_cells: list[int],
        gene_maps: list[np.ndarray],
        n_genes: int,
        target_size: float,
    ) -> None: ...
    def read_cells(self, cells: np.ndarray) -> Parts: ...
    def read_genes(self, genes: np.ndarray, cells: np.ndarray | None) -> Parts: ...
    def materialise(
        self, cells: np.ndarray, out_dir: Path, gene_file_mem_bytes: int | None
    ) -> np.ndarray: ...
    def mann_whitney(
        self,
        grp_1: np.ndarray,
        grp_2: np.ndarray,
        min_proportion: float,
        alternative: str,
    ) -> dict[str, np.ndarray]: ...
    def aucell(
        self,
        gene_sets: list[np.ndarray],
        cells: np.ndarray,
        auc_type: str,
        max_rank: int | None,
    ) -> np.ndarray: ...
    def hvg(
        self, cells: np.ndarray, loess_span: float, clip_max: float | None
    ) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]: ...
    def pseudobulk(self, groups: list[np.ndarray], kind: str) -> Parts: ...

def h5ad_to_store(h5ad: Path, dst: Path, raw_slot: str) -> None: ...
def auto_cell_order(src: Path, n_clusters: int | None, seed: int) -> np.ndarray: ...
def ingest_store(
    src: Path,
    out_dir: Path,
    cells_per_shard: int,
    cell_order: np.ndarray | None,
    gene_order: np.ndarray | None,
) -> str: ...
def store_dims(src: Path) -> tuple[int, int]: ...
def read_h5ad_frame(
    h5ad: Path, group: str
) -> tuple[tuple[str, Any] | None, list[tuple[str, tuple[str, Any]]], list[str]]: ...
