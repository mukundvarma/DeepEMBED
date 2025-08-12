# datasets.py
import pyarrow.parquet as pq
import numpy as np
import torch
from torch.utils.data import IterableDataset

class ParquetMatrixIterableDataset(IterableDataset):
    """
    Streams rows from Parquet as mini-batches (NumPy float32), optionally with metadata.
    Assumptions:
      - Taxa and metadata Parquets are pre-aligned (same row order & length), already normalized.
      - Optional 'index' column can be dropped by name (if present).
    """
    def __init__(self,
                 taxa_parquet: str,
                 batch_size: int = 64,
                 taxa_drop_cols: list[str] | None = None,
                 meta_parquet: str | None = None,
                 meta_drop_cols: list[str] | None = None):
        super().__init__()
        self.taxa_parquet = taxa_parquet
        self.meta_parquet = meta_parquet
        self.batch_size = int(batch_size)
        self.taxa_drop_cols = set(taxa_drop_cols or [])
        self.meta_drop_cols = set(meta_drop_cols or [])

    def _iter_batches(self, path: str, drop_cols: set[str]):
        pf = pq.ParquetFile(path)
        # iter_batches yields pyarrow.RecordBatch
        for rb in pf.iter_batches(batch_size=self.batch_size):
            df = rb.to_pandas()  # converts just this batch
            for c in drop_cols:
                if c in df.columns:
                    df = df.drop(columns=[c])
            yield df.to_numpy(dtype=np.float32)

    def __iter__(self):
        taxa_iter = self._iter_batches(self.taxa_parquet, self.taxa_drop_cols)
        if self.meta_parquet is None:
            for xb in taxa_iter:
                yield xb
        else:
            meta_iter = self._iter_batches(self.meta_parquet, self.meta_drop_cols)
            for xb, mb in zip(taxa_iter, meta_iter):
                if xb.shape[0] != mb.shape[0]:
                    raise RuntimeError("Batch size mismatch between taxa and metadata Parquets.")
                yield xb, mb
