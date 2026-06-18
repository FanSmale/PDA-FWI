import os

import numpy as np
import torch
from torch.utils.data import Dataset


class PairedSeismicDataset(Dataset):
    """Source-domain paired dataset: reads seismic and vmodel .npy files."""

    def __init__(self, root: str, mmap: bool = False):
        seismic_dir = os.path.join(root, "seismic")
        vmodel_dir = os.path.join(root, "vmodel")
        self.seismic_files = sorted(
            [os.path.join(seismic_dir, f) for f in os.listdir(seismic_dir) if f.endswith(".npy")]
        )
        self.vmodel_files = sorted(
            [os.path.join(vmodel_dir, f) for f in os.listdir(vmodel_dir) if f.endswith(".npy")]
        )
        assert len(self.seismic_files) == len(self.vmodel_files), (
            f"Mismatched seismic ({len(self.seismic_files)}) and vmodel ({len(self.vmodel_files)}) file counts"
        )
        self.mmap = mmap
        self._index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        index = []
        for file_idx, seismic_file in enumerate(self.seismic_files):
            seismic = np.load(seismic_file, mmap_mode="r" if self.mmap else None)
            for sample_idx in range(seismic.shape[0]):
                index.append((file_idx, sample_idx))
        return index

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        file_idx, sample_idx = self._index[idx]
        mmap_mode = "r" if self.mmap else None
        seismic = np.load(self.seismic_files[file_idx], mmap_mode=mmap_mode)[sample_idx]
        vmodel = np.load(self.vmodel_files[file_idx], mmap_mode=mmap_mode)[sample_idx]
        return torch.from_numpy(seismic.copy()).float(), torch.from_numpy(vmodel.copy()).float()


class SeismicOnlyDataset(Dataset):
    """Target-domain seismic-only dataset: reads seismic .npy files."""

    def __init__(self, root: str, mmap: bool = False):
        seismic_dir = os.path.join(root, "seismic")
        self.seismic_files = sorted(
            [os.path.join(seismic_dir, f) for f in os.listdir(seismic_dir) if f.endswith(".npy")]
        )
        self.mmap = mmap
        self._index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        index = []
        for file_idx, seismic_file in enumerate(self.seismic_files):
            seismic = np.load(seismic_file, mmap_mode="r" if self.mmap else None)
            for sample_idx in range(seismic.shape[0]):
                index.append((file_idx, sample_idx))
        return index

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        file_idx, sample_idx = self._index[idx]
        mmap_mode = "r" if self.mmap else None
        seismic = np.load(self.seismic_files[file_idx], mmap_mode=mmap_mode)[sample_idx]
        return torch.from_numpy(seismic.copy()).float()


class CacheBatchDataset(Dataset):
    """Dataset reading from PDA intermediate-domain cache (batch .npy files)."""

    def __init__(self, cache_dir: str, mmap: bool = False):
        seismic_dir = os.path.join(cache_dir, "seismic")
        vmodel_dir = os.path.join(cache_dir, "vmodel")
        self.seismic_files = sorted(
            [os.path.join(seismic_dir, f) for f in os.listdir(seismic_dir) if f.endswith(".npy")]
        )
        self.vmodel_files = sorted(
            [os.path.join(vmodel_dir, f) for f in os.listdir(vmodel_dir) if f.endswith(".npy")]
        )
        assert len(self.seismic_files) == len(self.vmodel_files)
        self.mmap = mmap
        self._index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        index = []
        for file_idx, seismic_file in enumerate(self.seismic_files):
            seismic = np.load(seismic_file, mmap_mode="r" if self.mmap else None)
            for sample_idx in range(seismic.shape[0]):
                index.append((file_idx, sample_idx))
        return index

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx):
        file_idx, sample_idx = self._index[idx]
        mmap_mode = "r" if self.mmap else None
        seismic = np.load(self.seismic_files[file_idx], mmap_mode=mmap_mode)[sample_idx]
        vmodel = np.load(self.vmodel_files[file_idx], mmap_mode=mmap_mode)[sample_idx]
        return torch.from_numpy(seismic.copy()).float(), torch.from_numpy(vmodel.copy()).float()
