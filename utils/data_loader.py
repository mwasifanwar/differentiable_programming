# utils/data_loader.py
import numpy as np
from typing import Tuple, List, Iterator, Optional
from ..core.tensor import Tensor

class Dataset:
    def __init__(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx], None

class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int = 32, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(dataset))
        self.current_idx = 0

        if self.shuffle:
            np.random.shuffle(self.indices)

    def __iter__(self) -> Iterator[Tuple[Tensor, Optional[Tensor]]]:
        self.current_idx = 0
        if self.shuffle:
            np.random.shuffle(self.indices)
        return self

    def __next__(self) -> Tuple[Tensor, Optional[Tensor]]:
        if self.current_idx >= len(self.dataset):
            raise StopIteration

        end_idx = min(self.current_idx + self.batch_size, len(self.dataset))
        batch_indices = self.indices[self.current_idx:end_idx]
        
        batch_X = self.dataset.X[batch_indices]
        batch_X_tensor = Tensor(batch_X)
        
        if self.dataset.y is not None:
            batch_y = self.dataset.y[batch_indices]
            batch_y_tensor = Tensor(batch_y)
        else:
            batch_y_tensor = None

        self.current_idx = end_idx
        
        return batch_X_tensor, batch_y_tensor

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size