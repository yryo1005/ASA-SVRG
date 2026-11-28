"""
前処理済みのテンソル（`datasets/*/cache`）からミニバッチを取り出すデータローダー．

前処理は決定論的なので，1回だけ適用した結果をキャッシュして使う．ミニバッチの順序は，長さ $ N $ の添字に対する
`DataLoader(shuffle=True, generator=torch.Generator().manual_seed(seed))` で決める．
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class IndexDataset(Dataset):
    """
    概要: 添字 $ 0, \\dots, N-1 $ をそのまま返す `Dataset`．`DataLoader` の添字の生成（シャッフル）
        だけを利用するために用いる．
    """

    def __init__(self, length: int):
        """
        概要: 添字の `Dataset` を初期化する．
        引数: length (int)．データ数 $ N $．
        戻り値: なし
        """
        self.length = length

    def __len__(self) -> int:
        """
        概要: データ数を返す．
        引数: なし
        戻り値: length (int)．
        """
        return self.length

    def __getitem__(self, index: int) -> int:
        """
        概要: 添字をそのまま返す．
        引数: index (int)．
        戻り値: index (int)．
        """
        return index


class CachedTensorLoader:
    """
    概要: キャッシュされた入力・教師信号からミニバッチを取り出すローダー．`len(loader)` は
        ミニバッチ数，`len(loader.dataset)` はデータ数を返し，`torch.utils.data.DataLoader`
        と同じ使い方ができる．
    """

    def __init__(self, inputs, targets: torch.Tensor, batch_size: int, shuffle: bool,
                 generator: torch.Generator = None, device: torch.device = None):
        """
        概要: ローダーを初期化する．
        引数:
            inputs (torch.Tensor または numpy.ndarray)，形状 (N, ...)．前処理済みの入力．
                `numpy.memmap` を渡した場合は，ミニバッチごとに必要な行だけを読み出す．
            targets (torch.Tensor)，形状 (N,)．教師信号．
            batch_size (int)．ミニバッチサイズ．
            shuffle (bool)．エポックごとにデータの順序をシャッフルするか．
            generator (torch.Generator) = None．シャッフルに用いる乱数生成器．
            device (torch.device) = None．ミニバッチを転送するデバイス．`None` の場合は転送しない．
        戻り値: なし
        """
        self.inputs = inputs
        self.targets = targets
        self.device = device
        self.dataset = IndexDataset(len(targets))
        self.index_loader = DataLoader(
            self.dataset, batch_size=batch_size, shuffle=shuffle, generator=generator
        )

    def __len__(self) -> int:
        """
        概要: 1エポックあたりのミニバッチ数 $ K $ を返す．
        引数: なし
        戻り値: num_batches (int)．
        """
        return len(self.index_loader)

    def _gather_inputs(self, indices: torch.Tensor) -> torch.Tensor:
        """
        概要: 指定した添字の入力を取り出す．
        引数: indices (torch.Tensor)，形状 (B,)，dtype long．
        戻り値: inputs (torch.Tensor)，形状 (B, ...)．
        """
        if isinstance(self.inputs, np.ndarray):
            return torch.from_numpy(np.ascontiguousarray(self.inputs[indices.numpy()]))
        return self.inputs[indices.to(self.inputs.device)]

    def __iter__(self):
        """
        概要: 1エポック分のミニバッチを順に返す．
        引数: なし
        戻り値: (inputs, targets) の組を返すイテレータ．inputs の形状は (B, ...)，targets の形状は (B,)．
        """
        for indices in self.index_loader:
            inputs = self._gather_inputs(indices)
            targets = self.targets[indices.to(self.targets.device)]
            if self.device is not None:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
            yield inputs, targets
