r"""
横軸 $ \#\mathrm{grad}/N $（学習データ数 $ N $ で割った確率的勾配の計算回数）を，ログの `oracle_calls` から求めるモジュール．

全勾配を用いる SVRG 系の手法のログの `oracle_calls` は，外側ループ $ s $ の評価点で $ (1 + 3s)N $ である（次の外側ループで
使う全勾配を，評価点を記録する前に計算するため）．論文では，スナップショットの全勾配をそれを使う外側ループで数えるので，
SVRG 系の評価点は $ 3s $ とする．SGD（$ s $）と NFG-SVRG・ASA-SVRG（$ 2s $）はログの値のままである．
"""

import numpy as np


def is_full_gradient_log(x: np.ndarray) -> bool:
    """
    概要: `oracle_calls / N` の列が，全勾配を用いる SVRG 系の手法のログ（$ (1 + 3s) $）かを判定する．
        外側ループ1の評価点が4であることで判定する（SGD は1，NFG-SVRG・ASA-SVRG は2）．
    引数: x (numpy.ndarray)，形状 (T,)．`oracle_calls / N`．
    戻り値: bool．
    """
    return x.size >= 2 and bool(np.isclose(x[0], 0.0)) and bool(np.isclose(x[1], 4.0))


def grad_per_n(oracle_calls, n_train: float) -> np.ndarray:
    """
    概要: ログの `oracle_calls` から，論文の横軸 $ \\#\\mathrm{grad}/N $ を求める．SVRG 系の手法は，評価点を
        $ (1 + 3s) $ から $ 3s $ に換算する（学習前の評価点 $ s = 0 $ は0のまま）．
    引数: oracle_calls (array-like)，形状 (T,)．n_train (float)．学習データ数 $ N $．
    戻り値: x (numpy.ndarray)，形状 (T,)．
    """
    x = np.asarray(oracle_calls, dtype=np.float64) / float(n_train)
    if not is_full_gradient_log(x):
        return x
    x = x.copy()
    x[1:] -= 1.0
    expected = 3.0 * np.arange(x.size)
    if not np.allclose(x, expected):
        raise ValueError("SVRG 系のログの oracle_calls が (1 + 3s)N になっていません")
    return x
