"""
論文に置く図の寸法と字の大きさをまとめたモジュール．`use_paper()` を呼ぶと，論文と同じ寸法で描く．
"""

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

TEXT_WIDTH_IN = 455.24 / 72.27  # nolta.cls の \textwidth（pt）をインチにした値
PAPER_HEIGHT_IN = 1.9  # 論文に置く図の高さ（凡例を含む）．
LEGEND_ROW_IN = 0.24            # 凡例の1段の高さの目安（インチ）
_STATE = {"paper": False}


def use_paper() -> None:
    """
    概要: 論文用の寸法と字の大きさに切り替え，matplotlib の既定の字の大きさを設定する．
    引数: なし．
    戻り値: なし．
    """
    _STATE["paper"] = True
    matplotlib.rcParams.update({
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8.0,
        "axes.titlesize": 8.5,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "axes.labelpad": 2.0,
    })


def is_paper() -> bool:
    """
    概要: 論文用の設定かどうかを返す．
    引数: なし．
    戻り値: paper (bool)．
    """
    return _STATE["paper"]


def figsize(legacy: tuple) -> tuple:
    """
    概要: 図の寸法を返す．論文用なら（本文の幅, PAPER_HEIGHT_IN），そうでなければ従来の寸法．
    引数: legacy (tuple of float)．従来の (幅, 高さ)．
    戻り値: size (tuple of float)．
    """
    return (TEXT_WIDTH_IN, PAPER_HEIGHT_IN) if is_paper() else legacy


def line_width(width: float) -> float:
    """
    概要: 線の太さを返す．論文用では図が縮小されなくなるので，従来の太さの 0.6 倍にする．
    引数: width (float)．従来の太さ．
    戻り値: width (float)．
    """
    return width * 0.6 if is_paper() else width


def title_size() -> float:
    """
    概要: パネルのタイトル（(A) など）の字の大きさを返す．
    引数: なし．
    戻り値: size (float)．pt．
    """
    return 8.5 if is_paper() else 10


def legend(fig, handles: list, legacy_kwargs: dict, legacy_top: float) -> None:
    """
    概要: 図の上に共有の凡例を置き，凡例の分だけ上を空けて tight_layout する．
        論文用では凡例を1段（全ての項目を横に並べる）にし，上の空きを凡例の高さ（インチ）から決める．
    引数: fig (Figure)．handles (list of Line2D)．legacy_kwargs (dict)．従来の fig.legend の引数（ncol など）．
        legacy_top (float)．従来の tight_layout の rect の上端．
    戻り値: なし．
    """
    if not is_paper():
        fig.legend(handles=handles, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.0), **legacy_kwargs)
        fig.tight_layout(rect=(0, 0, 1, legacy_top))
        return
    thin_x_ticks(fig)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=2.0, columnspacing=1.0, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - LEGEND_ROW_IN / PAPER_HEIGHT_IN), pad=0.3, w_pad=0.8)


def thin_x_ticks(fig, max_ticks: int = 9) -> None:
    """
    概要: 横軸の目盛りが max_ticks を超えるパネルは，目盛りを減らして数字が重ならないようにする（論文用）．
    引数: fig (Figure)．max_ticks (int)．
    戻り値: なし．
    """
    for ax in fig.axes:
        locator = ax.xaxis.get_major_locator()
        lo, hi = ax.get_xlim()
        ticks = [t for t in locator() if lo <= t <= hi]
        if not isinstance(locator, MaxNLocator) or not ticks:
            continue
        # 3桁以上の数字は幅が広いので，目盛りを5つ程度にする
        if max(abs(t) for t in ticks) >= 100 and len(ticks) > 6:
            locator.set_params(nbins=5)
        elif len(ticks) > max_ticks:
            locator.set_params(nbins=6)


def sampling_handles(methods: list) -> list:
    """
    概要: 手法の色（実線）と，線種（実線：random reshuffling，破線：uniform sampling）を分けた凡例の項目を作る．
        論文用の図で，手法 × サンプリングの8項目の凡例を1段に収めるために使う．
    引数: methods (list of tuple)．(名前, 色, 太さ) の並び．
    戻り値: handles (list of Line2D)．
    """
    handles = [Line2D([], [], color=c, lw=line_width(w), ls="-", label=n) for n, c, w in methods]
    handles.append(Line2D([], [], color="0.3", lw=line_width(1.5), ls="-", label="random reshuffling"))
    handles.append(Line2D([], [], color="0.3", lw=line_width(1.5), ls="--", label="uniform sampling"))
    return handles
