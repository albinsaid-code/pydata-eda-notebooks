"""Toolkit visualisasi: tema konsisten dan helper plot yang dipakai lintas notebook.

Semua helper mengembalikan objek figure/axes matplotlib agar tetap bisa dikustomisasi
pemanggilnya. Grafik final disimpan lewat save_fig() ke reports/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# --- Konfigurasi global -------------------------------------------------------

FIGURES_DIR = Path("../reports/figures")

PALETTES = {
    "categorical": "tab10",
    "diverging": "vlag_r",
    "sequential": "viridis",
    # Aksen tunggal untuk highlight: seluruh elemen abu, satu kategori berwarna.
    "highlight": "#d55e00",
    "muted": "#8c8c8c",
}

TEXT_KW = {"ha": "center", "fontsize": 9, "color": "#333333"}


def set_theme() -> None:
    """Terapkan tema editorial yang konsisten untuk seluruh notebook."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
        }
    )


def save_fig(fig: plt.Figure, filename: str) -> Path:
    """Simpan grafik ke reports/figures dengan DPI siap README."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURES_DIR / filename
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Tersimpan: {out}")
    return out


# --- Helper anotasi -----------------------------------------------------------


def annotate_bars(ax: plt.Axes, fmt: str = "{:.0f}", dy: float = 0.0) -> None:
    """Tulis nilai di atas tiap bar pada countplot/barplot vertikal."""
    for patch in ax.patches:
        value = patch.get_height()
        if np.isnan(value):
            continue
        ax.annotate(
            fmt.format(value),
            (patch.get_x() + patch.get_width() / 2, value + dy),
            **TEXT_KW,
        )


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# --- Plot audit ---------------------------------------------------------------


def plot_missing_matrix(df: pd.DataFrame, ax: plt.Axes | None = None):
    """Peta pola nilai hilang per baris (putih = ada nilai, hitam = hilang).

    Pengganti ringan missingno.matrix tanpa dependensi tambahan.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, max(2, df.shape[1] * 0.45)))
    ax.imshow(df.isna().to_numpy().T, aspect="auto", cmap="gray", interpolation="none")
    ax.set_yticks(range(df.shape[1]))
    ax.set_yticklabels(df.columns, fontsize=8)
    ax.set_xlabel("indeks baris")
    ax.set_title("Pola nilai hilang (hitam = hilang)")
    return ax


def plot_numeric_grid(df: pd.DataFrame, cols: list[str] | None = None):
    """Grid hist + boxplot untuk tiap kolom numerik: bentuk distribusi dan outlier."""
    cols = cols or df.select_dtypes("number").columns.tolist()
    if not cols:
        return None
    fig, axes = plt.subplots(2, len(cols), figsize=(3.6 * len(cols), 6), squeeze=False)
    for j, col in enumerate(cols):
        data = df[col].dropna()
        sns.histplot(data, kde=True, ax=axes[0][j], color="#4c72b0")
        axes[0][j].set_title(col)
        sns.boxplot(x=data, ax=axes[1][j], color="#c44e52", width=0.4)
        axes[1][j].set_xlabel("")
    fig.tight_layout()
    return fig


def plot_categorical_grid(df: pd.DataFrame, cols: list[str] | None = None, top: int = 12):
    """Grid bar horizontal frekuensi untuk kolom kategorikal."""
    cols = cols or df.select_dtypes(exclude="number").columns.tolist()
    if not cols:
        return None
    fig, axes = plt.subplots(
        1, len(cols), figsize=(4.2 * len(cols), 4), squeeze=False
    )
    for j, col in enumerate(cols):
        counts = df[col].value_counts().head(top)
        sns.barplot(x=counts.values, y=counts.index, ax=axes[0][j], color="#4c72b0")
        axes[0][j].set_title(col)
        axes[0][j].set_xlabel("frekuensi")
        axes[0][j].set_ylabel("")
    fig.tight_layout()
    return fig


def correlation_heatmap(
    df: pd.DataFrame,
    method: str = "spearman",
    cols: list[str] | None = None,
    ax: plt.Axes | None = None,
    cmap: str | None = None,
):
    """Heatmap korelasi segitiga bawah untuk kolom numerik."""
    data = df[cols] if cols else df.select_dtypes("number")
    corr = data.corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    if ax is None:
        size = max(6, corr.shape[0])
        _, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap=cmap or sns.diverging_palette(220, 20, as_cmap=True),
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title(f"Korelasi {method.capitalize()} antar kolom numerik")
    return ax


def cramers_heatmap(matrix: pd.DataFrame, ax: plt.Axes | None = None):
    """Heatmap matriks asosiasi Cramér's V hasil utils.cramers_v_matrix()."""
    if ax is None:
        _, ax = plt.subplots(figsize=(1.2 * matrix.shape[0], 1.0 * matrix.shape[0]))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Asosiasi kategorikal (Cramér's V)")
    return ax


# --- Plot siap pakai untuk storytelling ---------------------------------------


def plot_share_by_category(
    df: pd.DataFrame,
    feature: str,
    target: str,
    positive: str | int | float = 1,
    ax: plt.Axes | None = None,
    annotate: bool = True,
):
    """Bar horizontal proporsi kategori pada `target` bernilai `positive`.

    Contoh: proporsi penumpang selamat menurut kelas. Urutan bar menurun
    sehingga pembaca langsung melihat kelompok teratas.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    share = (
        df.assign(_pos=(df[target] == positive).astype(float))
        .groupby(feature, dropna=True)["_pos"]
        .mean()
        .sort_values()
    )
    colors = [PALETTES["muted"]] * len(share)
    colors[-1] = PALETTES["highlight"]
    bars = ax.barh(share.index.astype(str), share.values, color=colors)
    ax.set_xlim(0, max(0.15, share.max() * 1.25))
    ax.set_xlabel(f"Proporsi {target} = {positive}")
    ax.set_title(f"Proporsi {target}={positive} menurut {feature}")
    if annotate:
        for bar, val in zip(bars, share.values):
            ax.text(val + share.max() * 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}", va="center", fontsize=9)
    despine(ax)
    return ax
