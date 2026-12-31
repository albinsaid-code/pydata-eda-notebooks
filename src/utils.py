"""Toolkit EDA: audit kualitas data, ringkasan statistik, dan uji asosiasi.

Dipakai bersama oleh semua notebook di notebooks/. Modul visualisasi ada di src/viz.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = [
    "section",
    "overview",
    "missing_table",
    "data_quality_report",
    "numeric_summary",
    "outlier_counts_iqr",
    "constant_columns",
    "cardinality_table",
    "cramers_v",
    "cramers_v_matrix",
    "chi2_summary",
    "anova_summary",
    "ttest_summary",
]


def section(title: str) -> None:
    """Cetak header bagian agar output notebook mudah dipindai."""
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def overview(df: pd.DataFrame, name: str = "dataset") -> None:
    """Ringkasan struktur DataFrame."""
    print(f"=== {name} ===")
    print(f"Jumlah baris   : {df.shape[0]}")
    print(f"Jumlah kolom   : {df.shape[1]}")
    print(f"Baris duplikat : {df.duplicated().sum()}")
    print("\nTipe kolom:")
    print(df.dtypes.value_counts().to_string())


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Jumlah dan persentase nilai hilang per kolom, diurutkan menurun."""
    table = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        }
    )
    return table[table["missing_count"] > 0].sort_values(
        "missing_count", ascending=False
    )


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Audit otomatis beberapa masalah kualitas data yang lazim.

    Baris = pemeriksaan, kolom = temuan. Berguna sebagai gerbang pertama EDA
    sebelum analisis substantif dijalankan.
    """
    dup_rows = int(df.duplicated().sum())
    report = pd.DataFrame(
        {
            "pemeriksaan": [
                "baris duplikat",
                "kolom konstan (satu nilai)",
                "kolom seluruhnya hilang",
                "kolom numerik",
                "kolom kategorikal",
                "kolom missing > 30%",
            ],
            "jumlah": [
                dup_rows,
                len(constant_columns(df)),
                int((df.isna().all(axis=0)).sum()),
                len(df.select_dtypes("number").columns),
                len(df.select_dtypes(exclude="number").columns),
                int((df.isna().mean() > 0.30).sum()),
            ],
            "detail": [
                "index duplikat tetap dipertahankan bila memang observasi sah",
                ", ".join(constant_columns(df)) or "-",
                ", ".join(df.columns[df.isna().all(axis=0)]) or "-",
                ", ".join(df.select_dtypes("number").columns),
                ", ".join(df.select_dtypes(exclude="number").columns),
                ", ".join(df.columns[df.isna().mean() > 0.30]) or "-",
            ],
        }
    )
    return report


def numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Tabel statistik lengkap untuk semua kolom numerik.

    Menambahkan kemiringan (skew), kurtosis, dan jumlah outlier IQR
    yang tidak tersedia di df.describe().
    """
    num = df.select_dtypes("number")
    if num.empty:
        return pd.DataFrame()

    summary = pd.DataFrame(
        {
            "dtype": num.dtypes.astype(str),
            "n": num.notna().sum(),
            "missing_pct": (num.isna().mean() * 100).round(2),
            "mean": num.mean().round(2),
            "std": num.std().round(2),
            "min": num.min().round(2),
            "q1": num.quantile(0.25).round(2),
            "median": num.median().round(2),
            "q3": num.quantile(0.75).round(2),
            "max": num.max().round(2),
            "skew": num.skew().round(2),
            "kurtosis": num.kurtosis().round(2),
        }
    )
    summary["outlier_iqr"] = outlier_counts_iqr(df)
    return summary


def outlier_counts_iqr(df: pd.DataFrame, cols: list[str] | None = None) -> pd.Series:
    """Jumlah outlier per kolom numerik memakai aturan pagar IQR (1.5x)."""
    num = df[cols] if cols else df.select_dtypes("number")
    q1 = num.quantile(0.25)
    q3 = num.quantile(0.75)
    iqr = q3 - q1
    mask = (num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)
    return mask.sum().astype(int)


def constant_columns(df: pd.DataFrame) -> list[str]:
    """Kolom yang hanya memuat satu nilai unik (tidak informatif)."""
    nunique = df.nunique(dropna=False)
    return nunique[nunique <= 1].index.tolist()


def cardinality_table(df: pd.DataFrame, threshold: int = 20) -> pd.DataFrame:
    """Jumlah nilai unik tiap kolom kategorikal, tandai yang ber-kardinalitas tinggi."""
    cat = df.select_dtypes(exclude="number")
    if cat.empty:
        return pd.DataFrame()
    table = pd.DataFrame(
        {
            "n_unique": cat.nunique(dropna=True),
            "most_common": cat.mode(dropna=True).iloc[0].astype(str),
        }
    )
    table["status"] = np.where(table["n_unique"] > threshold, "kardinalitas tinggi", "aman")
    return table.sort_values("n_unique", ascending=False)


# --- Asosiasi antar variabel -------------------------------------------------


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Ukuran asosiasi kategorikal Cramér's V (0 = tak ada, mendekati 1 = kuat).

    Di-bias-corrected agar tidak terlalu optimis pada tabel dengan sel kecil.
    """
    confusion = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(confusion)[0]
    n = confusion.to_numpy().sum()
    r, k = confusion.shape
    if n == 0 or min(r - 1, k - 1) == 0:
        return np.nan
    phi2 = chi2 / n
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min((kcorr - 1), (rcorr - 1))
    if denom == 0:
        return np.nan
    return float(np.sqrt(phi2corr / denom))


def cramers_v_matrix(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Matriks Cramér's V antar kolom kategorikal."""
    cat_cols = cols or df.select_dtypes(exclude="number").columns.tolist()
    mat = pd.DataFrame(np.nan, index=cat_cols, columns=cat_cols)
    for i, ci in enumerate(cat_cols):
        for cj in cat_cols[i:]:
            val = (
                1.0
                if ci == cj
                else cramers_v(df[ci].dropna().reset_index(drop=True),
                               df[cj].dropna().reset_index(drop=True))
            )
            mat.loc[ci, cj] = mat.loc[cj, ci] = round(val, 3)
    return mat


def chi2_summary(df: pd.DataFrame, feature: str, target: str) -> pd.Series:
    """Uji chi-square + Cramér's V antara satu fitur kategorikal dan target."""
    table = pd.crosstab(df[feature], df[target])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return pd.Series(
        {
            "feature": feature,
            "chi2": round(chi2, 2),
            "p_value": f"{p:.2e}",
            "dof": dof,
            "cramers_v": round(cramers_v(df[feature], df[target]), 3),
            "significant_5pct": p < 0.05,
        }
    )


def anova_summary(df: pd.DataFrame, numeric: str, group: str) -> pd.Series:
    """ANOVA satu arah: apakah rata-rata `numeric` berbeda antar level `group`."""
    samples = [g.dropna().to_numpy() for _, g in df.groupby(group)[numeric]
               if len(g.dropna()) >= 2]
    samples = [s for s in samples if s.size >= 2]
    fstat, p = stats.f_oneway(*samples)
    return pd.Series(
        {
            "numeric": numeric,
            "group": group,
            "F": round(fstat, 2),
            "p_value": f"{p:.2e}",
            "significant_5pct": p < 0.05,
        }
    )


def ttest_summary(df: pd.DataFrame, numeric: str, group: str) -> pd.Series:
    """Uji-t Welch antar dua level pertama kolom `group`."""
    levels = sorted(df[group].dropna().unique(), key=str)
    a = df.loc[df[group] == levels[0], numeric].dropna()
    b = df.loc[df[group] == levels[1], numeric].dropna()
    tstat, p = stats.ttest_ind(a, b, equal_var=False)
    return pd.Series(
        {
            "numeric": numeric,
            "group": f"{levels[0]} vs {levels[1]}",
            "t": round(tstat, 2),
            "p_value": f"{p:.2e}",
            "mean_1": round(a.mean(), 2),
            "mean_2": round(b.mean(), 2),
            "significant_5pct": p < 0.05,
        }
    )


# Kompatibilitas dengan notebook versi awal proyek.
def save_best_fig(fig, filename: str):  # pragma: no cover - delegasi
    from viz import save_fig

    return save_fig(fig, filename)
