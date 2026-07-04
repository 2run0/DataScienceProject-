"""Yol yönetimi ve ortak yardımcı fonksiyonlar."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

# Proje kök dizini: src/ bir üst klasör
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PathLike = Union[str, Path]


def setup_logging(level: int = logging.INFO) -> None:
    """Konsol çıktısı için standart log formatını yapılandırır.

    Parameters
    ----------
    level : int
        ``logging`` modülü seviye sabiti (varsayılan: ``logging.INFO``).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def get_data_path(*parts: str) -> Path:
    """``data/`` altındaki dosya yolunu döndürür.

    Parameters
    ----------
    *parts : str
        ``data/`` sonrası alt yol parçaları.

    Returns
    -------
    Path
        Birleştirilmiş mutlak dosya yolu.
    """
    return PROJECT_ROOT / "data" / Path(*parts)


def get_output_path(*parts: str) -> Path:
    """Çıktı dosyaları için ``outputs/`` altındaki yolu döndürür.

    Parameters
    ----------
    *parts : str
        ``outputs/`` sonrası alt yol parçaları.

    Returns
    -------
    Path
        Birleştirilmiş mutlak dosya yolu.
    """
    path = PROJECT_ROOT / "outputs" / Path(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_mode(series: pd.Series) -> float | str | np.floating:
    """Bir serinin modunu (en sık değer) güvenli şekilde döndürür.

    Parameters
    ----------
    series : pd.Series
        Modu hesaplanacak veri serisi.

    Returns
    -------
    float | str | np.floating
        Mod değeri; seri boşsa ``np.nan``.
    """
    modes = pd.Series.mode(series)
    if modes.empty:
        return np.nan
    return modes.iloc[0]


def ensure_directory(path: PathLike) -> Path:
    """Dizinin var olduğundan emin olur, yoksa oluşturur.

    Parameters
    ----------
    path : str | Path
        Hedef dizin yolu.

    Returns
    -------
    Path
        Oluşturulmuş veya mevcut dizin yolu.
    """
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved
