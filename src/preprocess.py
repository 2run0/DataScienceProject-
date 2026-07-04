"""Veri yükleme, temizleme, özellik mühendisliği ve kodlama işlemleri."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.utils import ensure_directory, get_data_path, get_mode

logger = logging.getLogger(__name__)

EXPENSE_COLUMNS = [
    "RoomService",
    "FoodCourt",
    "ShoppingMall",
    "Spa",
    "VRDeck",
]
BOOLEAN_COLUMNS = ["CryoSleep", "VIP", "Transported"]
CATEGORICAL_COLUMNS = ["HomePlanet", "Destination", "Deck", "Side"]
COLUMNS_TO_DROP = [
    "Name",
    "FirstName",
    "Surname",
    "Cabin",
    "PassengerId",
    *EXPENSE_COLUMNS,
]

TEST_DEFAULTS = {
    "HomePlanet": "Earth",
    "Cabin": "F/0/S",
    "Destination": "TRAPPIST-1e",
}


@dataclass
class PreprocessResult:
    """Ön işleme sonucunda üretilen veri kümeleri.

    Attributes
    ----------
    X_train : pd.DataFrame
        Eğitim özellik matrisi.
    y_train : pd.Series
        Eğitim hedef değişkeni (0/1).
    X_test : pd.DataFrame
        Test özellik matrisi.
    test_ids : pd.Series
        Kaggle teslimi için yolcu kimlikleri.
    processed_train_path : Path | None
        Kaydedilen işlenmiş eğitim dosyası yolu.
    """

    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    test_ids: pd.Series
    processed_train_path: Optional[Path] = None


def load_raw_data(
    train_filename: str = "train.csv",
    test_filename: str = "test.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ham eğitim ve test veri setlerini yükler.

    Parameters
    ----------
    train_filename : str
        ``data/`` altındaki eğitim dosyası adı.
    test_filename : str
        ``data/`` altındaki test dosyası adı.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Eğitim ve test çerçeveleri.

    Raises
    ------
    FileNotFoundError
        Dosyalar bulunamazsa.
    """
    train_path = get_data_path(train_filename)
    test_path = get_data_path(test_filename)

    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Veri dosyası bulunamadı: {exc.filename}. "
            f"Lütfen {train_path} ve {test_path} dosyalarının mevcut olduğundan emin olun."
        ) from exc

    logger.info("Ham veri yüklendi: train=%s, test=%s", train_df.shape, test_df.shape)
    return train_df, test_df


def extract_name_features(df: pd.DataFrame) -> pd.DataFrame:
    """İsim, soyisim ve grup bilgilerini türetir.

    Parameters
    ----------
    df : pd.DataFrame
        ``Name`` ve ``PassengerId`` sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Yeni sütunlar eklenmiş çerçevenin kopyası.
    """
    result = df.copy()
    result[["FirstName", "Surname"]] = result["Name"].str.split(" ", expand=True)
    result["Group"] = result["PassengerId"].apply(lambda passenger_id: passenger_id.split("_")[0])
    return result


def add_total_expense(df: pd.DataFrame) -> pd.DataFrame:
    """Harcama sütunlarının toplamını ``Total_Expense`` olarak ekler.

    Parameters
    ----------
    df : pd.DataFrame
        Harcama sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        ``Total_Expense`` eklenmiş çerçevenin kopyası.
    """
    result = df.copy()
    result["Total_Expense"] = result[EXPENSE_COLUMNS].sum(axis=1)
    return result


def impute_home_planet(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    """``HomePlanet`` eksik değerlerini grup ve soyisim bilgisine göre doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        İşlenecek çerçeve.
    is_test : bool
        Test verisi için kalan boşluklara varsayılan değer uygulanır.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    group_planet = (
        result.dropna(subset=["HomePlanet"])
        .groupby("Group")["HomePlanet"]
        .first()
        .to_dict()
    )
    result["HomePlanet"] = result["HomePlanet"].fillna(result["Group"].map(group_planet))

    surname_planet = (
        result.dropna(subset=["HomePlanet"])
        .groupby("Surname")["HomePlanet"]
        .first()
        .to_dict()
    )
    result["HomePlanet"] = result["HomePlanet"].fillna(result["Surname"].map(surname_planet))

    if is_test:
        result["HomePlanet"] = result["HomePlanet"].fillna(TEST_DEFAULTS["HomePlanet"])

    return result


def impute_cryo_sleep(df: pd.DataFrame) -> pd.DataFrame:
    """``CryoSleep`` eksik değerlerini harcama ve kabin bilgisine göre doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        ``Total_Expense`` ve ``Cabin`` sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    result.loc[
        (result["CryoSleep"].isnull()) & (result["Total_Expense"] > 0),
        "CryoSleep",
    ] = False

    cabin_cryo_unique = (
        result.dropna(subset=["CryoSleep"])
        .groupby("Cabin")["CryoSleep"]
        .nunique()
    )
    pure_cabins = cabin_cryo_unique[cabin_cryo_unique == 1].index
    cabin_cryo_map = (
        result[result["Cabin"].isin(pure_cabins)]
        .groupby("Cabin")["CryoSleep"]
        .first()
        .to_dict()
    )
    result["CryoSleep"] = result["CryoSleep"].fillna(result["Cabin"].map(cabin_cryo_map))

    result.loc[
        (result["CryoSleep"].isnull()) & (result["Total_Expense"] == 0),
        "CryoSleep",
    ] = True
    result["CryoSleep"] = result["CryoSleep"].fillna(False)

    return result


def impute_cabin(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    """``Cabin`` eksik değerlerini soyisim moduna göre doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        İşlenecek çerçeve.
    is_test : bool
        Test verisi için kalan boşluklara varsayılan kabin uygulanır.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    surname_cabin_map = (
        result.dropna(subset=["Cabin"])
        .groupby("Surname")["Cabin"]
        .agg(get_mode)
        .to_dict()
    )
    result["Cabin"] = result["Cabin"].fillna(result["Surname"].map(surname_cabin_map))

    if is_test:
        result["Cabin"] = result["Cabin"].fillna(TEST_DEFAULTS["Cabin"])

    return result


def impute_destination(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    """``Destination`` eksik değerlerini soyisim moduna göre doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        İşlenecek çerçeve.
    is_test : bool
        Test verisi için kalan boşluklara varsayılan destinasyon uygulanır.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    surname_dest_map = (
        result.dropna(subset=["Destination"])
        .groupby("Surname")["Destination"]
        .agg(get_mode)
        .to_dict()
    )
    result["Destination"] = result["Destination"].fillna(result["Surname"].map(surname_dest_map))

    if is_test:
        result["Destination"] = result["Destination"].fillna(TEST_DEFAULTS["Destination"])

    return result


def impute_age(df: pd.DataFrame) -> pd.DataFrame:
    """``Age`` eksik değerlerini gezegen medyanı ve genel medyan ile doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        ``HomePlanet`` ve ``Age`` sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()
    result["Age"] = result.groupby("HomePlanet")["Age"].transform(
        lambda values: values.fillna(values.median())
    )
    result["Age"] = result["Age"].fillna(result["Age"].median())
    return result


def impute_vip(df: pd.DataFrame) -> pd.DataFrame:
    """``VIP`` eksik değerlerini kabin bilgisine göre doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        ``Cabin`` ve ``VIP`` sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    cabin_vip_map = (
        result.dropna(subset=["VIP"])
        .groupby("Cabin")["VIP"]
        .agg(lambda values: any(values))
        .to_dict()
    )
    result["VIP"] = result["VIP"].fillna(result["Cabin"].map(cabin_vip_map))
    result["VIP"] = result["VIP"].fillna(False)
    return result


def split_cabin(df: pd.DataFrame) -> pd.DataFrame:
    """``Cabin`` sütununu ``Deck``, ``Num`` ve ``Side`` bileşenlerine ayırır.

    Parameters
    ----------
    df : pd.DataFrame
        ``Cabin`` sütununu içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Kabin bileşenleri eklenmiş çerçevenin kopyası.
    """
    result = df.copy()
    result[["Deck", "Num", "Side"]] = result["Cabin"].str.split("/", expand=True)
    return result


def impute_expense_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Harcama sütunlarındaki eksik değerleri kural tabanlı olarak doldurur.

    Parameters
    ----------
    df : pd.DataFrame
        ``CryoSleep``, ``Age``, ``VIP`` ve ``HomePlanet`` sütunlarını içeren çerçeve.

    Returns
    -------
    pd.DataFrame
        Doldurulmuş çerçevenin kopyası.
    """
    result = df.copy()

    for column in EXPENSE_COLUMNS:
        result.loc[
            (result["CryoSleep"] == True) & (result[column].isnull()),  # noqa: E712
            column,
        ] = 0
        result.loc[
            (result["Age"] < 13) & (result[column].isnull()),
            column,
        ] = 0
        result[column] = result.groupby(["VIP", "HomePlanet"])[column].transform(
            lambda values: values.fillna(values.median())
        )
        result[column] = result.groupby("VIP")[column].transform(
            lambda values: values.fillna(values.median())
        )
        result[column] = result[column].fillna(result[column].median())

    result["Total_Expense"] = result[EXPENSE_COLUMNS].sum(axis=1)
    return result


def impute_missing_values(df: pd.DataFrame, is_test: bool = False) -> pd.DataFrame:
    """Tüm eksik değer doldurma adımlarını sırayla uygular.

    Parameters
    ----------
    df : pd.DataFrame
        Ham veya kısmen işlenmiş çerçeve.
    is_test : bool
        Test verisi için satır silme yerine varsayılan değerler kullanılır.

    Returns
    -------
    pd.DataFrame
        Eksik değerleri doldurulmuş çerçevenin kopyası.
    """
    result = extract_name_features(df)
    result = add_total_expense(result)
    result = impute_home_planet(result, is_test=is_test)
    result = impute_cryo_sleep(result)
    result = impute_cabin(result, is_test=is_test)
    result = impute_destination(result, is_test=is_test)
    result = impute_age(result)
    result = impute_vip(result)

    if is_test:
        result = split_cabin(result)
        result = impute_expense_columns(result)
        return result

    result = result.dropna(subset=["HomePlanet", "Cabin", "Destination"])
    result = split_cabin(result)
    result = impute_expense_columns(result)
    return result


def encode_features(df: pd.DataFrame, include_target: bool = True) -> pd.DataFrame:
    """Kategorik sütunları one-hot kodlar ve sayısal tipleri düzenler.

    Parameters
    ----------
    df : pd.DataFrame
        Özellik mühendisliği uygulanmış çerçeve.
    include_target : bool
        ``Transported`` hedef sütunu varsa kodlamaya dahil edilir.

    Returns
    -------
    pd.DataFrame
        Kodlanmış çerçevenin kopyası.
    """
    result = df.copy()

    bool_cols = [col for col in BOOLEAN_COLUMNS if col in result.columns]
    if include_target:
        for column in bool_cols:
            result[column] = result[column].astype(int)
    else:
        for column in [col for col in bool_cols if col != "Transported"]:
            result[column] = result[column].astype(int)

    result["Num"] = pd.to_numeric(result["Num"], errors="coerce").fillna(0).astype(int)
    result["Group"] = result["Group"].astype(int)

    columns_to_drop = [col for col in COLUMNS_TO_DROP if col in result.columns]
    result = result.drop(columns=columns_to_drop, errors="ignore")

    cat_cols = [col for col in CATEGORICAL_COLUMNS if col in result.columns]
    result = pd.get_dummies(result, columns=cat_cols, drop_first=True, dtype=int)

    if "PassengerId" in result.columns:
        result = result.drop(columns=["PassengerId"])

    return result


def align_feature_columns(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Eğitim ve test özellik sütunlarını hizalar.

    Parameters
    ----------
    X_train : pd.DataFrame
        Eğitim özellik matrisi.
    X_test : pd.DataFrame
        Test özellik matrisi.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Sütunları eşleştirilmiş eğitim ve test matrisleri.
    """
    aligned_train, aligned_test = X_train.align(X_test, join="left", axis=1, fill_value=0)
    return aligned_train, aligned_test


def preprocess_train_frame(train_df: pd.DataFrame) -> pd.DataFrame:
    """Eğitim verisini uçtan uca ön işler.

    Parameters
    ----------
    train_df : pd.DataFrame
        Ham eğitim çerçevesi.

    Returns
    -------
    pd.DataFrame
        Kodlanmış eğitim çerçevesi (hedef dahil).
    """
    processed = impute_missing_values(train_df, is_test=False)
    return encode_features(processed, include_target=True)


def preprocess_test_frame(test_df: pd.DataFrame) -> pd.DataFrame:
    """Test verisini uçtan uca ön işler.

    Parameters
    ----------
    test_df : pd.DataFrame
        Ham test çerçevesi.

    Returns
    -------
    pd.DataFrame
        Kodlanmış test özellik matrisi (hedef hariç).
    """
    processed = impute_missing_values(test_df, is_test=True)
    return encode_features(processed, include_target=False)


def preprocess_pipeline(
    train_filename: str = "train.csv",
    test_filename: str = "test.csv",
    save_processed: bool = True,
    processed_filename: str = "processed/final_train_data.csv",
) -> PreprocessResult:
    """Ham veriden model eğitimine hazır veri kümeleri üretir.

    Parameters
    ----------
    train_filename : str
        Eğitim dosyası adı (``data/`` altında).
    test_filename : str
        Test dosyası adı (``data/`` altında).
    save_processed : bool
        İşlenmiş eğitim verisini diske kaydeder.
    processed_filename : str
        Kaydedilecek işlenmiş dosyanın ``data/`` altındaki yolu.

    Returns
    -------
    PreprocessResult
        Eğitim/test özellikleri, hedef ve kimlik bilgileri.
    """
    train_df, test_df = load_raw_data(train_filename, test_filename)
    test_ids = test_df["PassengerId"].copy()

    processed_train = preprocess_train_frame(train_df)
    processed_test = preprocess_test_frame(test_df)

    X_train = processed_train.drop("Transported", axis=1)
    y_train = processed_train["Transported"]
    X_test = processed_test

    X_train, X_test = align_feature_columns(X_train, X_test)

    processed_path: Optional[Path] = None
    if save_processed:
        processed_path = get_data_path(processed_filename)
        ensure_directory(processed_path.parent)
        processed_train.to_csv(processed_path, index=False)
        logger.info("İşlenmiş eğitim verisi kaydedildi: %s", processed_path)

    logger.info(
        "Ön işleme tamamlandı: X_train=%s, X_test=%s",
        X_train.shape,
        X_test.shape,
    )

    return PreprocessResult(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        test_ids=test_ids,
        processed_train_path=processed_path,
    )
