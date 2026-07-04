"""Model eğitimi, değerlendirme ve Kaggle teslim dosyası üretimi."""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocess import PreprocessResult
from src.utils import get_output_path

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


@dataclass
class ModelEvaluationResult:
    """Tek bir modelin doğrulama performansı.

    Attributes
    ----------
    model_name : str
        Model adı.
    accuracy : float
        Doğruluk skoru.
    f1 : float
        F1 skoru.
    duration_seconds : float
        Eğitim süresi (saniye).
    """

    model_name: str
    accuracy: float
    f1: float
    duration_seconds: float


@dataclass
class TrainingPipelineResult:
    """Eğitim hattının nihai çıktıları.

    Attributes
    ----------
    evaluation_results : list[ModelEvaluationResult]
        Doğrulama setindeki model karşılaştırması.
    best_model_name : str
        En yüksek doğruluğa sahip model adı.
    submission_path : Path
        Oluşturulan Kaggle teslim dosyası yolu.
    final_model : Any
        Tüm eğitim verisiyle eğitilmiş nihai model.
    """

    evaluation_results: List[ModelEvaluationResult]
    best_model_name: str
    submission_path: Path
    final_model: Any


def get_model_registry() -> Dict[str, Any]:
    """Önceden ayarlanmış sınıflandırıcı modellerini döndürür.

    Hiperparametreler notebook'lardaki GridSearch sonuçlarına göre seçilmiştir.

    Returns
    -------
    dict[str, Any]
        Model adı -> sklearn uyumlu estimator eşlemesi.
    """
    return {
        "Logistic Regression": LogisticRegression(
            C=0.01,
            solver="liblinear",
            max_iter=2000,
            random_state=42,
        ),
        "Naive Bayes": GaussianNB(var_smoothing=1e-8),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=2,
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            max_depth=10,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            learning_rate=0.05,
            max_depth=5,
            n_estimators=200,
            random_state=42,
            eval_metric="logloss",
        ),
        "LightGBM": LGBMClassifier(
            learning_rate=0.1,
            max_depth=5,
            n_estimators=50,
            random_state=42,
            verbose=-1,
        ),
    }


def create_voting_ensemble() -> VotingClassifier:
    """XGBoost, LightGBM ve Random Forest içeren yumuşak oylama ensemble'ı oluşturur.

    Returns
    -------
    VotingClassifier
        Üç güçlü modeli birleştiren ensemble sınıflandırıcı.
    """
    estimators = [
        ("xgboost", XGBClassifier(random_state=42, eval_metric="logloss")),
        ("lightgbm", LGBMClassifier(random_state=42, verbose=-1)),
        ("random_forest", RandomForestClassifier(random_state=42)),
    ]
    return VotingClassifier(estimators=estimators, voting="soft")


def scale_features(
    X_train: pd.DataFrame,
    X_test: Optional[pd.DataFrame] = None,
    X_val: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, StandardScaler, Optional[np.ndarray], Optional[np.ndarray]]:
    """Özellikleri StandardScaler ile ölçeklendirir.

    Parameters
    ----------
    X_train : pd.DataFrame
        Eğitim özellik matrisi.
    X_test : pd.DataFrame, optional
        Test özellik matrisi.
    X_val : pd.DataFrame, optional
        Doğrulama özellik matrisi.

    Returns
    -------
    tuple
        ``(X_train_scaled, scaler, X_test_scaled, X_val_scaled)`` dizisi.
        Test veya doğrulama verilmediyse ilgili değer ``None`` olur.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test) if X_test is not None else None
    X_val_scaled = scaler.transform(X_val) if X_val is not None else None

    return X_train_scaled, scaler, X_test_scaled, X_val_scaled


def evaluate_models(
    models: Dict[str, Any],
    X_train: np.ndarray,
    y_train: pd.Series,
    X_val: np.ndarray,
    y_val: pd.Series,
) -> List[ModelEvaluationResult]:
    """Modelleri eğitir ve doğrulama setinde karşılaştırır.

    Parameters
    ----------
    models : dict[str, Any]
        Değerlendirilecek modeller.
    X_train : np.ndarray
        Ölçeklenmiş eğitim özellikleri.
    y_train : pd.Series
        Eğitim hedefi.
    X_val : np.ndarray
        Ölçeklenmiş doğrulama özellikleri.
    y_val : pd.Series
        Doğrulama hedefi.

    Returns
    -------
    list[ModelEvaluationResult]
        Doğruluğa göre azalan sırada sıralanmış sonuçlar.
    """
    results: List[ModelEvaluationResult] = []

    logger.info("Model değerlendirmesi başlıyor (%d model)...", len(models))
    print(f"{'Model':<22} | {'Süre (sn)':<10} | {'Doğruluk':<10} | {'F1'}")
    print("-" * 60)

    for model_name, model in models.items():
        start_time = time.time()
        try:
            model.fit(X_train, y_train)
            predictions = model.predict(X_val)
            duration = time.time() - start_time
            accuracy = accuracy_score(y_val, predictions)
            f1 = f1_score(y_val, predictions)

            result = ModelEvaluationResult(
                model_name=model_name,
                accuracy=accuracy,
                f1=f1,
                duration_seconds=duration,
            )
            results.append(result)
            print(
                f"{model_name:<22} | {duration:<10.3f} | {accuracy:<10.3f} | {f1:.3f}"
            )
        except Exception as exc:
            logger.error("Model '%s' değerlendirmesi başarısız: %s", model_name, exc)

    results.sort(key=lambda item: item.accuracy, reverse=True)
    return results


def predictions_to_submission(
    predictions: np.ndarray,
    test_ids: pd.Series,
) -> pd.DataFrame:
    """Model tahminlerini Kaggle formatına dönüştürür.

    Parameters
    ----------
    predictions : np.ndarray
        0/1 veya True/False tahmin dizisi.
    test_ids : pd.Series
        Yolcu kimlikleri.

    Returns
    -------
    pd.DataFrame
        ``PassengerId`` ve ``Transported`` sütunlarını içeren çerçeve.
    """
    transported = [bool(value) for value in predictions]
    return pd.DataFrame({"PassengerId": test_ids.values, "Transported": transported})


def save_submission(
    submission_df: pd.DataFrame,
    filename: str = "submission.csv",
) -> Path:
    """Teslim dosyasını ``outputs/`` altına kaydeder.

    Parameters
    ----------
    submission_df : pd.DataFrame
        Kaggle formatında tahmin çerçevesi.
    filename : str
        Çıktı dosya adı.

    Returns
    -------
    Path
        Kaydedilen dosyanın yolu.
    """
    output_path = get_output_path(filename)
    submission_df.to_csv(output_path, index=False)
    logger.info("Teslim dosyası kaydedildi: %s", output_path)
    return output_path


def run_training_pipeline(
    preprocess_result: PreprocessResult,
    validation_size: float = 0.2,
    random_state: int = 42,
    use_ensemble: bool = True,
    submission_filename: str = "submission.csv",
    evaluate_all_models: bool = True,
) -> TrainingPipelineResult:
    """Ön işlenmiş veri üzerinde eğitim, değerlendirme ve tahmin hattını çalıştırır.

    Parameters
    ----------
    preprocess_result : PreprocessResult
        ``preprocess_pipeline`` çıktısı.
    validation_size : float
        Doğrulama kümesi oranı.
    random_state : int
        Tekrarlanabilirlik için rastgele tohum.
    use_ensemble : bool
        ``True`` ise VotingClassifier ile nihai tahmin üretilir.
    submission_filename : str
        Teslim dosyası adı.
    evaluate_all_models : bool
        ``True`` ise tüm modeller doğrulama setinde karşılaştırılır.

    Returns
    -------
    TrainingPipelineResult
        Değerlendirme sonuçları, nihai model ve teslim dosyası yolu.
    """
    X = preprocess_result.X_train
    y = preprocess_result.y_train.astype(int)
    X_test = preprocess_result.X_test
    test_ids = preprocess_result.test_ids

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_size,
        random_state=random_state,
        stratify=y,
    )

    X_train_scaled, scaler, X_test_scaled, X_val_scaled = scale_features(
        X_train,
        X_test=X_test,
        X_val=X_val,
    )

    evaluation_results: List[ModelEvaluationResult] = []
    if evaluate_all_models:
        evaluation_results = evaluate_models(
            get_model_registry(),
            X_train_scaled,
            y_train,
            X_val_scaled,
            y_val,
        )

    if use_ensemble:
        final_model = create_voting_ensemble()
        best_model_name = "Voting Ensemble (XGBoost + LightGBM + Random Forest)"
    elif evaluation_results:
        best_model_name = evaluation_results[0].model_name
        final_model = get_model_registry()[best_model_name]
    else:
        best_model_name = "LightGBM"
        final_model = get_model_registry()["LightGBM"]

    logger.info("Nihai model eğitiliyor: %s", best_model_name)
    X_full_scaled = scaler.fit_transform(X)
    final_model.fit(X_full_scaled, y)

    test_predictions = final_model.predict(X_test_scaled)
    submission_df = predictions_to_submission(test_predictions, test_ids)
    submission_path = save_submission(submission_df, submission_filename)

    print("\nTeslim dosyası özeti:")
    print(submission_df["Transported"].value_counts())
    print(f"\nDosya: {submission_path}")

    return TrainingPipelineResult(
        evaluation_results=evaluation_results,
        best_model_name=best_model_name,
        submission_path=submission_path,
        final_model=final_model,
    )
