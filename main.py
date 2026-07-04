#!/usr/bin/env python3
"""Spaceship Titanic projesi — uçtan uca veri bilimi hattı."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Proje kökünü Python yoluna ekle (doğrudan çalıştırma desteği)
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import run_training_pipeline
from src.preprocess import preprocess_pipeline
from src.utils import setup_logging


def parse_arguments() -> argparse.Namespace:
    """Komut satırı argümanlarını ayrıştırır.

    Returns
    -------
    argparse.Namespace
        Kullanıcı tarafından sağlanan yapılandırma.
    """
    parser = argparse.ArgumentParser(
        description="Spaceship Titanic — veri ön işleme, model eğitimi ve tahmin hattı",
    )
    parser.add_argument(
        "--train-file",
        default="train.csv",
        help="data/ altındaki eğitim dosyası (varsayılan: train.csv)",
    )
    parser.add_argument(
        "--test-file",
        default="test.csv",
        help="data/ altındaki test dosyası (varsayılan: test.csv)",
    )
    parser.add_argument(
        "--submission-file",
        default="submission.csv",
        help="outputs/ altına yazılacak teslim dosyası adı",
    )
    parser.add_argument(
        "--no-save-processed",
        action="store_true",
        help="İşlenmiş eğitim verisini diske kaydetme",
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Model karşılaştırmasını atla, doğrudan ensemble ile eğit",
    )
    parser.add_argument(
        "--single-model",
        action="store_true",
        help="Ensemble yerine en iyi tek modeli kullan",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="Doğrulama kümesi oranı (varsayılan: 0.2)",
    )
    return parser.parse_args()


def main() -> int:
    """Ana çalıştırma fonksiyonu.

    Returns
    -------
    int
        Başarılı çıkış kodu (0) veya hata kodu (1).
    """
    setup_logging()
    args = parse_arguments()

    try:
        print("=" * 60)
        print("ADIM 1/2 — Veri yükleme ve ön işleme")
        print("=" * 60)

        preprocess_result = preprocess_pipeline(
            train_filename=args.train_file,
            test_filename=args.test_file,
            save_processed=not args.no_save_processed,
        )

        print("\n" + "=" * 60)
        print("ADIM 2/2 — Model eğitimi ve tahmin")
        print("=" * 60)

        training_result = run_training_pipeline(
            preprocess_result,
            validation_size=args.validation_size,
            use_ensemble=not args.single_model,
            submission_filename=args.submission_file,
            evaluate_all_models=not args.skip_evaluation,
        )

        print("\n" + "=" * 60)
        print("İŞLEM TAMAMLANDI")
        print("=" * 60)
        print(f"Nihai model : {training_result.best_model_name}")
        print(f"Teslim dosyası: {training_result.submission_path}")

        if training_result.evaluation_results:
            best = training_result.evaluation_results[0]
            print(
                f"En iyi tek model (doğrulama): {best.model_name} "
                f"(doğruluk={best.accuracy:.3f}, F1={best.f1:.3f})"
            )

        return 0

    except FileNotFoundError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Beklenmeyen hata: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
