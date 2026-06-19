"""
╔══════════════════════════════════════════════════════════════════╗
║  CodeToAGI — Episode 38 Challenge                               ║
║  Turn a Script Folder Into a Real Package                      ║
║  Step 1: pyproject.toml with name & version                    ║
║  Step 2: src layout with __init__.py                          ║
║  Step 3: pip install -e . to test it locally                  ║
║  Bonus: optional [dev] dependency group                      ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ══════════════════════════════════════════════════════════════════
# src/ml_utils/__init__.py
# ══════════════════════════════════════════════════════════════════

"""
ml_utils — A collection of lightweight ML utilities.

Exports:
    - DataSplitter: split datasets into train/validation/test
    - ModelEvaluator: compute accuracy, precision, recall, f1
    - scaler: fit and transform features
    - load_dataset: load a simple sample dataset
"""

from .data import DataSplitter, load_dataset
from .evaluate import ModelEvaluator
from .preprocess import scaler

__version__ = "0.1.0"
__all__ = [
    "DataSplitter",
    "ModelEvaluator",
    "scaler",
    "load_dataset",
]


# ══════════════════════════════════════════════════════════════════
# src/ml_utils/data.py
# ══════════════════════════════════════════════════════════════════

"""Data handling utilities."""

import numpy as np
from typing import Tuple, Optional, Union
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


class DataSplitter:
    """
    Split a dataset into train, validation, and test sets.
    
    Example:
        >>> splitter = DataSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        >>> X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X, y)
    """
    
    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: Optional[int] = 42,
    ):
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Ratios must sum to 1.0, got {total}")
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
    
    def split(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
    ) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray],
               Tuple[np.ndarray, np.ndarray, np.ndarray,
                     np.ndarray, np.ndarray, np.ndarray]]:
        n = len(X)
        train_size = int(n * self.train_ratio)
        
        if y is not None:
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, train_size=train_size,
                random_state=self.random_state, stratify=y
            )
        else:
            X_train, X_temp = train_test_split(
                X, train_size=train_size,
                random_state=self.random_state
            )
        
        val_ratio_temp = self.val_ratio / (self.val_ratio + self.test_ratio)
        
        if y is not None:
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=1 - val_ratio_temp,
                random_state=self.random_state
            )
            return X_train, X_val, X_test, y_train, y_val, y_test
        else:
            X_val, X_test = train_test_split(
                X_temp, test_size=1 - val_ratio_temp,
                random_state=self.random_state
            )
            return X_train, X_val, X_test


def load_dataset(
    n_samples: int = 1000,
    n_features: int = 20,
    n_classes: int = 2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic classification dataset."""
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=int(n_features * 0.7),
        n_redundant=int(n_features * 0.15),
        n_classes=n_classes,
        random_state=random_state,
    )
    return X, y


# ══════════════════════════════════════════════════════════════════
# src/ml_utils/evaluate.py
# ══════════════════════════════════════════════════════════════════

"""Model evaluation utilities."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from typing import Dict, Optional, List


class ModelEvaluator:
    """
    Evaluate classification models with comprehensive metrics.
    
    Example:
        >>> evaluator = ModelEvaluator()
        >>> evaluator.fit_predict(y_true, y_pred)
        >>> metrics = evaluator.get_metrics()
        >>> print(metrics['accuracy'])
    """
    
    def __init__(
        self,
        average: str = "weighted",
        zero_division: float = 0.0,
    ):
        self.average = average
        self.zero_division = zero_division
        self._metrics = {}
    
    def fit_predict(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[int]] = None,
    ) -> Dict[str, float]:
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        
        if len(y_true) != len(y_pred):
            raise ValueError(f"Length mismatch: y_true={len(y_true)}, y_pred={len(y_pred)}")
        
        self._metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true, y_pred,
                average=self.average,
                zero_division=self.zero_division,
            ),
            "recall": recall_score(
                y_true, y_pred,
                average=self.average,
                zero_division=self.zero_division,
            ),
            "f1": f1_score(
                y_true, y_pred,
                average=self.average,
                zero_division=self.zero_division,
            ),
        }
        return self._metrics
    
    def get_metrics(self) -> Dict[str, float]:
        if not self._metrics:
            raise ValueError("No metrics computed yet. Call fit_predict first.")
        return self._metrics
    
    def summary(self) -> str:
        if not self._metrics:
            raise ValueError("No metrics computed yet. Call fit_predict first.")
        
        lines = [
            "─" * 50,
            "Model Evaluation Summary",
            "─" * 50,
            f"Accuracy:  {self._metrics['accuracy']:.4f}",
            f"Precision: {self._metrics['precision']:.4f} (avg: {self.average})",
            f"Recall:    {self._metrics['recall']:.4f} (avg: {self.average})",
            f"F1 Score:  {self._metrics['f1']:.4f} (avg: {self.average})",
            "─" * 50,
        ]
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════
# src/ml_utils/preprocess.py
# ══════════════════════════════════════════════════════════════════

"""Data preprocessing utilities."""

import numpy as np
from sklearn.preprocessing import StandardScaler as SklearnScaler


class Scaler:
    """
    Standardize features by removing mean and scaling to unit variance.
    
    Example:
        >>> scaler = Scaler()
        >>> X_scaled = scaler.fit_transform(X_train)
        >>> X_test_scaled = scaler.transform(X_test)
    """
    
    def __init__(self, copy: bool = True):
        self._scaler = SklearnScaler(copy=copy)
        self._fitted = False
    
    def fit(self, X: np.ndarray) -> "Scaler":
        self._scaler.fit(X)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Scaler hasn't been fitted yet. Call fit first.")
        return self._scaler.transform(X)
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Scaler hasn't been fitted yet. Call fit first.")
        return self._scaler.inverse_transform(X)
    
    @property
    def mean_(self) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Scaler hasn't been fitted yet. Call fit first.")
        return self._scaler.mean_
    
    @property
    def scale_(self) -> np.ndarray:
        if not self._fitted:
            raise ValueError("Scaler hasn't been fitted yet. Call fit first.")
        return self._scaler.scale_


# Create a singleton instance for convenience
scaler = Scaler()


# ══════════════════════════════════════════════════════════════════
# Example usage (__main__)
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("ml_utils — Episode 38 Challenge Demo")
    print("=" * 60)
    
    # 1. Generate data
    print("\n📊 Generating synthetic dataset...")
    X, y = load_dataset(n_samples=500, n_features=10, n_classes=2)
    print(f"   Data shape: {X.shape}")
    print(f"   Target shape: {y.shape}")
    
    # 2. Scale features
    print("\n📐 Scaling features...")
    X_scaled = scaler.fit_transform(X)
    print(f"   Mean: {scaler.mean_[:5]}...")
    print(f"   Scale: {scaler.scale_[:5]}...")
    
    # 3. Split data
    print("\n✂️  Splitting data...")
    splitter = DataSplitter(train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    X_train, X_val, X_test, y_train, y_val, y_test = splitter.split(X_scaled, y)
    print(f"   Training: {len(X_train)} samples")
    print(f"   Validation: {len(X_val)} samples")
    print(f"   Test: {len(X_test)} samples")
    
    # 4. Train a simple model
    print("\n🧠 Training a simple model...")
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate
    print("\n📊 Evaluating model...")
    y_pred = model.predict(X_test)
    evaluator = ModelEvaluator()
    metrics = evaluator.fit_predict(y_test, y_pred)
    
    print(f"   Accuracy:  {metrics['accuracy']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall:    {metrics['recall']:.4f}")
    print(f"   F1 Score:  {metrics['f1']:.4f}")
    
    print("\n" + evaluator.summary())
    
    print("\n" + "=" * 60)
    print("✅ Challenge complete! Your package works.")
    print("=" * 60)
