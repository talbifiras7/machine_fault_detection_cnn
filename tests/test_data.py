"""
test_data.py
============
Unit tests for the data loading and validation pipeline.
"""

import numpy as np
import pytest

from src.data.validator import DataValidationError, validate_dataset, check_class_balance


class TestValidateDataset:

    def _make_valid(self, n_samples=200, n_features=1024):
        X = np.abs(np.random.randn(n_samples, n_features).astype(np.float32))
        y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int32)
        return X, y

    def test_valid_dataset_passes(self):
        X, y = self._make_valid()
        validate_dataset(X, y)  # should not raise

    def test_wrong_n_features_raises(self):
        X, y = self._make_valid(n_features=512)
        with pytest.raises(DataValidationError, match="Expected 1024 features"):
            validate_dataset(X, y, expected_n_features=1024)

    def test_nan_raises(self):
        X, y = self._make_valid()
        X[0, 0] = np.nan
        with pytest.raises(DataValidationError, match="NaN fraction"):
            validate_dataset(X, y, max_nan_fraction=0.0)

    def test_inf_raises(self):
        X, y = self._make_valid()
        X[0, 0] = np.inf
        with pytest.raises(DataValidationError):
            validate_dataset(X, y)

    def test_shape_mismatch_raises(self):
        X, y = self._make_valid()
        with pytest.raises(DataValidationError):
            validate_dataset(X, y[:-1])

    def test_missing_class_raises(self):
        X, y = self._make_valid()
        y[:] = 0  # remove class 1
        with pytest.raises(DataValidationError, match="Missing expected labels"):
            validate_dataset(X, y)


class TestClassBalance:

    def test_balanced(self):
        y = np.array([0] * 100 + [1] * 100)
        balance = check_class_balance(y)
        assert abs(balance[0] - 0.5) < 1e-6
        assert abs(balance[1] - 0.5) < 1e-6

    def test_imbalanced(self):
        y = np.array([0] * 900 + [1] * 100)
        balance = check_class_balance(y)
        assert balance[0] > balance[1]