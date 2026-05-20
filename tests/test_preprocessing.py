"""
test_preprocessing.py
=====================
Unit tests for the preprocessing pipeline.
"""

import numpy as np
import pytest

from src.preprocessing.preprocess import (
    apply_scaler,
    compute_class_weights,
    fit_scaler,
    impute_missing,
    split_dataset,
)


class TestImpute:

    def test_no_nan_passthrough(self):
        X = np.ones((10, 5), dtype=np.float32)
        result = impute_missing(X)
        np.testing.assert_array_equal(result, X)

    def test_nan_filled(self):
        X = np.ones((10, 5), dtype=np.float32)
        X[0, 0] = np.nan
        result = impute_missing(X, strategy="median")
        assert not np.isnan(result).any()
        assert result[0, 0] == pytest.approx(1.0)


class TestSplitter:

    def _data(self, n=500):
        X = np.random.randn(n, 1024).astype(np.float32)
        y = np.array([0] * (n // 2) + [1] * (n // 2), dtype=np.int32)
        return X, y

    def test_split_sizes(self):
        X, y = self._data(1000)
        X_tr, X_v, X_te, y_tr, y_v, y_te = split_dataset(X, y, 0.7, 0.15, 0.15)
        assert len(X_tr) + len(X_v) + len(X_te) == 1000

    def test_stratified(self):
        X, y = self._data(1000)
        _, _, _, y_tr, y_v, y_te = split_dataset(X, y)
        for y_split in [y_tr, y_v, y_te]:
            ratio = (y_split == 0).mean()
            assert 0.4 < ratio < 0.6, f"Unexpected class ratio: {ratio}"

    def test_bad_ratios_raises(self):
        X, y = self._data()
        with pytest.raises(ValueError):
            split_dataset(X, y, 0.6, 0.2, 0.3)  # sums to 1.1


class TestScaler:

    def test_standard_scaler_zero_mean(self):
        X = np.random.randn(200, 10).astype(np.float32) * 5 + 3
        scaler = fit_scaler(X, "standard")
        X_sc = apply_scaler(X, scaler)
        assert abs(X_sc.mean()) < 0.1
        assert abs(X_sc.std() - 1.0) < 0.1

    def test_minmax_range(self):
        X = np.random.rand(200, 10).astype(np.float32) * 100
        scaler = fit_scaler(X, "minmax")
        X_sc = apply_scaler(X, scaler)
        assert X_sc.min() >= -1e-5
        assert X_sc.max() <= 1.0 + 1e-5


class TestClassWeights:

    def test_balanced_weights(self):
        y = np.array([0] * 100 + [1] * 100)
        cw = compute_class_weights(y)
        assert abs(cw[0] - cw[1]) < 0.01

    def test_imbalanced_weights(self):
        y = np.array([0] * 900 + [1] * 100)
        cw = compute_class_weights(y)
        assert cw[1] > cw[0]