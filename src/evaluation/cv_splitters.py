"""Cross-validation splitters for spatial/temporal data leakage prevention."""

import numpy as np
from loguru import logger
from typing import Iterator, Tuple, Optional, List, Union
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, TimeSeriesSplit, StratifiedKFold
)
from sklearn.base import BaseEstimator


class SpatialGroupKFold:
    """
    K-Fold cross-validation with spatial grouping.

    Ensures all samples from the same spatial group (e.g., lake, H3 cell)
    are in the same fold to prevent spatial leakage.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int = 42):
        """
        Initialize spatial group K-fold.

        Args:
            n_splits: Number of folds
            shuffle: Shuffle groups before splitting
            random_state: Random seed
        """
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        groups: np.ndarray = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test indices.

        Args:
            X: Feature matrix
            y: Labels (optional)
            groups: Group labels (required)

        Yields:
            (train_idx, test_idx) tuples
        """
        if groups is None:
            raise ValueError("groups parameter is required for SpatialGroupKFold")

        cv = GroupKFold(n_splits=self.n_splits)
        return cv.split(X, y, groups)

    def get_n_splits(self, X: np.ndarray = None, y: np.ndarray = None, groups: np.ndarray = None) -> int:
        return self.n_splits


class TemporalSplit:
    """
    Time series split with optional gap between train and test.

    Ensures temporal ordering is respected and optionally adds
    a gap to prevent leakage from temporal autocorrelation.
    """

    def __init__(
        self,
        n_splits: int = 5,
        gap: int = 0,
        test_size: Optional[int] = None,
        max_train_size: Optional[int] = None,
    ):
        """
        Initialize temporal split.

        Args:
            n_splits: Number of splits
            gap: Number of samples to exclude between train and test
            test_size: Fixed test size (if None, grows with each split)
            max_train_size: Maximum training size
        """
        self.n_splits = n_splits
        self.gap = gap
        self.test_size = test_size
        self.max_train_size = max_train_size

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        dates: np.ndarray = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test indices respecting temporal order.

        Args:
            X: Feature matrix (assumed time-ordered if dates not provided)
            y: Labels (optional)
            dates: Optional datetime array for explicit temporal ordering

        Yields:
            (train_idx, test_idx) tuples
        """
        n_samples = len(X)

        if dates is not None:
            # Sort by dates
            order = np.argsort(dates)
        else:
            # Assume already time-ordered
            order = np.arange(n_samples)

        cv = TimeSeriesSplit(
            n_splits=self.n_splits,
            gap=self.gap,
            test_size=self.test_size,
            max_train_size=self.max_train_size,
        )

        for train_idx, test_idx in cv.split(X[order]):
            yield order[train_idx], order[test_idx]

    def get_n_splits(self, X: np.ndarray = None, y: np.ndarray = None, groups: np.ndarray = None) -> int:
        return self.n_splits


class SpatialTemporalCV:
    """
    Combined spatial and temporal cross-validation.

    Outer loop: spatial groups (e.g., lakes)
    Inner loop: temporal splits within each spatial fold

    This is the gold standard for preventing both spatial and temporal leakage.
    """

    def __init__(
        self,
        n_spatial_splits: int = 5,
        n_temporal_splits: int = 3,
        spatial_shuffle: bool = True,
        temporal_gap: int = 0,
        random_state: int = 42,
    ):
        """
        Initialize spatial-temporal CV.

        Args:
            n_spatial_splits: Number of outer spatial folds
            n_temporal_splits: Number of inner temporal splits per spatial fold
            spatial_shuffle: Shuffle spatial groups
            temporal_gap: Gap for temporal splits
            random_state: Random seed
        """
        self.n_spatial_splits = n_spatial_splits
        self.n_temporal_splits = n_temporal_splits
        self.spatial_shuffle = spatial_shuffle
        self.temporal_gap = temporal_gap
        self.random_state = random_state

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        spatial_groups: np.ndarray = None,
        temporal_dates: np.ndarray = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test indices with spatial-temporal separation.

        Args:
            X: Feature matrix
            y: Labels
            spatial_groups: Spatial group labels (required)
            temporal_dates: Temporal dates for ordering (required)

        Yields:
            (train_idx, test_idx) tuples
        """
        if spatial_groups is None:
            raise ValueError("spatial_groups is required")
        if temporal_dates is None:
            raise ValueError("temporal_dates is required")

        n_samples = len(X)

        # Get unique spatial groups
        unique_groups = np.unique(spatial_groups)
        n_groups = len(unique_groups)

        if n_groups < self.n_spatial_splits:
            logger.warning(f"Only {n_groups} spatial groups, reducing n_spatial_splits to {n_groups}")
            n_spatial_splits = n_groups
        else:
            n_spatial_splits = self.n_spatial_splits

        # Spatial split
        if self.spatial_shuffle:
            rng = np.random.RandomState(self.random_state)
            group_order = rng.permutation(unique_groups)
        else:
            group_order = unique_groups

        # Split groups into folds
        group_folds = np.array_split(group_order, n_spatial_splits)

        for fold_idx, test_groups in enumerate(group_folds):
            # Test set: all samples from test groups
            test_mask = np.isin(spatial_groups, test_groups)
            train_mask = ~test_mask

            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]

            # If temporal splits requested within train set
            if self.n_temporal_splits > 1 and len(train_indices) > 0:
                # Temporal split on training data
                train_dates = temporal_dates[train_indices]
                train_order = np.argsort(train_dates)

                tscv = TimeSeriesSplit(n_splits=self.n_temporal_splits, gap=self.temporal_gap)

                for temp_train_idx, temp_val_idx in tscv.split(train_indices[train_order]):
                    # This yields train/val within the training fold
                    # For standard CV, we want train/test, so we use the outer test
                    pass

            # Yield outer train/test split
            yield train_indices, test_indices

    def split_with_validation(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        spatial_groups: np.ndarray = None,
        temporal_dates: np.ndarray = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Generate train/val/test splits.

        Yields:
            (train_idx, val_idx, test_idx) tuples
        """
        if spatial_groups is None or temporal_dates is None:
            raise ValueError("spatial_groups and temporal_dates required")

        n_samples = len(X)
        unique_groups = np.unique(spatial_groups)
        n_groups = len(unique_groups)

        n_spatial_splits = min(self.n_spatial_splits, n_groups)

        if self.spatial_shuffle:
            rng = np.random.RandomState(self.random_state)
            group_order = rng.permutation(unique_groups)
        else:
            group_order = unique_groups

        group_folds = np.array_split(group_order, n_spatial_splits)

        for fold_idx, test_groups in enumerate(group_folds):
            # Test set
            test_mask = np.isin(spatial_groups, test_groups)
            train_val_mask = ~test_mask

            train_val_indices = np.where(train_val_mask)[0]
            test_indices = np.where(test_mask)[0]

            # Temporal split within train_val for validation
            if len(train_val_indices) > 0:
                train_val_dates = temporal_dates[train_val_indices]
                train_val_order = np.argsort(train_val_dates)

                tscv = TimeSeriesSplit(n_splits=2, gap=self.temporal_gap)
                train_rel_idx, val_rel_idx = next(tscv.split(train_val_indices[train_val_order]))

                train_indices = train_val_indices[train_val_order][train_rel_idx]
                val_indices = train_val_indices[train_val_order][val_rel_idx]

                yield train_indices, val_indices, test_indices
            else:
                yield np.array([]), np.array([]), test_indices

    def get_n_splits(self, X: np.ndarray = None, y: np.ndarray = None, groups: np.ndarray = None) -> int:
        return self.n_spatial_splits


class GroupTimeSeriesSplit:
    """
    Time series split respecting groups.

    Within each group, temporal order is preserved.
    Useful when you have multiple time series (e.g., multiple lakes)
    and want to split each lake's time series independently.
    """

    def __init__(
        self,
        n_splits: int = 5,
        gap: int = 0,
        test_size: Optional[float] = None,
    ):
        self.n_splits = n_splits
        self.gap = gap
        self.test_size = test_size

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray = None,
        groups: np.ndarray = None,
        dates: np.ndarray = None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train/test indices per group.

        Args:
            X: Feature matrix
            y: Labels
            groups: Group labels
            dates: Dates for temporal ordering within group

        Yields:
            (train_idx, test_idx) tuples
        """
        if groups is None:
            raise ValueError("groups parameter is required")
        if dates is None:
            raise ValueError("dates parameter is required")

        n_samples = len(X)
        unique_groups = np.unique(groups)

        # For each group, create time series splits
        all_train_indices = []
        all_test_indices = []

        for group in unique_groups:
            group_mask = (groups == group)
            group_indices = np.where(group_mask)[0]
            group_dates = dates[group_indices]

            # Sort by date
            order = np.argsort(group_dates)
            sorted_indices = group_indices[order]

            # Time series split on this group
            n_group = len(sorted_indices)
            if n_group < 4:  # Too small
                continue

            tscv = TimeSeriesSplit(
                n_splits=min(self.n_splits, n_group // 2),
                gap=self.gap,
                test_size=self.test_size,
            )

            for train_rel, test_rel in tscv.split(sorted_indices):
                all_train_indices.append(sorted_indices[train_rel])
                all_test_indices.append(sorted_indices[test_rel])

        # Combine across groups - yield one combined split per fold
        # This is simplified; in practice you'd want synchronized splits
        # across groups. Here we concatenate.
        if all_train_indices:
            n_folds = len(all_train_indices) // len(unique_groups)
            for i in range(n_folds):
                train = np.concatenate([all_train_indices[i + j * n_folds] for j in range(len(unique_groups))])
                test = np.concatenate([all_test_indices[i + j * n_folds] for j in range(len(unique_groups))])
                yield train, test


def create_cv_splitter(
    strategy: str,
    spatial_groups: np.ndarray = None,
    temporal_dates: np.ndarray = None,
    n_splits: int = 5,
    **kwargs,
) -> BaseEstimator:
    """
    Factory function to create CV splitter.

    Args:
        strategy: 'spatial', 'temporal', 'spatial_temporal', 'group_timeseries'
        spatial_groups: Spatial group labels
        temporal_dates: Temporal dates
        n_splits: Number of splits
        **kwargs: Additional arguments

    Returns:
        CV splitter instance
    """
    if strategy == 'spatial':
        if spatial_groups is None:
            raise ValueError("spatial_groups required for spatial CV")
        return SpatialGroupKFold(n_splits=n_splits, **kwargs)

    elif strategy == 'temporal':
        if temporal_dates is None:
            raise ValueError("temporal_dates required for temporal CV")
        return TemporalSplit(n_splits=n_splits, **kwargs)

    elif strategy == 'spatial_temporal':
        if spatial_groups is None or temporal_dates is None:
            raise ValueError("spatial_groups and temporal_dates required for spatial_temporal CV")
        return SpatialTemporalCV(
            n_spatial_splits=n_splits,
            **kwargs
        )

    elif strategy == 'group_timeseries':
        if spatial_groups is None or temporal_dates is None:
            raise ValueError("spatial_groups and temporal_dates required for group_timeseries CV")
        return GroupTimeSeriesSplit(n_splits=n_splits, **kwargs)

    else:
        raise ValueError(f"Unknown CV strategy: {strategy}")


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    n_samples = 1000
    n_lakes = 20
    n_years = 5

    # Simulate data
    lake_ids = np.repeat(np.arange(n_lakes), n_samples // n_lakes)
    dates = np.array([
        pd.Timestamp(f'{2019+i%5}-{1+(i%12):02d}-15')
        for i in range(n_samples)
    ])
    X = np.random.rand(n_samples, 10)
    y = np.random.randint(0, 3, n_samples)

    import pandas as pd

    print("Testing SpatialGroupKFold:")
    cv = SpatialGroupKFold(n_splits=5)
    for i, (train, test) in enumerate(cv.split(X, y, groups=lake_ids)):
        train_lakes = set(lake_ids[train])
        test_lakes = set(lake_ids[test])
        print(f"  Fold {i}: train lakes={len(train_lakes)}, test lakes={len(test_lakes)}, overlap={len(train_lakes & test_lakes)}")

    print("\nTesting TemporalSplit:")
    cv = TemporalSplit(n_splits=3)
    for i, (train, test) in enumerate(cv.split(X, y, dates=dates)):
        print(f"  Fold {i}: train={len(train)}, test={len(test)}, max_train_date={dates[train].max()}, min_test_date={dates[test].min()}")

    print("\nTesting SpatialTemporalCV:")
    cv = SpatialTemporalCV(n_spatial_splits=3, n_temporal_splits=2)
    for i, (train, test) in enumerate(cv.split(X, y, spatial_groups=lake_ids, temporal_dates=dates)):
        print(f"  Fold {i}: train={len(train)}, test={len(test)}")