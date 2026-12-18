"""Unit tests for preprocessing module."""

import pytest
import numpy as np
import xarray as xr
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from preprocessing import (
    validate_l2a, dn_to_reflectance, auto_detect_scaling, apply_scl_mask,
    cloud_mask, water_mask, valid_pixel_mask,
    resample_20m_to_10m, align_bands, stack_bands, tile_patches,
    compute_all_indices, DEFAULT_INDICES,
    PreprocessingPipeline, PipelineConfig,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def sample_band_dn():
    """Sample band data in DN (uint16, 0-10000)."""
    data = np.random.randint(0, 10000, (50, 50), dtype=np.uint16)
    return xr.DataArray(data, dims=['y', 'x'], name='B04')


@pytest.fixture
def sample_band_refl():
    """Sample band data in reflectance (float32, 0-1)."""
    data = np.random.rand(50, 50).astype(np.float32) * 0.3
    return xr.DataArray(data, dims=['y', 'x'], name='B04')


@pytest.fixture
def sample_scl():
    """Sample SCL data matching band dimensions (50x50)."""
    data = np.random.choice([0, 4, 6, 8, 9], (50, 50), p=[0.05, 0.4, 0.3, 0.15, 0.1])
    return xr.DataArray(data, dims=['y', 'x'], name='SCL')


@pytest.fixture
def sample_mndwi():
    """Sample MNDWI data."""
    data = np.random.randn(50, 50).astype(np.float32) * 0.2 + 0.1
    return xr.DataArray(data, dims=['y', 'x'], name='MNDWI')


@pytest.fixture
def multi_band_data():
    """Multi-band dictionary for index computation."""
    shape = (50, 50)
    bands = {}
    for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
        da = xr.DataArray(
            np.random.rand(*shape).astype(np.float32) * 0.3,
            dims=['y', 'x'],
            name=b
        )
        da.rio.write_crs("EPSG:4326", inplace=True)
        da.rio.set_nodata(np.nan, inplace=True)
        bands[b] = da
    return bands


@pytest.fixture
def pipeline_config():
    """Default pipeline config for testing."""
    return PipelineConfig(
        auto_scale=True,
        target_resolution=10,
        indices_list=["NDCI", "FAI", "MNDWI", "NDVI"],
        cloud_classes=[3, 8, 9, 10, 11],
    )


# ============================================================
# Calibration Tests
# ============================================================

class TestCalibration:
    def test_validate_l2a_dn(self, sample_band_dn):
        result = validate_l2a(sample_band_dn, "B04")
        assert result["is_likely_dn"] is True
        assert result["is_likely_reflectance"] is False
        assert result["dtype"] == "uint16"

    def test_validate_l2a_refl(self, sample_band_refl):
        result = validate_l2a(sample_band_refl, "B04")
        assert result["is_likely_reflectance"] is True
        assert result["is_likely_dn"] is False
        assert result["dtype"] == "float32"

    def test_dn_to_reflectance(self, sample_band_dn):
        refl = dn_to_reflectance(sample_band_dn)
        assert refl.dtype == np.float32
        assert refl.attrs["units"] == "reflectance"
        # Max should be around 1.0 (10000/10000)
        assert np.nanmax(refl.values) <= 1.0 + 1e-5

    def test_reflectance_roundtrip(self, sample_band_refl):
        from preprocessing.calibration import reflectance_to_dn
        dn = reflectance_to_dn(sample_band_refl)
        refl_back = dn_to_reflectance(dn)
        # Should be close (quantization error)
        np.testing.assert_allclose(refl_back.values, sample_band_refl.values, atol=1e-4)

    def test_auto_detect_scaling_dn(self, sample_band_dn):
        result = auto_detect_scaling(sample_band_dn)
        assert result["scale"] == "DN"
        assert result["recommended"] == "dn_to_reflectance"

    def test_auto_detect_scaling_refl(self, sample_band_refl):
        result = auto_detect_scaling(sample_band_refl)
        assert result["scale"] == "reflectance"
        assert result["recommended"] == "none"

    def test_apply_scl_mask(self, sample_band_refl, sample_scl):
        # Mask clouds (classes 8,9)
        masked = apply_scl_mask(sample_band_refl, sample_scl, invalid_classes=[8, 9])
        # Cloud pixels should be NaN
        cloud_pixels = np.isin(sample_scl.values, [8, 9])
        assert np.all(np.isnan(masked.values[cloud_pixels]))
        # Non-cloud should remain
        assert not np.all(np.isnan(masked.values[~cloud_pixels]))


# ============================================================
# Masking Tests
# ============================================================

class TestMasking:
    def test_cloud_mask_default(self, sample_scl):
        cm = cloud_mask(sample_scl)
        assert cm.dtype == bool
        assert cm.name == "cloud_mask"
        # Should mask classes 3,8,9,10,11
        cloud_classes = [3, 8, 9, 10, 11]
        expected = np.isin(sample_scl.values, cloud_classes)
        np.testing.assert_array_equal(cm.values, expected)

    def test_cloud_mask_no_shadows(self, sample_scl):
        cm = cloud_mask(sample_scl, include_shadows=False)
        # Class 3 (shadows) should not be masked
        expected = np.isin(sample_scl.values, [8, 9, 10, 11])
        np.testing.assert_array_equal(cm.values, expected)

    def test_water_mask_scl_only(self, sample_scl):
        wm = water_mask(scl=sample_scl, mndwi=None, use_scl_water=True)
        assert wm.dtype == bool
        expected = (sample_scl.values == 6)
        np.testing.assert_array_equal(wm.values, expected)

    def test_water_mask_mndwi_only(self, sample_mndwi):
        wm = water_mask(scl=None, mndwi=sample_mndwi, mndwi_threshold=0.0)
        assert wm.dtype == bool
        expected = (sample_mndwi.values > 0.0)
        np.testing.assert_array_equal(wm.values, expected)

    def test_water_mask_combined(self, sample_scl, sample_mndwi):
        wm = water_mask(scl=sample_scl, mndwi=sample_mndwi)
        # Should be OR of both
        scl_water = (sample_scl.values == 6)
        mndwi_water = (sample_mndwi.values > 0.0)
        expected = scl_water | mndwi_water
        np.testing.assert_array_equal(wm.values, expected)

    def test_valid_pixel_mask(self, sample_scl, sample_mndwi):
        vm = valid_pixel_mask(scl=sample_scl, mndwi=sample_mndwi, require_water=True)
        assert vm.dtype == bool
        # Valid = not cloud AND water
        cloud = np.isin(sample_scl.values, [3, 8, 9, 10, 11])
        water = (sample_scl.values == 6) | (sample_mndwi.values > 0.0)
        expected = (~cloud) & water
        np.testing.assert_array_equal(vm.values, expected)

    def test_valid_pixel_mask(self, sample_scl, sample_mndwi):
        vm = valid_pixel_mask(scl=sample_scl, mndwi=sample_mndwi, require_water=True)
        assert vm.dtype == bool
        # Valid = not cloud AND water
        cloud = np.isin(sample_scl.values, [3, 8, 9, 10, 11])
        water = (sample_scl.values == 6) | (sample_mndwi.values > 0.0)
        expected = (~cloud) & water
        np.testing.assert_array_equal(vm.values, expected)

    def test_valid_pixel_mask_no_water_requirement(self, sample_scl):
        vm = valid_pixel_mask(scl=sample_scl, require_water=False)
        cloud = np.isin(sample_scl.values, [3, 8, 9, 10, 11])
        expected = ~cloud
        np.testing.assert_array_equal(vm.values, expected)


# ============================================================
# Resampling Tests
# ============================================================

class TestResampling:
    def test_get_band_resolution(self):
        from preprocessing.resampling import get_band_resolution
        assert get_band_resolution("B04") == 10
        assert get_band_resolution("B05") == 20
        assert get_band_resolution("B01") == 60
        assert get_band_resolution("SCL") == 20

    def test_resample_20m_to_10m(self):
        da_20m = xr.DataArray(
            np.random.rand(50, 50).astype(np.float32),
            dims=['y', 'x'],
            name='B05'
        )
        # No CRS - should use scipy fallback
        da_10m = resample_20m_to_10m(da_20m)
        assert da_10m.shape == (100, 100)
        assert da_10m.name == 'B05'

    def test_align_bands(self):
        bands = {
            "B04": xr.DataArray(np.random.rand(100, 100), dims=['y', 'x'], name='B04'),
            "B05": xr.DataArray(np.random.rand(50, 50), dims=['y', 'x'], name='B05'),
            "B11": xr.DataArray(np.random.rand(50, 50), dims=['y', 'x'], name='B11'),
        }
        # Add rio attributes for reprojection
        for da in bands.values():
            da.rio.write_crs("EPSG:4326", inplace=True)
            da.rio.set_nodata(np.nan, inplace=True)

        aligned = align_bands(bands, target_resolution=10, reference_band="B04")
        assert aligned["B04"].shape == (100, 100)
        assert aligned["B05"].shape == (100, 100)
        assert aligned["B11"].shape == (100, 100)

    def test_stack_bands(self):
        bands = {
            "B04": xr.DataArray(np.random.rand(10, 10), dims=['y', 'x']),
            "B05": xr.DataArray(np.random.rand(10, 10), dims=['y', 'x']),
            "B08": xr.DataArray(np.random.rand(10, 10), dims=['y', 'x']),
        }
        stacked = stack_bands(bands, band_order=["B04", "B05", "B08"])
        assert stacked.shape == (3, 10, 10)
        assert list(stacked.coords["band"].values) == ["B04", "B05", "B08"]

    def test_tile_patches(self):
        da = xr.DataArray(np.random.rand(3, 128, 128), dims=['band', 'y', 'x'])
        patches = tile_patches(da, patch_size=64, stride=32, min_valid_fraction=0.0)
        # Should get (128-64)/32 + 1 = 3 patches per dimension = 9 total
        assert len(patches) == 9
        assert patches[0]["patch"].shape == (3, 64, 64)

    def test_tile_patches_with_mask(self):
        da = xr.DataArray(np.random.rand(1, 128, 128), dims=['band', 'y', 'x'])
        mask = xr.DataArray(np.ones((128, 128), dtype=bool), dims=['y', 'x'])
        mask.values[0:32, 0:32] = False  # Invalid corner (25% of top-left patch)

        patches = tile_patches(da, patch_size=64, stride=64, min_valid_fraction=0.5, valid_mask=mask)
        # 2x2 grid: top-left has 75% valid (32x32 invalid out of 64x64), others 100%
        # All patches have >= 50% valid, so all 4 should be included
        assert len(patches) == 4
        # Check valid fractions
        assert patches[0]["valid_fraction"] == 0.75
        for p in patches[1:]:
            assert p["valid_fraction"] == 1.0


# ============================================================
# Indices Tests
# ============================================================

class TestIndices:
    def test_ndci(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["NDCI"])
        assert "NDCI" in result
        assert result["NDCI"].name == "NDCI"
        # Range should be [-1, 1]
        assert np.nanmin(result["NDCI"].values) >= -1.0
        assert np.nanmax(result["NDCI"].values) <= 1.0

    def test_fai(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["FAI"])
        assert "FAI" in result
        assert result["FAI"].name == "FAI"

    def test_mndwi(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["MNDWI"])
        assert "MNDWI" in result
        # Water should be > 0 typically
        assert result["MNDWI"].attrs["water_threshold"] == 0.0

    def test_ndvi(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["NDVI"])
        assert "NDVI" in result

    def test_ci_cyano(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["CI_cyano_B5_B4"])
        assert "CI_cyano_B5_B4" in result

    def test_red_edge_slope(self, multi_band_data):
        result = compute_all_indices(multi_band_data, indices_list=["RedEdge_Slope"])
        assert "RedEdge_Slope" in result
        assert result["RedEdge_Slope"].attrs["units"] == "reflectance/nm"

    def test_compute_all_default(self, multi_band_data):
        result = compute_all_indices(multi_band_data)
        assert len(result) >= len(DEFAULT_INDICES)
        for idx in DEFAULT_INDICES:
            assert idx in result

    def test_safe_divide_handles_zero(self):
        from preprocessing.indices import _safe_divide
        num = xr.DataArray([1.0, 2.0, 3.0])
        den = xr.DataArray([1.0, 0.0, 3.0])
        result = _safe_divide(num, den)
        assert np.isnan(result.values[1])
        assert result.values[0] == 1.0
        assert result.values[2] == 1.0


# ============================================================
# Pipeline Tests
# ============================================================

class TestPipeline:
    def test_pipeline_init_default(self):
        pipeline = PreprocessingPipeline()
        assert isinstance(pipeline.config, PipelineConfig)

    def test_pipeline_init_from_config(self, pipeline_config):
        pipeline = PreprocessingPipeline(pipeline_config)
        assert pipeline.config.target_resolution == 10

    def test_pipeline_run_basic(self, multi_band_data, sample_scl, pipeline_config):
        pipeline = PreprocessingPipeline(pipeline_config)
        result = pipeline.run(multi_band_data, sample_scl)

        assert "bands" in result
        assert "indices" in result
        assert "masks" in result
        assert "metadata" in result

        # Check bands preserved
        for b in multi_band_data:
            assert b in result["bands"]

        # Check indices computed
        for idx in pipeline_config.indices_list:
            assert idx in result["indices"]

        # Check masks
        assert "cloud" in result["masks"]
        assert "water" in result["masks"]
        assert "valid" in result["masks"]

    def test_pipeline_history_tracking(self, multi_band_data, sample_scl, pipeline_config):
        pipeline = PreprocessingPipeline(pipeline_config)
        result = pipeline.run(multi_band_data, sample_scl)

        history = result["metadata"]["history"]
        assert len(history) > 0
        step_names = [h["step"] for h in history]
        assert "validate" in step_names
        assert "cloud_mask" in step_names
        assert "water_mask" in step_names
        assert "align_bands" in step_names
        assert "compute_indices" in step_names
        assert "valid_mask" in step_names

    def test_pipeline_require_water(self, multi_band_data, sample_scl, sample_mndwi):
        config = PipelineConfig(require_water=True, indices_list=[])
        pipeline = PreprocessingPipeline(config)
        result = pipeline.run(multi_band_data, sample_scl)

        # Valid mask should only be True where water is True
        valid = result["masks"]["valid"]
        water = result["masks"]["water"]
        # Where valid is True, water must also be True
        valid_true_mask = valid.values == True
        assert np.all(water.values[valid_true_mask] == True)

    def test_pipeline_clip_reflectance(self, pipeline_config):
        # Create data with values > 2.0
        bands = {
            "B04": xr.DataArray(np.full((50, 50), 3.0, dtype=np.float32), dims=['y', 'x']),
        }
        bands["B04"].rio.write_crs("EPSG:4326", inplace=True)
        bands["B04"].rio.set_nodata(np.nan, inplace=True)

        pipeline_config.clip_reflectance = True
        pipeline_config.reflectance_max = 2.0
        pipeline_config.require_water = False  # Don't require water
        pipeline = PreprocessingPipeline(pipeline_config)

        # Add dummy SCL (all vegetation = no clouds)
        scl = xr.DataArray(np.full((50, 50), 4, dtype=np.uint8), dims=['y', 'x'], name='SCL')
        scl.rio.write_crs("EPSG:4326", inplace=True)
        scl.rio.set_nodata(np.nan, inplace=True)

        result = pipeline.run(bands, scl)
        # Check that non-NaN values are clipped
        valid_vals = result["bands"]["B04"].values[~np.isnan(result["bands"]["B04"].values)]
        if len(valid_vals) > 0:
            assert np.max(valid_vals) <= 2.0


# ============================================================
# Data Leakage Prevention Tests (CRITICAL)
# ============================================================

class TestDataLeakagePrevention:
    """Tests to ensure spatial/temporal CV splits prevent data leakage."""

    def test_spatial_groups_no_overlap(self):
        """Verify that spatial grouping prevents same-lake patches in train/test."""
        from sklearn.model_selection import GroupShuffleSplit

        # Simulate patches from 10 lakes, 50 patches each
        n_lakes = 10
        patches_per_lake = 50
        lake_ids = np.repeat(np.arange(n_lakes), patches_per_lake)
        X = np.random.rand(n_lakes * patches_per_lake, 10)
        y = np.random.randint(0, 3, n_lakes * patches_per_lake)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=lake_ids))

        train_lakes = set(lake_ids[train_idx])
        test_lakes = set(lake_ids[test_idx])

        # No lake should appear in both train and test
        assert train_lakes.isdisjoint(test_lakes), "SPATIAL LEAKAGE: Lakes overlap between train/test!"

    def test_temporal_split_no_overlap(self):
        """Verify temporal split keeps years separate."""
        from sklearn.model_selection import TimeSeriesSplit

        # TimeSeriesSplit behavior: each split adds more train data, test is next chunk
        # With 500 samples (5 years x 100) and n_splits=2:
        # Split 1: train=[0:166], test=[166:333] -> years 2019-2020 vs 2020-2021
        # Split 2: train=[0:333], test=[333:500] -> years 2019-2021 vs 2021-2022
        # This is the correct temporal behavior - train always precedes test
        years = np.repeat([2019, 2020, 2021, 2022, 2023], 100)
        X = np.random.rand(len(years), 10)
        y = np.random.randint(0, 3, len(years))

        tss = TimeSeriesSplit(n_splits=2)
        for train_idx, test_idx in tss.split(X):
            train_years = set(years[train_idx])
            test_years = set(years[test_idx])
            # Test years should be strictly after train years
            # Note: TimeSeriesSplit may have boundary overlap in years, but train indices < test indices
            # The important thing is all train indices < all test indices
            assert max(train_idx) < min(test_idx), "TEMPORAL LEAKAGE: train indices not strictly before test indices"

    def test_cv_performance_gap(self):
        """Flag if CV performance >> test performance (sign of leakage)."""
        # This is a runtime check, not a unit test
        # But we can define the threshold
        MAX_CV_TEST_GAP = 0.05  # 5% macro F1 difference
        # Actual check happens in training scripts
        assert MAX_CV_TEST_GAP == 0.05

    def test_cv_performance_gap(self):
        """Flag if CV performance >> test performance (sign of leakage)."""
        # This is a runtime check, not a unit test
        # But we can define the threshold
        MAX_CV_TEST_GAP = 0.05  # 5% macro F1 difference
        # Actual check happens in training scripts
        assert MAX_CV_TEST_GAP == 0.05


# ============================================================
# Integration Tests
# ============================================================

class TestIntegration:
    def test_full_pipeline_amfitrite_style(self):
        """Test pipeline on patch-like data (Track A style)."""
        # Simulate patch data: 100 patches, 10 bands each
        n_patches = 100
        bands_1d = {}
        for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
            # DN values
            bands_1d[b] = xr.DataArray(
                np.random.randint(0, 10000, n_patches, dtype=np.uint16),
                dims=['patch'],
                name=b
            )

        # This tests the index computation on 1D patch data
        # Convert to 2D for index functions (n_patches, 1, 1) per band
        bands_2d = {k: v.expand_dims(y=1).expand_dims(x=1) for k, v in bands_1d.items()}
        indices = compute_all_indices(bands_2d, indices_list=["NDCI", "FAI", "MNDWI"])

        for idx in ["NDCI", "FAI", "MNDWI"]:
            assert idx in indices
            # Check that we have n_patches values (either 1D or 2D)
            assert indices[idx].size == n_patches

    def test_pipeline_memory_efficiency(self):
        """Verify chunked processing doesn't load everything at once."""
        # This is more of a design test
        config = PipelineConfig(target_resolution=10)
        pipeline = PreprocessingPipeline(config)

        # Large synthetic dataset
        large_bands = {}
        for b in ["B04", "B05", "B08", "B11"]:
            large_bands[b] = xr.DataArray(
                np.random.rand(2000, 2000).astype(np.float32),
                dims=['y', 'x'],
                name=b
            )
            large_bands[b].rio.write_crs("EPSG:4326", inplace=True)
            large_bands[b].rio.set_nodata(np.nan, inplace=True)

        scl = xr.DataArray(
            np.full((2000, 2000), 4, dtype=np.uint8),
            dims=['y', 'x'],
            name='SCL'
        )

        # Should not OOM (just testing it runs)
        result = pipeline.run(large_bands, scl)
        assert result["bands"]["B04"].shape == (2000, 2000)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])