import re
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import photon_mosaic.extractors as extractors_module
from photon_mosaic.core import BaseImaging, geometry_table
from photon_mosaic.core.tests.test_geometry import _rows
from photon_mosaic.extractors import ScanImageMultiROIImagingExtractor
from photon_mosaic.extractors.roiextractors import (
    _BaseROIExtractorImaging,
    _BaseROIExtractorImagingEpoch,
    get_classes_and_functions_to_import,
    read_scan_image_multi_roi_fields,
)

# --------------- Helpers ---------------


def _make_mock_imaging_extractor(num_samples=100, shape=(64, 64), sampling_frequency=30.0):
    """Create a mock ImagingExtractor from roiextractors."""
    mock = MagicMock()
    mock.get_num_samples.return_value = num_samples
    mock.get_sample_shape.return_value = shape
    mock.get_sampling_frequency.return_value = sampling_frequency
    mock.get_series.return_value = np.random.default_rng(0).random((num_samples, *shape))
    mock.get_dtype.return_value = np.dtype("float64")
    # A bare MagicMock has every attribute; most extractors do not list ROIs, so neither does this mock.
    del mock.get_available_rois
    return mock


# --------------- _BaseROIExtractorImagingEpoch ---------------


def test_epoch_get_num_samples():
    mock_extractor = _make_mock_imaging_extractor(num_samples=200)
    epoch = _BaseROIExtractorImagingEpoch(mock_extractor)

    assert epoch.get_num_samples() == 200
    mock_extractor.get_num_samples.assert_called_once()


def test_epoch_get_series_delegates_to_extractor():
    mock_extractor = _make_mock_imaging_extractor()
    epoch = _BaseROIExtractorImagingEpoch(mock_extractor)

    epoch.get_series(start_frame=10, end_frame=50)
    mock_extractor.get_series.assert_called_once_with(10, 50)


def test_epoch_get_series_slices_planes_when_provided():
    mock_extractor = _make_mock_imaging_extractor()
    # Return 4D data (frames, H, W, planes)
    data_4d = np.random.default_rng(0).random((40, 64, 64, 3))
    mock_extractor.get_series.return_value = data_4d
    epoch = _BaseROIExtractorImagingEpoch(mock_extractor)

    result = epoch.get_series(start_frame=10, end_frame=50, plane_indices=[0, 2])
    assert result.shape[-1] == 2
    np.testing.assert_array_equal(result[..., 0], data_4d[..., 0])
    np.testing.assert_array_equal(result[..., 1], data_4d[..., 2])


def test_epoch_get_series_adds_plane_axis_for_3d_data():
    mock_extractor = _make_mock_imaging_extractor()
    data_3d = np.random.default_rng(0).random((40, 64, 64))
    mock_extractor.get_series.return_value = data_3d
    epoch = _BaseROIExtractorImagingEpoch(mock_extractor)

    result = epoch.get_series(start_frame=10, end_frame=50, plane_indices=[0])
    # 3D data should be expanded to 4D and then sliced
    assert result.shape == (40, 64, 64, 1)


# --------------- _BaseROIExtractorImaging ---------------


@patch("photon_mosaic.extractors.roiextractors.imaging_extractor_dict")
def test_base_roi_extractor_imaging_init(mock_dict):
    mock_extractor = _make_mock_imaging_extractor()
    mock_class = MagicMock(return_value=mock_extractor)
    mock_dict.__getitem__ = MagicMock(return_value=mock_class)

    imaging = _BaseROIExtractorImaging(imaging_name="TestExtractor", file_path="/fake/path.tif")

    assert isinstance(imaging, BaseImaging)
    assert imaging.sampling_frequency == 30.0
    assert imaging.shape[:2] == (64, 64)
    assert imaging.get_num_epochs() == 1
    assert "TestExtractor" in imaging.name
    assert imaging._kwargs == {"file_path": "/fake/path.tif"}


# --------------- get_classes_and_functions_to_import ---------------


def test_get_classes_and_functions_returns_lists():
    classes, functions = get_classes_and_functions_to_import()
    assert isinstance(classes, list)
    assert isinstance(functions, list)
    assert len(classes) == len(functions)


def test_dynamic_classes_inherit_from_base():
    classes, _ = get_classes_and_functions_to_import()
    for cls in classes:
        assert issubclass(cls, _BaseROIExtractorImaging)


def test_dynamic_read_functions_have_read_prefix():
    _, functions = get_classes_and_functions_to_import()
    for func in functions:
        assert func.__name__.startswith("read_"), f"Expected read_ prefix, got {func.__name__}"


def test_dynamic_read_function_names_are_snake_case():
    _, functions = get_classes_and_functions_to_import()
    snake_case_pattern = re.compile(r"^read_[a-z][a-z0-9_]*$")
    for func in functions:
        assert snake_case_pattern.match(func.__name__), f"'{func.__name__}' is not snake_case"


def test_dynamic_read_function_names_do_not_contain_extractor():
    _, functions = get_classes_and_functions_to_import()
    for func in functions:
        assert "_extractor" not in func.__name__, f"'{func.__name__}' should not contain '_extractor'"


def test_dynamic_class_names_match_extractor_dict():
    from roiextractors.extractorlist import imaging_extractor_dict

    classes, _ = get_classes_and_functions_to_import()
    class_names = {cls.__name__ for cls in classes}
    assert class_names == set(imaging_extractor_dict.keys())


def test_dynamic_class_round_trips_through_dict(tmp_path):
    import tifffile

    from photon_mosaic.core import BaseImaging
    from photon_mosaic.extractors import read_tiff_imaging

    data = np.random.default_rng(0).integers(0, 100, (10, 8, 8), dtype=np.uint16)
    file_path = tmp_path / "movie.tif"
    tifffile.imwrite(file_path, data)

    imaging = read_tiff_imaging(file_path=file_path, sampling_frequency=30.0)
    loaded = BaseImaging.from_dict(imaging.to_dict())

    assert type(loaded) is type(imaging)
    np.testing.assert_array_equal(loaded.get_series(), imaging.get_series())


# --------------- geometry from get_available_rois ---------------

# Shaped like roiextractors 0.11.0 `get_available_rois` output on a real mesoscope file; names can repeat.
ROI_ENTRIES = [
    {
        "roi_index": 0,
        "name": "ROI 7",
        "uuid": "AEF0E4BD9382753E",
        "center_xy_um": (-1468.2285714, -127.232142855),
        "size_xy_um": (699.975, 699.975),
    },
    {
        "roi_index": 1,
        "name": "ROI 3",
        "uuid": "F30594C7CA58209F",
        "center_xy_um": (1118.30357145, -578.1250000499999),
        "size_xy_um": (699.975, 699.975),
    },
    {
        "roi_index": 2,
        "name": "ROI 3",
        "uuid": "AEF4579E650B8C92",
        "center_xy_um": (1064.7321429, -1278.10000005),
        "size_xy_um": (699.975, 699.975),
    },
]


@pytest.fixture
def multiroi_upstream():
    """Patch the roiextractors lookup with a mock multi-ROI class whose instances and class list ROI_ENTRIES."""
    extractor = _make_mock_imaging_extractor()
    extractor.file_path = "/fake/first_file.tif"
    upstream = MagicMock(return_value=extractor)
    # `get_available_rois` is a static method upstream: the class and its instances share it.
    upstream.get_available_rois = extractor.get_available_rois = MagicMock(return_value=ROI_ENTRIES)
    lookup = {"ScanImageMultiROIImagingExtractor": upstream}
    with patch("photon_mosaic.extractors.roiextractors.imaging_extractor_dict", lookup):
        yield upstream


def test_geometry_filled_from_matching_roi_entry(multiroi_upstream):
    imaging = ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif", roi_index=1)

    assert imaging.geometry == {
        "field_name": "ROI 3",
        "field_uuid": "F30594C7CA58209F",
        "units": "um",
        "reference_frame": "scanimage_scan_center",
        "center_xy": [1118.30357145, -578.1250000499999],
        "size_xy": [699.975, 699.975],
        "microns_per_unit": 1.0,
        "affine": None,
    }


def test_geometry_without_roi_index_on_single_roi_file_uses_first_entry(multiroi_upstream):
    multiroi_upstream.get_available_rois.return_value = ROI_ENTRIES[:1]

    imaging = ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif")

    assert imaging.geometry["field_name"] == "ROI 7"


def test_geometry_missing_uuid_stored_as_none(multiroi_upstream):
    # ScanImage 2018a and earlier record no ROI UUID.
    multiroi_upstream.get_available_rois.return_value = [{**ROI_ENTRIES[0], "uuid": None}]

    imaging = ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif", roi_index=0)

    assert imaging.geometry["field_uuid"] is None


def test_geometry_roi_list_read_from_file_the_extractor_keeps(multiroi_upstream):
    ScanImageMultiROIImagingExtractor(file_paths=["/fake/first_file.tif", "/fake/second_file.tif"], roi_index=0)

    multiroi_upstream.get_available_rois.assert_called_once_with("/fake/first_file.tif")


def test_geometry_warns_about_missing_affine_with_same_text_for_every_field(multiroi_upstream):
    with pytest.warns(UserWarning, match="affine") as records:
        ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif", roi_index=0)
        ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif", roi_index=1)

    # Identical text lets Python's default filter show the warning once per session.
    assert len({str(record.message) for record in records if "affine" in str(record.message)}) == 1


def test_geometry_rebuilt_after_round_trip_through_dict(multiroi_upstream):
    imaging = ScanImageMultiROIImagingExtractor(file_path="/fake/first_file.tif", roi_index=1)

    loaded = BaseImaging.from_dict(imaging.to_dict())

    assert type(loaded) is ScanImageMultiROIImagingExtractor
    assert loaded.geometry == imaging.geometry


@patch("photon_mosaic.extractors.roiextractors.imaging_extractor_dict")
def test_extractor_without_roi_list_keeps_geometry_none_and_does_not_warn(mock_dict, recwarn):
    mock_dict.__getitem__ = MagicMock(return_value=MagicMock(return_value=_make_mock_imaging_extractor()))

    imaging = _BaseROIExtractorImaging(imaging_name="TestExtractor", file_path="/fake/path.tif")

    assert imaging.geometry is None
    assert not [record for record in recwarn if "affine" in str(record.message)]


# --------------- read_scan_image_multi_roi_fields ---------------


def test_read_fields_builds_one_field_per_roi_entry_in_order(multiroi_upstream):
    fields = read_scan_image_multi_roi_fields("/fake/first_file.tif", channel_name="Channel 1")

    # Names repeat within a file ("ROI 3" twice), so order is checked by uuid too.
    assert [field.geometry["field_name"] for field in fields] == ["ROI 7", "ROI 3", "ROI 3"]
    assert [field.geometry["field_uuid"] for field in fields] == [entry["uuid"] for entry in ROI_ENTRIES]
    assert [(call.kwargs["channel_name"], call.kwargs["roi_index"]) for call in multiroi_upstream.call_args_list] == [
        ("Channel 1", 0),
        ("Channel 1", 1),
        ("Channel 1", 2),
    ]


def test_read_fields_output_tabulates_with_geometry_table(multiroi_upstream):
    rows = _rows(geometry_table(read_scan_image_multi_roi_fields("/fake/first_file.tif")))

    expected_center_x = [entry["center_xy_um"][0] for entry in ROI_ENTRIES]
    assert [row["center_x"] for row in rows] == expected_center_x
    # microns_per_unit = 1.0, so the micron columns repeat the micrometer values.
    assert [row["center_x_um"] for row in rows] == expected_center_x


def test_package_exports_read_fields():
    assert extractors_module.read_scan_image_multi_roi_fields is read_scan_image_multi_roi_fields
    assert "read_scan_image_multi_roi_fields" in extractors_module.__all__
