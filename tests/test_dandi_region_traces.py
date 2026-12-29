from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import zarr
from pynwb import NWBHDF5IO, NWBFile

import neuroflow
from examples.dandi_region_traces import (
    DEFAULT_OUTPUT_ROOT,
    MOVIE_SHAPE,
    RegionTracesConfig,
    export_traces_to_nwb,
    parse_args,
)
from neuroflow.adapters import SegmentationFunctionAdapter, SegmentationTaskOutput
from neuroflow.source.array import ArraySource


def test_region_traces_defaults_match_the_measured_configuration() -> None:
    """Pin the defaults the README/docs transfer numbers were measured with."""
    config, record = parse_args([])

    assert config == RegionTracesConfig()
    assert record is None
    assert config.block_size == 32_768
    assert config.backend == "remfile"
    assert config.projection_frames == 96
    assert (config.height, config.width) == (256, 256)
    assert config.output_root == DEFAULT_OUTPUT_ROOT
    # The documented region must stay chunk-aligned to the 128-pixel chunks.
    assert config.y_start % 128 == 0
    assert config.x_start % 128 == 0
    assert config.y_start + config.height <= MOVIE_SHAPE[1]
    assert config.x_start + config.width <= MOVIE_SHAPE[2]


def test_region_traces_arguments_round_trip(tmp_path: Path) -> None:
    output_root = tmp_path / "region"
    record = tmp_path / "record.json"
    config, record_path = parse_args(
        [
            "--y-start",
            "256",
            "--x-start",
            "0",
            "--height",
            "128",
            "--width",
            "128",
            "--projection-frames",
            "32",
            "--backend",
            "lindi",
            "--cellpose-device",
            "cpu",
            "--block-size",
            "65536",
            "--output-root",
            str(output_root),
            "--record",
            str(record),
        ]
    )

    assert config == RegionTracesConfig(
        y_start=256,
        x_start=0,
        height=128,
        width=128,
        projection_frames=32,
        backend="lindi",
        cellpose_device="cpu",
        block_size=65536,
        output_root=output_root,
    )
    assert record_path == record


@pytest.mark.parametrize(
    "arguments",
    [
        ["--y-start", "100"],
        ["--x-start", "70"],
    ],
)
def test_region_traces_rejects_unaligned_regions(arguments: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(arguments)


def test_export_traces_to_nwb_maps_filtered_columns_to_masks(
    tmp_path: Path,
) -> None:
    movie_data = np.zeros((4, 4, 4), dtype=np.float32)
    movie_data[:, 0, 0] = [10.0, 20.0, 30.0, 40.0]  # 1 pixel (filtered out)
    movie_data[:, 1:3, 1:3] = np.array([1.0, 2.0, 3.0, 4.0])[:, None, None]  # 4 px
    movie_data[:, 3, 2:4] = np.array([5.0, 6.0, 7.0, 8.0])[:, None]  # 2 px (kept)

    movie_path = tmp_path / "movie.zarr"
    group = zarr.open_group(str(movie_path), mode="w")
    group.create_dataset("movie", data=movie_data)
    movie_source = ArraySource(movie_path, component="movie", axes=("time", "y", "x"))
    movie = neuroflow.NeuroArray(movie_source, movie_source.select())

    proj_path = tmp_path / "proj.zarr"
    proj = np.mean(
        movie,
        axis="time",  # pyright: ignore[reportCallIssue, reportArgumentType]
    ).astype(np.float32).persist(proj_path)

    def fake_segment(_image: np.ndarray) -> SegmentationTaskOutput:
        mask = np.zeros((4, 4), dtype=np.uint32)
        mask[0, 0] = 1
        mask[1:3, 1:3] = 2
        mask[3, 2:4] = 3
        objects = pd.DataFrame(
            {"label_id": [1, 2, 3], "voxel_count": [1, 4, 2]}
        )
        return SegmentationTaskOutput(mask, objects)

    seg_path = tmp_path / "seg.zarr"
    proj.segment(
        SegmentationFunctionAdapter(function=fake_segment, name="fake", version="1"),
        output=seg_path,
        tile_shape=proj.shape,
        axes=proj.axes,
    )
    label_source, label_sel = neuroflow.open_array(seg_path, component="labels")
    labels = neuroflow.NeuroArray(label_source, label_sel)

    traces_path = tmp_path / "traces.zarr"
    traces = movie.extract_traces(labels, output=traces_path, time_chunk=2)
    traces.close()
    labels.close()
    proj.close()
    movie.close()

    nwb_path = tmp_path / "region-traces.nwb"
    mapping = export_traces_to_nwb(
        seg_path=seg_path,
        traces_path=traces_path,
        output_nwb=nwb_path,
        min_voxels=2,
    )

    assert [row["trace_column"] for row in mapping] == [0, 1]
    assert [row["segmentation_row"] for row in mapping] == [1, 2]

    seg_labels = (
        neuroflow.open_result(seg_path).arrays["labels"].as_dask_array().compute()
    )
    with NWBHDF5IO(path=str(nwb_path), mode="r") as io:
        nwbfile = io.read()
        assert isinstance(nwbfile, NWBFile)
        ophys = cast(Any, nwbfile).processing["ophys"]
        rrs = ophys["Fluorescence"]["RoiResponseSeries"]
        ps = rrs.rois.table
        assert rrs.data.shape == (4, 2)
        assert [int(r) for r in rrs.rois.data[:]] == [1, 2]
        assert len(ps) == 3
        for col, seg_row in enumerate([1, 2]):
            mask = np.asarray(ps["image_mask"][seg_row], dtype=bool)
            label_id = int(ps["label_id"][seg_row])
            np.testing.assert_array_equal(mask, seg_labels == label_id)
            np.testing.assert_allclose(
                rrs.data[:, col], movie_data[:, mask].mean(axis=1)
            )
