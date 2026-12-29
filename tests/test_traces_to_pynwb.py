from pathlib import Path
from typing import Any, cast

from pynwb import NWBHDF5IO, NWBFile

from examples.traces_to_pynwb import run_example


def test_traces_to_pynwb_example_maps_filtered_columns_to_masks(
    tmp_path: Path,
) -> None:
    first = run_example(tmp_path)
    second = run_example(tmp_path)

    for summary in (first, second):
        assert summary["total_rois"] == 4
        assert summary["kept_rois"] == 2
        assert summary["raw_traces_shape"] == (16, 4)
        assert summary["filtered_traces_shape"] == (16, 2)
        assert summary["kept_segmentation_rows"] == [1, 3]
        mapping = summary["mapping"]
        assert isinstance(mapping, list)
        assert [row["trace_column"] for row in mapping] == [0, 1]
        assert [row["segmentation_row"] for row in mapping] == [1, 3]

    with NWBHDF5IO(path=str(first["nwb_output"]), mode="r") as io:
        nwbfile = io.read()
        assert isinstance(nwbfile, NWBFile)
        ophys = cast(Any, nwbfile).processing["ophys"]
        rrs = ophys["Fluorescence"]["RoiResponseSeries"]
        assert rrs.data.shape == (16, 2)
        assert [int(row) for row in rrs.rois.data[:]] == [1, 3]
        assert len(rrs.rois.table) == 4
