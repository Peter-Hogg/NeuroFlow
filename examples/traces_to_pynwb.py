"""Map NeuroFlow (time, cell) traces back to segmentation masks and PyNWB ROIs.

Run from the repository root with::

    uv run python -m examples.traces_to_pynwb

NeuroFlow writes ``(time, cell)`` traces alongside ``cell_ids`` and
``timestamps`` coordinate arrays.  Each column ``k`` in ``traces`` corresponds
to global label ``cell_ids[k]`` in the segmentation ``labels`` array and
``objects`` table (whether produced by ``projection.cellpose(...)`` or any
``SegmentationFunctionAdapter``).

This network-free example:

1. Creates a small synthetic ``TwoPhotonSeries`` NWB-Zarr movie with four ROIs.
2. Computes a temporal mean projection, segments it into dense global labels
   plus an object table, and extracts ``(time, cell)`` mean traces.
3. Populates a PyNWB ``PlaneSegmentation`` table with one row per ROI mask and
   records the ``label_id`` for each row.
4. Filters out small or inactive ROIs, keeping the ``PlaneSegmentation`` row
   index for every retained trace column via ``create_roi_table_region(...)``.
5. Writes an ``RoiResponseSeries`` to NWB and verifies on reopen that every
   filtered trace column maps back to its exact segmentation row and binary
   mask.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from hdmf_zarr import NWBZarrIO, ZarrDataIO
from pynwb import NWBHDF5IO, NWBFile
from pynwb.ophys import (
    Fluorescence,
    ImageSegmentation,
    OpticalChannel,
    RoiResponseSeries,
    TwoPhotonSeries,
)
from scipy import ndimage

import neuroflow
from neuroflow.adapters import SegmentationFunctionAdapter, SegmentationTaskOutput
from neuroflow.selection import NWBQuery


def _build_synthetic_movie() -> tuple[np.ndarray, float]:
    """Return a (time, y, x) synthetic movie with four distinct ROIs."""
    n_frames, height, width = 16, 12, 12
    rate = 10.0
    t = np.arange(n_frames, dtype=np.float32)
    movie = np.full((n_frames, height, width), 5.0, dtype=np.float32)

    # ROI 1 (top-left): tiny 2-pixel spot -> dropped by area filter
    movie[:, 1:2, 1:3] = 50.0 + 15.0 * np.sin(0.6 * t)[:, None, None]

    # ROI 2 (top-right): 3x3 active cell -> retained
    movie[:, 1:4, 8:11] = 60.0 + 25.0 * np.sin(0.5 * t + 0.3)[:, None, None]

    # ROI 3 (bottom-left): 3x3 static/flat bright artifact -> dropped by std filter
    movie[:, 8:11, 1:4] = 80.0

    # ROI 4 (bottom-right): 3x3 active cell -> retained
    movie[:, 8:11, 8:11] = 55.0 + 20.0 * np.cos(0.4 * t)[:, None, None]

    return movie, rate


def _create_nwb_with_imaging_plane(
    *, identifier: str, description: str
) -> tuple[NWBFile, object]:
    nwbfile = NWBFile(
        session_description=description,
        identifier=identifier,
        session_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        session_id="traces-to-pynwb-example",
    )
    device = nwbfile.create_device(
        name="Microscope",
        description="Synthetic two-photon microscope",
    )
    optical_channel = OpticalChannel(
        name="OpticalChannel",
        description="Green emission channel",
        emission_lambda=510.0,
    )
    imaging_plane = nwbfile.create_imaging_plane(
        name="ImagingPlane",
        optical_channel=optical_channel,
        imaging_rate=10.0,
        description="Synthetic 2-D imaging plane",
        device=device,
        excitation_lambda=920.0,
        indicator="GCaMP",
        location="cortex",
    )
    return nwbfile, imaging_plane


def create_demo_source(path: Path) -> np.ndarray:
    """Create a small chunked TwoPhotonSeries NWB-Zarr source if absent."""
    movie, rate = _build_synthetic_movie()
    if path.exists():
        return movie

    nwbfile, imaging_plane = _create_nwb_with_imaging_plane(
        identifier="neuroflow-traces-to-pynwb-source",
        description="Synthetic optical physiology source for ROI trace mapping",
    )
    nwbfile.add_acquisition(
        TwoPhotonSeries(
            name="TwoPhotonSeries",
            imaging_plane=imaging_plane,  # type: ignore[arg-type]
            data=ZarrDataIO(movie, chunks=(8, 12, 12)),
            unit="a.u.",
            rate=rate,
        )
    )
    with NWBZarrIO(path, mode="w") as io:
        io.write(nwbfile)
    return movie


def _segment_projection(image: np.ndarray) -> SegmentationTaskOutput:
    """Connected-component stand-in matching CellposeAdapter's output schema.

    In a real workflow, replace ``projection.segment(...)`` with::

        labels = projection.cellpose(
            pretrained_model="cpsam",
            output=seg_path,
            memory_limit="4 GiB",
        )

    Both produce the exact same ``labels`` Zarr array (collision-free uint64
    global IDs) and ``objects`` Parquet table.
    """
    labeled, n_objects = ndimage.label(image > 20.0)
    labels = np.asarray(labeled, dtype=np.uint32)
    records: list[dict[str, int | float]] = []
    for label_id in range(1, int(n_objects) + 1):
        ys, xs = np.nonzero(labels == label_id)
        records.append(
            {
                "label_id": label_id,
                "voxel_count": int(len(ys)),
                "centroid_0": float(ys.mean()),
                "bbox_min_0": int(ys.min()),
                "bbox_max_0": int(ys.max()) + 1,
                "centroid_1": float(xs.mean()),
                "bbox_min_1": int(xs.min()),
                "bbox_max_1": int(xs.max()) + 1,
            }
        )
    return SegmentationTaskOutput(labels, pd.DataFrame.from_records(records))


def run_example(
    workdir: Path,
    *,
    min_voxels: int = 4,
    min_trace_std: float = 1.0,
) -> dict[str, object]:
    """Run segmentation + trace extraction, filter ROIs, and write PyNWB."""
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / "ophys_source.nwb.zarr"
    projection_path = workdir / "projection.zarr"
    seg_path = workdir / "segmentation.zarr"
    traces_path = workdir / "traces.zarr"
    nwb_output_path = workdir / "filtered_traces.nwb"

    raw_movie = create_demo_source(source_path)

    # 1. Standard NeuroFlow pipeline: projection -> segmentation -> traces.
    with neuroflow.open_source(source_path) as source:
        selection = source.select(NWBQuery(neurodata_type="TwoPhotonSeries"))
        movie = neuroflow.NeuroArray(source, selection)

        projection = np.mean(
            movie,
            axis="time",  # pyright: ignore[reportCallIssue, reportArgumentType]
        ).astype(np.float32)
        persisted_projection = projection.persist(projection_path)

        adapter = SegmentationFunctionAdapter(
            function=_segment_projection,
            name="connected-components",
            version="1",
        )
        persisted_projection.segment(
            adapter,
            output=seg_path,
            tile_shape=persisted_projection.shape,
            axes=persisted_projection.axes,
        )
        label_source, label_selection = neuroflow.open_array(
            seg_path, component="labels", verify=True
        )
        labels = neuroflow.NeuroArray(label_source, label_selection)

        traces = movie.extract_traces(labels, output=traces_path, time_chunk=8)
        traces.close()
        labels.close()
        persisted_projection.close()

    # 2. Load traces alongside their (time, cell) coordinates and segmentation.
    trace_result = neuroflow.open_result(traces_path)
    assert trace_result.verify().valid
    trace_matrix = trace_result.arrays["traces"].as_dask_array().compute()
    cell_ids = trace_result.coordinates["cell"].as_dask_array().compute()
    timestamps = trace_result.coordinates["time"].as_dask_array().compute()

    seg_result = neuroflow.open_result(seg_path)
    assert seg_result.verify().valid
    label_image = seg_result.arrays["labels"].as_dask_array().compute()
    objects = seg_result.tables["objects"].as_dask_dataframe().compute()
    objects_by_id = objects.set_index("label_id")

    # 3. Build a PyNWB PlaneSegmentation with one row per segmented ROI.
    out_nwb, imaging_plane = _create_nwb_with_imaging_plane(
        identifier="neuroflow-traces-to-pynwb-output",
        description="Filtered NeuroFlow traces linked to PlaneSegmentation masks",
    )
    ophys_module = out_nwb.create_processing_module(
        name="ophys",
        description="Optical physiology segmentation and fluorescence traces",
    )
    img_seg = ImageSegmentation(name="ImageSegmentation")
    ophys_module.add(img_seg)
    plane_seg = img_seg.create_plane_segmentation(
        name="PlaneSegmentation",
        description="Segmentation masks imported from NeuroFlow",
        imaging_plane=imaging_plane,  # type: ignore[arg-type]
    )
    plane_seg.add_column(
        name="label_id",
        description="Global uint64 label ID from NeuroFlow segmentation",
    )
    plane_seg.add_column(
        name="voxel_count",
        description="Number of pixels in the ROI mask",
    )

    # Keep an explicit mapping from each NeuroFlow label_id to its
    # PlaneSegmentation row index.
    label_to_seg_row: dict[int, int] = {}
    for seg_row, raw_label_id in enumerate(cell_ids):
        label_id = int(raw_label_id)
        mask = (label_image == label_id).astype(np.float32)
        voxel_count = int(objects_by_id.loc[label_id, "voxel_count"])
        plane_seg.add_roi(
            image_mask=mask,
            label_id=label_id,
            voxel_count=voxel_count,
        )
        label_to_seg_row[label_id] = seg_row

    # 4. Filter trace columns while preserving each column's PlaneSegmentation
    #    row index in a DynamicTableRegion.
    kept_columns: list[int] = []
    kept_seg_rows: list[int] = []
    for col_idx, raw_label_id in enumerate(cell_ids):
        label_id = int(raw_label_id)
        voxel_count = int(objects_by_id.loc[label_id, "voxel_count"])
        trace_std = float(np.std(trace_matrix[:, col_idx]))
        if voxel_count >= min_voxels and trace_std >= min_trace_std:
            kept_columns.append(col_idx)
            kept_seg_rows.append(label_to_seg_row[label_id])

    filtered_traces = trace_matrix[:, kept_columns]
    roi_table_region = plane_seg.create_roi_table_region(
        region=kept_seg_rows,
        description="ROIs retained after area and activity filtering",
    )
    fluorescence = Fluorescence()
    ophys_module.add(fluorescence)
    fluorescence.add_roi_response_series(
        RoiResponseSeries(
            name="RoiResponseSeries",
            data=filtered_traces,
            rois=roi_table_region,
            unit="a.u.",
            timestamps=timestamps,
        )
    )

    with NWBHDF5IO(nwb_output_path, mode="w") as io:
        io.write(out_nwb)

    # 5. Reopen the NWB file and verify that each filtered trace column maps
    #    back to its exact PlaneSegmentation row, mask, and NeuroFlow label_id.
    mapping_rows: list[dict[str, object]] = []
    with NWBHDF5IO(nwb_output_path, mode="r") as io:
        reopened = io.read()
        rrs = reopened.processing["ophys"]["Fluorescence"]["RoiResponseSeries"]
        ps = rrs.rois.table
        reopened_data = np.asarray(rrs.data[:])
        reopened_rows = [int(row) for row in rrs.rois.data[:]]

        for col_idx, seg_row in enumerate(reopened_rows):
            mask = np.asarray(ps["image_mask"][seg_row], dtype=bool)
            label_id = int(ps["label_id"][seg_row])
            np.testing.assert_array_equal(mask, label_image == label_id)
            np.testing.assert_allclose(
                reopened_data[:, col_idx],
                raw_movie[:, mask].mean(axis=1),
                rtol=1e-5,
                atol=1e-5,
            )
            mapping_rows.append(
                {
                    "trace_column": col_idx,
                    "segmentation_row": seg_row,
                    "label_id": label_id,
                    "voxel_count": int(ps["voxel_count"][seg_row]),
                }
            )

    return {
        "total_rois": int(len(cell_ids)),
        "kept_rois": int(len(kept_columns)),
        "raw_traces_shape": tuple(int(v) for v in trace_matrix.shape),
        "filtered_traces_shape": tuple(int(v) for v in filtered_traces.shape),
        "kept_segmentation_rows": kept_seg_rows,
        "mapping": mapping_rows,
        "nwb_output": str(nwb_output_path),
    }


def main() -> None:
    summary = run_example(Path(__file__).parent / "_output" / "traces-to-pynwb")
    print(f"Total segmented ROIs: {summary['total_rois']}")
    print(f"Filtered traces shape: {summary['filtered_traces_shape']}")
    print(f"Retained PlaneSegmentation rows: {summary['kept_segmentation_rows']}")
    print(f"NWB output: {summary['nwb_output']}")
    print("Column -> PlaneSegmentation row -> NeuroFlow label_id:")
    for entry in summary["mapping"]:  # type: ignore[union-attr]
        print(
            f"  col {entry['trace_column']} -> "
            f"row {entry['segmentation_row']} "
            f"(label_id={entry['label_id']}, pixels={entry['voxel_count']})"
        )


if __name__ == "__main__":
    main()
