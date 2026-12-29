# Runnable examples

At a glance:

| Example | Network | Data moved | Extras | Runtime |
|---|---|---|---|---|
| `local_nwb_zarr` | none | ~1 MiB, generated locally | none | seconds |
| `traces_to_pynwb` | none | ~1 MiB, generated locally | none | seconds |
| `dandi_hdf5` | DANDI | bounded region (~MiB) | none | seconds–minutes |
| `dandi_region_traces` | DANDI | ~504 MB (13% of movie) | `cellpose` | ~30–60 min |
| `dandi_fish_projection` | DANDI | ~GBs (50 frames × 29 planes) | none | minutes–hour |
| `dandi_fish_reference_volume` | DANDI | bounded | none | minutes |
| `dandi_dual_channel_cells` | DANDI | bounded, budgeted | `cellpose` (optional) | minutes |

No example requires a GPU: Cellpose runs on CPU with a larger memory target,
and the planner refuses up front rather than exceeding a budget.

## Local NWB-Zarr

Run the complete example from the repository root:

```bash
uv run python -m examples.local_nwb_zarr
```

The script creates a tiny, chunked NWB-Zarr source locally, selects its movie
without reading the numerical chunks, and builds four Dask tasks. Each task reads
one bounded time block and passes a NumPy array to the user-defined
`scale_block` function. NeuroFlow persists the blocks to Zarr with provenance
and completion manifests, verifies their checksums, exercises resume, and
reopens the output as a lazy Dask array.

All generated files live in `examples/_output/`, which is ignored by Git. The
example uses only NeuroFlow's core dependencies and never accesses the network.

## Mapping traces back to segmentation masks and PyNWB ROIs

```bash
uv run python -m examples.traces_to_pynwb
```

NeuroFlow stores extracted traces as a `(time, cell)` array alongside
`timestamps` and `cell_ids` coordinate arrays, accessible via
`neuroflow.open_result(traces_path).coordinates["cell"]`. Column `k` of
`traces` corresponds to global label `cell_ids[k]` in the segmentation
`labels` array and `objects` table (whether produced by
`projection.cellpose(...)` or `SegmentationFunctionAdapter`).

This network-free example runs a small synthetic `TwoPhotonSeries` through
projection, segmentation, and `extract_traces`, populates a PyNWB
`PlaneSegmentation` table with one row per ROI mask (including its NeuroFlow
`label_id`), filters out small and inactive ROIs, and links the filtered
`(time, cell)` trace columns back to their exact `PlaneSegmentation` row
indices via `plane_seg.create_roi_table_region(region=kept_seg_rows, ...)`
inside a `RoiResponseSeries`. On reopen, it verifies that every filtered trace
column resolves back to the exact Cellpose/segmentation mask and source-movie
mean.

## Remote NWB-HDF5 from DANDI

```bash
uv run python -m examples.dandi_hdf5
```

This example requires public internet access. It pins DANDI:000049 version
`0.230223.1424` and asset
`sub-760940732/sub-760940732_ses-798500537_behavior+ophys.nwb` (27.8 MB). The
asset was chosen because it is the smallest recording in that version. The
example selects only `max_project`, a `1 x 512 x 512` float32 dataset. It first
asks Dask for one logical `128 x 128` block and saves that block as
`examples/_output/dandi-hdf5-preview.png`. It then runs one bounded task
(~1 MiB of numerical input) before persisting and verifying a local Zarr result.

The HDF5 file is opened with the PyNWB-recommended `remfile` HTTP range reader,
using 256 KiB minimum requests and a bounded 64 MiB in-memory cache. NeuroFlow
does not download it to local disk or convert the whole file to an in-memory
array. HDF5 metadata discovery can still make many small remote requests, and
this asset's datasets are contiguous rather than physically chunked.
`--block-size` tunes the minimum request and `--cache-size-mib` bounds the cache;
neither makes HDF5 datasets physically chunked or increases the selected work.
`--preview-size` changes the logical Dask block used for the PNG and is capped at
512 pixels. Run `uv run python -m examples.dandi_hdf5 --help` for all options.

## Whole-brain zebrafish median projection

```bash
uv run python -m examples.dandi_fish_projection
```

This example uses Misha Ahrens' DANDI:000350 version `0.240822.1759`. It pins
the smallest recording in that Dandiset, a 150 GB NWB-HDF5 asset, and selects
the real `NeuronOnePhotonSeries` calcium movie with shape
`3065 x 888 x 2048 x 29` (`time, y, x, z`).

The movie axes are `(time, y, x, z)`. The example bounds the selection to the
first 50 time frames and describes the projection directly as
`np.median(movie, axis="time")`. Constructing that expression performs no
numerical read. At `.persist()`, NeuroFlow keeps `time` whole, plans 29 resumable
z-plane tasks, and assembles the resulting `(y, x, z)` array in
`examples/_output/fish-projection-numpy-t50-full-volume.zarr`. The output is
chunked into `256 x 256 x 1` y/x/z tiles. Z-plane 14 is also saved as
`examples/_output/fish-projection-numpy-t50-full-volume-z14.png` for a quick
visual check.

The source's physical HDF5 chunks are `1 x 888 x 2048 x 1`. Subdividing source
reads over y/x would repeatedly fetch and decode the same complete image-plane
chunks, so NeuroFlow partitions computation over z and tiles y/x in the output
store instead. The default touches exactly 1,450 native chunks—about 5 GiB
uncompressed before gzip—without downloading the 150 GB file.

The example uses PyNWB's recommended `remfile` transport with a bounded 64 MiB
memory cache. `--frames` is capped at 50. `--tile-y` and `--tile-x` configure
bounded output chunks. `--max-workers` defaults to one and is capped at four for
archive-friendly concurrency, while `--block-size` and `--cache-size-mib`
retain safe transport limits. Run
`uv run python -m examples.dandi_fish_projection --help` for all options.

### NumPy reference volume and napari

To save a compact reference volume for all 29 z-planes and open it in napari:

```bash
uv run python -m examples.dandi_fish_reference_volume
```

The default takes the temporal median of 9 frames over a centered `512 x 512`
crop, writing a guaranteed `float32` `(z, y, x)` NumPy file at
`examples/_output/fish-reference.npy`. It computes one z-plane at a time, so
working data are bounded to one plane's 9 input frames plus Dask's median
workspace and the 64 MiB remfile cache (roughly 84 MiB for uint16 source data,
excluding Python/HDF5 overhead). The output is about 29 MiB.

The physical chunks are still `1 x 888 x 2048 x 1`: the spatial crop reduces
the retained array and median workspace, but HDF5 must transfer and decompress
the complete native image-plane chunk for every selected `(time, z)` pair. The
default therefore touches 261 native chunks (about 0.88 GiB uncompressed at
uint16), exactly once each. Use `--tiff path/to/reference.tif` for an optional
TIFF stack when `tifffile` is installed. Use `--no-view` for batch/headless
runs; napari is imported only after outputs are saved, and a missing package or
display produces a friendly message. `--frames` is capped at 50 and all crop,
transport, and cache arguments are validated. See `--help` for every option.

## Dual-channel neuronal and glial reference volumes

`dandi_dual_channel_cells.py` starts an atlas-mapping case study for fish with
separately identified neuronal and radial-astrocyte channels. Channel object names
and asset IDs are explicit because these identities must come from experimental
metadata, not image morphology:

```bash
uv run python -m examples.dandi_dual_channel_cells \
  --neuron-name NEURON_NWB_OBJECT \
  --glia-name GLIA_NWB_OBJECT \
  --neuron-asset ASSET_ID \
  --glia-asset ASSET_ID
```

The script computes resumable temporal-median reference volumes for both channels.
The default output directory is `examples/_output/dual-channel-cells-numpy`,
which is separate from results made by the earlier projection engine. Choose a
fresh `--output` directory when changing channel identities or projection settings.
Passing `--detect` also runs a deliberately simple 3-D local-maximum detector and
writes native-coordinate candidate tables for manual annotation and detector
validation. These tables are not validated cell counts. Atlas registration,
region assignment, and brainrender visualization are intentionally deferred until
the correct channel metadata, voxel geometry, and registration target are known.

## Region traces across every timepoint

```bash
uv sync --locked --dev --extra cellpose
uv run python -m examples.dandi_region_traces
```

This example answers the question the projection examples cannot: what does it
cost to extract a *trace*, which needs every one of the 1,800 timepoints, when
you only care about one region? It uses DANDI:000223 version `0.260528.0906`
(paired dendritic-spine calcium imaging), whose `TwoPhotonSeries` is
`1800 x 1024 x 1024` uint16 stored as fine `1 x 128 x 128` chunks.

The workflow is the ordinary public API: discover the series with
`NWBQuery(neurodata_type="TwoPhotonSeries")`, slice a chunk-aligned `256 x 256`
region by named axes, persist a 96-frame mean projection, segment it with
Cellpose (CUDA when available), then run `extract_traces` over the complete
recording. The traces are verified and resumable like every NeuroFlow result.

Measured on the default region: full-length traces for the detected cell,
transferring ~504 MB of a 3,775 MB movie (13.4%) with 32 KiB transport blocks
matched to the chunk size — the other ~87% is never downloaded. The same run
transfers 9,118 MB (2.4x the whole movie) with the 1 MiB default block, which
is exactly what the plan's `estimated_transport_bytes_read` predicts: on
fine-chunked assets, check that number before reading. This asset has sparse
cpsam-detectable somata; the example demonstrates the data-access ratio, not
segmentation richness.

Two caveats measured rather than assumed. First, client-side parallel readers
do not help on either transport: against a 16.4 MB/s sequential baseline
(line rate ~30 MB/s), a 4-worker Dask read measured 0.77x through
remfile+h5py (global lock), 0.99x through a shared LINDI handle, and 0.62x /
0.76x with per-task and pre-opened per-worker LINDI handles — concurrent
connections split this path's throughput rather than adding to it. The only
configuration that reached line rate was LINDI's coalesced ~1.8 MB span
requests: request size, not request parallelism, is what closes the latency
gap. Second, chunk geometry decides everything — on the fish asset, whose
chunks are whole `888 x 2048` planes, any region in a plane costs the full
plane across time.

### Transport choice is a measured latency/bandwidth trade

The same example runs over LINDI with `--backend lindi`, and the two
transports produce the identical verified result while sitting on opposite
ends of a trade (all runs on the same machine and connection; LINDI transfer
measured at the requests layer from Content-Length headers, corroborated by
the read phase saturating the measured line rate for its entire duration):

| Transport | Configuration | Wall | Transfer | Requests |
| --- | --- | --- | --- | --- |
| remfile | 1 MiB default block | 569 s | 9,118 MB | — |
| remfile | 64 KiB blocks | 398 s | 924 MB | — |
| remfile | 32 KiB blocks (matched) | 415 s | 504 MB | ~6,200 small |
| LINDI | no knobs | **213 s** | ~5,600 MB | ~3,100 coalesced |

remfile with matched blocks fetches nearly the minimum bytes but pays a round
trip for thousands of small serialized reads, so it is latency-bound with the
pipe mostly idle. LINDI's reference index coalesces chunk ranges into ~1.8 MB
spans, overfetching unwanted tiles but keeping the pipe saturated, so it is
bandwidth-bound and here twice as fast. Choose by constraint: wall time on a
fast connection favors `backend="lindi"`; metered or slow connections favor
remfile with `block_size` matched to the chunk size. On coarse-chunked assets
(the fish) the archival records measured the two transports byte-identical in
output at wall times within 1%. Two LINDI caveats: its open cost parses the
remote HDF5 metadata (dominates tiny jobs; pre-built `.lindi.json` indexes
would remove it), and its process can segfault at interpreter teardown after
all results are written — outputs and records are unaffected.
