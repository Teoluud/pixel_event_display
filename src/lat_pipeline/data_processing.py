# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
import logging
from typing import Any, Union
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import h5py

from .merit_reprocessing import merit_reprocessing
from .stream_parser import StreamParser
from .utils import F32Array, MaskedF64

logger = logging.getLogger(__name__)

IMG_SHAPE: tuple[int, int] = (113, 113)
VIEW_NAMES = ("view_x", "view_y", "view_top")
META_DTYPE = np.dtype(
    [
        ("run_id", np.int64),
        ("event_id", np.int64),
        ("total_energy", np.float64),
        ("mc_energy", np.float64),
        ("zdir", np.float64),
        ("mc_zdir", np.float64)
    ]
)
META_NAMES: tuple[str, ...] = META_DTYPE.names or ()


class ChunkWriter:
    """Writes events incrementally to a resizable HDF5 chunk file.

    Data goes to `<name>.part` and is renamed to `name` when close() is called, so an
    interrupted job never leaves a file that looks complete but isn't.
    """

    def __init__(
        self, path: Path, merit_names: list[str], block_size: int = 500, compression: str = "none"
    ) -> None:
        self._final_path = path
        self._tmp_path = path.with_name(path.name + ".part")
        self._block_size = block_size
        self._compression = None if compression == "none" else compression
        self._n_written = 0
        self._buf_views: dict[str, list[F32Array]] = {name: [] for name in VIEW_NAMES}
        self._buf_meta: list[dict[str, float]] = []
        self._buf_merit: list[list[float]] = []
        self._n_merit = len(merit_names)
        self._closed: bool = False

        self._file = h5py.File(self._tmp_path, "w")
        # Create datasets
        self.datasets: dict[str, h5py.Dataset] = {}
        for name in VIEW_NAMES:
            self.datasets[name] = self._file.create_dataset(
                name,
                shape=(0, *IMG_SHAPE),
                maxshape=(None, *IMG_SHAPE),
                dtype=np.float32,
                chunks=(1, *IMG_SHAPE),
                compression=self._compression,
                compression_opts=1 if self._compression == "gzip" else None,
            )
        # Metadata stays in float64 just to be safe
        self.datasets["meta"] = self._file.create_dataset(
            "meta",
            shape=(0,),
            maxshape=(None,),
            dtype=META_DTYPE,
        )
        self.datasets["merit_values"] = self._file.create_dataset(
            "merit_values",
            shape=(0, self._n_merit),
            maxshape=(None, self._n_merit),
            dtype=np.float32,
        )
        self._file.create_dataset(
            "merit_names", data=merit_names, dtype=h5py.string_dtype(encoding="utf-8")
        )

    def __len__(self) -> int:
        """Number of events added so far (written or still buffered)."""
        return self._n_written + len(self._buf_meta)

    def add(
        self,
        view_x: F32Array,
        view_y: F32Array,
        view_top: F32Array,
        meta: dict[str, float],
        merit: list[float],
    ) -> None:
        """Adds an event to the buffer. Flushes it to the file if over block size."""
        self._buf_views["view_x"].append(view_x)
        self._buf_views["view_y"].append(view_y)
        self._buf_views["view_top"].append(view_top)
        self._buf_meta.append(meta)
        self._buf_merit.append(merit)
        if len(self._buf_meta) >= self._block_size:
            self._flush()

    def _append(self, name: str, block: NDArray[Any]) -> None:
        """Updates the dataset with the block."""
        dset = self._file[name]
        assert isinstance(dset, h5py.Dataset)
        dset.resize(self._n_written + block.shape[0], axis=0)
        dset[self._n_written :] = block

    def _flush(self) -> None:
        """Flushes the current buffer to the file."""
        n_buffered = len(self._buf_meta)
        if n_buffered == 0:
            return
        for name in VIEW_NAMES:
            self._append(name, np.stack(self._buf_views[name]))
            # reset
            self._buf_views[name] = []
        self._append("meta", np.array([tuple(m[k] for k in META_NAMES) for m in self._buf_meta], dtype=META_DTYPE))
        self._append("merit_values", np.asarray(self._buf_merit, dtype=np.float32))
        # update the number of written events
        self._n_written += len(self._buf_meta)
        # reset state
        self._buf_meta = []
        self._buf_merit = []
        # flush
        self._file.flush()

    def close(self) -> Path:
        """Flushes the remaining events and changes the file name."""
        if self._closed:
            return self._final_path
        self._flush()
        self._file.close()
        self._tmp_path.replace(self._final_path)
        self._closed = True
        return self._final_path

    def abort(self) -> None:
        """Closes the file without changing the name (the `.part` is kept)."""
        if self._closed:
            return
        self._file.close()
        self._closed = True


class BatchProcessor:
    """Processes piped events and saves matrices in bulk."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Constructor."""
        self.config = config
        self.chunk_size: int = int(self.config["pipeline"]["chunk_size"])
        self.block_size: int = int(self.config["pipeline"].get("write_block_size", 500))
        self.stream_parser = StreamParser(config=self.config)

    @staticmethod
    def _to_float32(matrix: NDArray[Any]) -> F32Array:
        """Replaces the masked pixels with zeroes and casts to float32."""
        return np.ma.filled(matrix, fill_value=0.0).astype(np.float32)

    def _stack_side_view(
        self, tkr_matrix: MaskedF64, cal_matrix: MaskedF64
    ) -> F32Array:
        """Helper to stack a side projection."""
        raw_tkr = self._to_float32(tkr_matrix)
        raw_cal = self._to_float32(cal_matrix)
        # Physical gap between CAL and TKR (3 pixels (~75mm))
        gap_pad = np.zeros((3, IMG_SHAPE[1]), dtype=np.float32)
        # Stack vertically: CAL (bottom), Gap, TKR (top)
        # Total rows = 8 + 3 + 18 = 27 rows
        combined_matrix = np.vstack((raw_cal, gap_pad, raw_tkr))
        rows, columns = combined_matrix.shape
        if columns != IMG_SHAPE[1] or rows > IMG_SHAPE[0]:
            raise ValueError(
                f"Unexpected side view shape {combined_matrix.shape}, "
                f"expected at most {IMG_SHAPE[0]} rows and exactly {IMG_SHAPE[1]} columns."
            )
        # Pad the top to reach exactly IMG_SHAPE
        square_matrix = np.pad(
            combined_matrix,
            pad_width=((0, IMG_SHAPE[0] - rows), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        return square_matrix

    @staticmethod
    def _check_no_existing_output(output_dir: Path, output_prefix: str) -> None:
        """Refuses to start if chunks with this prefix already exist in the output folder."""
        existing = sorted(output_dir.glob(f"{output_prefix}_chunk_*.hdf5*"))
        if existing:
            raise FileExistsError(
                f"{len(existing)} file(s) matching {output_prefix}_chunk_* already exist in "
                f"{output_dir} (first: {existing[0].name}). Use a different prefix or output "
                f"directory, or pass overwrite=True."
            )

    def process_and_save(
        self,
        output_prefix: str = "dataset",
        output_dir: Union[Path, str] = ".",
        overwrite: bool = False,
        compression: str = "none"
    ) -> int:
        """Runs the full pipeline in batch on a piped stream.

        Args:
            output_prefix: Prefix of the output files.
            output_dir: Folder where the chunks are written (created if missing).
            overwrite: If True, existing chunks with the same names are replaced.
                Stale chunks with higher indices then the new run are left untouched.

        Returns:
            The total number of events written.
        """
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not overwrite:
            self._check_no_existing_output(out_dir, output_prefix)

        writer: Union[ChunkWriter, None] = None
        merit_names: list[str] = []
        chunk_index: int = 0
        n_files: int = 0
        total_events: int = 0

        try:
            for event, tkr, cal, merit_vars in self.stream_parser.parse_stream():
                merit_vars = merit_reprocessing(merit_vars)
                if writer is None:
                    if not merit_names:
                        merit_names = list(merit_vars.keys())
                    path = out_dir / f"{output_prefix}_chunk_{chunk_index:04d}.hdf5"
                    writer = ChunkWriter(path, merit_names, self.block_size, compression)
                if list(merit_vars.keys()) != merit_names:
                    raise ValueError(
                        f"Merit variables of run {event.run_id} event {event.event_id} "
                        f"do not match those of the first event."
                    )
                # Process X-Z, Y-Z views, then X-Y view (CAL only)
                tkr_x, _, _ = tkr.get_matrix("x")
                cal_x, _, _ = cal.get_matrix_side("x")
                tkr_y, _, _ = tkr.get_matrix("y")
                cal_y, _, _ = cal.get_matrix_side("y")
                cal_top, _, _ = cal.get_matrix_top()
                mc_energy = (
                    float("nan") if event.mc_energy is None else float(event.mc_energy)
                )
                zdir = merit_vars.get("Tkr1ZDir", np.nan)
                mc_zdir = (
                    float("nan") if event.mc_zdir is None else float(event.mc_zdir)
                )
                writer.add(
                    self._stack_side_view(tkr_x, cal_x),
                    self._stack_side_view(tkr_y, cal_y),
                    self._to_float32(cal_top),
                    {
                        "run_id": float(event.run_id),
                        "event_id": float(event.event_id),
                        "total_energy": float(event.total_energy),
                        "mc_energy": mc_energy,
                        "zdir": zdir,
                        "mc_zdir": mc_zdir,
                    },
                    [merit_vars[name] for name in merit_names],
                )
                total_events += 1
                # Close the chunk when full
                if len(writer) >= self.chunk_size:
                    saved = writer.close()
                    logger.info(f"Saved {saved} with {len(writer)} events.")
                    writer = None
                    chunk_index += 1
                    n_files += 1
            # Save any remaining events after the pipe closes
            if writer is not None:
                saved = writer.close()
                logger.info(f"Saved {saved} with {len(writer)} events.")
                writer = None
                n_files += 1
        except BaseException:
            if writer is not None:
                writer.abort()
                logger.error(
                    "Processing interrupted: the incomplete chunk was left as a .part file."
                )
            raise
        logger.info(f"Processed {total_events} in {n_files} chunk(s).")
        return total_events
