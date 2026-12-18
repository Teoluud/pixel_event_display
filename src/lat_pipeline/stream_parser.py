import sys
from typing import Any, Iterator, Union

from .event import Event
from .tkr_data import TkrData
from .cal_data import CalData
from .utils import read_csv_lines


class StreamParser:
    """Reads pipeline standard input (sys.stdin) line by line.

    Yields parsed Event, TkrData, and CalData objects dynamically.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def parse_stream(
        self,
    ) -> Iterator[tuple[Event, TkrData, CalData, dict[str, float]]]:
        """Generator that yields one event at a time from the pipe."""
        current_run_id: Union[str, None] = None
        current_event_id: Union[str, None] = None
        current_energy = 0.0
        current_mc_energy = 0.0
        current_mc_zdir = 0.0
        reconstructed_variables_lines: dict[str, float] = {}
        tkr_lines: list[str] = []
        cal_lines: list[str] = []
        current_block: Union[str, None] = None
        # Read line by line from the piped upstream program
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            if line.startswith("EVENT_START"):
                # Reset the state
                tkr_lines, cal_lines, reconstructed_variables_lines = [], [], {}
                # Example line: "EVENT_START Run: 50 Event: 39 Energy: 407600 McEnergy: 400000 McZDir: 0.1"
                parts = line.split()
                current_run_id = parts[2]
                current_event_id = parts[4]
                current_energy = parts[6]
                current_mc_energy = parts[8]
                current_mc_zdir = parts[10]
            elif line.startswith("RECONSTRUCTED_VARIABLES"):
                current_block = "RECONSTRUCTED_VARIABLES"
                reconstructed_variables_lines = {}  # Reset for new event
            elif line.startswith("TKR_START"):
                current_block = "TKR"
                tkr_lines = []  # Reset for new event
            elif line.startswith("CAL_START"):
                current_block = "CAL"
                cal_lines = []  # Reset for new event
            elif line.startswith("EVENT_END"):
                # We have all the text for this event, we can process it.
                if (
                    reconstructed_variables_lines
                    and tkr_lines
                    and cal_lines
                    and current_run_id is not None
                    and current_event_id is not None
                ):
                    # Convert text lists to single strings, then to string-buffers for pandas
                    tkr_df = read_csv_lines(tkr_lines)
                    cal_df = read_csv_lines(cal_lines)
                    event = Event(
                        int(current_run_id),
                        int(current_event_id),
                        float(current_energy),
                        config=self.config,
                    )
                    event.set_mc_energy(float(current_mc_energy))
                    event.set_mc_zdir(float(current_mc_zdir))
                    tkr = TkrData(tkr_df, event, config=self.config)
                    cal = CalData(cal_df, event, config=self.config)
                    yield event, tkr, cal, reconstructed_variables_lines
            # Collect data based on the current block
            else:
                if current_block == "RECONSTRUCTED_VARIABLES":
                    parts = line.split()
                    reconstructed_variables_lines[parts[0].strip(":")] = float(parts[1])
                elif current_block == "TKR":
                    tkr_lines.append(line)
                elif current_block == "CAL":
                    cal_lines.append(line)
