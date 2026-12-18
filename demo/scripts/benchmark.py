"""Time the bundled parser on the 10,000-block example, without rendering."""
import platform
import statistics
import sys
import time
from pathlib import Path

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
from cap3d_viz.parser import StreamingCap3DParser


def run():
    start = time.perf_counter()
    parser = StreamingCap3DParser(str(repo / 'examples/large_test_10k.cap3d'))
    count = sum(1 for _ in parser.parse_blocks_streaming())
    elapsed = time.perf_counter() - start
    if count != 10000:
        raise ValueError(f"Expected 10000 blocks, read {count}")
    return elapsed


if __name__ == "__main__":
    run()
    times = [run() for _ in range(5)]
    median = statistics.median(times)
    print(platform.python_version(), platform.system(), platform.machine())
    print("Seconds per file:", [round(t, 4) for t in times])
    print(f"Median {median:.4f} seconds, {10000/median:,.0f} blocks/s")
