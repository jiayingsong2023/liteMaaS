"""Sample the APU independently of Python model execution, including idle bookends."""

import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess
import sys
from time import perf_counter_ns, sleep


def read_metrics(data: bytes) -> tuple[int, int, int, int]:
    # Linux v7.0 kgd_pp_interface.h, gpu_metrics_v3_0, little endian.
    if len(data) != 264 or struct.unpack_from("<HBB", data) != (264, 3, 0):
        raise ValueError("expected a 264-byte gpu_metrics v3.0")
    busy, = struct.unpack_from("<H", data, 42)
    reads, writes = struct.unpack_from("<HH", data, 94)
    alpha_us, = struct.unpack_from("<I", data, 256)
    if busy > 100 or alpha_us != 1_000_000:
        raise ValueError("invalid busy or unexpected firmware filter")
    return busy, reads, writes, alpha_us


def record(device: Path, output: Path, command: list[str]) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["ns", "gfx_pct", "read_u16", "write_u16", "alpha_us", "read_ns"])

        def sample() -> None:
            begin = perf_counter_ns()
            metrics = read_metrics(device.read_bytes())
            now = perf_counter_ns()
            writer.writerow([now, *metrics, now-begin])
            stream.flush()
            sleep(0.04)

        for _ in range(175):
            sample()
        with subprocess.Popen([sys.executable, "-u", *command]) as child:
            try:
                while child.poll() is None:
                    sample()
            except BaseException:
                child.terminate()
                raise
        for _ in range(175):
            sample()
        return child.returncode


def calibrate(path: Path) -> None:
    import torch

    a = torch.ones(128*1024**2, device="cuda", dtype=torch.float32)
    b, c = torch.empty_like(a), torch.ones_like(a)
    ops = {"read": (1, 0, lambda: a.sum()), "copy": (1, 1, lambda: torch.neg(a, out=b)),
           "add": (2, 1, lambda: torch.add(a, c, out=b)), "write": (0, 1, lambda: b.zero_())}
    for _, _, op in ops.values():
        op()
    torch.cuda.synchronize()
    windows = {}
    sleep(7)
    for name, (reads, writes, op) in ops.items():
        start = perf_counter_ns()
        count = 0
        while perf_counter_ns()-start < 7_000_000_000:
            for _ in range(25):
                op()
            torch.cuda.synchronize()
            count += 25
        end = perf_counter_ns()
        windows[name] = dict(start=start, end=end, read_bytes=reads*count*a.nbytes,
                             write_bytes=writes*count*a.nbytes, iterations=count)
        print(name, windows[name], flush=True)
        sleep(7)
    path.write_text(json.dumps(windows, indent=2)+"\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.output)
        return
    devices = [args.device] if args.device else list(Path("/sys/class/drm").glob("card[0-9]*/device/gpu_metrics"))
    if len(devices) != 1 or args.command[:1] != ["--"] or len(args.command) < 2:
        parser.error("select one metrics file via --device and supply -- script.py [args]")
    print("meter", devices[0].resolve(), flush=True)
    sys.exit(record(devices[0], args.output, args.command[1:]))


if __name__ == "__main__":
    main()
