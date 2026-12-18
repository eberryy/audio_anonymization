"""Time the bundled, editable sample with live CPU workers and the local runtime."""
import argparse
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from submission_app.core import CONDITIONS, DEFAULT_CONFIG, REPO, demo_catalog, load_config, write_json
from submission_app.pipeline import run_pipeline


def monitor(stop, stats):
    try:
        import psutil
    except ImportError:
        print("Install psutil in the launcher environment to sample memory.", flush=True)
        return
    parent = psutil.Process()
    while not stop.is_set():
        try:
            rss = sum(proc.memory_info().rss for proc in [parent, *parent.children(recursive=True)])
            stats["peak_sampled_tree_rss_mib"] = max(stats["peak_sampled_tree_rss_mib"] or 0,
                                                     round(rss / 2**20, 1))
        except psutil.Error:
            pass  # A worker can exit between enumeration and sampling.
        stop.wait(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    config = load_config(args.config)
    config.update(device="cpu", cpu_threads=args.threads)
    sample = demo_catalog()["samples"][0]
    source = REPO / "examples" / sample["conditions"]["original"]["file"]
    root = REPO / "runs"
    root.mkdir(exist_ok=True)
    job = Path(tempfile.mkdtemp(prefix="cpu-review-", dir=root))
    print("Output", job, flush=True)
    write_json(job / "cpu.json", config)
    stats = dict(threads=args.threads, passed=False, peak_sampled_tree_rss_mib=None, events=[])
    stop = threading.Event()
    watcher = threading.Thread(target=monitor, args=(stop, stats), daemon=True)
    watcher.start()
    start = time.perf_counter()

    def progress(stage):
        seconds = round(time.perf_counter() - start, 2)
        stats["events"].append(dict(stage=stage, elapsed_seconds=seconds))
        write_json(job / "profile.json", stats)
        print(f"{seconds:7.2f}s  {stage}", flush=True)

    try:
        result = run_pipeline(source, sample["text"], "all", job, job / "cpu.json", progress)
        if result["device"] != "cpu" or set(result["conditions"]) != set(CONDITIONS):
            raise RuntimeError("Incomplete CPU comparison")
        if not result["edits"] or result["edited_text"] == sample["text"]:
            raise RuntimeError("No text replacement detected in the bundled example")
        for a, b in (("original", "f3va"), ("original", "seca"), ("f3va", "f3va_seca")):
            if result["conditions"][a]["sha256"] == result["conditions"][b]["sha256"]:
                raise RuntimeError(f"Unchanged audio for {b}")
        stats.update(passed=True, stage_seconds=result["stage_seconds"], edits=result["edits"])
    finally:
        stop.set()
        watcher.join()
        stats["total_seconds"] = round(time.perf_counter() - start, 2)
        write_json(job / "profile.json", stats)
        print(stats, flush=True)


if __name__ == "__main__":
    main()
