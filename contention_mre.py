import argparse
import csv
import cupy as cp


def run(iters, size, out_path, mem_mib, warmup, bursts):
    stream_a = cp.cuda.Stream(non_blocking=True)
    stream_b = cp.cuda.Stream(non_blocking=True)

    a = cp.random.rand(size, size, dtype=cp.float32)
    b = cp.random.rand(size, size, dtype=cp.float32)
    n_elems = (mem_mib * 1024 * 1024) // 4
    src = cp.random.rand(n_elems, dtype=cp.float32)
    dst = cp.empty_like(src)

    start_evt = cp.cuda.Event()
    end_evt = cp.cuda.Event()

    def time_compute_once(contend):
        with stream_a:
            start_evt.record(stream_a)
            if contend:
                for _ in range(bursts):
                    with stream_b:
                        cp.copyto(dst, src)
            cp.matmul(a, b)
            end_evt.record(stream_a)
        end_evt.synchronize()
        return cp.cuda.get_elapsed_time(start_evt, end_evt)

    for _ in range(warmup):
        time_compute_once(False)
    cp.cuda.Device().synchronize()

    rows = []
    for i in range(iters):
        rows.append(("baseline", i, time_compute_once(False)))
    cp.cuda.Device().synchronize()

    for i in range(iters):
        rows.append(("contended", i, time_compute_once(True)))
    cp.cuda.Device().synchronize()

    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "iter", "latency_ms"])
        w.writerows(rows)
    print("wrote", len(rows), "rows to", out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=500)
    p.add_argument("--size", type=int, default=4096)
    p.add_argument("--mem-mib", type=int, default=512)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--bursts", type=int, default=8)
    p.add_argument("--out", default="data/latencies.csv")
    args = p.parse_args()
    run(args.iters, args.size, args.out, args.mem_mib, args.warmup, args.bursts)


if __name__ == "__main__":
    main()