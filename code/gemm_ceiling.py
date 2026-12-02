"""GEMM ceilings: BF16 (torch.matmul) and FP8 e4m3 (torch._scaled_mm), square sizes.

Usage: python gemm_ceiling.py [min_samples=100] [min_seconds=5]
Output CSV (stdout): precision,n,launches_per_sample,samples,median_tflops,p01_tflops,p99_tflops,t_start,t_end
"""
import sys, time
import torch

def bench(fn, flops, min_samples, min_seconds):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record(); [fn() for _ in range(3)]; e1.record(); e1.synchronize()
    reps = max(1, int(2.0 / (e0.elapsed_time(e1) / 3)))
    vals, t0 = [], time.time()
    while len(vals) < min_samples or time.time() - t0 < min_seconds:
        e0.record()
        for _ in range(reps):
            fn()
        e1.record(); e1.synchronize()
        vals.append(flops * reps / (e0.elapsed_time(e1) * 1e-3) / 1e12)
    t1 = time.time()
    vals.sort(); m = len(vals)
    return reps, m, vals[m // 2], vals[m // 100], vals[(m * 99) // 100], t0, t1

def main():
    min_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    min_seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    print("precision,n,launches_per_sample,samples,median_tflops,p01_tflops,p99_tflops,t_start,t_end")
    for n in (1024, 2048, 4096, 8192, 16384):
        flops = 2.0 * n ** 3
        a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
        r = bench(lambda: torch.matmul(a, b), flops, min_samples, min_seconds)
        print("bf16,%d,%d,%d,%.2f,%.2f,%.2f,%.4f,%.4f" % ((n,) + r), flush=True)
        a8 = a.to(torch.float8_e4m3fn)
        b8 = b.to(torch.float8_e4m3fn).t().contiguous().t()   # column-major, as _scaled_mm needs
        one = torch.ones((), device="cuda")
        r = bench(lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16),
                  flops, min_samples, min_seconds)
        print("fp8_e4m3,%d,%d,%d,%.2f,%.2f,%.2f,%.4f,%.4f" % ((n,) + r), flush=True)
        del a, b, a8, b8
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
