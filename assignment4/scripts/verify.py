"""Correctness tests for the distributed multiplication, run before benchmarking.

For several sizes (including sizes not divisible by the number of panels), numbers of panels and numbers of workers:
  - known products (1x1, A x I = A, A x 0 = 0): exact comparison;
  - numpy.matmul (trusted reference) with the tolerances of config.json;
  - bit by bit against the same kernel applied to the whole matrices (the sequential method).
In addition, one case is compared bit by bit with the output of the Assignment 3 program (sequential method).
Output: results/correctness.csv
"""
import csv
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from common import RESULTS, build, load_config, start_cluster
from dist_matmul import distributed_multiply, local_multiply


def main():
    config = load_config()
    programs = build(config)
    rtol, atol = config["tolerance"]["rtol"], config["tolerance"]["atol"]
    block = config["block"]
    rng = np.random.default_rng(config["seed"])
    A8 = rng.random((8, 8))
    cases = [("known_1x1", np.array([[3.0]]), np.array([[4.0]]), np.array([[12.0]]), True),
             ("identity_8x8", A8, np.eye(8), A8, True),
             ("zero_8x8", A8, np.zeros((8, 8)), np.zeros((8, 8)), True)]
    for n in config["correctness"]["sizes"]:
        A, B = rng.random((n, n)), rng.random((n, n))
        cases.append((f"random_{n}x{n}", A, B, A @ B, False))

    rows, all_ok = [], True
    for workers in config["correctness"]["workers"]:
        cluster, client = start_cluster(workers)
        try:
            for case, A, B, expected, exact in cases:
                seq = local_multiply(A, B, block)
                for panels in config["correctness"]["panels"]:
                    if panels > A.shape[0]:
                        continue
                    C, _ = distributed_multiply(client, A, B, panels, block, tag=f"t{workers}{panels}{case}")
                    ok = np.array_equal(C, expected) if exact else np.allclose(C, expected, rtol=rtol, atol=atol)
                    same = bool(np.array_equal(C.view(np.int64), seq.view(np.int64)))
                    ok = bool(ok and same)
                    all_ok &= ok
                    rows.append({"case": case, "workers": workers, "panels": panels,
                                 "max_abs_error": f"{np.abs(C - expected).max():.3e}",
                                 "bitwise_equal_to_sequential": same, "passed": ok})
            print(f"workers={workers}: {sum(r['passed'] for r in rows if r['workers'] == workers)} of "
                  f"{sum(1 for r in rows if r['workers'] == workers)} passed")
        finally:
            client.close()
            cluster.close()

    # Same bits as the sequential program of Assignment 3
    n = 300
    A, B = rng.random((n, n)), rng.random((n, n))
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        A.astype("<f8").tofile(tmp / "A.bin")
        B.astype("<f8").tofile(tmp / "B.bin")
        subprocess.run([programs["a3"], "multiply", "seq", str(n), "1", str(tmp / "A.bin"), str(tmp / "B.bin"),
                        str(tmp / "C.bin"), str(block)], check=True)
        a3 = np.fromfile(tmp / "C.bin", dtype="<f8").reshape(n, n)
    cluster, client = start_cluster(2)
    try:
        C, _ = distributed_multiply(client, A, B, 3, block, tag="a3")
    finally:
        client.close()
        cluster.close()
    same = bool(np.array_equal(C.view(np.int64), a3.view(np.int64)))
    all_ok &= same
    rows.append({"case": "random_300x300_vs_assignment3_seq", "workers": 2, "panels": 3,
                 "max_abs_error": f"{np.abs(C - a3).max():.3e}", "bitwise_equal_to_sequential": same, "passed": same})

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "correctness.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{sum(r['passed'] for r in rows)} of {len(rows)} tests passed")
    print("ALL TESTS PASSED" if all_ok else "SOME TESTS FAILED")
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
