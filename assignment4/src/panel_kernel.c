/*
 * Blocked kernel used by every Dask task (Assignment 4), compiled as a shared library:
 *   gcc -O2 -std=c11 -shared -o panel_kernel.dll panel_kernel.c
 *
 * panel_product computes C = A * B for a row panel A (m x k) and a column panel B (k x p), all row-major float64,
 * C zero-initialised by the caller. It uses the blocked i-k-j loops of Assignments 2 and 3 (same block size and the
 * same order of the additions), so every element of C adds its products in increasing k order: assembling the
 * blocks computed by the tasks gives exactly the same bits as the sequential method of Assignment 3.
 */
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

EXPORT void panel_product(const double *restrict A, const double *restrict B, double *restrict C,
                          int m, int k, int p, int block) {
    for (int ii = 0; ii < m; ii += block) {
        int imax = ii + block < m ? ii + block : m;
        for (int kk = 0; kk < k; kk += block) {
            int kmax = kk + block < k ? kk + block : k;
            for (int jj = 0; jj < p; jj += block) {
                int jmax = jj + block < p ? jj + block : p;
                for (int i = ii; i < imax; i++) {
                    double *Ci = C + (long)i * p;
                    for (int kx = kk; kx < kmax; kx++) {
                        double a = A[(long)i * k + kx];
                        const double *Bk = B + (long)kx * p;
                        for (int j = jj; j < jmax; j++)
                            Ci[j] += a * Bk[j];
                    }
                }
            }
        }
    }
}
