package io.github.motchii709.hoshichat.engine.safetensors;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.ForkJoinTask;
import java.util.concurrent.ForkJoinWorkerThread;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Pure Java 17 optimized scalar implementation of {@link TensorOps}.
 * Features 4-row unrolled matrix-vector kernels, direct BF16 and LUT-backed FP16 matvec,
 * cache-tiled GEMM, bounded daemon-thread row striping, and high-precision erf GELU.
 */
public final class ScalarTensorOps implements TensorOps {
    public static final ScalarTensorOps INSTANCE = new ScalarTensorOps();

    static final double INV_SQRT2 = 1.0 / Math.sqrt(2.0);
    private static final double SQRT_PI = Math.sqrt(Math.PI);
    private static final double TWO_OVER_SQRT_PI = 2.0 / SQRT_PI;

    private static final int PARALLEL_MIN_ROWS = 256;
    private static final int PARALLEL_MIN_ROWS_PER_WORKER = 64;
    private static final int MAX_PARALLEL_THREADS =
            Math.max(2, Math.min(Runtime.getRuntime().availableProcessors(), 8));

    private static final int GEMM_BM = 32;
    private static final int GEMM_BN = 32;
    private static final int GEMM_BK = 64;

    private static volatile ForkJoinPool sharedPool;
    private static final AtomicInteger WORKER_ID = new AtomicInteger(1);

    public ScalarTensorOps() {
    }

    @Override
    public String backendName() {
        return "scalar";
    }

    @Override
    public boolean isVectorAccelerated() {
        return false;
    }

    @Override
    public float dot(float[] a, int aOff, float[] b, int bOff, int len) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        checkRange(a.length, aOff, len, "a");
        checkRange(b.length, bOff, len, "b");
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            sum += (double) a[aOff + i] * (double) b[bOff + i];
        }
        return (float) sum;
    }

    @Override
    public void matvec(float[] weights, int rows, int cols, float[] x, float[] out) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        validateMatvecArgs(weights.length, rows, cols, x.length, out.length, "weights");
        matvecRange(weights, cols, x, out, 0, rows);
    }

    @Override
    public void matvecBf16(short[] weightsBf16, int rows, int cols, float[] x, float[] out) {
        Objects.requireNonNull(weightsBf16, "weightsBf16");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        validateMatvecArgs(weightsBf16.length, rows, cols, x.length, out.length, "weightsBf16");

        int r = 0;
        for (; r + 3 < rows; r += 4) {
            int o0 = r * cols;
            int o1 = o0 + cols;
            int o2 = o1 + cols;
            int o3 = o2 + cols;
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            for (int c = 0; c < cols; c++) {
                double xv = x[c];
                s0 += (double) HalfFloat.bf16ToFloat(weightsBf16[o0 + c]) * xv;
                s1 += (double) HalfFloat.bf16ToFloat(weightsBf16[o1 + c]) * xv;
                s2 += (double) HalfFloat.bf16ToFloat(weightsBf16[o2 + c]) * xv;
                s3 += (double) HalfFloat.bf16ToFloat(weightsBf16[o3 + c]) * xv;
            }
            out[r] = (float) s0;
            out[r + 1] = (float) s1;
            out[r + 2] = (float) s2;
            out[r + 3] = (float) s3;
        }
        for (; r < rows; r++) {
            int rowOff = r * cols;
            double s0 = 0.0;
            double s1 = 0.0;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += (double) HalfFloat.bf16ToFloat(weightsBf16[rowOff + c]) * (double) x[c];
                s1 += (double) HalfFloat.bf16ToFloat(weightsBf16[rowOff + c + 1]) * (double) x[c + 1];
            }
            if (c < cols) {
                s0 += (double) HalfFloat.bf16ToFloat(weightsBf16[rowOff + c]) * (double) x[c];
            }
            out[r] = (float) (s0 + s1);
        }
    }

    @Override
    public void matvecFp16(short[] weightsFp16, int rows, int cols, float[] x, float[] out) {
        Objects.requireNonNull(weightsFp16, "weightsFp16");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        validateMatvecArgs(weightsFp16.length, rows, cols, x.length, out.length, "weightsFp16");

        int r = 0;
        for (; r + 3 < rows; r += 4) {
            int o0 = r * cols;
            int o1 = o0 + cols;
            int o2 = o1 + cols;
            int o3 = o2 + cols;
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            for (int c = 0; c < cols; c++) {
                double xv = x[c];
                s0 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[o0 + c]) * xv;
                s1 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[o1 + c]) * xv;
                s2 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[o2 + c]) * xv;
                s3 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[o3 + c]) * xv;
            }
            out[r] = (float) s0;
            out[r + 1] = (float) s1;
            out[r + 2] = (float) s2;
            out[r + 3] = (float) s3;
        }
        for (; r < rows; r++) {
            int rowOff = r * cols;
            double s0 = 0.0;
            double s1 = 0.0;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c]) * (double) x[c];
                s1 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c + 1]) * (double) x[c + 1];
            }
            if (c < cols) {
                s0 += (double) HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c]) * (double) x[c];
            }
            out[r] = (float) (s0 + s1);
        }
    }

    @Override
    public void matvecParallel(float[] weights, int rows, int cols, float[] x, float[] out, int threads) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        validateMatvecArgs(weights.length, rows, cols, x.length, out.length, "weights");

        if (rows < PARALLEL_MIN_ROWS || threads <= 1 || cols == 0) {
            matvecRange(weights, cols, x, out, 0, rows);
            return;
        }

        int workers = Math.min(Math.min(threads, MAX_PARALLEL_THREADS), rows / PARALLEL_MIN_ROWS_PER_WORKER);
        if (workers <= 1) {
            matvecRange(weights, cols, x, out, 0, rows);
            return;
        }

        ForkJoinPool pool = getOrCreatePool();
        int baseChunk = rows / workers;
        int remainder = rows % workers;

        List<ForkJoinTask<?>> tasks = new ArrayList<>(workers - 1);
        int cursor = 0;
        int stripe0End = baseChunk + (remainder > 0 ? 1 : 0);
        cursor = stripe0End;
        for (int w = 1; w < workers; w++) {
            int stripeSize = baseChunk + (w < remainder ? 1 : 0);
            int start = cursor;
            int end = start + stripeSize;
            cursor = end;
            tasks.add(pool.submit(() -> matvecRange(weights, cols, x, out, start, end)));
        }

        RuntimeException failure = null;
        try {
            matvecRange(weights, cols, x, out, 0, stripe0End);
        } catch (RuntimeException e) {
            failure = e;
        } finally {
            for (ForkJoinTask<?> task : tasks) {
                try {
                    task.join();
                } catch (RuntimeException e) {
                    if (failure == null) {
                        failure = e;
                    } else {
                        failure.addSuppressed(e);
                    }
                }
            }
        }
        if (failure != null) {
            throw failure;
        }
    }

    @Override
    public void gemm(float[] a, int m, int k, float[] bTransposed, int n, float[] out) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(bTransposed, "bTransposed");
        Objects.requireNonNull(out, "out");
        if (m < 0 || k < 0 || n < 0) {
            throw new IllegalArgumentException("m, k, and n must be non-negative: " + m + ", " + k + ", " + n);
        }
        long reqA = (long) m * (long) k;
        long reqB = (long) n * (long) k;
        long reqOut = (long) m * (long) n;
        if (a.length < reqA) {
            throw new IllegalArgumentException("a length " + a.length + " < m*k " + reqA);
        }
        if (bTransposed.length < reqB) {
            throw new IllegalArgumentException("bTransposed length " + bTransposed.length + " < n*k " + reqB);
        }
        if (out.length < reqOut) {
            throw new IllegalArgumentException("out length " + out.length + " < m*n " + reqOut);
        }
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0) {
            Arrays.fill(out, 0, (int) reqOut, 0.0f);
            return;
        }

        double[] tile = new double[Math.min(m, GEMM_BM) * Math.min(n, GEMM_BN)];
        for (int mi = 0; mi < m; mi += GEMM_BM) {
            int mEnd = Math.min(mi + GEMM_BM, m);
            int tileM = mEnd - mi;
            for (int ni = 0; ni < n; ni += GEMM_BN) {
                int nEnd = Math.min(ni + GEMM_BN, n);
                int tileN = nEnd - ni;
                int tileLen = tileM * tileN;
                Arrays.fill(tile, 0, tileLen, 0.0);

                for (int ki = 0; ki < k; ki += GEMM_BK) {
                    int kEnd = Math.min(ki + GEMM_BK, k);
                    for (int i = mi; i < mEnd; i++) {
                        int aRowOff = i * k;
                        int tRowOff = (i - mi) * tileN;
                        for (int j = ni; j < nEnd; j++) {
                            int bRowOff = j * k;
                            double s0 = 0.0;
                            double s1 = 0.0;
                            double s2 = 0.0;
                            double s3 = 0.0;
                            int c = ki;
                            for (; c + 3 < kEnd; c += 4) {
                                s0 += (double) a[aRowOff + c] * (double) bTransposed[bRowOff + c];
                                s1 += (double) a[aRowOff + c + 1] * (double) bTransposed[bRowOff + c + 1];
                                s2 += (double) a[aRowOff + c + 2] * (double) bTransposed[bRowOff + c + 2];
                                s3 += (double) a[aRowOff + c + 3] * (double) bTransposed[bRowOff + c + 3];
                            }
                            for (; c < kEnd; c++) {
                                s0 += (double) a[aRowOff + c] * (double) bTransposed[bRowOff + c];
                            }
                            tile[tRowOff + (j - ni)] += (s0 + s1) + (s2 + s3);
                        }
                    }
                }

                for (int i = mi; i < mEnd; i++) {
                    int outRowOff = i * n + ni;
                    int tRowOff = (i - mi) * tileN;
                    for (int j = 0; j < tileN; j++) {
                        out[outRowOff + j] = (float) tile[tRowOff + j];
                    }
                }
            }
        }
    }

    @Override
    public void siluMulInPlace(float[] gate, float[] up, int len) {
        Objects.requireNonNull(gate, "gate");
        Objects.requireNonNull(up, "up");
        checkRange(gate.length, 0, len, "gate");
        checkRange(up.length, 0, len, "up");
        for (int i = 0; i < len; i++) {
            double g = gate[i];
            double silu = g / (1.0 + Math.exp(-g));
            gate[i] = (float) (silu * up[i]);
        }
    }

    @Override
    public void geluErfInPlace(float[] x, int len) {
        Objects.requireNonNull(x, "x");
        checkRange(x.length, 0, len, "x");
        for (int i = 0; i < len; i++) {
            float v = x[i];
            if (v == Float.NEGATIVE_INFINITY) {
                x[i] = 0.0f;
            } else if (v == Float.POSITIVE_INFINITY || Float.isNaN(v)) {
                x[i] = v;
            } else {
                double d = v;
                x[i] = (float) (0.5 * d * (1.0 + erf(d * INV_SQRT2)));
            }
        }
    }

    @Override
    public void addInPlace(float[] dst, float[] src, int len) {
        Objects.requireNonNull(dst, "dst");
        Objects.requireNonNull(src, "src");
        checkRange(dst.length, 0, len, "dst");
        checkRange(src.length, 0, len, "src");
        for (int i = 0; i < len; i++) {
            dst[i] += src[i];
        }
    }

    @Override
    public void rmsNorm(float[] x, float[] weight, float eps, float[] out) {
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int n = x.length;
        if (out.length < n) {
            throw new IllegalArgumentException("out length " + out.length + " < x length " + n);
        }
        if (weight != null && weight.length < n) {
            throw new IllegalArgumentException("weight length " + weight.length + " < x length " + n);
        }
        if (n == 0) {
            return;
        }
        double sumSq = 0.0;
        for (int i = 0; i < n; i++) {
            double v = x[i];
            sumSq += v * v;
        }
        double invRms = 1.0 / Math.sqrt(sumSq / n + eps);
        if (weight != null) {
            for (int i = 0; i < n; i++) {
                out[i] = (float) (x[i] * invRms * weight[i]);
            }
        } else {
            for (int i = 0; i < n; i++) {
                out[i] = (float) (x[i] * invRms);
            }
        }
    }

    @Override
    public void layerNorm(float[] x, float[] weight, float[] bias, float eps, float[] out) {
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int n = x.length;
        if (out.length < n) {
            throw new IllegalArgumentException("out length " + out.length + " < x length " + n);
        }
        if (weight != null && weight.length < n) {
            throw new IllegalArgumentException("weight length " + weight.length + " < x length " + n);
        }
        if (bias != null && bias.length < n) {
            throw new IllegalArgumentException("bias length " + bias.length + " < x length " + n);
        }
        if (n == 0) {
            return;
        }
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            sum += x[i];
        }
        double mean = sum / n;
        double varSum = 0.0;
        for (int i = 0; i < n; i++) {
            double diff = x[i] - mean;
            varSum += diff * diff;
        }
        double invStd = 1.0 / Math.sqrt(varSum / n + eps);
        for (int i = 0; i < n; i++) {
            double normalized = (x[i] - mean) * invStd;
            if (weight != null) {
                normalized *= weight[i];
            }
            if (bias != null) {
                normalized += bias[i];
            }
            out[i] = (float) normalized;
        }
    }

    @Override
    public void softmaxInPlace(float[] x, int off, int len) {
        Objects.requireNonNull(x, "x");
        checkRange(x.length, off, len, "x");
        if (len == 0) {
            return;
        }
        float max = x[off];
        for (int i = 1; i < len; i++) {
            float v = x[off + i];
            if (v > max) {
                max = v;
            }
        }
        double sum = 0.0;
        for (int i = 0; i < len; i++) {
            double e = Math.exp((double) x[off + i] - (double) max);
            x[off + i] = (float) e;
            sum += e;
        }
        double invSum = 1.0 / sum;
        for (int i = 0; i < len; i++) {
            x[off + i] = (float) (x[off + i] * invSum);
        }
    }

    private static void matvecRange(float[] weights, int cols, float[] x, float[] out, int startRow, int endRow) {
        int r = startRow;
        for (; r + 3 < endRow; r += 4) {
            int o0 = r * cols;
            int o1 = o0 + cols;
            int o2 = o1 + cols;
            int o3 = o2 + cols;
            double s0 = 0.0;
            double s1 = 0.0;
            double s2 = 0.0;
            double s3 = 0.0;
            for (int c = 0; c < cols; c++) {
                double xv = x[c];
                s0 += (double) weights[o0 + c] * xv;
                s1 += (double) weights[o1 + c] * xv;
                s2 += (double) weights[o2 + c] * xv;
                s3 += (double) weights[o3 + c] * xv;
            }
            out[r] = (float) s0;
            out[r + 1] = (float) s1;
            out[r + 2] = (float) s2;
            out[r + 3] = (float) s3;
        }
        for (; r < endRow; r++) {
            int rowOff = r * cols;
            double s0 = 0.0;
            double s1 = 0.0;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += (double) weights[rowOff + c] * (double) x[c];
                s1 += (double) weights[rowOff + c + 1] * (double) x[c + 1];
            }
            if (c < cols) {
                s0 += (double) weights[rowOff + c] * (double) x[c];
            }
            out[r] = (float) (s0 + s1);
        }
    }

    private static void validateMatvecArgs(
            int weightsLen, int rows, int cols, int xLen, int outLen, String weightsName
    ) {
        if (rows < 0 || cols < 0) {
            throw new IllegalArgumentException("rows and cols must be non-negative: " + rows + "x" + cols);
        }
        long requiredWeights = (long) rows * (long) cols;
        if (weightsLen < requiredWeights) {
            throw new IllegalArgumentException(
                    weightsName + " length " + weightsLen + " < rows*cols " + requiredWeights);
        }
        if (xLen < cols) {
            throw new IllegalArgumentException("x length " + xLen + " < cols " + cols);
        }
        if (outLen < rows) {
            throw new IllegalArgumentException("out length " + outLen + " < rows " + rows);
        }
    }

    private static ForkJoinPool getOrCreatePool() {
        ForkJoinPool pool = sharedPool;
        if (pool == null) {
            synchronized (ScalarTensorOps.class) {
                pool = sharedPool;
                if (pool == null) {
                    ForkJoinPool.ForkJoinWorkerThreadFactory factory = fjPool -> {
                        ForkJoinWorkerThread worker =
                                ForkJoinPool.defaultForkJoinWorkerThreadFactory.newThread(fjPool);
                        worker.setDaemon(true);
                        worker.setName("hoshichat-tensor-" + WORKER_ID.getAndIncrement());
                        return worker;
                    };
                    pool = new ForkJoinPool(MAX_PARALLEL_THREADS, factory, null, false);
                    sharedPool = pool;
                }
            }
        }
        return pool;
    }

    /**
     * Full double-precision pure Java error function {@code erf(x)} using Maclaurin series
     * for {@code |x| <= 1.5} and Laplace continued fraction (modified Lentz) for {@code |x| > 1.5}.
     */
    static double erf(double x) {
        if (Double.isNaN(x)) {
            return Double.NaN;
        }
        double z = Math.abs(x);
        if (z == 0.0) {
            return x;
        }
        if (z >= 6.0) {
            return Math.copySign(1.0, x);
        }
        if (z <= 1.5) {
            double z2 = z * z;
            double term = 1.0;
            double sum = 1.0;
            for (int k = 1; k < 64; k++) {
                term *= -z2 / k;
                double delta = term / (2 * k + 1);
                sum += delta;
                if (Math.abs(delta) <= 1e-16 * Math.abs(sum)) {
                    break;
                }
            }
            return Math.copySign(TWO_OVER_SQRT_PI * z * sum, x);
        }
        // Laplace continued fraction for erfc(z) = exp(-z^2) / (sqrt(pi) * (z + 0.5/(z + 1.0/(z + ...))))
        double f = z;
        double c = f;
        double d = 0.0;
        for (int n = 1; n <= 100; n++) {
            double a = 0.5 * n;
            d = z + a * d;
            if (Math.abs(d) < 1e-30) {
                d = 1e-30;
            }
            c = z + a / c;
            if (Math.abs(c) < 1e-30) {
                c = 1e-30;
            }
            d = 1.0 / d;
            double delta = c * d;
            f *= delta;
            if (Math.abs(delta - 1.0) <= 1e-16) {
                break;
            }
        }
        double erfc = Math.exp(-z * z) / (SQRT_PI * f);
        return Math.copySign(1.0 - erfc, x);
    }

    private static void checkRange(int arrayLen, int off, int len, String name) {
        if (off < 0 || len < 0 || len > arrayLen - off) {
            throw new IndexOutOfBoundsException(
                    "Range [" + off + ", " + (off + (long) len) + ") out of bounds for "
                            + name + " of length " + arrayLen);
        }
    }
}
