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
    private static final long Q8_PARALLEL_MIN_WORK = 65_536L;
    private static final int Q8_PARALLEL_MIN_ROWS_PER_WORKER = 32;
    private static final int Q8_GEMM_BM = 16;
    private static final int MAX_PARALLEL_THREADS =
            Math.max(1, Math.min(Runtime.getRuntime().availableProcessors(), 8));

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
        float s0 = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        float s3 = 0.0f;
        int i = 0;
        for (; i + 3 < len; i += 4) {
            s0 += a[aOff + i] * b[bOff + i];
            s1 += a[aOff + i + 1] * b[bOff + i + 1];
            s2 += a[aOff + i + 2] * b[bOff + i + 2];
            s3 += a[aOff + i + 3] * b[bOff + i + 3];
        }
        for (; i < len; i++) {
            s0 += a[aOff + i] * b[bOff + i];
        }
        return (s0 + s1) + (s2 + s3);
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
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = 0; c < cols; c++) {
                float xv = x[c];
                s0 += HalfFloat.bf16ToFloat(weightsBf16[o0 + c]) * xv;
                s1 += HalfFloat.bf16ToFloat(weightsBf16[o1 + c]) * xv;
                s2 += HalfFloat.bf16ToFloat(weightsBf16[o2 + c]) * xv;
                s3 += HalfFloat.bf16ToFloat(weightsBf16[o3 + c]) * xv;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < rows; r++) {
            int rowOff = r * cols;
            float s0 = 0.0f;
            float s1 = 0.0f;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += HalfFloat.bf16ToFloat(weightsBf16[rowOff + c]) * x[c];
                s1 += HalfFloat.bf16ToFloat(weightsBf16[rowOff + c + 1]) * x[c + 1];
            }
            if (c < cols) {
                s0 += HalfFloat.bf16ToFloat(weightsBf16[rowOff + c]) * x[c];
            }
            out[r] = s0 + s1;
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
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = 0; c < cols; c++) {
                float xv = x[c];
                s0 += HalfFloat.fp16ToFloatLut(weightsFp16[o0 + c]) * xv;
                s1 += HalfFloat.fp16ToFloatLut(weightsFp16[o1 + c]) * xv;
                s2 += HalfFloat.fp16ToFloatLut(weightsFp16[o2 + c]) * xv;
                s3 += HalfFloat.fp16ToFloatLut(weightsFp16[o3 + c]) * xv;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < rows; r++) {
            int rowOff = r * cols;
            float s0 = 0.0f;
            float s1 = 0.0f;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c]) * x[c];
                s1 += HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c + 1]) * x[c + 1];
            }
            if (c < cols) {
                s0 += HalfFloat.fp16ToFloatLut(weightsFp16[rowOff + c]) * x[c];
            }
            out[r] = s0 + s1;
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

        float[] tile = new float[Math.min(m, GEMM_BM) * Math.min(n, GEMM_BN)];
        for (int mi = 0; mi < m; mi += GEMM_BM) {
            int mEnd = Math.min(mi + GEMM_BM, m);
            int tileM = mEnd - mi;
            for (int ni = 0; ni < n; ni += GEMM_BN) {
                int nEnd = Math.min(ni + GEMM_BN, n);
                int tileN = nEnd - ni;
                int tileLen = tileM * tileN;
                Arrays.fill(tile, 0, tileLen, 0.0f);

                for (int ki = 0; ki < k; ki += GEMM_BK) {
                    int kEnd = Math.min(ki + GEMM_BK, k);
                    for (int i = mi; i < mEnd; i++) {
                        int aRowOff = i * k;
                        int tRowOff = (i - mi) * tileN;
                        int j = ni;
                        for (; j + 3 < nEnd; j += 4) {
                            int b0 = j * k;
                            int b1 = b0 + k;
                            int b2 = b1 + k;
                            int b3 = b2 + k;
                            float s0 = 0.0f;
                            float s1 = 0.0f;
                            float s2 = 0.0f;
                            float s3 = 0.0f;
                            for (int c = ki; c < kEnd; c++) {
                                float av = a[aRowOff + c];
                                s0 += av * bTransposed[b0 + c];
                                s1 += av * bTransposed[b1 + c];
                                s2 += av * bTransposed[b2 + c];
                                s3 += av * bTransposed[b3 + c];
                            }
                            int tj = tRowOff + (j - ni);
                            tile[tj] += s0;
                            tile[tj + 1] += s1;
                            tile[tj + 2] += s2;
                            tile[tj + 3] += s3;
                        }
                        for (; j < nEnd; j++) {
                            int bRowOff = j * k;
                            float s0 = 0.0f;
                            float s1 = 0.0f;
                            float s2 = 0.0f;
                            float s3 = 0.0f;
                            int c = ki;
                            for (; c + 3 < kEnd; c += 4) {
                                s0 += a[aRowOff + c] * bTransposed[bRowOff + c];
                                s1 += a[aRowOff + c + 1] * bTransposed[bRowOff + c + 1];
                                s2 += a[aRowOff + c + 2] * bTransposed[bRowOff + c + 2];
                                s3 += a[aRowOff + c + 3] * bTransposed[bRowOff + c + 3];
                            }
                            for (; c < kEnd; c++) {
                                s0 += a[aRowOff + c] * bTransposed[bRowOff + c];
                            }
                            tile[tRowOff + (j - ni)] += (s0 + s1) + (s2 + s3);
                        }
                    }
                }

                for (int i = mi; i < mEnd; i++) {
                    int outRowOff = i * n + ni;
                    int tRowOff = (i - mi) * tileN;
                    System.arraycopy(tile, tRowOff, out, outRowOff, tileN);
                }
            }
        }
    }

    @Override
    public void matvecQ8(Q8Matrix weights, float[] x, float[] out) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int rows = weights.rows();
        int cols = weights.cols();
        if (x.length < cols) {
            throw new IllegalArgumentException("x length " + x.length + " < cols " + cols);
        }
        if (out.length < rows) {
            throw new IllegalArgumentException("out length " + out.length + " < rows " + rows);
        }
        if (rows == 0) {
            return;
        }
        if (cols == 0) {
            Arrays.fill(out, 0, rows, 0.0f);
            return;
        }
        byte[] qX = new byte[cols];
        float xScale = Q8Matrix.quantizeVector(x, 0, cols, qX, 0);
        if (xScale == 0.0f) {
            Arrays.fill(out, 0, rows, 0.0f);
            return;
        }
        matvecQ8Range(weights.data(), weights.scales(), cols, qX, xScale, out, 0, rows);
    }

    @Override
    public void matvecQ8Parallel(Q8Matrix weights, float[] x, float[] out, int threads) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(x, "x");
        Objects.requireNonNull(out, "out");
        int rows = weights.rows();
        int cols = weights.cols();
        if (x.length < cols) {
            throw new IllegalArgumentException("x length " + x.length + " < cols " + cols);
        }
        if (out.length < rows) {
            throw new IllegalArgumentException("out length " + out.length + " < rows " + rows);
        }
        if (rows == 0) {
            return;
        }
        if (cols == 0) {
            Arrays.fill(out, 0, rows, 0.0f);
            return;
        }
        byte[] qX = new byte[cols];
        float xScale = Q8Matrix.quantizeVector(x, 0, cols, qX, 0);
        if (xScale == 0.0f) {
            Arrays.fill(out, 0, rows, 0.0f);
            return;
        }

        byte[] wData = weights.data();
        float[] wScales = weights.scales();
        long work = (long) rows * (long) cols;
        int workers = work < Q8_PARALLEL_MIN_WORK
                ? 1
                : resolveQ8Workers(threads, rows, Q8_PARALLEL_MIN_ROWS_PER_WORKER);
        if (workers <= 1) {
            matvecQ8Range(wData, wScales, cols, qX, xScale, out, 0, rows);
            return;
        }

        ForkJoinPool pool = getOrCreatePool();
        int stripeChunk = Math.max(4, ((rows + workers - 1) / workers + 3) & ~3);
        int stripeCount = (rows + stripeChunk - 1) / stripeChunk;
        List<ForkJoinTask<?>> tasks = new ArrayList<>(Math.max(0, stripeCount - 1));
        for (int s = 1; s < stripeCount; s++) {
            int start = s * stripeChunk;
            int end = Math.min(start + stripeChunk, rows);
            tasks.add(pool.submit(() -> matvecQ8Range(wData, wScales, cols, qX, xScale, out, start, end)));
        }

        int firstEnd = Math.min(stripeChunk, rows);
        runWithJoin(tasks, () -> matvecQ8Range(wData, wScales, cols, qX, xScale, out, 0, firstEnd));
    }

    @Override
    public void gemmQ8(float[] a, int m, int k, Q8Matrix bTransposed, float[] out) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(bTransposed, "bTransposed");
        Objects.requireNonNull(out, "out");
        int n = validateGemmQ8Args(a, m, k, bTransposed, out);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0) {
            Arrays.fill(out, 0, m * n, 0.0f);
            return;
        }
        byte[] qA = new byte[m * k];
        float[] aScales = new float[m];
        for (int i = 0; i < m; i++) {
            int off = i * k;
            aScales[i] = Q8Matrix.quantizeVector(a, off, k, qA, off);
        }
        gemmQ8Tile(qA, aScales, k, bTransposed.data(), bTransposed.scales(), n, out, 0, m, 0, n);
    }

    @Override
    public void gemmQ8Parallel(float[] a, int m, int k, Q8Matrix bTransposed, float[] out, int threads) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(bTransposed, "bTransposed");
        Objects.requireNonNull(out, "out");
        int n = validateGemmQ8Args(a, m, k, bTransposed, out);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0) {
            Arrays.fill(out, 0, m * n, 0.0f);
            return;
        }

        byte[] qA = new byte[m * k];
        float[] aScales = new float[m];
        for (int i = 0; i < m; i++) {
            int off = i * k;
            aScales[i] = Q8Matrix.quantizeVector(a, off, k, qA, off);
        }

        byte[] wData = bTransposed.data();
        float[] wScales = bTransposed.scales();
        long work = (long) m * (long) n * (long) k;
        int requested = (threads <= 0) ? MAX_PARALLEL_THREADS : Math.min(threads, MAX_PARALLEL_THREADS);
        if (work < Q8_PARALLEL_MIN_WORK || requested <= 1) {
            gemmQ8Tile(qA, aScales, k, wData, wScales, n, out, 0, m, 0, n);
            return;
        }

        // Partition into disjoint (mTile, nTile) slices when m >= 4 so both wide and tall GEMMs scale.
        int mStripes = (m >= 4 && n < requested * 16) ? Math.min(requested, Math.max(1, m / 2)) : 1;
        int nWorkersTarget = Math.max(1, requested / mStripes);
        int nChunk = (n >= 4)
                ? Math.max(4, ((n + nWorkersTarget - 1) / nWorkersTarget + 3) & ~3)
                : n;
        int nStripes = (n + nChunk - 1) / nChunk;
        int mChunk = (m + mStripes - 1) / mStripes;
        int totalTasks = mStripes * nStripes;
        if (totalTasks <= 1) {
            gemmQ8Tile(qA, aScales, k, wData, wScales, n, out, 0, m, 0, n);
            return;
        }

        ForkJoinPool pool = getOrCreatePool();
        List<ForkJoinTask<?>> tasks = new ArrayList<>(totalTasks - 1);
        int firstMEnd = Math.min(mChunk, m);
        int firstNEnd = Math.min(nChunk, n);
        for (int ms = 0; ms < mStripes; ms++) {
            int mStart = ms * mChunk;
            if (mStart >= m) {
                break;
            }
            int mEnd = Math.min(mStart + mChunk, m);
            for (int ns = 0; ns < nStripes; ns++) {
                int nStart = ns * nChunk;
                if (nStart >= n) {
                    break;
                }
                int nEnd = Math.min(nStart + nChunk, n);
                if (ms == 0 && ns == 0) {
                    continue;
                }
                tasks.add(pool.submit(() -> gemmQ8Tile(
                        qA, aScales, k, wData, wScales, n, out, mStart, mEnd, nStart, nEnd)));
            }
        }
        runWithJoin(tasks, () -> gemmQ8Tile(
                qA, aScales, k, wData, wScales, n, out, 0, firstMEnd, 0, firstNEnd));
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
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int c = 0; c < cols; c++) {
                float xv = x[c];
                s0 += weights[o0 + c] * xv;
                s1 += weights[o1 + c] * xv;
                s2 += weights[o2 + c] * xv;
                s3 += weights[o3 + c] * xv;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
        }
        for (; r < endRow; r++) {
            int rowOff = r * cols;
            float s0 = 0.0f;
            float s1 = 0.0f;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                s0 += weights[rowOff + c] * x[c];
                s1 += weights[rowOff + c + 1] * x[c + 1];
            }
            if (c < cols) {
                s0 += weights[rowOff + c] * x[c];
            }
            out[r] = s0 + s1;
        }
    }

    private static void matvecQ8Range(
            byte[] wData, float[] wScales, int cols,
            byte[] qX, float xScale, float[] out, int startRow, int endRow
    ) {
        int r = startRow;
        for (; r + 3 < endRow; r += 4) {
            int o0 = r * cols;
            int o1 = o0 + cols;
            int o2 = o1 + cols;
            int o3 = o2 + cols;
            int a0 = 0;
            int a1 = 0;
            int a2 = 0;
            int a3 = 0;
            for (int c = 0; c < cols; c++) {
                int xv = qX[c];
                a0 += wData[o0 + c] * xv;
                a1 += wData[o1 + c] * xv;
                a2 += wData[o2 + c] * xv;
                a3 += wData[o3 + c] * xv;
            }
            out[r] = a0 * (wScales[r] * xScale);
            out[r + 1] = a1 * (wScales[r + 1] * xScale);
            out[r + 2] = a2 * (wScales[r + 2] * xScale);
            out[r + 3] = a3 * (wScales[r + 3] * xScale);
        }
        for (; r < endRow; r++) {
            int rowOff = r * cols;
            int a0 = 0;
            int a1 = 0;
            int c = 0;
            for (; c + 1 < cols; c += 2) {
                a0 += wData[rowOff + c] * qX[c];
                a1 += wData[rowOff + c + 1] * qX[c + 1];
            }
            if (c < cols) {
                a0 += wData[rowOff + c] * qX[c];
            }
            out[r] = (a0 + a1) * (wScales[r] * xScale);
        }
    }

    private static void gemmQ8Tile(
            byte[] qA, float[] aScales, int k,
            byte[] wData, float[] wScales, int n,
            float[] out, int mStart, int mEnd, int nStart, int nEnd
    ) {
        // Outer token blocks keep qA warm in L1 while 4x2 micro-kernels reuse wData rows across 2 tokens.
        for (int mb = mStart; mb < mEnd; mb += Q8_GEMM_BM) {
            int mbEnd = Math.min(mb + Q8_GEMM_BM, mEnd);
            int r = nStart;
            for (; r + 3 < nEnd; r += 4) {
                int w0 = r * k;
                int w1 = w0 + k;
                int w2 = w1 + k;
                int w3 = w2 + k;
                float ws0 = wScales[r];
                float ws1 = wScales[r + 1];
                float ws2 = wScales[r + 2];
                float ws3 = wScales[r + 3];

                int i = mb;
                for (; i + 1 < mbEnd; i += 2) {
                    int aOff0 = i * k;
                    int aOff1 = aOff0 + k;
                    int acc00 = 0, acc01 = 0, acc02 = 0, acc03 = 0;
                    int acc10 = 0, acc11 = 0, acc12 = 0, acc13 = 0;
                    for (int c = 0; c < k; c++) {
                        int x0 = qA[aOff0 + c];
                        int x1 = qA[aOff1 + c];
                        int v0 = wData[w0 + c];
                        int v1 = wData[w1 + c];
                        int v2 = wData[w2 + c];
                        int v3 = wData[w3 + c];
                        acc00 += v0 * x0;
                        acc01 += v1 * x0;
                        acc02 += v2 * x0;
                        acc03 += v3 * x0;
                        acc10 += v0 * x1;
                        acc11 += v1 * x1;
                        acc12 += v2 * x1;
                        acc13 += v3 * x1;
                    }
                    float s0 = aScales[i];
                    float s1 = aScales[i + 1];
                    int out0 = i * n + r;
                    int out1 = out0 + n;
                    out[out0] = acc00 * (ws0 * s0);
                    out[out0 + 1] = acc01 * (ws1 * s0);
                    out[out0 + 2] = acc02 * (ws2 * s0);
                    out[out0 + 3] = acc03 * (ws3 * s0);
                    out[out1] = acc10 * (ws0 * s1);
                    out[out1 + 1] = acc11 * (ws1 * s1);
                    out[out1 + 2] = acc12 * (ws2 * s1);
                    out[out1 + 3] = acc13 * (ws3 * s1);
                }
                for (; i < mbEnd; i++) {
                    int aOff0 = i * k;
                    int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                    for (int c = 0; c < k; c++) {
                        int x0 = qA[aOff0 + c];
                        acc0 += wData[w0 + c] * x0;
                        acc1 += wData[w1 + c] * x0;
                        acc2 += wData[w2 + c] * x0;
                        acc3 += wData[w3 + c] * x0;
                    }
                    float s0 = aScales[i];
                    int out0 = i * n + r;
                    out[out0] = acc0 * (ws0 * s0);
                    out[out0 + 1] = acc1 * (ws1 * s0);
                    out[out0 + 2] = acc2 * (ws2 * s0);
                    out[out0 + 3] = acc3 * (ws3 * s0);
                }
            }
            for (; r < nEnd; r++) {
                int w0 = r * k;
                float ws0 = wScales[r];
                for (int i = mb; i < mbEnd; i++) {
                    int aOff0 = i * k;
                    int acc0 = 0;
                    int acc1 = 0;
                    int c = 0;
                    for (; c + 1 < k; c += 2) {
                        acc0 += wData[w0 + c] * qA[aOff0 + c];
                        acc1 += wData[w0 + c + 1] * qA[aOff0 + c + 1];
                    }
                    if (c < k) {
                        acc0 += wData[w0 + c] * qA[aOff0 + c];
                    }
                    out[i * n + r] = (acc0 + acc1) * (ws0 * aScales[i]);
                }
            }
        }
    }

    private static int validateGemmQ8Args(float[] a, int m, int k, Q8Matrix bTransposed, float[] out) {
        if (m < 0 || k < 0) {
            throw new IllegalArgumentException("m and k must be non-negative: " + m + ", " + k);
        }
        int n = bTransposed.rows();
        if (bTransposed.cols() != k) {
            throw new IllegalArgumentException(
                    "bTransposed cols " + bTransposed.cols() + " != k " + k);
        }
        long reqA = (long) m * (long) k;
        long reqOut = (long) m * (long) n;
        if (a.length < reqA) {
            throw new IllegalArgumentException("a length " + a.length + " < m*k " + reqA);
        }
        if (out.length < reqOut) {
            throw new IllegalArgumentException("out length " + out.length + " < m*n " + reqOut);
        }
        return n;
    }

    private static int resolveQ8Workers(int threads, int units, int minUnitsPerWorker) {
        int requested = (threads <= 0) ? MAX_PARALLEL_THREADS : Math.min(threads, MAX_PARALLEL_THREADS);
        if (requested <= 1) {
            return 1;
        }
        return Math.min(requested, Math.max(1, units / minUnitsPerWorker));
    }

    private static void runWithJoin(List<ForkJoinTask<?>> tasks, Runnable localTask) {
        RuntimeException failure = null;
        try {
            localTask.run();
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
