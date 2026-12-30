package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.ConversionCandidate;
import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Full Pure Java 17 {@link ConversionEngine} for {@code zenz_hc4} ({@code zenz-v3.5-xsmall}).
 *
 * <p>Weights are quantized into compact {@link io.github.motchii709.hoshichat.engine.safetensors.Q8Matrix}
 * instances at load time and the underlying {@link io.github.motchii709.hoshichat.engine.safetensors.SafeTensorsFile}
 * mmap handle is released immediately so memory stays minimal.
 *
 * <p>Thread-safe: serializes inference calls on a reusable {@link ZenzKvCache} and scratch workspace
 * to keep memory bounded without per-request GC churn.
 */
public final class ZenzConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "zenz";

    private final String modelId;
    private final ZenzConfig config;
    private final ZenzTokenizer tokenizer;
    private final ZenzEngramHash engramHash;
    private final ZenzWeights weights;
    private final ZenzForward forward;
    private final ZenzGreedyDecoder decoder;
    private final ZenzKvCache kvCache;
    private final ZenzForward.Scratch scratch;
    private final Object inferLock = new Object();
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle) {
        this(modelId, bundle, 0);
    }

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle, int threads) {
        this(
                modelId,
                Objects.requireNonNull(bundle, "bundle").config(),
                bundle.tokenizer(),
                bundle.engramHash(),
                loadAndCloseUnchecked(bundle),
                threads
        );
    }

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle, ZenzWeights weights) {
        this(modelId, bundle, weights, 0);
    }

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle, ZenzWeights weights, int threads) {
        this(
                modelId,
                Objects.requireNonNull(bundle, "bundle").config(),
                bundle.tokenizer(),
                bundle.engramHash(),
                weights,
                threads
        );
        closeBundleUnchecked(bundle);
    }

    public ZenzConversionEngine(
            String modelId,
            ZenzConfig config,
            ZenzTokenizer tokenizer,
            ZenzEngramHash engramHash,
            ZenzWeights weights,
            int threads
    ) {
        this.modelId = Objects.requireNonNull(modelId, "modelId");
        this.config = Objects.requireNonNull(config, "config");
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        this.engramHash = Objects.requireNonNull(engramHash, "engramHash");
        this.weights = Objects.requireNonNull(weights, "weights");
        this.forward = new ZenzForward(weights, engramHash, threads);
        this.decoder = new ZenzGreedyDecoder(config, tokenizer, forward);
        this.kvCache = new ZenzKvCache(config);
        this.scratch = forward.createScratch();
    }

    /**
     * Loads quantized weights from {@code bundle}, immediately closes its {@code SafeTensorsFile}
     * mmap handle (even if loading fails), and returns a ready {@link ZenzConversionEngine}.
     */
    public static ZenzConversionEngine loadFromBundle(String modelId, ZenzModelBundle bundle, int threads)
            throws IOException {
        Objects.requireNonNull(modelId, "modelId");
        Objects.requireNonNull(bundle, "bundle");
        ZenzConfig config = bundle.config();
        ZenzTokenizer tokenizer = bundle.tokenizer();
        ZenzEngramHash engramHash = bundle.engramHash();
        final ZenzWeights weights;
        try {
            weights = ZenzWeights.load(bundle);
        } finally {
            bundle.close();
        }
        return new ZenzConversionEngine(modelId, config, tokenizer, engramHash, weights, threads);
    }

    @Override
    public String engineId() {
        return ENGINE_ID;
    }

    @Override
    public String modelId() {
        return modelId;
    }

    @Override
    public boolean isReady() {
        return !closed.get();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request");
        if (!isReady()) {
            return new ConversionResult(List.of(), 0L, ENGINE_ID, modelId, true, "zenz engine is closed");
        }
        String reading = request.readingHiragana();
        if (reading.isEmpty()) {
            return new ConversionResult(
                    List.of(new ConversionCandidate("", 0.0f)),
                    0L,
                    ENGINE_ID,
                    modelId,
                    false,
                    "empty reading"
            );
        }

        synchronized (inferLock) {
            if (!isReady()) {
                return new ConversionResult(List.of(), 0L, ENGINE_ID, modelId, true, "zenz engine is closed");
            }

            ZenzGreedyDecoder.DecodeOutput output = decoder.decode(
                    reading,
                    request.leftContext(),
                    request.deadlineMs(),
                    ZenzGreedyDecoder.DEFAULT_MAX_NEW_TOKENS,
                    kvCache,
                    scratch
            );

            if (output.timedOut() && output.text().isEmpty()) {
                return new ConversionResult(
                        List.of(),
                        output.latencyMs(),
                        ENGINE_ID,
                        modelId,
                        true,
                        "zenz inference deadline exceeded"
                );
            }

            String note = output.timedOut() ? "deadline reached (partial)"
                    : output.truncated() ? "max tokens reached"
                    : "ok";
            List<ConversionCandidate> candidates = List.of(
                    new ConversionCandidate(output.text(), output.avgLogitScore())
            );
            return new ConversionResult(candidates, output.latencyMs(), ENGINE_ID, modelId, false, note);
        }
    }

    public ZenzConfig config() {
        return config;
    }

    public ZenzTokenizer tokenizer() {
        return tokenizer;
    }

    public ZenzEngramHash engramHash() {
        return engramHash;
    }

    public ZenzWeights weights() {
        return weights;
    }

    public ZenzForward forward() {
        return forward;
    }

    public ZenzGreedyDecoder decoder() {
        return decoder;
    }

    public int threads() {
        return forward.threads();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            synchronized (inferLock) {
                // SafeTensorsFile was already closed during engine construction.
            }
        }
    }

    private static ZenzWeights loadAndCloseUnchecked(ZenzModelBundle bundle) {
        try {
            return ZenzWeights.load(bundle);
        } finally {
            closeBundleUnchecked(bundle);
        }
    }

    private static void closeBundleUnchecked(ZenzModelBundle bundle) {
        try {
            bundle.close();
        } catch (IOException e) {
            throw new UncheckedIOException("Failed to close ZenzModelBundle SafeTensorsFile", e);
        }
    }
}
