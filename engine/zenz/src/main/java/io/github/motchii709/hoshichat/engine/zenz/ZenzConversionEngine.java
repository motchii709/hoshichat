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
 * <p>Thread-safe: serializes inference calls on a reusable {@link ZenzKvCache} and scratch workspace
 * to keep memory bounded without per-request GC churn.
 */
public final class ZenzConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "zenz";

    private final String modelId;
    private final ZenzModelBundle bundle;
    private final ZenzForward forward;
    private final ZenzGreedyDecoder decoder;
    private final ZenzKvCache kvCache;
    private final ZenzForward.Scratch scratch;
    private final Object inferLock = new Object();
    private final AtomicBoolean closed = new AtomicBoolean(false);

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle) {
        this(modelId, bundle, ZenzWeights.load(Objects.requireNonNull(bundle, "bundle")));
    }

    public ZenzConversionEngine(String modelId, ZenzModelBundle bundle, ZenzWeights weights) {
        this.modelId = Objects.requireNonNull(modelId, "modelId");
        this.bundle = Objects.requireNonNull(bundle, "bundle");
        Objects.requireNonNull(weights, "weights");
        this.forward = new ZenzForward(weights, bundle.engramHash());
        this.decoder = new ZenzGreedyDecoder(bundle.config(), bundle.tokenizer(), forward);
        this.kvCache = new ZenzKvCache(bundle.config());
        this.scratch = forward.createScratch();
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
        return !closed.get() && bundle.isOpen();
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

    public ZenzModelBundle bundle() {
        return bundle;
    }

    public ZenzForward forward() {
        return forward;
    }

    public ZenzGreedyDecoder decoder() {
        return decoder;
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            synchronized (inferLock) {
                try {
                    bundle.close();
                } catch (IOException e) {
                    throw new UncheckedIOException("Failed to close zenz model bundle: " + modelId, e);
                }
            }
        }
    }
}
