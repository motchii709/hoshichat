package io.github.motchii709.hoshichat.engine.api;

import java.util.List;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Fallback conversion engine that passes the hiragana reading through unchanged.
 */
public final class RomajiOnlyConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "romaji_only";
    public static final String MODEL_ID = "builtin";

    private final AtomicBoolean closed = new AtomicBoolean(false);

    @Override
    public String engineId() {
        return ENGINE_ID;
    }

    @Override
    public String modelId() {
        return MODEL_ID;
    }

    @Override
    public boolean isReady() {
        return !closed.get();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request must not be null");
        long startNanos = System.nanoTime();
        if (closed.get()) {
            return new ConversionResult(
                    List.of(),
                    elapsedMillis(startNanos),
                    ENGINE_ID,
                    MODEL_ID,
                    false,
                    "engine closed"
            );
        }
        return new ConversionResult(
                List.of(new ConversionCandidate(request.readingHiragana(), 1.0f)),
                elapsedMillis(startNanos),
                ENGINE_ID,
                MODEL_ID,
                false,
                ""
        );
    }

    @Override
    public void close() {
        closed.set(true);
    }

    private static long elapsedMillis(long startNanos) {
        return Math.max(0L, TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - startNanos));
    }
}
