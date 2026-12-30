package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;
import java.util.Objects;

/**
 * P0 {@link ConversionEngine} implementation for {@code zenz_hc4}.
 *
 * <p>Validates and holds the loaded {@link ZenzModelBundle}, and returns {@code fallbackUsed = true}
 * until P1 HC4/GQA/Engram/MoE inference is implemented.
 */
public final class ZenzP0ConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "zenz";
    public static final String FALLBACK_NOTE = "P0 bundle ready; P1 HC4/MoE inference pending";

    private final String modelId;
    private final ZenzModelBundle bundle;

    public ZenzP0ConversionEngine(String modelId, ZenzModelBundle bundle) {
        this.modelId = Objects.requireNonNull(modelId, "modelId");
        this.bundle = Objects.requireNonNull(bundle, "bundle");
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
        return bundle.isOpen();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        Objects.requireNonNull(request, "request");
        long startNanos = System.nanoTime();
        String note = isReady() ? FALLBACK_NOTE : "zenz engine is closed";
        long latencyMs = Math.max(0L, (System.nanoTime() - startNanos) / 1_000_000L);
        return new ConversionResult(List.of(), latencyMs, ENGINE_ID, modelId, true, note);
    }

    public ZenzModelBundle bundle() {
        return bundle;
    }

    @Override
    public void close() {
        try {
            bundle.close();
        } catch (IOException e) {
            throw new UncheckedIOException("Failed to close zenz model bundle: " + modelId, e);
        }
    }
}
