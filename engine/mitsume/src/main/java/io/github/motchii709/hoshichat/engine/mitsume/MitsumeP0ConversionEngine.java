package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.ConversionEngine;
import io.github.motchii709.hoshichat.engine.api.ConversionRequest;
import io.github.motchii709.hoshichat.engine.api.ConversionResult;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * P0 {@link ConversionEngine} backed by a validated {@link MitsumeModelBundle}.
 *
 * <p>In P0, model loading, safetensors verification, vocabulary/config parsing, and dictionary
 * lookup are live; neural conversion returns {@code fallbackUsed = true} so {@code EngineManager}
 * cleanly falls back to Google/Romaji until P1–P3 inference lands.
 */
public final class MitsumeP0ConversionEngine implements ConversionEngine {
    public static final String ENGINE_ID = "mitsume";
    public static final String P0_NOTE = "P0 bundle ready; P1-P3 inference pending";

    private final MitsumeModelBundle bundle;
    private final MdictOverlay overlay;
    private volatile boolean closed;

    public MitsumeP0ConversionEngine(MitsumeModelBundle bundle) {
        this(bundle, new MdictOverlay(Objects.requireNonNull(bundle, "bundle").lexicon()));
    }

    public MitsumeP0ConversionEngine(MitsumeModelBundle bundle, MdictOverlay overlay) {
        this.bundle = Objects.requireNonNull(bundle, "bundle");
        this.overlay = Objects.requireNonNull(overlay, "overlay");
    }

    @Override
    public String engineId() {
        return ENGINE_ID;
    }

    @Override
    public String modelId() {
        return bundle.modelId();
    }

    @Override
    public boolean isReady() {
        return !closed && !bundle.isClosed();
    }

    @Override
    public ConversionResult convert(ConversionRequest request) {
        long startNanos = System.nanoTime();
        long latencyMs = Math.max(0L, (System.nanoTime() - startNanos) / 1_000_000L);
        if (!isReady()) {
            return new ConversionResult(List.of(), latencyMs, ENGINE_ID, bundle.modelId(), true, "Engine closed");
        }
        return new ConversionResult(List.of(), latencyMs, ENGINE_ID, bundle.modelId(), true, P0_NOTE);
    }

    /** Probes the loaded MTSMDICT lexicon (plus configured overlays) for a reading. */
    public List<DictEntry> dictionaryProbe(String reading) {
        if (!isReady()) {
            throw new IllegalStateException("MitsumeP0ConversionEngine is closed");
        }
        return overlay.lookup(reading);
    }

    /** Probes the loaded MTSMDICT lexicon with per-request dynamic dictionary overlays. */
    public List<DictEntry> dictionaryProbe(
            String reading,
            Map<String, String> userDict,
            Map<String, String> serverDict) {
        if (!isReady()) {
            throw new IllegalStateException("MitsumeP0ConversionEngine is closed");
        }
        return overlay.lookup(reading, userDict, serverDict);
    }

    public MitsumeModelBundle bundle() {
        return bundle;
    }

    public MdictOverlay overlay() {
        return overlay;
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        overlay.close();
        bundle.close();
    }
}
