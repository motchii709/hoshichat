package io.github.motchii709.hoshichat.engine.api;

import java.util.Map;

/**
 * Runtime configuration passed when loading a {@link ConversionEngine} from an {@link EngineProvider}.
 */
public record EngineOptions(
        int threads,
        long timeoutMs,
        boolean autoDownload,
        Map<String, String> extra
) {
    public static final long DEFAULT_TIMEOUT_MS = 1500L;

    public EngineOptions {
        if (threads < 0) {
            throw new IllegalArgumentException("threads must be >= 0, got: " + threads);
        }
        if (timeoutMs < 0L) {
            throw new IllegalArgumentException("timeoutMs must be >= 0, got: " + timeoutMs);
        }
        extra = extra == null ? Map.of() : Map.copyOf(extra);
    }

    public static EngineOptions defaults() {
        return new EngineOptions(0, DEFAULT_TIMEOUT_MS, false, Map.of());
    }
}
