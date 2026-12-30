package io.github.motchii709.hoshichat.engine.api;

import java.util.List;
import java.util.Optional;

/**
 * Output of a conversion call, including provenance and latency metadata.
 */
public record ConversionResult(
        List<ConversionCandidate> candidates,
        long latencyMs,
        String engineId,
        String modelId,
        boolean fallbackUsed,
        String note
) {
    public ConversionResult {
        candidates = candidates == null ? List.of() : List.copyOf(candidates);
        latencyMs = Math.max(0L, latencyMs);
        engineId = engineId == null ? "" : engineId;
        modelId = modelId == null ? "" : modelId;
        note = note == null ? "" : note;
    }

    public Optional<String> topText() {
        return candidates.isEmpty() ? Optional.empty() : Optional.of(candidates.get(0).text());
    }
}
