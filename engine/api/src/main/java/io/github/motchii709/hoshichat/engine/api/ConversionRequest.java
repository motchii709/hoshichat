package io.github.motchii709.hoshichat.engine.api;

import java.util.Map;
import java.util.Objects;

/**
 * Immutable input request for kana-to-kanji conversion.
 */
public record ConversionRequest(
        String readingHiragana,
        String leftContext,
        Map<String, String> userDict,
        Map<String, String> serverDict,
        long deadlineMs,
        int maxCandidates
) {
    public static final long DEFAULT_DEADLINE_MS = 1500L;
    public static final int DEFAULT_MAX_CANDIDATES = 5;

    public ConversionRequest {
        Objects.requireNonNull(readingHiragana, "readingHiragana must not be null");
        leftContext = leftContext == null ? "" : leftContext;
        userDict = userDict == null ? Map.of() : Map.copyOf(userDict);
        serverDict = serverDict == null ? Map.of() : Map.copyOf(serverDict);
        if (deadlineMs < 0L) {
            throw new IllegalArgumentException("deadlineMs must be >= 0, got: " + deadlineMs);
        }
        if (maxCandidates <= 0) {
            throw new IllegalArgumentException("maxCandidates must be > 0, got: " + maxCandidates);
        }
    }

    public static ConversionRequest simple(String readingHiragana) {
        return new ConversionRequest(
                readingHiragana,
                "",
                Map.of(),
                Map.of(),
                DEFAULT_DEADLINE_MS,
                DEFAULT_MAX_CANDIDATES
        );
    }
}
