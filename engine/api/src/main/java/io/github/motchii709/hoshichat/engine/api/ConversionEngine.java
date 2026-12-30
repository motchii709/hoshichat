package io.github.motchii709.hoshichat.engine.api;

import java.util.Optional;

/**
 * Pure Java conversion engine contract implemented by neural, API, and fallback engines.
 */
public interface ConversionEngine extends AutoCloseable {
    String engineId();

    String modelId();

    boolean isReady();

    ConversionResult convert(ConversionRequest request);

    /**
     * Optional English word oracle backed by the engine's loaded dictionary (if available).
     */
    default Optional<EnglishWordOracle> englishWordOracle() {
        return Optional.empty();
    }

    /**
     * Optional Japanese reading oracle backed by the engine's loaded dictionary (if available).
     */
    default Optional<JapaneseWordOracle> japaneseWordOracle() {
        return Optional.empty();
    }

    @Override
    void close();
}
