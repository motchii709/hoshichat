package io.github.motchii709.hoshichat.engine.api;

import java.util.Objects;

/**
 * A single ranked conversion candidate with its score.
 */
public record ConversionCandidate(String text, float score) {
    public ConversionCandidate {
        Objects.requireNonNull(text, "text must not be null");
    }
}
