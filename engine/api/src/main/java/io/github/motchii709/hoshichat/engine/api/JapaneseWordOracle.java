package io.github.motchii709.hoshichat.engine.api;

/**
 * Provides Japanese reading (hiragana) existence checks for the Viterbi
 * Japanese-vs-English lattice in {@link RomajiEnglishSegmenter}.
 */
public interface JapaneseWordOracle {
    int DEFAULT_MAX_READING_LENGTH = 12;

    /**
     * Returns {@code true} if {@code hiragana} is a known Japanese reading.
     */
    boolean containsReading(String hiragana);

    /**
     * Maximum hiragana reading length (in characters) to probe against this oracle.
     */
    default int maxReadingLength() {
        return DEFAULT_MAX_READING_LENGTH;
    }

    /**
     * Returns an oracle that always returns {@code false}.
     */
    static JapaneseWordOracle empty() {
        return EmptyJapaneseWordOracle.INSTANCE;
    }

    final class EmptyJapaneseWordOracle implements JapaneseWordOracle {
        static final EmptyJapaneseWordOracle INSTANCE = new EmptyJapaneseWordOracle();

        private EmptyJapaneseWordOracle() {
        }

        @Override
        public boolean containsReading(String hiragana) {
            return false;
        }
    }
}
