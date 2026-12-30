package io.github.motchii709.hoshichat.engine.mitsume;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.io.StringReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/**
 * Reader for the multi-section UTF-8 TSV {@code english.dat} file used by {@code mitsume-v1}
 * (matching upstream {@code mitsume-core/src/english.rs}).
 *
 * <p>File structure:
 * <pre>{@code
 * mitsume-english 1
 * #words
 * <key>\t<count>\t<surface1>\t...
 * #en grams 1
 * <gram>\t<double>
 * #en contexts 1
 * <context>\t<double>
 * #ja grams 0
 * <gram>\t<double>
 * #ja contexts 0
 * <context>\t<double>
 * }</pre>
 */
public final class EnglishDatReader {
    public static final String FORMAT_HEADER = "mitsume-english 1";

    private final Map<String, WordEntry> words;
    private final int maxLen;
    private final boolean ascii;
    private final LetterModel enModel;
    private final LetterModel jaModel;

    private EnglishDatReader(
            Map<String, WordEntry> words,
            int maxLen,
            boolean ascii,
            LetterModel enModel,
            LetterModel jaModel) {
        this.words = words;
        this.maxLen = maxLen;
        this.ascii = ascii;
        this.enModel = enModel;
        this.jaModel = jaModel;
    }

    /** Opens and parses an {@code english.dat} file from disk. */
    public static EnglishDatReader open(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            return parse(reader);
        }
    }

    /** Parses an {@code english.dat} payload from a UTF-8 string. */
    public static EnglishDatReader parse(String text) throws IOException {
        Objects.requireNonNull(text, "text");
        try (BufferedReader reader = new BufferedReader(new StringReader(text))) {
            return parse(reader);
        }
    }

    /** Parses an {@code english.dat} payload from a {@link Reader}. */
    public static EnglishDatReader parse(Reader source) throws IOException {
        Objects.requireNonNull(source, "source");
        BufferedReader reader = source instanceof BufferedReader br ? br : new BufferedReader(source);
        String firstLine = reader.readLine();
        if (!FORMAT_HEADER.equals(firstLine)) {
            throw new IOException("Invalid english.dat header: expected \"" + FORMAT_HEADER
                    + "\", got \"" + firstLine + "\"");
        }

        Map<String, WordEntry> words = new HashMap<>();
        Map<String, ModelBuilder> models = new HashMap<>();
        String sectionModel = null;
        String sectionTable = null;

        String line;
        int lineNumber = 1;
        while ((line = reader.readLine()) != null) {
            lineNumber++;
            if (line.startsWith("#")) {
                String header = line.substring(1);
                String[] parts = header.split(" ", -1);
                if (parts.length == 1 && "words".equals(parts[0])) {
                    sectionModel = "";
                    sectionTable = "words";
                } else if (parts.length == 3 && ("grams".equals(parts[1]) || "contexts".equals(parts[1]))) {
                    String modelName = parts[0];
                    String table = parts[1];
                    boolean bounds = "1".equals(parts[2]);
                    models.computeIfAbsent(modelName, ignored -> new ModelBuilder(bounds));
                    sectionModel = modelName;
                    sectionTable = table;
                } else {
                    throw new IOException("english.dat line " + lineNumber + ": unknown section \"#" + header + "\"");
                }
                continue;
            }

            if (sectionTable == null) {
                if (line.isEmpty()) {
                    continue;
                }
                throw new IOException("english.dat line " + lineNumber + ": data before section header");
            }

            String[] fields = line.split("\t", -1);
            if ("words".equals(sectionTable)) {
                if (fields.length < 2) {
                    throw new IOException("english.dat line " + lineNumber + ": malformed word entry");
                }
                String key = fields[0];
                long count;
                try {
                    count = Long.parseUnsignedLong(fields[1]);
                } catch (NumberFormatException e) {
                    throw new IOException("english.dat line " + lineNumber + ": invalid word count \"" + fields[1] + "\"", e);
                }
                List<String> surfaces = new ArrayList<>(Math.max(0, fields.length - 2));
                for (int i = 2; i < fields.length; i++) {
                    surfaces.add(fields[i]);
                }
                words.put(key, new WordEntry(count, Collections.unmodifiableList(surfaces)));
            } else {
                if (fields.length != 2) {
                    throw new IOException("english.dat line " + lineNumber + ": malformed gram entry");
                }
                double value;
                try {
                    value = Double.parseDouble(fields[1]);
                } catch (NumberFormatException e) {
                    throw new IOException("english.dat line " + lineNumber + ": invalid gram value \"" + fields[1] + "\"", e);
                }
                ModelBuilder mb = models.get(sectionModel);
                if ("grams".equals(sectionTable)) {
                    mb.grams.put(fields[0], value);
                } else {
                    mb.contexts.put(fields[0], value);
                }
            }
        }

        ModelBuilder enBuilder = models.remove("en");
        ModelBuilder jaBuilder = models.remove("ja");
        if (enBuilder == null || jaBuilder == null) {
            throw new IOException("english.dat is missing required #en or #ja letter models");
        }

        int maxLen = 0;
        boolean ascii = true;
        for (String key : words.keySet()) {
            int len = key.codePointCount(0, key.length());
            if (len > maxLen) {
                maxLen = len;
            }
            if (ascii && !isAscii(key)) {
                ascii = false;
            }
        }

        return new EnglishDatReader(
                Collections.unmodifiableMap(words),
                maxLen,
                ascii,
                enBuilder.build(),
                jaBuilder.build());
    }

    /** Looks up a word by spelling (case-insensitive via lower-casing). */
    public Optional<WordEntry> lookup(String key) {
        Objects.requireNonNull(key, "key");
        return Optional.ofNullable(words.get(key.toLowerCase(Locale.ROOT)));
    }

    /**
     * Log-likelihood ratio per character comparing the English 4-gram model against the Japanese
     * romaji 4-gram model: {@code (en.logp(keys) - ja.logp(keys)) / charCount}.
     */
    public double typedScore(String keys) {
        Objects.requireNonNull(keys, "keys");
        String lower = keys.toLowerCase(Locale.ROOT);
        int len = lower.codePointCount(0, lower.length());
        if (len == 0) {
            return 0.0;
        }
        return (enModel.logp(lower) - jaModel.logp(lower)) / (double) len;
    }

    public LetterModel englishModel() {
        return enModel;
    }

    public LetterModel japaneseModel() {
        return jaModel;
    }

    public int wordCount() {
        return words.size();
    }

    public boolean isEmpty() {
        return words.isEmpty();
    }

    public int maxLen() {
        return maxLen;
    }

    public boolean isAscii() {
        return ascii;
    }

    private static boolean isAscii(String s) {
        for (int i = 0; i < s.length(); i++) {
            if (s.charAt(i) > 0x7F) {
                return false;
            }
        }
        return true;
    }

    /** Word entry storing corpus frequency count and ranked surface casings. */
    public record WordEntry(long count, List<String> surfaces) {
        public WordEntry {
            surfaces = surfaces == null ? List.of() : List.copyOf(surfaces);
        }
    }

    /** Add-k smoothed character 4-gram model with longest-context backoff. */
    public static final class LetterModel {
        public static final int N = 4;
        public static final double K = 0.1;
        public static final double VOCAB = 28.0;

        private final boolean bounds;
        private final Map<String, Double> grams;
        private final Map<String, Double> contexts;

        public LetterModel(boolean bounds, Map<String, Double> grams, Map<String, Double> contexts) {
            this.bounds = bounds;
            this.grams = Collections.unmodifiableMap(new HashMap<>(grams));
            this.contexts = Collections.unmodifiableMap(new HashMap<>(contexts));
        }

        public boolean hasBounds() {
            return bounds;
        }

        public int gramCount() {
            return grams.size();
        }

        public int contextCount() {
            return contexts.size();
        }

        public double logp(String word) {
            Objects.requireNonNull(word, "word");
            int[] cp = buildText(word);
            double total = 0.0;
            int start = bounds ? N - 1 : 0;
            for (int i = start; i < cp.length; i++) {
                for (int order = N; order >= 1; order--) {
                    if (order > i + 1) {
                        continue;
                    }
                    String ctx = new String(cp, i + 1 - order, order - 1);
                    Double seenObj = contexts.get(ctx);
                    double seen = seenObj != null ? seenObj : 0.0;
                    if (seen > 0.0 || order == 1) {
                        String gram = new String(cp, i + 1 - order, order);
                        Double countObj = grams.get(gram);
                        double count = countObj != null ? countObj : 0.0;
                        total += Math.log((count + K) / (seen + K * VOCAB));
                        break;
                    }
                }
            }
            return total;
        }

        private int[] buildText(String word) {
            int[] wordCp = word.codePoints().toArray();
            if (!bounds) {
                return wordCp;
            }
            int prefix = N - 1;
            int[] out = new int[prefix + wordCp.length + 1];
            for (int i = 0; i < prefix; i++) {
                out[i] = '^';
            }
            System.arraycopy(wordCp, 0, out, prefix, wordCp.length);
            out[out.length - 1] = '$';
            return out;
        }
    }

    private static final class ModelBuilder {
        final boolean bounds;
        final Map<String, Double> grams = new HashMap<>();
        final Map<String, Double> contexts = new HashMap<>();

        ModelBuilder(boolean bounds) {
            this.bounds = bounds;
        }

        LetterModel build() {
            return new LetterModel(bounds, grams, contexts);
        }
    }
}
