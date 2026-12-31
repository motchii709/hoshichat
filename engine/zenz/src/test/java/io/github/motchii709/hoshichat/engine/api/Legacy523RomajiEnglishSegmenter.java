package io.github.motchii709.hoshichat.engine.api;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.BiFunction;
import java.util.function.Function;

/**
 * Deterministic segmenter that detects English words embedded inline within
 * Japanese romaji chat inputs (e.g. {@code minecrafthatanosii} -&gt;
 * {@code Minecraft} + {@code hatanosii}) while avoiding false splits on pure
 * Japanese romaji (e.g. {@code modoru} stays intact).
 */
public final class Legacy523RomajiEnglishSegmenter {
    private static final double MIN_WHOLE_TOKEN_ORACLE_SCORE = 0.15;
    private static final double SPAN_COUNT_PENALTY = 2.5;
    private static final int MIN_INLINE_ENGLISH_LEN = 3;
    private static final int MIN_INLINE_DICT_LEN = 5;
    private static final Set<String> ALLOWED_MINECRAFT_ACRONYMS = Set.of(
            "fps", "tps", "mod", "mods", "api", "gui", "pvp", "pve", "npc", "exp", "xp"
    );

    private Legacy523RomajiEnglishSegmenter() {
    }

    /**
     * A contiguous segment produced by {@link #segment}.
     */
    public record Segment(boolean isEnglish, String text) {
        public Segment {
            Objects.requireNonNull(text, "text must not be null");
        }
    }

    /**
     * Splits {@code input} into English and non-English (romaji / literal) segments,
     * preserving whitespace, non-ASCII characters, and Minecraft {@code §.} formatting codes.
     * Adjacent non-English segments are merged.
     */
    public static List<Segment> segment(
            String input,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            Function<String, String> romajiToHiragana
    ) {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(romajiToHiragana, "romajiToHiragana must not be null");

        if (input.isEmpty()) {
            return List.of();
        }

        EnglishWordOracle effectiveOracle = oracle != null ? oracle : EnglishWordOracle.EmptyOracle.INSTANCE;
        DictOverlay dictOverlay = DictOverlay.from(userDict, serverDict);
        int maxWordLen = Math.max(effectiveOracle.maxWordLength(), dictOverlay.maxKeyLength());

        List<Segment> raw = new ArrayList<>();
        int i = 0;
        int len = input.length();
        while (i < len) {
            char c = input.charAt(i);
            // Preserve Minecraft formatting code pairs (§.) verbatim so codes never merge into romaji tokens
            if (c == '§' && i + 1 < len) {
                appendSegment(raw, false, input.substring(i, i + 2));
                i += 2;
                continue;
            }
            if (isAsciiLetter(c)) {
                int end = i + 1;
                while (end < len && isAsciiLetter(input.charAt(end))) {
                    end++;
                }
                String token = input.substring(i, end);
                segmentAsciiToken(token, dictOverlay, effectiveOracle, maxWordLen, romajiToHiragana, raw);
                i = end;
                continue;
            }
            int end = i + 1;
            while (end < len) {
                char next = input.charAt(end);
                if (isAsciiLetter(next) || (next == '§' && end + 1 < len)) {
                    break;
                }
                end++;
            }
            appendSegment(raw, false, input.substring(i, end));
            i = end;
        }
        return List.copyOf(raw);
    }

    /**
     * Segments {@code rawInput}, passes English tokens verbatim while converting romaji spans
     * through {@code romajiToHiragana} and {@code hiraganaConverter}, and preserves whitespace,
     * non-ASCII characters, and Minecraft {@code §.} formatting codes intact.
     *
     * <p>Maintains a rolling context string seeded from {@code initialContext} so that English
     * words immediately preceding Japanese text are visible to {@code hiraganaConverter}.
     */
    public static String convertSegmented(
            String rawInput,
            String initialContext,
            Map<String, String> userDict,
            Map<String, String> serverDict,
            EnglishWordOracle oracle,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        Objects.requireNonNull(rawInput, "rawInput must not be null");
        Objects.requireNonNull(romajiToHiragana, "romajiToHiragana must not be null");
        Objects.requireNonNull(hiraganaConverter, "hiraganaConverter must not be null");

        List<Segment> segments = segment(rawInput, userDict, serverDict, oracle, romajiToHiragana);
        if (segments.isEmpty()) {
            return "";
        }

        StringBuilder out = new StringBuilder(rawInput.length());
        StringBuilder context = new StringBuilder(initialContext == null ? "" : initialContext);

        for (Segment seg : segments) {
            if (seg.isEnglish()) {
                out.append(seg.text());
                context.append(seg.text());
                continue;
            }
            convertNonEnglishSegment(seg.text(), out, context, romajiToHiragana, hiraganaConverter);
        }
        return out.toString();
    }

    private static void convertNonEnglishSegment(
            String text,
            StringBuilder out,
            StringBuilder context,
            Function<String, String> romajiToHiragana,
            BiFunction<String, String, String> hiraganaConverter
    ) {
        int i = 0;
        int len = text.length();
        while (i < len) {
            char c = text.charAt(i);
            if (c == '§' && i + 1 < len) {
                // Keep formatting codes in output without polluting conversion context
                out.append(text, i, i + 2);
                i += 2;
                continue;
            }
            if (isAsciiLetter(c)) {
                int end = i + 1;
                while (end < len && isAsciiLetter(text.charAt(end))) {
                    end++;
                }
                String romaji = text.substring(i, end);
                String hiragana = romajiToHiragana.apply(romaji);
                String converted = hiraganaConverter.apply(hiragana, context.toString());
                String safeConverted = converted != null ? converted : hiragana;
                out.append(safeConverted);
                context.append(safeConverted);
                i = end;
                continue;
            }
            int end = i + 1;
            while (end < len) {
                char next = text.charAt(end);
                if (isAsciiLetter(next) || (next == '§' && end + 1 < len)) {
                    break;
                }
                end++;
            }
            String literal = text.substring(i, end);
            out.append(literal);
            if (context.length() > 0 || !literal.isBlank()) {
                context.append(literal);
            }
            i = end;
        }
    }

    private static void segmentAsciiToken(
            String token,
            DictOverlay dictOverlay,
            EnglishWordOracle oracle,
            int maxWordLen,
            Function<String, String> romajiToHiragana,
            List<Segment> out
    ) {
        int n = token.length();
        double[] dpScore = new double[n + 1];
        int[] nextIdx = new int[n + 1];
        String[] chosenCanonical = new String[n + 1];
        for (int i = 0; i <= n; i++) {
            nextIdx[i] = -1;
        }

        int upperLimit = Math.min(n, Math.max(1, maxWordLen));
        for (int i = n - 1; i >= 0; i--) {
            dpScore[i] = dpScore[i + 1];
            int maxEnd = Math.min(n, i + upperLimit);
            for (int j = maxEnd; j > i; j--) {
                int spanLen = j - i;
                boolean isWholeToken = (i == 0 && j == n);
                String word = token.substring(i, j);
                String lower = word.toLowerCase(Locale.ROOT);

                String exactDict = dictOverlay.lookupExact(word);
                String ciDict = exactDict == null ? dictOverlay.lookupCaseInsensitive(lower) : null;
                boolean inUserOrServer = exactDict != null || ciDict != null;
                Optional<String> oracleHit = inUserOrServer ? Optional.empty() : oracle.lookupCanonical(lower);
                if (!inUserOrServer && oracleHit.isEmpty()) {
                    continue;
                }

                String canonical = exactDict != null
                        ? exactDict
                        : (ciDict != null ? ciDict : oracleHit.get());
                double oracleScore = inUserOrServer ? 1.0 : oracle.englishVsJapaneseScore(lower);

                if (!shouldAcceptSpan(
                        token,
                        i,
                        j,
                        word,
                        lower,
                        canonical,
                        isWholeToken,
                        inUserOrServer,
                        exactDict != null,
                        oracleScore,
                        romajiToHiragana
                )) {
                    continue;
                }

                boolean inDefaultOracle = !inUserOrServer
                        && EnglishWordOracle.defaultMinecraftOracle().lookupCanonical(lower).isPresent();
                double spanGain = spanLen
                        + 0.4 * Math.max(0, spanLen - 3)
                        - SPAN_COUNT_PENALTY
                        + (inUserOrServer ? 0.5 : 0.0)
                        + (inDefaultOracle ? 1.5 : 0.0)
                        + (Math.max(0.0, oracleScore) * 0.1);
                double candidateScore = spanGain + dpScore[j];
                if (candidateScore > dpScore[i] + 1e-9) {
                    dpScore[i] = candidateScore;
                    nextIdx[i] = j;
                    chosenCanonical[i] = canonical;
                }
            }
        }

        int pos = 0;
        while (pos < n) {
            if (nextIdx[pos] > pos) {
                appendSegment(out, true, chosenCanonical[pos]);
                pos = nextIdx[pos];
            } else {
                int start = pos;
                pos++;
                while (pos < n && nextIdx[pos] <= pos) {
                    pos++;
                }
                appendSegment(out, false, token.substring(start, pos));
            }
        }
    }

    private static boolean shouldAcceptSpan(
            String token,
            int i,
            int j,
            String word,
            String lower,
            String canonical,
            boolean isWholeToken,
            boolean inUserOrServer,
            boolean isExactDictMatch,
            double oracleScore,
            Function<String, String> romajiToHiragana
    ) {
        if (isWholeToken) {
            return inUserOrServer
                    || hasAnyUnconvertibleAscii(lower, romajiToHiragana)
                    || (lower.length() >= MIN_INLINE_ENGLISH_LEN && oracleScore > MIN_WHOLE_TOKEN_ORACLE_SCORE);
        }

        // Reject open-vocab ALL-CAPS tokens (e.g. NEC, RAF, FORGED) inline when user typed lowercase
        if (!inUserOrServer && !hasUppercase(word)
                && isAllUppercaseAscii(canonical) && canonical.length() >= 2
                && !ALLOWED_MINECRAFT_ACRONYMS.contains(lower)) {
            return false;
        }

        int spanLen = j - i;
        if (spanLen < MIN_INLINE_ENGLISH_LEN) {
            return isExactDictMatch && hasUppercase(word) && isValidLeftBoundary(token, i, romajiToHiragana);
        }

        if (!isValidLeftBoundary(token, i, romajiToHiragana)) {
            return false;
        }

        // Rule (a): strongly unconvertible romaji (internal or multi-char leftover ASCII)
        // Examples: minecraft -> みねcらft, forge -> fおrげ, github -> ぎtふb,
        // discord -> でぃscおrd, push -> ぷsh, build -> ぶいld, server -> せrゔぇr
        String converted = romajiToHiragana.apply(lower);
        if (hasStrongUnconvertibleAscii(converted)) {
            return true;
        }

        // Rule (b): single trailing unconvertible consonant at a consonant boundary
        // Accepts mod+wo / mod+ni / mod+de, while rejecting mod+oru (vowel) and set+tei (sokuon)
        if (hasSingleTrailingAscii(converted)) {
            if (j == token.length()) {
                return true;
            }
            char lastCh = Character.toLowerCase(lower.charAt(lower.length() - 1));
            char nextCh = Character.toLowerCase(token.charAt(j));
            if (!isVowelOrY(nextCh) && !isSokuonBoundary(lastCh, nextCh)) {
                return true;
            }
        }

        // Rule (c): explicit user/server dict entry of sufficient length
        if (inUserOrServer && spanLen >= MIN_INLINE_DICT_LEN && isValidRightBoundary(token, j)) {
            return isExactDictMatch && hasUppercase(word)
                    || hasAnyUnconvertibleAscii(lower, romajiToHiragana)
                    || !isPureVowelEnding(lower);
        }

        return false;
    }

    private static boolean hasAnyUnconvertibleAscii(String lower, Function<String, String> romajiToHiragana) {
        String converted = romajiToHiragana.apply(lower);
        for (int i = 0; i < converted.length(); i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                return true;
            }
        }
        return false;
    }

    private static boolean hasStrongUnconvertibleAscii(String converted) {
        int asciiCount = 0;
        for (int i = 0; i < converted.length(); i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                asciiCount++;
                if (asciiCount >= 2 || i < converted.length() - 1) {
                    return true;
                }
            }
        }
        return false;
    }

    private static boolean hasSingleTrailingAscii(String converted) {
        if (converted.isEmpty()) {
            return false;
        }
        char last = converted.charAt(converted.length() - 1);
        if (!isAsciiLetter(last)) {
            return false;
        }
        for (int i = 0; i < converted.length() - 1; i++) {
            if (isAsciiLetter(converted.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean isValidLeftBoundary(
            String token,
            int i,
            Function<String, String> romajiToHiragana
    ) {
        if (i == 0) {
            return true;
        }
        char prev = Character.toLowerCase(token.charAt(i - 1));
        char curr = Character.toLowerCase(token.charAt(i));
        if (isVowel(prev)) {
            return true;
        }
        if (prev == 'n') {
            return !isVowelOrY(curr);
        }
        String prefix = token.substring(0, i).toLowerCase(Locale.ROOT);
        String prefixHira = romajiToHiragana.apply(prefix);
        if (prefixHira.isEmpty() || !isAsciiLetter(prefixHira.charAt(prefixHira.length() - 1))) {
            return true;
        }
        if (prev == curr) {
            return false;
        }
        if ((prev == 't' && curr == 's')
                || (prev == 's' && curr == 'h')
                || (prev == 'c' && curr == 'h')
                || (prev == 't' && curr == 'c')) {
            return false;
        }
        return !(curr == 'y' && isYoonConsonant(prev));
    }

    private static boolean isValidRightBoundary(String token, int j) {
        if (j >= token.length()) {
            return true;
        }
        char prev = Character.toLowerCase(token.charAt(j - 1));
        char next = Character.toLowerCase(token.charAt(j));
        if (prev == 'n' && isVowelOrY(next)) {
            return false;
        }
        return !isSokuonBoundary(prev, next);
    }

    private static boolean isSokuonBoundary(char last, char next) {
        return last == next && (last == 'k' || last == 's' || last == 't' || last == 'p' || last == 'c');
    }

    private static boolean isYoonConsonant(char c) {
        return switch (c) {
            case 'k', 's', 't', 'n', 'h', 'm', 'r', 'g', 'z', 'd', 'b', 'p', 'f', 'j' -> true;
            default -> false;
        };
    }

    private static boolean isPureVowelEnding(String lower) {
        return !lower.isEmpty() && isVowel(lower.charAt(lower.length() - 1));
    }

    private static boolean isVowel(char c) {
        char lc = Character.toLowerCase(c);
        return lc == 'a' || lc == 'i' || lc == 'u' || lc == 'e' || lc == 'o';
    }

    private static boolean isVowelOrY(char c) {
        char lc = Character.toLowerCase(c);
        return isVowel(lc) || lc == 'y';
    }

    private static boolean isAsciiLetter(char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    }

    private static boolean isAllAsciiLetters(String s) {
        if (s == null || s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            if (!isAsciiLetter(s.charAt(i))) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasUppercase(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c >= 'A' && c <= 'Z') {
                return true;
            }
        }
        return false;
    }

    private static boolean isAllUppercaseAscii(String s) {
        if (s == null || s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c < 'A' || c > 'Z') {
                return false;
            }
        }
        return true;
    }

    private static void appendSegment(List<Segment> out, boolean isEnglish, String text) {
        if (text.isEmpty()) {
            return;
        }
        if (!isEnglish && !out.isEmpty()) {
            Segment last = out.get(out.size() - 1);
            if (!last.isEnglish()) {
                out.set(out.size() - 1, new Segment(false, last.text() + text));
                return;
            }
        }
        out.add(new Segment(isEnglish, text));
    }

    private static final class DictOverlay {
        private static final DictOverlay EMPTY = new DictOverlay(Map.of(), Map.of(), 0);

        private final Map<String, String> exact;
        private final Map<String, String> caseInsensitive;
        private final int maxKeyLen;

        private DictOverlay(Map<String, String> exact, Map<String, String> caseInsensitive, int maxKeyLen) {
            this.exact = exact;
            this.caseInsensitive = caseInsensitive;
            this.maxKeyLen = maxKeyLen;
        }

        static DictOverlay from(Map<String, String> userDict, Map<String, String> serverDict) {
            boolean emptyUser = userDict == null || userDict.isEmpty();
            boolean emptyServer = serverDict == null || serverDict.isEmpty();
            if (emptyUser && emptyServer) {
                return EMPTY;
            }
            Map<String, String> exact = new HashMap<>();
            Map<String, String> ci = new HashMap<>();
            int maxLen = 0;
            // Insert serverDict first so userDict takes precedence on key collisions
            if (!emptyServer) {
                maxLen = ingest(serverDict, exact, ci, maxLen);
            }
            if (!emptyUser) {
                maxLen = ingest(userDict, exact, ci, maxLen);
            }
            if (exact.isEmpty()) {
                return EMPTY;
            }
            return new DictOverlay(exact, ci, maxLen);
        }

        private static int ingest(
                Map<String, String> source,
                Map<String, String> exact,
                Map<String, String> ci,
                int maxLen
        ) {
            for (Map.Entry<String, String> entry : source.entrySet()) {
                String key = entry.getKey();
                String value = entry.getValue();
                if (value == null || value.isEmpty() || !isAllAsciiLetters(key)) {
                    continue;
                }
                exact.put(key, value);
                ci.put(key.toLowerCase(Locale.ROOT), value);
                maxLen = Math.max(maxLen, key.length());
            }
            return maxLen;
        }

        String lookupExact(String word) {
            return exact.get(word);
        }

        String lookupCaseInsensitive(String lower) {
            return caseInsensitive.get(lower);
        }

        int maxKeyLength() {
            return maxKeyLen;
        }
    }
}
