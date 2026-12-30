package io.github.motchii709.hoshichat.engine.zenz;

import com.google.gson.Gson;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ZenzTokenizerTest {
    private static final int ID_EE = 172; // 0xEE -> "î"
    private static final int ID_B8 = 120; // 0xB8 -> "¸"
    private static final int ID_80 = 202; // 0x80 -> "Ģ" (U+EE00 tail)
    private static final int ID_81 = 203; // 0x81 -> "ģ" (U+EE01 tail)
    private static final int ID_82 = 204; // 0x82 -> "Ĥ" (U+EE02 tail)

    private static final Set<Integer> OMITTED_BYTES = Set.of(0x0A, 0x0D, 0x20);

    private static final class MiniVocabBuilder {
        private final char[] b2u = ZenzTokenizer.byteToUnicodeTable();
        private final Map<String, Integer> vocab = new LinkedHashMap<>();
        private final StringBuilder merges = new StringBuilder("#version: 0.2\n");
        private int nextMergeId = 300;

        MiniVocabBuilder() {
            vocab.put("[UNK]", 0);
            vocab.put("[PAD]", 1);
            vocab.put("<s>", 2);
            vocab.put("</s>", 3);

            Map<Integer, Integer> pinnedBytes = Map.of(
                    0xB8, ID_B8,
                    0xEE, ID_EE,
                    0x80, ID_80,
                    0x81, ID_81,
                    0x82, ID_82
            );
            Set<Integer> pinnedIds = Set.copyOf(pinnedBytes.values());

            for (Map.Entry<Integer, Integer> entry : pinnedBytes.entrySet()) {
                vocab.put(String.valueOf(b2u[entry.getKey()]), entry.getValue());
            }

            int nextByteId = 4;
            for (int b = 0; b < 256; b++) {
                if (OMITTED_BYTES.contains(b) || pinnedBytes.containsKey(b)) {
                    continue;
                }
                while (pinnedIds.contains(nextByteId)) {
                    nextByteId++;
                }
                vocab.put(String.valueOf(b2u[b]), nextByteId++);
            }
        }

        String toByteString(String text) {
            byte[] utf8 = text.getBytes(StandardCharsets.UTF_8);
            StringBuilder sb = new StringBuilder(utf8.length);
            for (byte raw : utf8) {
                sb.append(b2u[raw & 0xFF]);
            }
            return sb.toString();
        }

        int addMerge(String firstMapped, String secondMapped) {
            merges.append(firstMapped).append(' ').append(secondMapped).append('\n');
            String combined = firstMapped + secondMapped;
            int id = nextMergeId++;
            vocab.put(combined, id);
            return id;
        }

        /**
         * Adds merges collapsing a multi-byte character or string into a single vocab token.
         */
        int addMergedText(String text) {
            String mapped = toByteString(text);
            String current = String.valueOf(mapped.charAt(0));
            int id = vocab.get(current);
            for (int i = 1; i < mapped.length(); i++) {
                String next = String.valueOf(mapped.charAt(i));
                String combined = current + next;
                Integer existing = vocab.get(combined);
                if (existing != null) {
                    id = existing;
                } else {
                    id = addMerge(current, next);
                }
                current = combined;
            }
            return id;
        }

        ZenzTokenizer build() throws IOException {
            return build(ZenzTokenizer.DEFAULT_MAX_POSITION_EMBEDDINGS, ZenzTokenizer.DEFAULT_RESERVED_OUTPUT_TOKENS);
        }

        ZenzTokenizer build(int maxPos, int reservedOutput) throws IOException {
            String vocabJson = new Gson().toJson(vocab);
            return ZenzTokenizer.fromStrings(vocabJson, merges.toString(), maxPos, reservedOutput);
        }

        String vocabJson() {
            return new Gson().toJson(vocab);
        }

        String mergesTxt() {
            return merges.toString();
        }
    }

    @Test
    void verifiesKnownGpt2ByteToUnicodeMappings() {
        char[] table = ZenzTokenizer.byteToUnicodeTable();
        assertEquals('\u00EE', table[0xEE]); // î
        assertEquals('\u00B8', table[0xB8]); // ¸
        assertEquals('\u0120', table[0x20]); // Ġ
        assertEquals('\u0122', table[0x80]); // Ģ
        assertEquals('\u0123', table[0x81]); // ģ
        assertEquals('\u0124', table[0x82]); // Ĥ
        assertEquals('\u010A', table[0x0A]); // Ċ
        assertEquals('\u010D', table[0x0D]); // č
    }

    @Test
    void puaMarkersExpandToExactThreeByteTokens() throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        int kyoId = builder.addMergedText("キョ");
        int uId = builder.addMergedText("ウ");
        int toId = builder.addMergedText("ト");
        int kyotoKanjiId = builder.addMergedText("京都");
        builder.addMergedText("\u3000");

        ZenzTokenizer tokenizer = builder.build();

        assertArrayEquals(new int[]{ID_EE, ID_B8, ID_80}, tokenizer.encode("\uEE00"));
        assertArrayEquals(new int[]{ID_EE, ID_B8, ID_81}, tokenizer.encode("\uEE01"));
        assertArrayEquals(new int[]{ID_EE, ID_B8, ID_82}, tokenizer.encode("\uEE02"));

        String prompt = "\uEE02京都\uEE00キョウト\uEE01";
        int[] expected = {
                ID_EE, ID_B8, ID_82,
                kyotoKanjiId,
                ID_EE, ID_B8, ID_80,
                kyoId, uId, toId,
                ID_EE, ID_B8, ID_81
        };
        int[] actual = tokenizer.encode(prompt);
        assertArrayEquals(expected, actual);
        assertEquals(prompt, tokenizer.decode(actual));
    }

    @Test
    void preprocessReplacesAsciiSpaceAndStripsNewlines() throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        int fullWidthSpaceId = builder.addMergedText("\u3000");
        ZenzTokenizer tokenizer = builder.build();

        assertEquals("a\u3000bcde", ZenzTokenizer.preprocess("a b\r\nc\nd\re"));
        assertEquals("", ZenzTokenizer.preprocess(null));
        assertEquals("", ZenzTokenizer.preprocess("\r\n"));

        // Raw ASCII space 0x20 is absent from vocab and becomes [UNK]=0.
        int[] rawIds = tokenizer.encode("a b");
        assertTrue(contains(rawIds, 0), "Expected missing 0x20 byte to map to [UNK]=0");

        // Preprocessed text uses U+3000 and contains zero [UNK] tokens.
        int[] cleanIds = tokenizer.encode(ZenzTokenizer.preprocess("a b\r\n"));
        assertFalse(contains(cleanIds, 0), "Expected no [UNK] after preprocess");
        assertTrue(contains(cleanIds, fullWidthSpaceId));
        assertEquals("a\u3000b", tokenizer.decode(cleanIds));
    }

    @Test
    void hiraganaToKatakanaConvertsFullRangeAndPreservesOtherChars() {
        assertEquals("ァアイウエオンヶー", ZenzTokenizer.hiraganaToKatakana("ぁあいうえおんゖー"));
        assertEquals("キョウトデハタラク", ZenzTokenizer.hiraganaToKatakana("きょうとではたらく"));
        assertEquals("京都123ABC\u3000。", ZenzTokenizer.hiraganaToKatakana("京都123ABC\u3000。"));
        assertEquals("", ZenzTokenizer.hiraganaToKatakana(null));
    }

    @Test
    void buildPromptOmitsLeftContextWhenEmptyAndTrimsFromLeft() throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        builder.addMergedText("キョ");
        builder.addMergedText("ウ");
        builder.addMergedText("ト");
        builder.addMergedText("あ");
        builder.addMergedText("い");
        builder.addMergedText("う");
        builder.addMergedText("え");
        builder.addMergedText("\u3000");

        ZenzTokenizer tokenizer = builder.build();

        // Empty / null / newline-only left context omits \uEE02 block.
        assertEquals("\uEE00キョウト\uEE01", tokenizer.buildPrompt("きょうと", ""));
        assertEquals("\uEE00キョウト\uEE01", tokenizer.buildPrompt("きょうと", null));
        assertEquals("\uEE00キョウト\uEE01", tokenizer.buildPrompt("きょうと", "\r\n"));

        // Non-empty left context prepends \uEE02 and preprocesses spaces/newlines.
        assertEquals(
                "\uEE02あい\u3000う\uEE00キョウト\uEE01",
                tokenizer.buildPrompt("きょうと\n", "あい う\r\n")
        );

        // basePrompt = \uEE00(3) + キョ(1) + ウ(1) + ト(1) + \uEE01(3) = 9 tokens.
        // With budget 14 tokens: \uEE02(3) + 2 context tokens + basePrompt(9) = 14 tokens -> keeps "うえ".
        ZenzTokenizer tightTokenizer = builder.build(18, 4);
        String trimmed = tightTokenizer.buildPrompt("きょうと", "あいうえ");
        assertEquals("\uEE02うえ\uEE00キョウト\uEE01", trimmed);
        assertTrue(tightTokenizer.encode(trimmed).length <= 14);

        // If basePrompt alone exceeds budget, keep basePrompt cleanly without left context.
        String tooTight = tightTokenizer.buildPrompt("きょうと", "あいうえ", 5);
        assertEquals("\uEE00キョウト\uEE01", tooTight);
    }

    @Test
    void appliesGreedyBpeMergeOrderByRank() throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        int aId = builder.addMergedText("あ");
        builder.addMergedText("い");
        builder.addMergedText("う");
        // Add higher-priority (lower-rank) merge い+う BEFORE あ+い.
        int iuId = builder.addMerge(builder.toByteString("い"), builder.toByteString("う"));
        builder.addMerge(builder.toByteString("あ"), builder.toByteString("い"));

        ZenzTokenizer tokenizer = builder.build();
        int[] ids = tokenizer.encode("あいう");
        assertArrayEquals(new int[]{aId, iuId}, ids);
        assertEquals("あいう", tokenizer.decode(ids));
    }

    @Test
    void decodeReplacesInvalidUtf8WithReplacementChar() throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        ZenzTokenizer tokenizer = builder.build();

        // Lone continuation byte 0x80 (ID 202) is invalid UTF-8 and must decode to U+FFFD.
        assertEquals("\uFFFD", tokenizer.decode(new int[]{ID_80}));
    }

    @Test
    void loadsFromDiskAndRejectsMalformedMerges(@TempDir Path tempDir) throws IOException {
        MiniVocabBuilder builder = new MiniVocabBuilder();
        builder.addMergedText("京都");
        Path vocabPath = tempDir.resolve("vocab.json");
        Path mergesPath = tempDir.resolve("merges.txt");
        Files.writeString(vocabPath, builder.vocabJson(), StandardCharsets.UTF_8);
        Files.writeString(mergesPath, builder.mergesTxt(), StandardCharsets.UTF_8);

        ZenzTokenizer tokenizer = ZenzTokenizer.load(vocabPath, mergesPath);
        assertTrue(tokenizer.vocabSize() > 250);
        assertEquals("京都", tokenizer.decode(tokenizer.encode("京都")));

        assertThrows(
                IllegalArgumentException.class,
                () -> ZenzTokenizer.fromStrings(builder.vocabJson(), "only_one_token\n")
        );
    }

    private static boolean contains(int[] array, int target) {
        for (int v : array) {
            if (v == target) {
                return true;
            }
        }
        return false;
    }
}
