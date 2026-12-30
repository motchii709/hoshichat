package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.JapaneseWordOracle;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.TreeMap;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MtsmDictReaderTest {

    @TempDir
    Path tempDir;

    @Test
    void lookupMultipleReadingsMozcSudachiAndSharedSurfaces() throws IOException {
        byte[] bytes = new SyntheticMtsmDictBuilder()
                .addMozc("みつめ", "三つ目", 3200)
                .addMozc("みつめ", "見つめ", 4100)
                .addSudachi("みつめ", "ミツメ", 6500)
                .addMozc("こうえん", "公園", 2100)
                .addMozc("こうえん", "公演", 2800)
                .addSudachi("こうえん", "講演", 2900)
                .addMozc("こんにちは", "今日は", 1800)
                .addMozc("かん", "缶", 10)
                .addMozc("かん", "間", 20)
                .addMozc("かんじ", "漢字", 5)
                .addMozc("かんじ", "感じ", 6)
                .addSudachi("かんじ", "幹事", 7)
                .addSudachi("かんじょう", "感情", 3)
                .addMozc("てすと", "テスト", -150)
                // Shared surface across two readings
                .addMozc("あいて", "相手", 1200)
                .addSudachi("そうて", "相手", 9900)
                .build();

        Path dictPath = tempDir.resolve("lexicon.dict");
        Files.write(dictPath, bytes);

        try (MtsmDictReader reader = MtsmDictReader.open(dictPath)) {
            assertEquals(2, reader.version());
            assertEquals(60, reader.topN());
            assertEquals(16, reader.maxSpan());
            assertEquals(9, reader.readingCount());
            assertEquals(16, reader.entryCount());
            assertEquals(15, reader.surfaceCount()); // "相手" is shared
            assertFalse(reader.hasSurfaceTable());

            List<DictEntry> kanji = reader.lookup("かんじ");
            assertEquals(List.of(
                    DictEntry.ofMtsm("漢字", 5, DictEntry.FLAG_MOZC),
                    DictEntry.ofMtsm("感じ", 6, DictEntry.FLAG_MOZC),
                    DictEntry.ofMtsm("幹事", 7, DictEntry.FLAG_SUDACHI)
            ), kanji);
            assertEquals(2, reader.lookupMozc("かんじ").size());
            assertEquals(1, reader.lookupSudachi("かんじ").size());
            assertTrue(kanji.get(2).isSudachi());
            assertFalse(kanji.get(0).isSudachi());

            List<DictEntry> kanjo = reader.lookup("かんじょう");
            assertEquals(0, reader.lookupMozc("かんじょう").size());
            assertEquals(List.of(DictEntry.ofMtsm("感情", 3, DictEntry.FLAG_SUDACHI)), kanjo);

            List<DictEntry> neg = reader.lookup("てすと");
            assertEquals(List.of(DictEntry.ofMtsm("テスト", -150, DictEntry.FLAG_MOZC)), neg);

            assertEquals("三つ目", reader.lookup("みつめ").get(0).surface());
            assertEquals("公園", reader.lookup("こうえん").get(0).surface());
            assertEquals("今日は", reader.lookup("こんにちは").get(0).surface());
            assertEquals("相手", reader.lookup("あいて").get(0).surface());
            assertEquals("相手", reader.lookup("そうて").get(0).surface());

            assertTrue(reader.lookup("そんざいしない").isEmpty());
            assertEquals(-1, reader.lookupIndex("か"));

            JapaneseWordOracle jaOracle = new JapaneseWordOracle() {
                @Override
                public boolean containsReading(String hiragana) {
                    if (hiragana == null || hiragana.isEmpty()) {
                        return false;
                    }
                    return reader.lookupIndex(hiragana) >= 0;
                }

                @Override
                public int maxReadingLength() {
                    return reader.maxSpan();
                }
            };
            assertTrue(jaOracle.containsReading("みつめ"));
            assertTrue(jaOracle.containsReading("かんじょう"));
            assertFalse(jaOracle.containsReading("そんざいしない"));
            assertFalse(jaOracle.containsReading("か"));
            assertFalse(jaOracle.containsReading(""));
            assertFalse(jaOracle.containsReading(null));
            assertEquals(16, jaOracle.maxReadingLength());
        }
    }

    @Test
    void narrowWalksSortedUtf8ReadingsLikeTrie() throws IOException {
        byte[] bytes = new SyntheticMtsmDictBuilder()
                .addMozc("かん", "缶", 10)
                .addMozc("かんじ", "漢字", 5)
                .addSudachi("かんじょう", "感情", 3)
                .addMozc("き", "木", 1)
                .build();

        Path dictPath = tempDir.resolve("narrow.dict");
        Files.write(dictPath, bytes);

        try (MtsmDictReader reader = MtsmDictReader.open(dictPath)) {
            int[] range = {0, reader.readingCount()};
            String[] prefixes = {"か", "かん", "かんじ", "かんじょ", "かんじょう"};
            int[] expectedLens = {3, 3, 2, 1, 1};
            boolean[] expectedExact = {false, true, true, false, true};

            for (int i = 0; i < prefixes.length; i++) {
                byte[] p = prefixes[i].getBytes(StandardCharsets.UTF_8);
                range = reader.narrow(range[0], range[1], p);
                assertEquals(expectedLens[i], range[1] - range[0], "range length for " + prefixes[i]);
                boolean exact = range[0] < range[1] && reader.readingAt(range[0]).equals(prefixes[i]);
                assertEquals(expectedExact[i], exact, "exact match for " + prefixes[i]);
            }
        }
    }

    @Test
    void fnv1a64AndSurfaceTableLinearProbing() throws IOException {
        // Canonical FNV-1a 64-bit test vectors
        assertEquals(0xcbf29ce484222325L, MtsmDictReader.fnv1a64(""));
        assertEquals(0xaf63dc4c8601ec8cL, MtsmDictReader.fnv1a64("a"));
        assertEquals(0x85944171f73967e8L, MtsmDictReader.fnv1a64("foobar"));

        // Include enough surfaces in a tight power-of-two table (load factor = 7/8) to force linear probing
        SyntheticMtsmDictBuilder builder = new SyntheticMtsmDictBuilder()
                .addMozc("いち", "一", 10)
                .addMozc("に", "二", 20)
                .addMozc("さん", "三", 30)
                .addMozc("し", "四", 40)
                .addMozc("ご", "五", 50)
                .addMozc("ろく", "六", 60)
                .addMozc("なな", "七", 70)
                .withSurfaceTable(Map.of(
                        "一", 100,
                        "二", 101,
                        "三", 102,
                        "四", 103,
                        "五", 104,
                        "六", 105
                        // "七" intentionally absent from table rows (u32::MAX)
                ), 8);

        Path dictPath = tempDir.resolve("with_table.dict");
        Files.write(dictPath, builder.build());

        try (MtsmDictReader reader = MtsmDictReader.open(dictPath)) {
            assertTrue(reader.hasSurfaceTable());
            assertEquals(8, reader.tableSlotCount());
            assertEquals(106, reader.tableRowCount());
            assertEquals(OptionalInt.of(100), reader.lookupSurfaceTableRow("一"));
            assertEquals(OptionalInt.of(101), reader.lookupSurfaceTableRow("二"));
            assertEquals(OptionalInt.of(102), reader.lookupSurfaceTableRow("三"));
            assertEquals(OptionalInt.of(103), reader.lookupSurfaceTableRow("四"));
            assertEquals(OptionalInt.of(104), reader.lookupSurfaceTableRow("五"));
            assertEquals(OptionalInt.of(105), reader.lookupSurfaceTableRow("六"));
            assertEquals(OptionalInt.empty(), reader.lookupSurfaceTableRow("七"));
            assertEquals(OptionalInt.empty(), reader.lookupSurfaceTableRow("八"));
        }
    }

    @Test
    void version1FileIsAccepted() throws IOException {
        byte[] bytes = new SyntheticMtsmDictBuilder()
                .version(1)
                .addMozc("き", "木", 42)
                .build();
        Path dictPath = tempDir.resolve("v1.dict");
        Files.write(dictPath, bytes);

        try (MtsmDictReader reader = MtsmDictReader.open(dictPath)) {
            assertEquals(1, reader.version());
            assertEquals(List.of(DictEntry.ofMtsm("木", 42, DictEntry.FLAG_MOZC)), reader.lookup("き"));
        }
    }

    @Test
    void mdictOverlayPrecedenceAndDeduplication() throws IOException {
        Path basePath = tempDir.resolve("base.dict");
        Path extraPath = tempDir.resolve("extra.mdict");
        Files.write(basePath, new SyntheticMtsmDictBuilder()
                .addMozc("ほし", "星", 1000)
                .addSudachi("ほし", "干し", 3000)
                .addMozc("ちゃっと", "チャット", 2000)
                .build());
        Files.write(extraPath, new SyntheticMtsmDictBuilder()
                .maxSpan(24)
                .addMozc("ほし", "ホシ", 500)
                .addMozc("ほし", "星", 900) // Duplicate of base surface; extra keeps higher priority
                .addMozc("ほしちゃっと", "HoshiChat", 100)
                .build());

        try (MtsmDictReader base = MtsmDictReader.open(basePath);
             MdictOverlay overlay = MdictOverlay.openWithMdicts(
                     base,
                     List.of(extraPath),
                     Map.of("ほし", "★"),
                     Map.of("ちゃっと", "Chat", "ほしちゃっと", "HoshiChat"))) {
            assertEquals(24, overlay.maxSpan());
            assertEquals(1, overlay.extraDictCount());

            List<DictEntry> hoshi = overlay.lookup("ほし");
            assertEquals(List.of("★", "ホシ", "星", "干し"),
                    hoshi.stream().map(DictEntry::surface).toList());
            assertTrue(hoshi.get(0).isUserDict());
            assertTrue(hoshi.get(1).isExtraMdict());
            assertTrue(hoshi.get(2).isExtraMdict());
            assertTrue(hoshi.get(3).isSudachi());

            // Per-request userDict overrides configured serverDict and deduplicates identical surface
            List<DictEntry> hoshiChat = overlay.lookup(
                    "ほしちゃっと",
                    Map.of("ほしちゃっと", "HoshiChat"),
                    Map.of("ちゃっと", "REQ_CHAT"));
            assertEquals(1, hoshiChat.size());
            assertTrue(hoshiChat.get(0).isUserDict());

            List<DictEntry> chat = overlay.lookup(
                    "ちゃっと",
                    Map.of(),
                    Map.of("ちゃっと", "REQ_CHAT"));
            assertEquals(List.of("REQ_CHAT", "Chat", "チャット"),
                    chat.stream().map(DictEntry::surface).toList());
            assertTrue(chat.get(0).isServerDict());
            assertTrue(chat.get(1).isServerDict());
            assertEquals(DictEntry.FLAG_MOZC, chat.get(2).flags());
        }
    }

    @Test
    void rejectsBadMagicUnsupportedVersionAndCorruptLengths() throws IOException {
        byte[] valid = new SyntheticMtsmDictBuilder()
                .addMozc("き", "木", 1)
                .build();

        // Bad magic
        byte[] badMagic = valid.clone();
        badMagic[0] = 'X';
        Path badMagicPath = tempDir.resolve("bad_magic.dict");
        Files.write(badMagicPath, badMagic);
        assertThrows(IOException.class, () -> MtsmDictReader.open(badMagicPath));

        // Unsupported versions (0 and 3)
        for (int badVer : new int[]{0, 3, 99}) {
            byte[] badVerBytes = valid.clone();
            ByteBuffer.wrap(badVerBytes).order(ByteOrder.LITTLE_ENDIAN).putInt(8, badVer);
            Path badVerPath = tempDir.resolve("bad_ver_" + badVer + ".dict");
            Files.write(badVerPath, badVerBytes);
            IOException ex = assertThrows(IOException.class, () -> MtsmDictReader.open(badVerPath));
            assertTrue(ex.getMessage().contains("version"), "expected version message, got: " + ex.getMessage());
        }

        // Truncated header
        Path shortPath = tempDir.resolve("short.dict");
        Files.write(shortPath, new byte[16]);
        assertThrows(IOException.class, () -> MtsmDictReader.open(shortPath));

        // Truncated body
        Path truncatedPath = tempDir.resolve("truncated.dict");
        byte[] truncated = new byte[valid.length - 1];
        System.arraycopy(valid, 0, truncated, 0, truncated.length);
        Files.write(truncatedPath, truncated);
        assertThrows(IOException.class, () -> MtsmDictReader.open(truncatedPath));

        // Trailing garbage byte
        Path trailingPath = tempDir.resolve("trailing.dict");
        byte[] trailing = new byte[valid.length + 1];
        System.arraycopy(valid, 0, trailing, 0, valid.length);
        Files.write(trailingPath, trailing);
        assertThrows(IOException.class, () -> MtsmDictReader.open(trailingPath));

        // Non-power-of-two surface table slots
        byte[] badSlots = valid.clone();
        ByteBuffer.wrap(badSlots).order(ByteOrder.LITTLE_ENDIAN).putInt(8 + 4 * 8, 3);
        Path badSlotsPath = tempDir.resolve("bad_slots.dict");
        Files.write(badSlotsPath, badSlots);
        assertThrows(IOException.class, () -> MtsmDictReader.open(badSlotsPath));
    }

    /**
     * Test-only binary writer producing exact {@code MTSMDICT} files matching upstream
     * {@code mitsume-core/src/dictionary.rs} and {@code dictionary/table_rows.rs}.
     */
    static final class SyntheticMtsmDictBuilder {
        private static final Comparator<String> UTF8_UNSIGNED_ORDER = (a, b) -> {
            byte[] ba = a.getBytes(StandardCharsets.UTF_8);
            byte[] bb = b.getBytes(StandardCharsets.UTF_8);
            int min = Math.min(ba.length, bb.length);
            for (int i = 0; i < min; i++) {
                int cmp = Byte.compareUnsigned(ba[i], bb[i]);
                if (cmp != 0) {
                    return cmp;
                }
            }
            return Integer.compare(ba.length, bb.length);
        };

        private int version = 2;
        private int topN = 60;
        private int maxSpan = 16;
        private final Map<String, List<EntrySpec>> mozc = new TreeMap<>(UTF8_UNSIGNED_ORDER);
        private final Map<String, List<EntrySpec>> sudachi = new TreeMap<>(UTF8_UNSIGNED_ORDER);
        private Map<String, Integer> tableRows;
        private int tableSlots;

        SyntheticMtsmDictBuilder version(int version) {
            this.version = version;
            return this;
        }

        SyntheticMtsmDictBuilder maxSpan(int maxSpan) {
            this.maxSpan = maxSpan;
            return this;
        }

        SyntheticMtsmDictBuilder addMozc(String reading, String surface, int cost) {
            mozc.computeIfAbsent(reading, k -> new ArrayList<>()).add(new EntrySpec(surface, cost));
            return this;
        }

        SyntheticMtsmDictBuilder addSudachi(String reading, String surface, int cost) {
            sudachi.computeIfAbsent(reading, k -> new ArrayList<>()).add(new EntrySpec(surface, cost));
            return this;
        }

        SyntheticMtsmDictBuilder withSurfaceTable(Map<String, Integer> rows, int slotCount) {
            this.tableRows = rows;
            this.tableSlots = slotCount;
            return this;
        }

        byte[] build() {
            TreeMap<String, Boolean> allSet = new TreeMap<>(UTF8_UNSIGNED_ORDER);
            for (String r : mozc.keySet()) {
                allSet.put(r, Boolean.TRUE);
            }
            for (String r : sudachi.keySet()) {
                allSet.put(r, Boolean.TRUE);
            }
            List<String> readings = new ArrayList<>(allSet.keySet());

            Map<String, Integer> surfaceIds = new LinkedHashMap<>();
            List<String> surfaces = new ArrayList<>();
            ByteArrayOutputStream readingsBlob = new ByteArrayOutputStream();
            List<Integer> readingOffsets = new ArrayList<>(readings.size() + 1);
            List<Integer> entryStarts = new ArrayList<>(readings.size() + 1);
            List<Integer> sudachiStarts = new ArrayList<>(readings.size());
            List<int[]> entries = new ArrayList<>();

            for (String reading : readings) {
                readingOffsets.add(readingsBlob.size());
                readingsBlob.writeBytes(reading.getBytes(StandardCharsets.UTF_8));
                entryStarts.add(entries.size());

                for (EntrySpec e : mozc.getOrDefault(reading, List.of())) {
                    int sid = internSurface(e.surface, surfaceIds, surfaces);
                    entries.add(new int[]{sid, e.cost});
                }
                sudachiStarts.add(entries.size());
                for (EntrySpec e : sudachi.getOrDefault(reading, List.of())) {
                    int sid = internSurface(e.surface, surfaceIds, surfaces);
                    entries.add(new int[]{sid, e.cost});
                }
            }
            readingOffsets.add(readingsBlob.size());
            entryStarts.add(entries.size());

            ByteArrayOutputStream surfacesBlob = new ByteArrayOutputStream();
            List<Integer> surfaceOffsets = new ArrayList<>(surfaces.size() + 1);
            for (String surface : surfaces) {
                surfaceOffsets.add(surfacesBlob.size());
                surfacesBlob.writeBytes(surface.getBytes(StandardCharsets.UTF_8));
            }
            surfaceOffsets.add(surfacesBlob.size());

            int readingBlobPadded = align4(readingsBlob.size());
            int surfaceBlobLen = surfacesBlob.size();
            int surfaceBlobPad = tableSlots > 0 ? align4(surfaceBlobLen) - surfaceBlobLen : 0;

            int rowCount = 0;
            int[] rowsSection = null;
            int[] slotsSection = null;
            if (tableSlots > 0) {
                rowCount = tableRows.values().stream().mapToInt(Integer::intValue).max().orElse(-1) + 1;
                rowsSection = new int[surfaces.size()];
                slotsSection = new int[tableSlots];
                int mask = tableSlots - 1;
                for (int id = 0; id < surfaces.size(); id++) {
                    String s = surfaces.get(id);
                    Integer row = tableRows.get(s);
                    rowsSection[id] = row != null ? row : 0xFFFFFFFF;
                    int slot = (int) (MtsmDictReader.fnv1a64(s) & mask);
                    while (slotsSection[slot] != 0) {
                        slot = (slot + 1) & mask;
                    }
                    slotsSection[slot] = id + 1;
                }
            }

            int totalSize = MtsmDictReader.HEADER_LEN
                    + 4 * readingOffsets.size()
                    + 4 * entryStarts.size()
                    + 4 * sudachiStarts.size()
                    + 8 * entries.size()
                    + 4 * surfaceOffsets.size()
                    + readingBlobPadded
                    + surfaceBlobLen
                    + (tableSlots > 0 ? surfaceBlobPad + 4 * surfaces.size() + 4 * tableSlots : 0);

            ByteBuffer buf = ByteBuffer.allocate(totalSize).order(ByteOrder.LITTLE_ENDIAN);
            buf.put(MtsmDictReader.MAGIC);
            buf.putInt(version);
            buf.putInt(topN);
            buf.putInt(maxSpan);
            buf.putInt(readings.size());
            buf.putInt(surfaces.size());
            buf.putInt(entries.size());
            buf.putInt(readingsBlob.size());
            buf.putInt(surfaceBlobLen);
            buf.putInt(tableSlots);
            buf.putInt(rowCount);
            buf.putInt(0); // lattice / reserved
            buf.position(MtsmDictReader.HEADER_LEN);

            for (int v : readingOffsets) {
                buf.putInt(v);
            }
            for (int v : entryStarts) {
                buf.putInt(v);
            }
            for (int v : sudachiStarts) {
                buf.putInt(v);
            }
            for (int[] e : entries) {
                buf.putInt(e[0]);
                buf.putInt(e[1]);
            }
            for (int v : surfaceOffsets) {
                buf.putInt(v);
            }
            buf.put(readingsBlob.toByteArray());
            for (int i = readingsBlob.size(); i < readingBlobPadded; i++) {
                buf.put((byte) 0);
            }
            buf.put(surfacesBlob.toByteArray());
            if (tableSlots > 0) {
                for (int i = 0; i < surfaceBlobPad; i++) {
                    buf.put((byte) 0);
                }
                for (int v : rowsSection) {
                    buf.putInt(v);
                }
                for (int v : slotsSection) {
                    buf.putInt(v);
                }
            }
            return buf.array();
        }

        private static int internSurface(String surface, Map<String, Integer> ids, List<String> surfaces) {
            Integer existing = ids.get(surface);
            if (existing != null) {
                return existing;
            }
            int id = surfaces.size();
            ids.put(surface, id);
            surfaces.add(surface);
            return id;
        }

        private static int align4(int value) {
            return (value + 3) & ~3;
        }

        private record EntrySpec(String surface, int cost) {
        }
    }
}
