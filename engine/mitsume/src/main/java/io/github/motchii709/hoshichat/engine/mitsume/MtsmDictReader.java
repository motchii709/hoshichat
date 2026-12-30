package io.github.motchii709.hoshichat.engine.mitsume;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;

/**
 * Zero-copy memory-mapped reader for the {@code MTSMDICT} binary dictionary format
 * (version 1 and 2, matching upstream {@code mitsume-core/src/dictionary.rs}).
 *
 * <p>Layout (all integers little-endian, 64-byte header):
 * <ol>
 *   <li>Header (64 bytes): magic {@code "MTSMDICT"}, version, top_n, max_span,
 *       reading_count (R), surface_count (S), entry_count (N), readings_blob_len,
 *       surfaces_blob_len, table_slots (H), table_row_count, reserved/lattice...</li>
 *   <li>{@code reading_offsets [R + 1] u32}: relative byte offsets into readings blob</li>
 *   <li>{@code entry_starts [R + 1] u32}: starting entry index for each reading</li>
 *   <li>{@code sudachi_starts [R] u32}: first Sudachi entry index for each reading</li>
 *   <li>{@code entries [N] (u32 surface_id, i32 cost)}: fixed 8-byte entries</li>
 *   <li>{@code surface_offsets [S + 1] u32}: relative byte offsets into surfaces blob</li>
 *   <li>{@code readings_blob}: UTF-8 bytes, padded to a multiple of 4</li>
 *   <li>{@code surfaces_blob}: UTF-8 bytes</li>
 *   <li>Optional surface table (when {@code H > 0}, H power of two): padding to 4 bytes,
 *       {@code rows [S] u32}, {@code slots [H] u32} (FNV-1a 64-bit linear probing, value = surface_id + 1)</li>
 * </ol>
 */
public final class MtsmDictReader implements AutoCloseable {
    public static final byte[] MAGIC = "MTSMDICT".getBytes(StandardCharsets.US_ASCII);
    public static final int HEADER_LEN = 64;
    public static final int MIN_SUPPORTED_VERSION = 1;
    public static final int MAX_SUPPORTED_VERSION = 2;

    /** FNV-1a 64-bit offset basis matching upstream {@code dictionary/table_rows.rs}. */
    public static final long FNV1A_64_OFFSET_BASIS = 0xcbf29ce484222325L;
    /** FNV-1a 64-bit prime matching upstream {@code dictionary/table_rows.rs}. */
    public static final long FNV1A_64_PRIME = 0x00000100000001b3L;

    private static final int ENTRY_BYTES = 8;

    private FileChannel channel;
    private MappedByteBuffer buffer;
    private volatile boolean closed;

    private final int version;
    private final int topN;
    private final int maxSpan;
    private final int readingCount;
    private final int surfaceCount;
    private final int entryCount;

    private final int readingOffsetsPos;
    private final int entryStartsPos;
    private final int sudachiStartsPos;
    private final int entriesPos;
    private final int surfaceOffsetsPos;
    private final int readingsBlobPos;
    private final int readingsBlobLen;
    private final int surfacesBlobPos;
    private final int surfacesBlobLen;

    private final int tableRowsPos;
    private final int tableSlotsPos;
    private final int tableSlotsCount;
    private final int tableRowCount;

    private MtsmDictReader(FileChannel channel, MappedByteBuffer buffer, long fileSize) throws IOException {
        if (fileSize < HEADER_LEN) {
            throw new IOException("MTSMDICT file is truncated: size " + fileSize + " < header " + HEADER_LEN);
        }
        for (int i = 0; i < MAGIC.length; i++) {
            if (buffer.get(i) != MAGIC[i]) {
                throw new IOException("Invalid MTSMDICT magic header");
            }
        }

        int ver = readU32AsCheckedInt(buffer, 8, "version");
        if (ver < MIN_SUPPORTED_VERSION || ver > MAX_SUPPORTED_VERSION) {
            throw new IOException("Unsupported MTSMDICT version " + ver
                    + " (expected " + MIN_SUPPORTED_VERSION + " or " + MAX_SUPPORTED_VERSION + ")");
        }

        long topNL = readU32(buffer, 8 + 4 * 1);
        long maxSpanL = readU32(buffer, 8 + 4 * 2);
        long readingsL = readU32(buffer, 8 + 4 * 3);
        long surfacesL = readU32(buffer, 8 + 4 * 4);
        long entriesL = readU32(buffer, 8 + 4 * 5);
        long readingsLenL = readU32(buffer, 8 + 4 * 6);
        long surfacesLenL = readU32(buffer, 8 + 4 * 7);
        long slotsL = readU32(buffer, 8 + 4 * 8);
        long tableRowsCountL = readU32(buffer, 8 + 4 * 9);

        if (slotsL > 0 && !isPowerOfTwo(slotsL)) {
            throw new IOException("MTSMDICT surface table slot count is not a power of two: " + slotsL);
        }

        long at = HEADER_LEN;
        long readingOffsets = at;
        at = safeAdd(at, safeMul(readingsL + 1L, 4L));
        long entryStarts = at;
        at = safeAdd(at, safeMul(readingsL + 1L, 4L));
        long sudachiStarts = at;
        at = safeAdd(at, safeMul(readingsL, 4L));
        long entries = at;
        at = safeAdd(at, safeMul(entriesL, ENTRY_BYTES));
        long surfaceOffsets = at;
        at = safeAdd(at, safeMul(surfacesL + 1L, 4L));
        long readingsBlob = at;
        at = safeAdd(at, align4(readingsLenL));
        long surfacesBlob = at;
        at = safeAdd(at, surfacesLenL);

        long tableRowsOffset = -1L;
        long tableSlotsOffset = -1L;
        if (slotsL > 0) {
            at = safeAdd(at, align4(surfacesLenL) - surfacesLenL);
            tableRowsOffset = at;
            at = safeAdd(at, safeMul(surfacesL, 4L));
            tableSlotsOffset = at;
            at = safeAdd(at, safeMul(slotsL, 4L));
        }

        if (at != fileSize) {
            throw new IOException("MTSMDICT file is truncated or has trailing bytes: expected "
                    + at + " bytes, found " + fileSize);
        }

        this.channel = channel;
        this.buffer = buffer;
        this.version = ver;
        this.topN = checkedInt(topNL, "topN");
        this.maxSpan = checkedInt(maxSpanL, "maxSpan");
        this.readingCount = checkedInt(readingsL, "readingCount");
        this.surfaceCount = checkedInt(surfacesL, "surfaceCount");
        this.entryCount = checkedInt(entriesL, "entryCount");
        this.readingOffsetsPos = (int) readingOffsets;
        this.entryStartsPos = (int) entryStarts;
        this.sudachiStartsPos = (int) sudachiStarts;
        this.entriesPos = (int) entries;
        this.surfaceOffsetsPos = (int) surfaceOffsets;
        this.readingsBlobPos = (int) readingsBlob;
        this.readingsBlobLen = checkedInt(readingsLenL, "readingsBlobLen");
        this.surfacesBlobPos = (int) surfacesBlob;
        this.surfacesBlobLen = checkedInt(surfacesLenL, "surfacesBlobLen");
        this.tableRowsPos = tableRowsOffset >= 0 ? (int) tableRowsOffset : -1;
        this.tableSlotsPos = tableSlotsOffset >= 0 ? (int) tableSlotsOffset : -1;
        this.tableSlotsCount = checkedInt(slotsL, "tableSlots");
        this.tableRowCount = checkedInt(tableRowsCountL, "tableRowCount");
    }

    /** Opens and validates an MTSMDICT binary file via read-only memory mapping. */
    public static MtsmDictReader open(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        FileChannel ch = FileChannel.open(path, StandardOpenOption.READ);
        boolean success = false;
        try {
            long size = ch.size();
            if (size > Integer.MAX_VALUE) {
                throw new IOException("MTSMDICT file exceeds 2 GiB MappedByteBuffer limit: " + size);
            }
            MappedByteBuffer map = ch.map(FileChannel.MapMode.READ_ONLY, 0L, size);
            map.order(ByteOrder.LITTLE_ENDIAN);
            MtsmDictReader reader = new MtsmDictReader(ch, map, size);
            success = true;
            return reader;
        } finally {
            if (!success) {
                ch.close();
            }
        }
    }

    /** Computes the exact FNV-1a 64-bit hash over raw bytes. */
    public static long fnv1a64(byte[] bytes) {
        Objects.requireNonNull(bytes, "bytes");
        long hash = FNV1A_64_OFFSET_BASIS;
        for (byte b : bytes) {
            hash ^= (b & 0xFFL);
            hash *= FNV1A_64_PRIME;
        }
        return hash;
    }

    /** Computes the exact FNV-1a 64-bit hash over the UTF-8 encoding of {@code text}. */
    public static long fnv1a64(String text) {
        Objects.requireNonNull(text, "text");
        return fnv1a64(text.getBytes(StandardCharsets.UTF_8));
    }

    public int version() {
        return version;
    }

    public int topN() {
        return topN;
    }

    public int maxSpan() {
        return maxSpan;
    }

    public int readingCount() {
        return readingCount;
    }

    public int surfaceCount() {
        return surfaceCount;
    }

    public int entryCount() {
        return entryCount;
    }

    public boolean hasSurfaceTable() {
        return tableSlotsCount > 0;
    }

    public int tableRowCount() {
        return tableRowCount;
    }

    public int tableSlotCount() {
        return tableSlotsCount;
    }

    /**
     * Looks up all entries (Mozc followed by Sudachi, each in stored cost order) for {@code reading}.
     * Returns an empty list if {@code reading} is absent.
     */
    public List<DictEntry> lookup(String reading) {
        ensureOpen();
        Objects.requireNonNull(reading, "reading");
        int idx = lookupIndex(reading);
        if (idx < 0) {
            return List.of();
        }
        int entryStart = u32AsClampedInt(entryStartsPos, idx);
        int sudachiStart = u32AsClampedInt(sudachiStartsPos, idx);
        int entryEnd = u32AsClampedInt(entryStartsPos, idx + 1);

        List<DictEntry> result = new ArrayList<>();
        appendEntries(entryStart, sudachiStart, DictEntry.FLAG_MOZC, result);
        appendEntries(sudachiStart, entryEnd, DictEntry.FLAG_SUDACHI, result);
        return result;
    }

    /** Looks up only the Mozc entries for {@code reading}. */
    public List<DictEntry> lookupMozc(String reading) {
        ensureOpen();
        Objects.requireNonNull(reading, "reading");
        int idx = lookupIndex(reading);
        if (idx < 0) {
            return List.of();
        }
        int entryStart = u32AsClampedInt(entryStartsPos, idx);
        int sudachiStart = u32AsClampedInt(sudachiStartsPos, idx);
        List<DictEntry> result = new ArrayList<>();
        appendEntries(entryStart, sudachiStart, DictEntry.FLAG_MOZC, result);
        return result;
    }

    /** Looks up only the Sudachi entries for {@code reading}. */
    public List<DictEntry> lookupSudachi(String reading) {
        ensureOpen();
        Objects.requireNonNull(reading, "reading");
        int idx = lookupIndex(reading);
        if (idx < 0) {
            return List.of();
        }
        int sudachiStart = u32AsClampedInt(sudachiStartsPos, idx);
        int entryEnd = u32AsClampedInt(entryStartsPos, idx + 1);
        List<DictEntry> result = new ArrayList<>();
        appendEntries(sudachiStart, entryEnd, DictEntry.FLAG_SUDACHI, result);
        return result;
    }

    /** Returns the index of {@code reading} in the sorted readings array, or {@code -1} if not found. */
    public int lookupIndex(String reading) {
        ensureOpen();
        Objects.requireNonNull(reading, "reading");
        byte[] key = reading.getBytes(StandardCharsets.UTF_8);
        return lookupIndex(key);
    }

    /** Returns the index of the UTF-8 {@code readingBytes}, or {@code -1} if not found. */
    public int lookupIndex(byte[] readingBytes) {
        ensureOpen();
        Objects.requireNonNull(readingBytes, "readingBytes");
        int low = 0;
        int high = readingCount;
        while (low < high) {
            int mid = (low + high) >>> 1;
            int cmp = compareReadingBytes(mid, readingBytes);
            if (cmp < 0) {
                low = mid + 1;
            } else {
                high = mid;
            }
        }
        if (low < readingCount && compareReadingBytes(low, readingBytes) == 0) {
            return low;
        }
        return -1;
    }

    /**
     * Narrows the sorted reading index range {@code [start, end)} to readings beginning with
     * UTF-8 {@code prefix}, returning a 2-element array {@code {first, lastExclusive}}.
     */
    public int[] narrow(int start, int end, byte[] prefix) {
        ensureOpen();
        Objects.requireNonNull(prefix, "prefix");
        int lo = start;
        int hi = end;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (compareReadingBytes(mid, prefix) < 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        int first = lo;
        lo = first;
        hi = end;
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (compareReadingPrefix(mid, prefix) <= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return new int[]{first, lo};
    }

    /** Returns the UTF-8 text of reading {@code index} (replacing invalid sequences safely). */
    public String readingAt(int index) {
        ensureOpen();
        if (index < 0 || index >= readingCount) {
            throw new IndexOutOfBoundsException("Reading index out of bounds: " + index);
        }
        byte[] bytes = readingBytes(index);
        return new String(bytes, StandardCharsets.UTF_8);
    }

    /**
     * Looks up a surface's row index in the optional FNV-1a 64-bit surface hash table
     * (linear probing, matching upstream {@code table_rows.rs}).
     */
    public OptionalInt lookupSurfaceTableRow(String surface) {
        ensureOpen();
        Objects.requireNonNull(surface, "surface");
        if (tableSlotsCount == 0) {
            return OptionalInt.empty();
        }
        byte[] key = surface.getBytes(StandardCharsets.UTF_8);
        int mask = tableSlotsCount - 1;
        int slot = (int) (fnv1a64(key) & mask);
        for (int probes = 0; probes <= mask; probes++) {
            long value = readU32(buffer, tableSlotsPos + slot * 4);
            if (value == 0L) {
                return OptionalInt.empty();
            }
            long id = value - 1L;
            if (id < surfaceCount && Arrays.equals(surfaceBytes((int) id), key)) {
                long row = readU32(buffer, tableRowsPos + (int) id * 4);
                return row < tableRowCount ? OptionalInt.of((int) row) : OptionalInt.empty();
            }
            slot = (slot + 1) & mask;
        }
        return OptionalInt.empty();
    }

    private void appendEntries(int start, int end, int flag, List<DictEntry> out) {
        int safeStart = Math.max(0, Math.min(start, entryCount));
        int safeEnd = Math.max(safeStart, Math.min(end, entryCount));
        ByteBuffer buf = buffer;
        for (int i = safeStart; i < safeEnd; i++) {
            int pos = entriesPos + i * ENTRY_BYTES;
            long surfaceId = readU32(buf, pos);
            int cost = buf.getInt(pos + 4);
            if (surfaceId >= surfaceCount) {
                continue;
            }
            String surface = decodeUtf8Strict(surfaceBytes((int) surfaceId));
            if (surface != null) {
                out.add(DictEntry.ofMtsm(surface, cost, flag));
            }
        }
    }

    private int compareReadingBytes(int index, byte[] key) {
        int[] bounds = sliceBounds(readingOffsetsPos, index, readingsBlobLen);
        int len = bounds[1] - bounds[0];
        int minLen = Math.min(len, key.length);
        ByteBuffer buf = buffer;
        int base = readingsBlobPos + bounds[0];
        for (int i = 0; i < minLen; i++) {
            int cmp = Byte.compareUnsigned(buf.get(base + i), key[i]);
            if (cmp != 0) {
                return cmp;
            }
        }
        return Integer.compare(len, key.length);
    }

    private int compareReadingPrefix(int index, byte[] prefix) {
        int[] bounds = sliceBounds(readingOffsetsPos, index, readingsBlobLen);
        int len = bounds[1] - bounds[0];
        int cmpLen = Math.min(len, prefix.length);
        ByteBuffer buf = buffer;
        int base = readingsBlobPos + bounds[0];
        for (int i = 0; i < cmpLen; i++) {
            int cmp = Byte.compareUnsigned(buf.get(base + i), prefix[i]);
            if (cmp != 0) {
                return cmp;
            }
        }
        return len < prefix.length ? -1 : 0;
    }

    private byte[] readingBytes(int index) {
        int[] bounds = sliceBounds(readingOffsetsPos, index, readingsBlobLen);
        return copySlice(readingsBlobPos, bounds[0], bounds[1]);
    }

    private byte[] surfaceBytes(int index) {
        int[] bounds = sliceBounds(surfaceOffsetsPos, index, surfacesBlobLen);
        return copySlice(surfacesBlobPos, bounds[0], bounds[1]);
    }

    /** Returns validated relative {@code [start, end)} inside a blob, or {@code [0, 0]} if damaged. */
    private int[] sliceBounds(int offsetsSectionPos, int index, int blobLen) {
        long start = readU32(buffer, offsetsSectionPos + index * 4);
        long end = readU32(buffer, offsetsSectionPos + (index + 1) * 4);
        if (start <= end && end <= blobLen) {
            return new int[]{(int) start, (int) end};
        }
        return new int[]{0, 0};
    }

    private byte[] copySlice(int blobBasePos, int relStart, int relEnd) {
        int len = relEnd - relStart;
        if (len <= 0) {
            return new byte[0];
        }
        byte[] out = new byte[len];
        ByteBuffer buf = buffer;
        int base = blobBasePos + relStart;
        for (int i = 0; i < len; i++) {
            out[i] = buf.get(base + i);
        }
        return out;
    }

    private int u32AsClampedInt(int sectionPos, int index) {
        long v = readU32(buffer, sectionPos + index * 4);
        return v > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) v;
    }

    private static String decodeUtf8Strict(byte[] bytes) {
        CharsetDecoder decoder = StandardCharsets.UTF_8.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        try {
            return decoder.decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException e) {
            return null;
        }
    }

    private static long readU32(ByteBuffer buf, int pos) {
        return Integer.toUnsignedLong(buf.getInt(pos));
    }

    private static int readU32AsCheckedInt(ByteBuffer buf, int pos, String fieldName) throws IOException {
        return checkedInt(readU32(buf, pos), fieldName);
    }

    private static int checkedInt(long value, String fieldName) throws IOException {
        if (value < 0L || value > Integer.MAX_VALUE) {
            throw new IOException("MTSMDICT field " + fieldName + " out of int range: " + value);
        }
        return (int) value;
    }

    private static long align4(long value) {
        return (value + 3L) & ~3L;
    }

    private static boolean isPowerOfTwo(long value) {
        return value > 0L && (value & (value - 1L)) == 0L;
    }

    private static long safeAdd(long a, long b) throws IOException {
        long sum = a + b;
        if (sum < a || sum > Integer.MAX_VALUE) {
            throw new IOException("MTSMDICT section offset overflow");
        }
        return sum;
    }

    private static long safeMul(long a, long b) throws IOException {
        if (a == 0L || b == 0L) {
            return 0L;
        }
        if (a > Integer.MAX_VALUE / b) {
            throw new IOException("MTSMDICT section size overflow");
        }
        return a * b;
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("MtsmDictReader is closed");
        }
    }

    @Override
    public synchronized void close() {
        if (closed) {
            return;
        }
        closed = true;
        FileChannel ch = this.channel;
        this.channel = null;
        this.buffer = null;
        if (ch != null) {
            try {
                ch.close();
            } catch (IOException ignored) {
                // Closing a read-only channel after mapping failure/shutdown is best-effort.
            }
        }
    }
}
