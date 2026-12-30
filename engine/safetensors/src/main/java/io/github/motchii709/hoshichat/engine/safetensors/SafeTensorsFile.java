package io.github.motchii709.hoshichat.engine.safetensors;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.JsonPrimitive;
import com.google.gson.JsonSyntaxException;

import java.io.IOException;
import java.math.BigDecimal;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Memory-mapped reader for the HuggingFace SafeTensors binary format.
 * Supports data sections larger than 2 GiB via tiled {@link MappedByteBuffer} chunks.
 */
public final class SafeTensorsFile implements AutoCloseable {
    private static final long MAX_HEADER_BYTES = 64L * 1024L * 1024L;
    private static final long CHUNK_SIZE = 1L << 30; // 1 GiB
    private static final long CHUNK_MASK = CHUNK_SIZE - 1L;
    private static final int CHUNK_SHIFT = 30;

    private final FileChannel channel;
    private final MappedByteBuffer[] chunks;
    private final boolean singleChunk;
    private final Map<String, TensorInfo> tensors;
    private final Map<String, String> metadata;
    private final AtomicBoolean closed = new AtomicBoolean(false);

    private SafeTensorsFile(
            FileChannel channel,
            MappedByteBuffer[] chunks,
            boolean singleChunk,
            Map<String, TensorInfo> tensors,
            Map<String, String> metadata
    ) {
        this.channel = channel;
        this.chunks = chunks;
        this.singleChunk = singleChunk;
        this.tensors = Collections.unmodifiableMap(tensors);
        this.metadata = Collections.unmodifiableMap(metadata);
    }

    /**
     * Opens and strictly validates a SafeTensors file at {@code path}.
     *
     * @throws IOException if the file cannot be read or violates the SafeTensors specification
     */
    public static SafeTensorsFile open(Path path) throws IOException {
        Objects.requireNonNull(path, "path");
        FileChannel channel = FileChannel.open(path, StandardOpenOption.READ);
        try {
            long fileSize = channel.size();
            if (fileSize < 8L) {
                throw new IOException("Truncated SafeTensors file: size " + fileSize + " < 8 bytes");
            }

            ByteBuffer lenBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
            readFully(channel, lenBuf, 0L);
            long headerLen = lenBuf.getLong(0);
            if (headerLen < 0L || headerLen > MAX_HEADER_BYTES) {
                throw new IOException(
                        "Invalid SafeTensors header length: " + Long.toUnsignedString(headerLen)
                                + " (max " + MAX_HEADER_BYTES + " bytes)");
            }
            if (headerLen == 0L) {
                throw new IOException("Invalid SafeTensors header: header length must be > 0");
            }
            if (headerLen > fileSize - 8L) {
                throw new IOException(
                        "Truncated SafeTensors file: header length " + headerLen
                                + " exceeds remaining bytes " + (fileSize - 8L));
            }

            byte[] headerBytes = new byte[(int) headerLen];
            readFully(channel, ByteBuffer.wrap(headerBytes), 8L);
            String headerJson = decodeUtf8Strict(headerBytes);

            long dataStart = 8L + headerLen;
            long dataSectionSize = fileSize - dataStart;

            Map<String, TensorInfo> tensors = new LinkedHashMap<>();
            Map<String, String> metadata = new LinkedHashMap<>();
            parseHeader(headerJson, dataSectionSize, tensors, metadata);

            MappedByteBuffer[] chunks;
            boolean singleChunk;
            if (dataSectionSize == 0L) {
                chunks = new MappedByteBuffer[0];
                singleChunk = true;
            } else if (dataSectionSize <= Integer.MAX_VALUE) {
                MappedByteBuffer buf = channel.map(FileChannel.MapMode.READ_ONLY, dataStart, dataSectionSize);
                buf.order(ByteOrder.LITTLE_ENDIAN);
                chunks = new MappedByteBuffer[]{buf};
                singleChunk = true;
            } else {
                int numChunks = Math.toIntExact((dataSectionSize + CHUNK_SIZE - 1L) >>> CHUNK_SHIFT);
                chunks = new MappedByteBuffer[numChunks];
                for (int i = 0; i < numChunks; i++) {
                    long chunkOffset = (long) i * CHUNK_SIZE;
                    long chunkLen = Math.min(CHUNK_SIZE, dataSectionSize - chunkOffset);
                    MappedByteBuffer buf = channel.map(
                            FileChannel.MapMode.READ_ONLY, dataStart + chunkOffset, chunkLen);
                    buf.order(ByteOrder.LITTLE_ENDIAN);
                    chunks[i] = buf;
                }
                singleChunk = false;
            }

            return new SafeTensorsFile(channel, chunks, singleChunk, tensors, metadata);
        } catch (IOException | RuntimeException e) {
            try {
                channel.close();
            } catch (IOException suppressed) {
                e.addSuppressed(suppressed);
            }
            throw e;
        }
    }

    /**
     * Returns an unmodifiable map of tensor names to their {@link TensorInfo} descriptors.
     */
    public Map<String, TensorInfo> tensors() {
        return tensors;
    }

    /**
     * Returns {@code true} if a tensor with the given name exists in this file.
     */
    public boolean hasTensor(String name) {
        Objects.requireNonNull(name, "name");
        return tensors.containsKey(name);
    }

    /**
     * Returns a zero-copy {@link TensorView} for the named tensor.
     *
     * @throws IllegalArgumentException if no tensor with {@code name} exists
     */
    public TensorView tensor(String name) {
        Objects.requireNonNull(name, "name");
        ensureOpen();
        TensorInfo info = tensors.get(name);
        if (info == null) {
            throw new IllegalArgumentException("Tensor not found: " + name);
        }
        return new MappedTensorView(info);
    }

    /**
     * Returns an unmodifiable map of optional {@code __metadata__} string entries.
     */
    public Map<String, String> metadata() {
        return metadata;
    }

    @Override
    public void close() throws IOException {
        if (closed.compareAndSet(false, true)) {
            channel.close();
        }
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("SafeTensorsFile is closed");
        }
    }

    private byte readRawByte(long offset) {
        if (singleChunk) {
            return chunks[0].get((int) offset);
        }
        int chunkIdx = (int) (offset >>> CHUNK_SHIFT);
        int inChunk = (int) (offset & CHUNK_MASK);
        return chunks[chunkIdx].get(inChunk);
    }

    private short readRawShortLE(long offset) {
        if (singleChunk) {
            return chunks[0].getShort((int) offset);
        }
        int chunkIdx = (int) (offset >>> CHUNK_SHIFT);
        int inChunk = (int) (offset & CHUNK_MASK);
        MappedByteBuffer chunk = chunks[chunkIdx];
        if (inChunk <= chunk.capacity() - 2) {
            return chunk.getShort(inChunk);
        }
        int b0 = readRawByte(offset) & 0xFF;
        int b1 = readRawByte(offset + 1L) & 0xFF;
        return (short) (b0 | (b1 << 8));
    }

    private float readRawFloatLE(long offset) {
        if (singleChunk) {
            return chunks[0].getFloat((int) offset);
        }
        int chunkIdx = (int) (offset >>> CHUNK_SHIFT);
        int inChunk = (int) (offset & CHUNK_MASK);
        MappedByteBuffer chunk = chunks[chunkIdx];
        if (inChunk <= chunk.capacity() - 4) {
            return chunk.getFloat(inChunk);
        }
        int b0 = readRawByte(offset) & 0xFF;
        int b1 = readRawByte(offset + 1L) & 0xFF;
        int b2 = readRawByte(offset + 2L) & 0xFF;
        int b3 = readRawByte(offset + 3L) & 0xFF;
        return Float.intBitsToFloat(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }

    private void readRawBytes(long startOffset, byte[] dst, int length) {
        if (length == 0) {
            return;
        }
        if (singleChunk) {
            ByteBuffer dup = chunks[0].duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dup.position((int) startOffset);
            dup.get(dst, 0, length);
            return;
        }
        int copied = 0;
        long cursor = startOffset;
        while (copied < length) {
            int chunkIdx = (int) (cursor >>> CHUNK_SHIFT);
            int inChunk = (int) (cursor & CHUNK_MASK);
            MappedByteBuffer chunk = chunks[chunkIdx];
            int remainingInChunk = chunk.capacity() - inChunk;
            int toCopy = Math.min(length - copied, remainingInChunk);
            ByteBuffer dup = chunk.duplicate().order(ByteOrder.LITTLE_ENDIAN);
            dup.position(inChunk);
            dup.get(dst, copied, toCopy);
            copied += toCopy;
            cursor += toCopy;
        }
    }

    private static void readFully(FileChannel channel, ByteBuffer dst, long position) throws IOException {
        long cursor = position;
        while (dst.hasRemaining()) {
            int read = channel.read(dst, cursor);
            if (read < 0) {
                throw new IOException("Unexpected EOF while reading SafeTensors header at offset " + cursor);
            }
            cursor += read;
        }
        dst.flip();
    }

    private static String decodeUtf8Strict(byte[] bytes) throws IOException {
        try {
            return StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes))
                    .toString();
        } catch (CharacterCodingException e) {
            throw new IOException("SafeTensors header is not valid UTF-8", e);
        }
    }

    private static void parseHeader(
            String headerJson,
            long dataSectionSize,
            Map<String, TensorInfo> tensors,
            Map<String, String> metadata
    ) throws IOException {
        JsonElement root;
        try {
            root = JsonParser.parseString(headerJson);
        } catch (JsonSyntaxException e) {
            throw new IOException("Malformed SafeTensors JSON header", e);
        }
        if (root == null || !root.isJsonObject()) {
            throw new IOException("SafeTensors JSON header root must be an object");
        }

        JsonObject rootObj = root.getAsJsonObject();
        for (Map.Entry<String, JsonElement> entry : rootObj.entrySet()) {
            String key = entry.getKey();
            JsonElement value = entry.getValue();
            if ("__metadata__".equals(key)) {
                parseMetadata(value, metadata);
                continue;
            }
            tensors.put(key, parseTensorInfo(key, value, dataSectionSize));
        }
    }

    private static void parseMetadata(JsonElement element, Map<String, String> metadata) throws IOException {
        if (element == null || !element.isJsonObject()) {
            throw new IOException("SafeTensors __metadata__ entry must be a JSON object");
        }
        for (Map.Entry<String, JsonElement> entry : element.getAsJsonObject().entrySet()) {
            JsonElement val = entry.getValue();
            if (val == null || !val.isJsonPrimitive() || !val.getAsJsonPrimitive().isString()) {
                throw new IOException(
                        "SafeTensors __metadata__ value for key '" + entry.getKey() + "' must be a string");
            }
            metadata.put(entry.getKey(), val.getAsString());
        }
    }

    private static TensorInfo parseTensorInfo(String name, JsonElement element, long dataSectionSize)
            throws IOException {
        if (element == null || !element.isJsonObject()) {
            throw new IOException("Tensor entry '" + name + "' must be a JSON object");
        }
        JsonObject obj = element.getAsJsonObject();

        JsonElement dtypeElem = obj.get("dtype");
        if (dtypeElem == null || !dtypeElem.isJsonPrimitive() || !dtypeElem.getAsJsonPrimitive().isString()) {
            throw new IOException("Tensor '" + name + "' is missing string field 'dtype'");
        }
        DType dtype;
        try {
            dtype = DType.fromName(dtypeElem.getAsString());
        } catch (IllegalArgumentException e) {
            throw new IOException("Tensor '" + name + "' has invalid dtype: " + dtypeElem.getAsString(), e);
        }

        JsonElement shapeElem = obj.get("shape");
        if (shapeElem == null || !shapeElem.isJsonArray()) {
            throw new IOException("Tensor '" + name + "' is missing array field 'shape'");
        }
        JsonArray shapeArr = shapeElem.getAsJsonArray();
        long[] shape = new long[shapeArr.size()];
        for (int i = 0; i < shapeArr.size(); i++) {
            shape[i] = parseNonNegativeLong(shapeArr.get(i), "tensor '" + name + "' shape[" + i + "]");
        }

        JsonElement offsetsElem = obj.get("data_offsets");
        if (offsetsElem == null || !offsetsElem.isJsonArray()) {
            throw new IOException("Tensor '" + name + "' is missing array field 'data_offsets'");
        }
        JsonArray offsetsArr = offsetsElem.getAsJsonArray();
        if (offsetsArr.size() != 2) {
            throw new IOException(
                    "Tensor '" + name + "' field 'data_offsets' must have length 2, got " + offsetsArr.size());
        }
        long start = parseNonNegativeLong(offsetsArr.get(0), "tensor '" + name + "' data_offsets[0]");
        long end = parseNonNegativeLong(offsetsArr.get(1), "tensor '" + name + "' data_offsets[1]");

        if (start > end) {
            throw new IOException(
                    "Tensor '" + name + "' has start offset (" + start + ") > end offset (" + end + ")");
        }
        if (end > dataSectionSize) {
            throw new IOException(
                    "Tensor '" + name + "' data_offsets end (" + end
                            + ") exceeds data section size (" + dataSectionSize + ")");
        }

        TensorInfo info = new TensorInfo(name, dtype, shape, start, end);
        long expectedBytes;
        try {
            long elementCount = info.elementCount();
            expectedBytes = Math.multiplyExact(elementCount, (long) dtype.byteSize());
        } catch (ArithmeticException e) {
            throw new IOException("Tensor '" + name + "' shape/byteLength overflow", e);
        }

        long actualBytes = info.byteLength();
        if (actualBytes != expectedBytes) {
            throw new IOException(
                    "Tensor '" + name + "' byteLength mismatch: data_offsets length is " + actualBytes
                            + " bytes, but shape * dtype requires " + expectedBytes + " bytes");
        }
        return info;
    }

    private static long parseNonNegativeLong(JsonElement elem, String context) throws IOException {
        if (elem == null || !elem.isJsonPrimitive()) {
            throw new IOException("Expected non-negative integer for " + context);
        }
        JsonPrimitive prim = elem.getAsJsonPrimitive();
        if (!prim.isNumber()) {
            throw new IOException("Expected numeric integer for " + context + ", got: " + prim);
        }
        try {
            BigDecimal bd = prim.getAsBigDecimal();
            long value = bd.longValueExact();
            if (value < 0L) {
                throw new IOException("Negative value not allowed for " + context + ": " + value);
            }
            return value;
        } catch (NumberFormatException | ArithmeticException e) {
            throw new IOException("Invalid integer value for " + context + ": " + prim, e);
        }
    }

    /**
     * Package-private row streaming fast path used by {@link Q8Matrix#quantizeFromTensor}.
     * Reads {@code count} consecutive elements starting at {@code startElem} directly into {@code dst}
     * without allocating a full-tensor float copy. Returns {@code false} if {@code view} is not a
     * {@link MappedTensorView}.
     */
    static boolean tryReadRowFloats(TensorView view, long startElem, int count, float[] dst) {
        if (!(view instanceof MappedTensorView mapped)) {
            return false;
        }
        mapped.readFloatsInto(startElem, count, dst);
        return true;
    }

    private final class MappedTensorView implements TensorView {
        private final TensorInfo info;
        private final long elementCount;
        private final long byteLength;

        MappedTensorView(TensorInfo info) {
            this.info = info;
            this.elementCount = info.elementCount();
            this.byteLength = info.byteLength();
        }

        @Override
        public TensorInfo info() {
            return info;
        }

        @Override
        public float[] copyToFloatArray() {
            ensureOpen();
            DType dtype = info.dtype();
            ensureFloatReadable(dtype);

            int count = Math.toIntExact(elementCount);
            float[] out = new float[count];
            if (count == 0) {
                return out;
            }

            long baseOffset = info.dataOffsetStart();
            if (singleChunk || isWithinSingleChunk(baseOffset, byteLength)) {
                ByteBuffer dup;
                if (singleChunk) {
                    dup = chunks[0].duplicate().order(ByteOrder.LITTLE_ENDIAN);
                    dup.position((int) baseOffset);
                } else {
                    int chunkIdx = (int) (baseOffset >>> CHUNK_SHIFT);
                    int inChunk = (int) (baseOffset & CHUNK_MASK);
                    dup = chunks[chunkIdx].duplicate().order(ByteOrder.LITTLE_ENDIAN);
                    dup.position(inChunk);
                }
                switch (dtype) {
                    case F32 -> {
                        for (int i = 0; i < count; i++) {
                            out[i] = dup.getFloat();
                        }
                    }
                    case F16 -> {
                        for (int i = 0; i < count; i++) {
                            out[i] = HalfFloat.fp16ToFloat(dup.getShort());
                        }
                    }
                    case BF16 -> {
                        for (int i = 0; i < count; i++) {
                            out[i] = HalfFloat.bf16ToFloat(dup.getShort());
                        }
                    }
                    case I8 -> {
                        for (int i = 0; i < count; i++) {
                            out[i] = dup.get();
                        }
                    }
                    default -> throw new UnsupportedOperationException("Unsupported dtype for float conversion: " + dtype);
                }
                return out;
            }

            switch (dtype) {
                case F32 -> {
                    for (int i = 0; i < count; i++) {
                        out[i] = readRawFloatLE(baseOffset + ((long) i << 2));
                    }
                }
                case F16 -> {
                    for (int i = 0; i < count; i++) {
                        out[i] = HalfFloat.fp16ToFloat(readRawShortLE(baseOffset + ((long) i << 1)));
                    }
                }
                case BF16 -> {
                    for (int i = 0; i < count; i++) {
                        out[i] = HalfFloat.bf16ToFloat(readRawShortLE(baseOffset + ((long) i << 1)));
                    }
                }
                case I8 -> {
                    for (int i = 0; i < count; i++) {
                        out[i] = readRawByte(baseOffset + i);
                    }
                }
                default -> throw new UnsupportedOperationException("Unsupported dtype for float conversion: " + dtype);
            }
            return out;
        }

        @Override
        public byte[] copyToByteArray() {
            ensureOpen();
            int len = Math.toIntExact(byteLength);
            byte[] out = new byte[len];
            readRawBytes(info.dataOffsetStart(), out, len);
            return out;
        }

        @Override
        public float readFloatAt(long index) {
            ensureOpen();
            DType dtype = info.dtype();
            ensureFloatReadable(dtype);
            if (index < 0L || index >= elementCount) {
                throw new IndexOutOfBoundsException(
                        "Element index " + index + " out of bounds for length " + elementCount);
            }
            long baseOffset = info.dataOffsetStart();
            return switch (dtype) {
                case F32 -> readRawFloatLE(baseOffset + (index << 2));
                case F16 -> HalfFloat.fp16ToFloat(readRawShortLE(baseOffset + (index << 1)));
                case BF16 -> HalfFloat.bf16ToFloat(readRawShortLE(baseOffset + (index << 1)));
                case I8 -> readRawByte(baseOffset + index);
                default -> throw new UnsupportedOperationException("Unsupported dtype for float conversion: " + dtype);
            };
        }

        @Override
        public byte readByteAt(long index) {
            ensureOpen();
            if (index < 0L || index >= byteLength) {
                throw new IndexOutOfBoundsException(
                        "Byte index " + index + " out of bounds for length " + byteLength);
            }
            return readRawByte(info.dataOffsetStart() + index);
        }

        void readFloatsInto(long startElem, int count, float[] dst) {
            ensureOpen();
            if (count == 0) {
                return;
            }
            DType dtype = info.dtype();
            ensureFloatReadable(dtype);
            if (startElem < 0L || count < 0 || startElem + count > elementCount) {
                throw new IndexOutOfBoundsException(
                        "Range [" + startElem + ", " + (startElem + count)
                                + ") out of bounds for elementCount " + elementCount);
            }
            long byteStart = info.dataOffsetStart() + startElem * dtype.byteSize();
            long byteLen = (long) count * dtype.byteSize();
            if (singleChunk || isWithinSingleChunk(byteStart, byteLen)) {
                ByteBuffer dup;
                if (singleChunk) {
                    dup = chunks[0].duplicate().order(ByteOrder.LITTLE_ENDIAN);
                    dup.position((int) byteStart);
                } else {
                    int chunkIdx = (int) (byteStart >>> CHUNK_SHIFT);
                    int inChunk = (int) (byteStart & CHUNK_MASK);
                    dup = chunks[chunkIdx].duplicate().order(ByteOrder.LITTLE_ENDIAN);
                    dup.position(inChunk);
                }
                switch (dtype) {
                    case F32 -> {
                        for (int i = 0; i < count; i++) {
                            dst[i] = dup.getFloat();
                        }
                    }
                    case F16 -> {
                        for (int i = 0; i < count; i++) {
                            dst[i] = HalfFloat.fp16ToFloatLut(dup.getShort());
                        }
                    }
                    case BF16 -> {
                        for (int i = 0; i < count; i++) {
                            dst[i] = HalfFloat.bf16ToFloat(dup.getShort());
                        }
                    }
                    case I8 -> {
                        for (int i = 0; i < count; i++) {
                            dst[i] = dup.get();
                        }
                    }
                    default -> throw new UnsupportedOperationException("Unsupported dtype for float conversion: " + dtype);
                }
                return;
            }
            switch (dtype) {
                case F32 -> {
                    for (int i = 0; i < count; i++) {
                        dst[i] = readRawFloatLE(byteStart + ((long) i << 2));
                    }
                }
                case F16 -> {
                    for (int i = 0; i < count; i++) {
                        dst[i] = HalfFloat.fp16ToFloatLut(readRawShortLE(byteStart + ((long) i << 1)));
                    }
                }
                case BF16 -> {
                    for (int i = 0; i < count; i++) {
                        dst[i] = HalfFloat.bf16ToFloat(readRawShortLE(byteStart + ((long) i << 1)));
                    }
                }
                case I8 -> {
                    for (int i = 0; i < count; i++) {
                        dst[i] = readRawByte(byteStart + i);
                    }
                }
                default -> throw new UnsupportedOperationException("Unsupported dtype for float conversion: " + dtype);
            }
        }

        private boolean isWithinSingleChunk(long startOffset, long length) {
            if (chunks.length == 0) {
                return true;
            }
            int chunkIdx = (int) (startOffset >>> CHUNK_SHIFT);
            int inChunk = (int) (startOffset & CHUNK_MASK);
            return length <= (long) (chunks[chunkIdx].capacity() - inChunk);
        }

        private void ensureFloatReadable(DType dtype) {
            switch (dtype) {
                case F32, F16, BF16, I8 -> {
                }
                default -> throw new UnsupportedOperationException(
                        "Tensor '" + info.name() + "' dtype " + dtype + " is not supported for float reads");
            }
        }
    }
}
