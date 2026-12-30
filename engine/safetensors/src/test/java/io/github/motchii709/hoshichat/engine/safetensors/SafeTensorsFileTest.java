package io.github.motchii709.hoshichat.engine.safetensors;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SafeTensorsFileTest {

    @TempDir
    Path tempDir;

    @Test
    void opensAndReadsAllSupportedDTypesAndMetadata() throws IOException {
        float[] f32Vals = {0.0f, -0.0f, 1.5f, -2.25f, 3.1415927f, Float.POSITIVE_INFINITY};
        float[] f16Input = {0.0f, 1.0f, -2.5f, 65504.0f};
        float[] bf16Input = {0.0f, 1.0f, -2.5f, 128.0f};
        byte[] i8Vals = {-128, -1, 0, 42, 127};
        int[] i32Vals = {1, -2, 0x01020304};
        float scalarVal = 7.5f;

        ByteArrayOutputStream payload = new ByteArrayOutputStream();

        long f32Start = payload.size();
        ByteBuffer f32Buf = ByteBuffer.allocate(f32Vals.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : f32Vals) {
            f32Buf.putFloat(v);
        }
        payload.write(f32Buf.array());
        long f32End = payload.size();

        long f16Start = payload.size();
        ByteBuffer f16Buf = ByteBuffer.allocate(f16Input.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : f16Input) {
            f16Buf.putShort(HalfFloat.floatToFp16(v));
        }
        payload.write(f16Buf.array());
        long f16End = payload.size();

        long bf16Start = payload.size();
        ByteBuffer bf16Buf = ByteBuffer.allocate(bf16Input.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (float v : bf16Input) {
            bf16Buf.putShort(HalfFloat.floatToBf16(v));
        }
        payload.write(bf16Buf.array());
        long bf16End = payload.size();

        long i8Start = payload.size();
        payload.write(i8Vals);
        long i8End = payload.size();

        long i32Start = payload.size();
        ByteBuffer i32Buf = ByteBuffer.allocate(i32Vals.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (int v : i32Vals) {
            i32Buf.putInt(v);
        }
        payload.write(i32Buf.array());
        long i32End = payload.size();

        long scalarStart = payload.size();
        ByteBuffer scalarBuf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN);
        scalarBuf.putFloat(scalarVal);
        payload.write(scalarBuf.array());
        long scalarEnd = payload.size();

        String headerJson = "{"
                + "\"__metadata__\":{\"format\":\"pt\",\"author\":\"hoshichat\"},"
                + "\"f32\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[" + f32Start + "," + f32End + "]},"
                + "\"f16\":{\"dtype\":\"F16\",\"shape\":[4],\"data_offsets\":[" + f16Start + "," + f16End + "]},"
                + "\"bf16\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[" + bf16Start + "," + bf16End + "]},"
                + "\"i8\":{\"dtype\":\"I8\",\"shape\":[5],\"data_offsets\":[" + i8Start + "," + i8End + "]},"
                + "\"i32\":{\"dtype\":\"I32\",\"shape\":[3],\"data_offsets\":[" + i32Start + "," + i32End + "]},"
                + "\"scalar\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[" + scalarStart + "," + scalarEnd + "]},"
                + "\"empty\":{\"dtype\":\"F32\",\"shape\":[0,3],\"data_offsets\":[0,0]}"
                + "}";

        Path file = writeSafeTensors(tempDir.resolve("valid.safetensors"), headerJson, payload.toByteArray());

        SafeTensorsFile st = SafeTensorsFile.open(file);
        try {
            assertEquals(Map.of("format", "pt", "author", "hoshichat"), st.metadata());
            assertThrows(UnsupportedOperationException.class, () -> st.metadata().put("x", "y"));
            assertThrows(UnsupportedOperationException.class, () -> st.tensors().clear());

            assertEquals(7, st.tensors().size());
            assertTrue(st.hasTensor("f32"));
            assertFalse(st.hasTensor("missing"));
            assertThrows(IllegalArgumentException.class, () -> st.tensor("missing"));

            // F32
            TensorView f32View = st.tensor("f32");
            assertEquals(DType.F32, f32View.info().dtype());
            assertArrayEquals(new long[]{2, 3}, f32View.info().shape());
            assertEquals(6L, f32View.info().elementCount());
            assertEquals(24L, f32View.info().byteLength());
            float[] f32Read = f32View.copyToFloatArray();
            assertEquals(f32Vals.length, f32Read.length);
            for (int i = 0; i < f32Vals.length; i++) {
                assertEquals(Float.floatToRawIntBits(f32Vals[i]), Float.floatToRawIntBits(f32Read[i]));
                assertEquals(Float.floatToRawIntBits(f32Vals[i]), Float.floatToRawIntBits(f32View.readFloatAt(i)));
            }
            assertArrayEquals(f32Buf.array(), f32View.copyToByteArray());
            assertEquals(f32Buf.array()[0], f32View.readByteAt(0));
            assertThrows(IndexOutOfBoundsException.class, () -> f32View.readFloatAt(-1));
            assertThrows(IndexOutOfBoundsException.class, () -> f32View.readFloatAt(6));
            assertThrows(IndexOutOfBoundsException.class, () -> f32View.readByteAt(24));

            // F16
            TensorView f16View = st.tensor("f16");
            assertArrayEquals(f16Input, f16View.copyToFloatArray(), 0.0f);
            assertEquals(-2.5f, f16View.readFloatAt(2), 0.0f);
            assertArrayEquals(f16Buf.array(), f16View.copyToByteArray());

            // BF16
            TensorView bf16View = st.tensor("bf16");
            assertArrayEquals(bf16Input, bf16View.copyToFloatArray(), 0.0f);
            assertEquals(128.0f, bf16View.readFloatAt(3), 0.0f);
            assertArrayEquals(bf16Buf.array(), bf16View.copyToByteArray());

            // I8
            TensorView i8View = st.tensor("i8");
            assertArrayEquals(new float[]{-128f, -1f, 0f, 42f, 127f}, i8View.copyToFloatArray(), 0.0f);
            assertEquals(-128f, i8View.readFloatAt(0), 0.0f);
            assertEquals(127f, i8View.readFloatAt(4), 0.0f);
            assertArrayEquals(i8Vals, i8View.copyToByteArray());
            assertEquals((byte) -128, i8View.readByteAt(0));

            // I32 raw bytes work, float conversion rejected
            TensorView i32View = st.tensor("i32");
            assertArrayEquals(i32Buf.array(), i32View.copyToByteArray());
            assertThrows(UnsupportedOperationException.class, i32View::copyToFloatArray);
            assertThrows(UnsupportedOperationException.class, () -> i32View.readFloatAt(0));

            // Scalar tensor (empty shape -> 1 element)
            TensorView scalarView = st.tensor("scalar");
            assertEquals(1L, scalarView.info().elementCount());
            assertArrayEquals(new long[0], scalarView.info().shape());
            assertArrayEquals(new float[]{scalarVal}, scalarView.copyToFloatArray(), 0.0f);

            // Empty tensor (0 elements)
            TensorView emptyView = st.tensor("empty");
            assertEquals(0L, emptyView.info().elementCount());
            assertEquals(0L, emptyView.info().byteLength());
            assertArrayEquals(new float[0], emptyView.copyToFloatArray());
            assertArrayEquals(new byte[0], emptyView.copyToByteArray());
        } finally {
            st.close();
        }

        assertThrows(IllegalStateException.class, () -> st.tensor("f32"));
    }

    @Test
    void rejectsTruncatedFileSmallerThanHeaderLength() throws IOException {
        Path file = tempDir.resolve("tiny.safetensors");
        Files.write(file, new byte[]{1, 2, 3, 4});
        assertThrows(IOException.class, () -> SafeTensorsFile.open(file));
    }

    @Test
    void rejectsHugeAndNegativeHeaderLength() throws IOException {
        Path huge = tempDir.resolve("huge_header.safetensors");
        ByteBuffer hugeBuf = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        hugeBuf.putLong((64L * 1024L * 1024L) + 1L);
        Files.write(huge, hugeBuf.array());
        assertThrows(IOException.class, () -> SafeTensorsFile.open(huge));

        Path negative = tempDir.resolve("neg_header.safetensors");
        ByteBuffer negBuf = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN);
        negBuf.putLong(-1L);
        Files.write(negative, negBuf.array());
        assertThrows(IOException.class, () -> SafeTensorsFile.open(negative));

        Path zero = tempDir.resolve("zero_header.safetensors");
        ByteBuffer zeroBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN);
        zeroBuf.putLong(0L);
        Files.write(zero, zeroBuf.array());
        assertThrows(IOException.class, () -> SafeTensorsFile.open(zero));
    }

    @Test
    void rejectsHeaderLengthExceedingFileSize() throws IOException {
        Path file = tempDir.resolve("truncated_header.safetensors");
        ByteBuffer buf = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(100L);
        buf.putInt(0x7B7D2020);
        Files.write(file, buf.array());
        assertThrows(IOException.class, () -> SafeTensorsFile.open(file));
    }

    @Test
    void rejectsOutOfBoundsDataOffsets() throws IOException {
        String header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
        // Only 4 bytes present instead of 8
        Path file = writeSafeTensors(tempDir.resolve("oob.safetensors"), header, new byte[4]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(file));
    }

    @Test
    void rejectsReversedDataOffsets() throws IOException {
        String header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[8,0]}}";
        Path file = writeSafeTensors(tempDir.resolve("reversed.safetensors"), header, new byte[8]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(file));
    }

    @Test
    void rejectsShapeVsByteLengthMismatch() throws IOException {
        String header = "{\"t\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":[0,8]}}";
        Path file = writeSafeTensors(tempDir.resolve("mismatch.safetensors"), header, new byte[8]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(file));
    }

    @Test
    void rejectsMalformedJsonAndInvalidMetadata() throws IOException {
        Path badJson = writeSafeTensors(tempDir.resolve("bad.safetensors"), "{not json", new byte[0]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(badJson));

        String badMetaHeader = "{\"__metadata__\":{\"count\":123}}";
        Path badMeta = writeSafeTensors(tempDir.resolve("bad_meta.safetensors"), badMetaHeader, new byte[0]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(badMeta));

        String badDtypeHeader = "{\"t\":{\"dtype\":\"F64\",\"shape\":[1],\"data_offsets\":[0,8]}}";
        Path badDtype = writeSafeTensors(tempDir.resolve("bad_dtype.safetensors"), badDtypeHeader, new byte[8]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(badDtype));
    }

    @Test
    void rejectsInvalidUtf8AndFractionalShape() throws IOException {
        byte[] invalidUtf8 = new byte[]{(byte) 0xFF, (byte) 0xFE, (byte) 0xFD};
        ByteBuffer buf = ByteBuffer.allocate(8 + invalidUtf8.length).order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(invalidUtf8.length);
        buf.put(invalidUtf8);
        Path utf8File = tempDir.resolve("bad_utf8.safetensors");
        Files.write(utf8File, buf.array());
        assertThrows(IOException.class, () -> SafeTensorsFile.open(utf8File));

        String fracHeader = "{\"t\":{\"dtype\":\"F32\",\"shape\":[1.5],\"data_offsets\":[0,4]}}";
        Path fracFile = writeSafeTensors(tempDir.resolve("frac_shape.safetensors"), fracHeader, new byte[4]);
        assertThrows(IOException.class, () -> SafeTensorsFile.open(fracFile));
    }

    @Test
    void dtypeAndTensorInfoUtilities() {
        assertEquals(DType.F32, DType.fromName("F32"));
        assertEquals(DType.BF16, DType.fromName("BF16"));
        assertEquals(DType.BOOL, DType.fromName("BOOL"));
        assertEquals(8, DType.I64.byteSize());
        assertThrows(IllegalArgumentException.class, () -> DType.fromName("UNKNOWN"));
        assertThrows(IllegalArgumentException.class, () -> DType.fromName(null));

        long[] shape = {2L, 3L};
        TensorInfo info = new TensorInfo("w", DType.F16, shape, 0L, 12L);
        shape[0] = 99L;
        assertArrayEquals(new long[]{2L, 3L}, info.shape());
        assertEquals(6L, info.elementCount());
        assertEquals(12L, info.byteLength());

        TensorInfo overflow = new TensorInfo("big", DType.I8, new long[]{Long.MAX_VALUE, 2L}, 0L, 0L);
        assertThrows(ArithmeticException.class, overflow::elementCount);
    }

    private static Path writeSafeTensors(Path path, String headerJson, byte[] payload) throws IOException {
        byte[] headerBytes = headerJson.getBytes(StandardCharsets.UTF_8);
        ByteBuffer buf = ByteBuffer.allocate(8 + headerBytes.length + payload.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        buf.putLong(headerBytes.length);
        buf.put(headerBytes);
        buf.put(payload);
        Files.write(path, buf.array());
        return path;
    }
}
