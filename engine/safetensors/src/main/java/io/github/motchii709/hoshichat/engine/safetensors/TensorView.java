package io.github.motchii709.hoshichat.engine.safetensors;

/**
 * Zero-copy view over a single tensor stored in a {@link SafeTensorsFile}.
 */
public interface TensorView {
    /**
     * Returns the metadata describing this tensor.
     */
    TensorInfo info();

    /**
     * Copies this tensor's elements into a new {@code float[]} array.
     * Supports {@link DType#F32}, {@link DType#F16}, {@link DType#BF16}, and {@link DType#I8}.
     *
     * @throws UnsupportedOperationException if this tensor's dtype cannot be converted to float
     */
    float[] copyToFloatArray();

    /**
     * Copies this tensor's raw little-endian bytes into a new {@code byte[]} array.
     */
    byte[] copyToByteArray();

    /**
     * Reads a single element at the given flat element index as a {@code float}.
     * Supports {@link DType#F32}, {@link DType#F16}, {@link DType#BF16}, and {@link DType#I8}.
     *
     * @throws UnsupportedOperationException if this tensor's dtype cannot be converted to float
     * @throws IndexOutOfBoundsException     if {@code index < 0 || index >= info().elementCount()}
     */
    float readFloatAt(long index);

    /**
     * Reads a single raw byte at the given byte offset within this tensor.
     *
     * @throws IndexOutOfBoundsException if {@code index < 0 || index >= info().byteLength()}
     */
    byte readByteAt(long index);
}
