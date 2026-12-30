package io.github.motchii709.hoshichat.engine.safetensors;

import java.util.Arrays;
import java.util.Objects;

/**
 * Immutable metadata descriptor for a tensor entry inside a SafeTensors file.
 * Offsets are byte offsets relative to the start of the SafeTensors data section.
 */
public record TensorInfo(
        String name,
        DType dtype,
        long[] shape,
        long dataOffsetStart,
        long dataOffsetEnd
) {
    public TensorInfo {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(dtype, "dtype");
        Objects.requireNonNull(shape, "shape");
        shape = shape.clone();
        for (int i = 0; i < shape.length; i++) {
            if (shape[i] < 0) {
                throw new IllegalArgumentException(
                        "Negative dimension at index " + i + " for tensor '" + name + "': " + shape[i]);
            }
        }
        if (dataOffsetStart < 0) {
            throw new IllegalArgumentException(
                    "Negative dataOffsetStart for tensor '" + name + "': " + dataOffsetStart);
        }
        if (dataOffsetEnd < dataOffsetStart) {
            throw new IllegalArgumentException(
                    "dataOffsetEnd (" + dataOffsetEnd + ") < dataOffsetStart (" + dataOffsetStart
                            + ") for tensor '" + name + "'");
        }
    }

    @Override
    public long[] shape() {
        return shape.clone();
    }

    /**
     * Returns the total number of elements (product of shape dimensions, or 1 for a scalar empty shape).
     *
     * @throws ArithmeticException if the product overflows a signed 64-bit integer
     */
    public long elementCount() {
        long count = 1L;
        for (long dim : shape) {
            count = Math.multiplyExact(count, dim);
        }
        return count;
    }

    /**
     * Returns the byte length of this tensor's raw payload ({@code dataOffsetEnd - dataOffsetStart}).
     */
    public long byteLength() {
        return dataOffsetEnd - dataOffsetStart;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) {
            return true;
        }
        if (!(o instanceof TensorInfo other)) {
            return false;
        }
        return dataOffsetStart == other.dataOffsetStart
                && dataOffsetEnd == other.dataOffsetEnd
                && name.equals(other.name)
                && dtype == other.dtype
                && Arrays.equals(shape, other.shape);
    }

    @Override
    public int hashCode() {
        int result = Objects.hash(name, dtype, dataOffsetStart, dataOffsetEnd);
        result = 31 * result + Arrays.hashCode(shape);
        return result;
    }

    @Override
    public String toString() {
        return "TensorInfo[name=" + name
                + ", dtype=" + dtype
                + ", shape=" + Arrays.toString(shape)
                + ", dataOffsetStart=" + dataOffsetStart
                + ", dataOffsetEnd=" + dataOffsetEnd
                + ']';
    }
}
