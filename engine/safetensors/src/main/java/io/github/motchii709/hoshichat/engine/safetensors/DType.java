package io.github.motchii709.hoshichat.engine.safetensors;

/**
 * Supported SafeTensors element data types and their byte widths.
 */
public enum DType {
    F32(4),
    F16(2),
    BF16(2),
    I8(1),
    I16(2),
    I32(4),
    I64(8),
    U8(1),
    BOOL(1);

    private final int byteSize;

    DType(int byteSize) {
        this.byteSize = byteSize;
    }

    /**
     * Returns the size of a single element in bytes.
     */
    public int byteSize() {
        return byteSize;
    }

    /**
     * Parses a SafeTensors dtype string into its corresponding enum constant.
     *
     * @throws IllegalArgumentException if {@code name} is null or unknown
     */
    public static DType fromName(String name) {
        if (name == null) {
            throw new IllegalArgumentException("DType name must not be null");
        }
        return switch (name) {
            case "F32" -> F32;
            case "F16" -> F16;
            case "BF16" -> BF16;
            case "I8" -> I8;
            case "I16" -> I16;
            case "I32" -> I32;
            case "I64" -> I64;
            case "U8" -> U8;
            case "BOOL" -> BOOL;
            default -> throw new IllegalArgumentException("Unknown SafeTensors dtype: " + name);
        };
    }
}
