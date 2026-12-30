package io.github.motchii709.hoshichat.engine.safetensors;

import java.util.Iterator;
import java.util.ServiceConfigurationError;
import java.util.ServiceLoader;

/**
 * Resolves the active {@link TensorOps} backend.
 *
 * <p>On Java 17 (or whenever no vector-accelerated provider is available), this returns
 * {@link ScalarTensorOps#INSTANCE}. A Multi-Release JAR targeting Java 21+ can supply
 * {@code VectorTensorOps} or register a {@link ServiceLoader} provider implementing
 * {@link TensorOps} without introducing any Java 21+ compile-time dependency here.
 */
public final class TensorOpsProvider {
    private static final String MRJ_VECTOR_CLASS =
            "io.github.motchii709.hoshichat.engine.safetensors.VectorTensorOps";

    private static final String SCALAR_BACKEND_INFO = "scalar-unrolled-lut";
    private static final TensorOps INSTANCE = resolve();

    private TensorOpsProvider() {
    }

    /**
     * Returns the process-wide {@link TensorOps} instance (never {@code null}).
     */
    public static TensorOps get() {
        return INSTANCE;
    }

    /**
     * Returns a descriptive identifier for the active backend capabilities
     * (for example {@code "scalar-unrolled-lut"} when using the Pure Java 17 kernel set).
     */
    public static String backendInfo() {
        return INSTANCE == ScalarTensorOps.INSTANCE ? SCALAR_BACKEND_INFO : INSTANCE.backendName();
    }

    private static TensorOps resolve() {
        TensorOps viaServiceLoader = tryLoadServiceProvider();
        if (viaServiceLoader != null) {
            return viaServiceLoader;
        }
        if (Runtime.version().feature() >= 21) {
            TensorOps viaMrj = tryLoadMrjVectorOps();
            if (viaMrj != null) {
                return viaMrj;
            }
        }
        return ScalarTensorOps.INSTANCE;
    }

    private static TensorOps tryLoadServiceProvider() {
        try {
            ServiceLoader<TensorOps> loader = ServiceLoader.load(
                    TensorOps.class, TensorOpsProvider.class.getClassLoader());
            Iterator<TensorOps> it = loader.iterator();
            while (it.hasNext()) {
                try {
                    TensorOps candidate = it.next();
                    if (candidate != null && candidate.isVectorAccelerated()) {
                        return candidate;
                    }
                } catch (ServiceConfigurationError | LinkageError | RuntimeException ignored) {
                    // Skip providers whose optional runtime modules (e.g. jdk.incubator.vector) are absent.
                }
            }
        } catch (ServiceConfigurationError | LinkageError | RuntimeException ignored) {
            // Fall through to scalar fallback.
        }
        return null;
    }

    private static TensorOps tryLoadMrjVectorOps() {
        try {
            Class<?> cls = Class.forName(MRJ_VECTOR_CLASS, true, TensorOpsProvider.class.getClassLoader());
            if (!TensorOps.class.isAssignableFrom(cls)) {
                return null;
            }
            Object instance = cls.getDeclaredConstructor().newInstance();
            return (TensorOps) instance;
        } catch (LinkageError | ReflectiveOperationException | RuntimeException ignored) {
            return null;
        }
    }
}
