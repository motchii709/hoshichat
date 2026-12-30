package io.github.motchii709.hoshichat.engine.zenz;

import io.github.motchii709.hoshichat.engine.api.EngineProvider;
import org.junit.jupiter.api.Test;

import java.util.ServiceLoader;

import static org.junit.jupiter.api.Assertions.assertTrue;

class ZenzSmokeTest {
    @Test
    void providerIsDiscoverable() {
        boolean found = ServiceLoader.load(EngineProvider.class).stream()
                .map(ServiceLoader.Provider::get)
                .anyMatch(p -> "zenz".equals(p.familyId()));
        assertTrue(found, "ZenzEngineProvider should be registered via ServiceLoader");
    }
}
