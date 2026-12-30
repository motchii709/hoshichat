package io.github.motchii709.hoshichat.engine.mitsume;

import io.github.motchii709.hoshichat.engine.api.EngineProvider;
import org.junit.jupiter.api.Test;

import java.util.ServiceLoader;

import static org.junit.jupiter.api.Assertions.assertTrue;

class MitsumeSmokeTest {
    @Test
    void providerIsDiscoverable() {
        boolean found = ServiceLoader.load(EngineProvider.class).stream()
                .map(ServiceLoader.Provider::get)
                .anyMatch(p -> "mitsume".equals(p.familyId()));
        assertTrue(found, "MitsumeEngineProvider should be registered via ServiceLoader");
    }
}
