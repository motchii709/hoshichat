package io.github.motchii709.hoshichat;

import net.fabricmc.api.ModInitializer;
import io.github.motchii709.hoshichat.config.ModConfigs;
import io.github.motchii709.hoshichat.mdk.config.PlatformConfigRegistrar;
import io.github.motchii709.hoshichat.mdk.config.VersionedConfigSpec;

public class ModMain implements ModInitializer {
    @Override
    public void onInitialize() {
        Constants.LOGGER.debug(Constants.INITIALIZING, ModUtils.loc("1.21.11-fabric"));
        PlatformConfigRegistrar.registerAll(Constants.MODID, VersionedConfigSpec.bindAll(ModConfigs.ALL));
    }
}
