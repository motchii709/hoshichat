package io.github.motchii709.hoshichat;

import io.github.motchii709.hoshichat.config.ModConfigs;
import io.github.motchii709.hoshichat.mdk.config.PlatformConfigRegistrar;
import io.github.motchii709.hoshichat.mdk.config.VersionedConfigSpec;
import net.minecraftforge.fml.common.Mod;

@Mod(Constants.MODID)
public class ModMain {
    public ModMain() {
        Constants.LOGGER.debug(Constants.INITIALIZING, ModUtils.loc("1.18.2-forge"));
        PlatformConfigRegistrar.registerAll(VersionedConfigSpec.bindAll(ModConfigs.ALL));
    }
}
