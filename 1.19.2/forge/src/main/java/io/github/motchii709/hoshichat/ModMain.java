package io.github.motchii709.hoshichat;

import io.github.motchii709.hoshichat.config.ModConfigs;
import io.github.motchii709.hoshichat.mdk.config.PlatformConfigRegistrar;
import io.github.motchii709.hoshichat.mdk.config.VersionedConfigSpec;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;

@Mod(Constants.MODID)
public class ModMain {
    public ModMain(FMLJavaModLoadingContext context) {
        Constants.LOGGER.debug(Constants.INITIALIZING, ModUtils.loc("1.19.2-forge"));
        PlatformConfigRegistrar.registerAll(context, VersionedConfigSpec.bindAll(ModConfigs.ALL));
    }
}
