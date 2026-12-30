package io.github.motchii709.hoshichat;

import io.github.motchii709.hoshichat.config.ModConfigs;
import io.github.motchii709.hoshichat.mdk.config.PlatformConfigRegistrar;
import io.github.motchii709.hoshichat.mdk.config.VersionedConfigSpec;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;

@Mod(Constants.MODID)
public class ModMain {
    public ModMain(FMLJavaModLoadingContext ctx) {
        Constants.LOGGER.debug(Constants.INITIALIZING, ModUtils.loc("1.21.11-forge"));
        PlatformConfigRegistrar.registerAll(ctx.getContainer(), VersionedConfigSpec.bindAll(ModConfigs.ALL));
    }
}
