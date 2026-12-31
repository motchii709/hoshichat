package io.github.motchii709.hoshichat;

import io.github.motchii709.hoshichat.compat.SDLinkServerChatEvent;
import io.github.motchii709.hoshichat.compat.mohist.MohistHelper;
import io.github.motchii709.hoshichat.config.CommonConfigs;
import io.github.motchii709.hoshichat.engine.HoshiChatEngineService;
import net.minecraftforge.api.distmarker.Dist;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.server.ServerStartingEvent;
import net.minecraftforge.event.server.ServerStoppingEvent;
import net.minecraftforge.eventbus.api.IEventBus;
import net.minecraftforge.fml.DistExecutor;
import net.minecraftforge.fml.ModList;
import net.minecraftforge.fml.ModLoadingContext;
import net.minecraftforge.fml.common.Mod;
import net.minecraftforge.fml.config.ModConfig;
import net.minecraftforge.fml.event.lifecycle.FMLCommonSetupEvent;
import net.minecraftforge.fml.javafmlmod.FMLJavaModLoadingContext;
import net.minecraftforge.fml.loading.FMLPaths;

import java.util.ArrayList;
import java.util.List;

// The value here should match an entry in the META-INF/mods.toml file
@Mod(ModMain.MODID)
public class ModMain {
    public static final String MODID = "hoshichat";

    public ModMain() {
        IEventBus modEventBus = FMLJavaModLoadingContext.get().getModEventBus();
        modEventBus.addListener(this::commonSetup);
        ModLoadingContext.get().registerConfig(ModConfig.Type.COMMON, CommonConfigs.COMMON_SPEC);
        HoshiChatEngineService.get().setSettingsSupplier(() -> new HoshiChatEngineService.EngineSettings(
                CommonConfigs.conversionEngine.get(),
                CommonConfigs.neuralModelId.get(),
                CommonConfigs.neuralAutoDownload.get(),
                CommonConfigs.neuralThreads.get(),
                CommonConfigs.neuralTimeoutMs.get(),
                CommonConfigs.neuralFallbackToGoogle.get(),
                FMLPaths.CONFIGDIR.get().resolve(MODID).resolve("models")
        ));
        MinecraftForge.EVENT_BUS.addListener(ModMain::onServerStarting);
        MinecraftForge.EVENT_BUS.addListener(ModMain::onServerStopping);

        // sdlink compat
        DistExecutor.unsafeRunWhenOn(Dist.DEDICATED_SERVER, () -> () -> {
            if (ModList.get().isLoaded("sdlink")) {
                Constants.LOGGER.info("Simple Discord Link is present!");
                Constants.LOGGER.info("Replacing the default chat event handler with Forge's event handler 😡");
                MinecraftForge.EVENT_BUS.register(new SDLinkServerChatEvent());
            }
        });

        // Mohist Compat
        DistExecutor.unsafeRunWhenOn(Dist.DEDICATED_SERVER, () -> () -> {
            if (!MohistHelper.isMohistLoaded()) return;
            if (CommonConfigs.mohistCompat.get()) {
                Constants.LOGGER.warn("Mohist is present! Oh no!");
                Constants.LOGGER.warn("We will check if the compat plugin is loaded...");
            } else {
                Constants.LOGGER.warn("Mohist is present!");
                Constants.LOGGER.warn("Although the compat feature is disabled in the config so we will not do anything.");
            }
        });
    }

    private void commonSetup(final FMLCommonSetupEvent event) {
    }

    private static void onServerStarting(final ServerStartingEvent event) {
        if ("true".equalsIgnoreCase(System.getenv("HOSHICHAT_BENCHMARK_CAPTURE_MODLIST")) && ModList.get() != null) {
            for (var info : ModList.get().getMods()) {
                io.github.motchii709.hoshichat.Constants.LOGGER.info(
                        "[chat-bench-modlist][forge-1.20.1] {}|{}", info.getModId(), info.getDisplayName());
            }
        }
        if (CommonConfigs.autoRegisterLoadedMods.get() && ModList.get() != null) {
            List<String> modNames = new ArrayList<>();
            for (var info : ModList.get().getMods()) {
                modNames.add(info.getDisplayName());
                modNames.add(info.getModId());
            }
            HoshiChatEngineService.get().setLoadedModNames(modNames);
        } else {
            HoshiChatEngineService.get().setLoadedModNames(List.of());
        }
        HoshiChatEngineService.get().start();
    }

    private static void onServerStopping(final ServerStoppingEvent event) {
        HoshiChatEngineService.get().shutdown();
    }
}
