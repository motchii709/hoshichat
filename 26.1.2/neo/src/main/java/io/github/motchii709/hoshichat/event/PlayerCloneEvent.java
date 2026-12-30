package io.github.motchii709.hoshichat.event;

import io.github.motchii709.hoshichat.util.PlayerNbtUtil;
import net.neoforged.neoforge.event.entity.player.PlayerEvent;

public class PlayerCloneEvent {
    public static void onPlayerClone(PlayerEvent.Clone event) {
        if (event.isWasDeath()) PlayerNbtUtil.clonePlayerData(event.getOriginal(), event.getEntity());
    }
}
