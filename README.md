[GitHub](https://github.com/motchii709/hoshichat) | [Issues](https://github.com/motchii709/hoshichat/issues)

# HoshiChat

> Based on [Tsuki Chat](https://github.com/Meatwo310/tsuki-chat) by **Meatwo310** (MIT License).

A server-side Minecraft mod that converts Romaji to Japanese in chat, forked from Tsuki Chat and extended with Pure Java on-demand neural IME engine architecture (**Mitsume v1** / **Zenz v3.5**).  
チャットに送信されたローマ字を自動的に日本語に変換するサーバーサイド Mod です。Meatwo310 氏による [Tsuki Chat](https://github.com/Meatwo310/tsuki-chat) をフォークし、Pure Java のオンデマンド・ニューラル IME 基盤（**Mitsume v1** / **Zenz v3.5**）を追加する開発を行っています。

## Supported Versions / 対応バージョン

- Minecraft `1.20.1` — Forge (Java 17)
- Minecraft `26.1.2` — NeoForge (Java 25)

## Features / 機能

### en_us

- Converts Romaji sent in chat to Hiragana and transliterates to Japanese (Google CGI API, plus Pure Java neural IME engine modules under active development).
- Pure Java multi-module engine architecture (`engine/api`, `engine/safetensors`, `engine/mitsume`, `engine/zenz`) with zero native/JNI dependencies.
- Model weights and dictionaries are **not** bundled in the JAR; they are downloaded on demand into `config/hoshichat/models/`.
- Replaces `&` with `§` and interprets basic markdown.
- Ignores messages that already contain Japanese or begin with a configurable prefix.
- Use `/hoshichat` to toggle personal settings and manage dictionaries.
- Edit config to fine-tune conversion behavior, ignore tags (`hoshichat_no_romaji`, `hoshichat_ignore`), and server dictionary entries.

### ja_jp

- 送信されたローマ字をひらがなに変換し、日本語に変換します（既存 Google CGI API に加え、Pure Java ニューラル IME エンジン基盤を実装中）。
- ネイティブライブラリ / JNI 不使用の Pure Java マルチモジュール構成（`engine/api`, `engine/safetensors`, `engine/mitsume`, `engine/zenz`）。
- モデル重み・辞書は Mod JAR に同梱せず、`config/hoshichat/models/` へオンデマンド取得します。
- `&` を `§` に置き換え、簡単な Markdown を解釈します。
- 既に日本語を含むメッセージや設定したプレフィックスで始まるメッセージを無視します。
- `/hoshichat` で個人設定の切替や辞書管理を行えます。
- コンフィグで動作・無視タグ（`hoshichat_no_romaji`, `hoshichat_ignore`）・サーバー辞書を調整できます。

## Constrained server benchmark / 限界環境でのサーバー実測

Measured on 2026-12-30: Minecraft 1.20.1, Forge 47.4.22, Temurin Java 17.0.21.1+2, Windows 11, Intel Core i5-10310U @ 1.70 GHz. Each server used **one logical CPU** (CPU affinity + `-XX:ActiveProcessorCount=1`), Serial GC, `-Xms128m -Xmx1024m`, an identical pre-generated flat-world snapshot, and no connected players. The 1 GiB limit is the Java heap limit, **not a cap on total process memory**. Twelve idle samples were taken at 5-second intervals after successful startup.

| Condition | Boot (s) | Median idle RSS (MiB) | Peak RSS through idle (MiB) | Last idle private bytes (MiB) | Median / max MSPT | Last sampled TPS |
|---|---:|---:|---:|---:|---:|---:|
| Forge only | 171.556 | 1136.54 | 1140.14 | 1256.54 | 1.245 / 44.636 | 20 |
| Tsuki Chat v1.3.2 | 300.113 | 1105.25 | 1108.80 | 1254.50 | 2.780 / 56.320 | 20 |
| HoshiChat v2.0.0-alpha.2 (`b2016e1`) | 329.316 | 1107.68 | 1130.59 | 1257.60 | 2.497 / 41.925 | 20 |

All three servers booted, completed all 12 idle samples and stopped gracefully without an OOM. HoshiChat used `romaji_only`, with automatic downloads and Google fallback disabled; **neural weights/dictionaries were not loaded**. Tsuki Chat's Google API was not called. RSS is the Windows process working set; private bytes are the private commit at the last idle sample. The peak includes startup, excludes the subsequent HoshiChat conversion benchmark. Tsuki Chat emitted an initial overload warning; a final 20 TPS does not imply sustained 20 TPS throughout startup. These are single sequential runs, not statistical evidence of a speedup or lower memory overhead.

Separate HoshiChat local console benchmark: 12 responses without fallback; first 27 ms, warm median 2 ms, maximum 284 ms (integer-millisecond timing). Nine of 12 outputs matched the expected phonetic target. `konnichiwa` produced `こんいちわ` in all three repetitions instead of `こんにちわ`; this is a known correctness issue in the measured revision. This is not a neural-model, network, or player-chat latency comparison.

同一ワールド・1論理CPU・最大ヒープ1GiBの3条件で、起動・60秒のアイドル測定・正常終了を確認しました。HoshiChatの常駐メモリ中央値は約1,108 MiBです。ニューラルモデル未ロードの結果で、最低動作メモリや他MODより軽いことを保証するものではありません。実モデル・プレイヤーチャット・より小さいヒープは別条件で検証します。

Measured HoshiChat source: [`b2016e1`](https://github.com/motchii709/hoshichat/commit/b2016e109012b13a6e06ac2aa0299a0d0b61bce7). [Build](https://github.com/motchii709/hoshichat/actions/runs/52742804610) / [Neural Verify](https://github.com/motchii709/hoshichat/actions/runs/52742915479). Snapshot benchmark result JSON SHA-256: `9543ff3e2a6b89cdc15b82a1c48593d60a51b870009f5dee87a0f7ec8abd2506`.

### 768 MiB heap follow-up / 768 MiB ヒープでの追加試験

The same machine, source revision, one logical CPU, Serial GC, pre-generated world snapshot, no connected players, and 12 five-second idle samples were used, now with `-Xms128m -Xmx768m`.

| Condition | Boot (s) | Median idle RSS (MiB) | Peak RSS through idle (MiB) | Last idle private bytes (MiB) | Median / max MSPT | Last sampled TPS |
|---|---:|---:|---:|---:|---:|---:|
| Forge only | 269.374 | 975.19 | 979.77 | 995.34 | 1.736 / 41.207 | 20 |
| Tsuki Chat v1.3.2 | 249.052 | 982.05 | 986.93 | 997.75 | 1.643 / 48.112 | 20 |
| HoshiChat v2.0.0-alpha.2 (`b2016e1`) | 222.236 | 999.52 | 1003.03 | 1001.64 | 1.6525 / 29.261 | 20 |

All three completed all idle samples and stopped gracefully without OOM. This is the smallest **tested heap limit**, not a minimum total RAM requirement. HoshiChat's median idle working set was 24.33 MiB above Forge alone and 17.47 MiB above Tsuki Chat in this cohort; one sequential run per variant does not establish statistical significance. Neural weights were not loaded and player chat was not tested. The HoshiChat console-only conversion timing was 15 ms first, warm median 0 ms (below integer-ms resolution), max 18 ms; 9/12 phonetic targets matched, with the same `konnichiwa` bug in the measured revision. No 512 MiB test was performed.

最大ヒープ768 MiBでも3構成とも起動・60秒アイドル測定・正常終了しました。HoshiChatの常駐メモリ中央値は約1,000 MiB。これはニューラルモデル未ロード、無人サーバーでの測定であり、最低必要RAMを保証するものではありません。

768 MiB snapshot benchmark result JSON SHA-256: `c1c8562f9635e169600e4dd42e740151cc6246de2d71dcff9e0e85fec23173b5`.

The measured revision's overlapping-`n` conversion bug was subsequently fixed in [`4a1acabb`](https://github.com/motchii709/hoshichat/commit/4a1acabbfc37e9afc7ae7fe7bcf38babd83af7c9). [Build](https://github.com/motchii709/hoshichat/actions/runs/52750236786) and [real-model verification](https://github.com/motchii709/hoshichat/actions/runs/52751804105) passed. The benchmark numbers above are still for `b2016e1`, not the fixed revision.

## Credits & Licenses / クレジットとライセンス

- **Original Mod**: [Tsuki Chat](https://github.com/Meatwo310/tsuki-chat) by **Meatwo310** — MIT License
- **Mitsume v1 & mitsume-engine**: [sizumita/mitsume-v1-xsmall](https://huggingface.co/sizumita/mitsume-v1-xsmall) by **sizumita** — Apache-2.0
  - Includes dictionary attributions for **Mozc** (BSD-3-Clause), **SudachiDict** (Apache-2.0), and **Unicode** (Unicode License v3)
- **Zenz v3.5**: [Miwa-Keita/zenz-v3.5-xsmall](https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall) by **Keita Miwa (azooKey)** — CC-BY-SA 4.0

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full license texts and attributions.

## Upstream Mohist Compatibility Note

For legacy 1.20.1 Mohist guidance from upstream Tsuki Chat, see: https://github.com/Meatwo310/tsuki-chat/blob/main/mohist-compat.md
