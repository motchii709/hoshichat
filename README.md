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

## Credits & Licenses / クレジットとライセンス

- **Original Mod**: [Tsuki Chat](https://github.com/Meatwo310/tsuki-chat) by **Meatwo310** — MIT License
- **Mitsume v1 & mitsume-engine**: [sizumita/mitsume-v1-xsmall](https://huggingface.co/sizumita/mitsume-v1-xsmall) by **sizumita** — Apache-2.0
  - Includes dictionary attributions for **Mozc** (BSD-3-Clause), **SudachiDict** (Apache-2.0), and **Unicode** (Unicode License v3)
- **Zenz v3.5**: [Miwa-Keita/zenz-v3.5-xsmall](https://huggingface.co/Miwa-Keita/zenz-v3.5-xsmall) by **Keita Miwa (azooKey)** — CC-BY-SA 4.0

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full license texts and attributions.

## Upstream Mohist Compatibility Note

For legacy 1.20.1 Mohist guidance from upstream Tsuki Chat, see: https://github.com/Meatwo310/tsuki-chat/blob/main/mohist-compat.md
