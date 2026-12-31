#!/usr/bin/env python3
"""
Build staging directory for Open JTalk system dictionary v2 (NAIST-jdic + modern_v2.csv).
Strictly validates 15-column Open JTalk CSV format, full-width surfaces, POS IDs, and accent/mora.
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_DIC_SRC = ROOT / "ojt-local" / "open_jtalk" / "src" / "mecab-naist-jdic"
DEFAULT_STAGE_DIR = ROOT / "tools" / "_dic_v2_stage"
SMALL_KANA = set("ァィゥェォャュョヮヵヶ")


def to_fullwidth(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if code == 0x20:
            out.append("\u3000")
        elif 0x21 <= code <= 0x7E:
            out.append(chr(code + 0xFEE0))
        else:
            out.append(ch)
    return "".join(out)


def count_mora(pron: str) -> int:
    return sum(1 for ch in pron if ch not in SMALL_KANA and "\u30A0" <= ch <= "\u30FF")


# (surface_variants, reading_kana, pron_kana, accent_pos, pos_kind, cost)
MODERN_ENTRIES = [
    (["Discord", "DISCORD", "discord"], "ディスコード", "ディスコード", 3, "proper", 2500),
    (["GitHub", "GITHUB", "github", "Github"], "ギットハブ", "ギットハブ", 3, "proper", 2500),
    (["Git", "GIT", "git"], "ギット", "ギット", 1, "proper", 2800),
    (["VOICEVOX", "VoiceVox", "voicevox"], "ボイスボックス", "ボイスボックス", 4, "proper", 2200),
    (["OpenAI", "OPENAI", "openai"], "オープンエーアイ", "オープンエーアイ", 5, "org", 2400),
    (["ChatGPT", "CHATGPT", "chatgpt"], "チャットジーピーティー", "チャットジーピーティー", 7, "proper", 2400),
    (["GPT", "gpt"], "ジーピーティー", "ジーピーティー", 5, "proper", 2800),
    (["Claude", "CLAUDE", "claude"], "クロード", "クロード", 2, "proper", 2500),
    (["Gemini", "GEMINI", "gemini"], "ジェミニ", "ジェミニ", 1, "proper", 2500),
    (["Anthropic", "anthropic"], "アンソロピック", "アンソロピック", 4, "org", 2500),
    (["DeepSeek", "DEEPSEEK", "deepseek"], "ディープシーク", "ディープシーク", 4, "proper", 2400),
    (["Copilot", "copilot"], "コパイロット", "コパイロット", 3, "proper", 2500),
    (["YouTube", "YOUTUBE", "youtube", "Youtube"], "ユーチューブ", "ユーチューブ", 3, "proper", 2400),
    (["Twitch", "TWITCH", "twitch"], "ツイッチ", "ツイッチ", 2, "proper", 2500),
    (["Steam", "STEAM", "steam"], "スチーム", "スチーム", 2, "proper", 2500),
    (["LINE", "Line"], "ライン", "ライン", 1, "proper", 2600),
    (["TikTok", "TIKTOK", "tiktok"], "ティックトック", "ティックトック", 4, "proper", 2500),
    (["Instagram", "instagram"], "インスタグラム", "インスタグラム", 4, "proper", 2500),
    (["Spotify", "spotify"], "スポティファイ", "スポティファイ", 3, "proper", 2500),
    (["Netflix", "netflix"], "ネットフリックス", "ネットフリックス", 5, "proper", 2500),
    (["Notion", "notion"], "ノーション", "ノーション", 1, "proper", 2500),
    (["Slack", "slack"], "スラック", "スラック", 2, "proper", 2500),
    (["Zoom", "zoom"], "ズーム", "ズーム", 1, "proper", 2600),
    (["Google", "GOOGLE", "google"], "グーグル", "グーグル", 1, "org", 2400),
    (["Microsoft", "microsoft"], "マイクロソフト", "マイクロソフト", 5, "org", 2400),
    (["Apple", "apple"], "アップル", "アップル", 1, "org", 2500),
    (["NVIDIA", "Nvidia", "nvidia"], "エヌビディア", "エヌビディア", 3, "org", 2400),
    (["AMD", "amd"], "エーエムディー", "エーエムディー", 5, "org", 2600),
    (["Ryzen", "RYZEN", "ryzen"], "ライゼン", "ライゼン", 1, "proper", 2500),
    (["Intel", "intel"], "インテル", "インテル", 1, "org", 2500),
    (["GeForce", "geforce"], "ジーフォース", "ジーフォース", 3, "proper", 2500),
    (["RTX", "rtx"], "アールティーエックス", "アールティーエックス", 7, "proper", 2600),
    (["Rust", "RUST", "rust"], "ラスト", "ラスト", 1, "proper", 2500),
    (["Python", "PYTHON", "python"], "パイソン", "パイソン", 1, "proper", 2500),
    (["TypeScript", "typescript", "TS"], "タイプスクリプト", "タイプスクリプト", 5, "proper", 2500),
    (["JavaScript", "javascript", "JS"], "ジャバスクリプト", "ジャバスクリプト", 5, "proper", 2500),
    (["Node.js", "nodejs"], "ノードジェーエス", "ノードジェーエス", 5, "proper", 2500),
    (["React", "react"], "リアクト", "リアクト", 2, "proper", 2500),
    (["Next.js", "nextjs"], "ネクストジェーエス", "ネクストジェーエス", 6, "proper", 2500),
    (["Docker", "docker"], "ドッカー", "ドッカー", 1, "proper", 2500),
    (["Linux", "linux"], "リナックス", "リナックス", 2, "proper", 2500),
    (["Windows", "windows"], "ウィンドウズ", "ウィンドウズ", 1, "proper", 2500),
    (["macOS", "MacOS", "macos"], "マックオーエス", "マックオーエス", 5, "proper", 2500),
    (["Ubuntu", "ubuntu"], "ウブントゥ", "ウブントゥ", 2, "proper", 2500),
    (["VSCode", "vscode"], "ブイエスコード", "ブイエスコード", 4, "proper", 2500),
    (["ONNX", "onnx"], "オニキス", "オニキス", 1, "proper", 2500),
    (["MeCab", "MECAB", "mecab"], "メカブ", "メカブ", 0, "proper", 2400),
    (["OpenJTalk", "Open JTalk", "openjtalk"], "オープンジェートーク", "オープンジェートーク", 6, "proper", 2400),
    (["NJD", "njd"], "エヌジェーディー", "エヌジェーディー", 6, "proper", 2600),
    (["TTFA", "ttfa"], "ティーティーエフエー", "ティーティーエフエー", 7, "noun", 2500),
    (["LLM", "llm"], "エルエルエム", "エルエルエム", 5, "noun", 2500),
    (["AI", "ＡＩ"], "エーアイ", "エーアイ", 3, "noun", 2600),
    (["API", "api"], "エーピーアイ", "エーピーアイ", 4, "noun", 2600),
    (["MCP", "mcp"], "エムシーピー", "エムシーピー", 4, "noun", 2600),
    (["CLI", "cli"], "シーエルアイ", "シーエルアイ", 4, "noun", 2600),
    (["GUI", "gui"], "ジーユーアイ", "ジーユーアイ", 4, "noun", 2600),
    (["SDK", "sdk"], "エスディーケー", "エスディーケー", 5, "noun", 2600),
    (["CPU", "cpu"], "シーピーユー", "シーピーユー", 4, "noun", 2500),
    (["GPU", "gpu"], "ジーピーユー", "ジーピーユー", 4, "noun", 2500),
    (["VRAM", "vram"], "ブイラム", "ブイラム", 0, "noun", 2500),
    (["RAM", "ram"], "ラム", "ラム", 1, "noun", 2700),
    (["SSD", "ssd"], "エスエスディー", "エスエスディー", 5, "noun", 2500),
    (["HDD", "hdd"], "エイチディーディー", "エイチディーディー", 6, "noun", 2500),
    (["USB", "usb"], "ユーエスビー", "ユーエスビー", 4, "noun", 2500),
    (["HDMI", "hdmi"], "エイチディーエムアイ", "エイチディーエムアイ", 7, "noun", 2500),
    (["Wi-Fi", "WiFi", "wifi"], "ワイファイ", "ワイファイ", 3, "noun", 2400),
    (["Bluetooth", "bluetooth"], "ブルートゥース", "ブルートゥース", 4, "noun", 2400),
    (["URL", "url"], "ユーアールエル", "ユーアールエル", 5, "noun", 2500),
    (["HTTP", "http"], "エイチティーティーピー", "エイチティーティーピー", 8, "noun", 2600),
    (["HTTPS", "https"], "エイチティーティーピーエス", "エイチティーティーピーエス", 9, "noun", 2600),
    (["JSON", "json"], "ジェイソン", "ジェイソン", 1, "noun", 2500),
    (["YAML", "yaml"], "ヤムル", "ヤムル", 1, "noun", 2500),
    (["TOML", "toml"], "トムル", "トムル", 1, "noun", 2500),
    (["HTML", "html"], "エイチティーエムエル", "エイチティーエムエル", 7, "noun", 2600),
    (["CSS", "css"], "シーエスエス", "シーエスエス", 4, "noun", 2600),
    (["SQL", "sql"], "エスキューエル", "エスキューエル", 5, "noun", 2600),
    (["CSV", "csv"], "シーエスブイ", "シーエスブイ", 4, "noun", 2600),
    (["PDF", "pdf"], "ピーディーエフ", "ピーディーエフ", 5, "noun", 2600),
    (["PNG", "png"], "ピング", "ピング", 1, "noun", 2600),
    (["JPEG", "JPG", "jpg"], "ジェイペグ", "ジェイペグ", 0, "noun", 2600),
    (["WAV", "wav"], "ワブ", "ワブ", 1, "noun", 2600),
    (["MP3", "mp3"], "エムピースリー", "エムピースリー", 5, "noun", 2600),
    (["MP4", "mp4"], "エムピーフォー", "エムピーフォー", 5, "noun", 2600),
    (["PCM", "pcm"], "ピーシーエム", "ピーシーエム", 4, "noun", 2600),
    (["Opus", "OPUS", "opus"], "オーパス", "オーパス", 1, "proper", 2500),
    (["WebSocket", "websocket"], "ウェブソケット", "ウェブソケット", 4, "noun", 2500),
    (["SSE", "sse"], "エスエスイー", "エスエスイー", 4, "noun", 2600),
    (["SIMD", "simd"], "シムド", "シムド", 1, "noun", 2600),
    (["AVX2", "avx2"], "エーブイエックスツー", "エーブイエックスツー", 7, "noun", 2600),
    (["Bot", "BOT", "bot"], "ボット", "ボット", 1, "noun", 2600),
    (["VC", "vc"], "ブイシー", "ブイシー", 3, "noun", 2600),
    (["DM", "dm"], "ディーエム", "ディーエム", 3, "noun", 2600),
    (["Ping", "PING", "ping"], "ピング", "ピング", 1, "noun", 2600),
    (["FPS", "fps"], "エフピーエス", "エフピーエス", 4, "noun", 2600),
    (["RPG", "rpg"], "アールピージー", "アールピージー", 5, "noun", 2600),
    (["MMO", "mmo"], "エムエムオー", "エムエムオー", 4, "noun", 2600),
    (["DLC", "dlc"], "ディーエルシー", "ディーエルシー", 5, "noun", 2600),
    (["NPC", "npc"], "エヌピーシー", "エヌピーシー", 4, "noun", 2600),
    (["AFK", "afk"], "エーエフケー", "エーエフケー", 4, "noun", 2600),
    (["GG", "gg"], "ジージー", "ジージー", 3, "interj", 2700),
    (["Apex", "APEX", "apex"], "エーペックス", "エーペックス", 3, "proper", 2400),
    (["Valorant", "VALORANT", "valorant"], "ヴァロラント", "ヴァロラント", 3, "proper", 2400),
    (["Minecraft", "MINECRAFT", "minecraft"], "マインクラフト", "マインクラフト", 4, "proper", 2400),
    (["Fortnite", "FORTNITE", "fortnite"], "フォートナイト", "フォートナイト", 4, "proper", 2400),
    (["VTuber", "Vtuber", "vtuber"], "ブイチューバー", "ブイチューバー", 3, "noun", 2400),
    (["ずんだもん"], "ズンダモン", "ズンダモン", 3, "person", 2200),
    (["四国めたん"], "シコクメタン", "シコクメタン", 4, "person", 2200),
    (["春日部つむぎ"], "カスカベツムギ", "カスカベツムギ", 4, "person", 2200),
    (["初音ミク"], "ハツネミク", "ハツネミク", 4, "person", 2200),
    (["ホロライブ"], "ホロライブ", "ホロライブ", 3, "org", 2300),
    (["にじさんじ"], "ニジサンジ", "ニジサンジ", 3, "org", 2300),
    (["原神"], "ゲンシン", "ゲンシン", 0, "proper", 2300),
    (["ブルアカ"], "ブルアカ", "ブルアカ", 0, "proper", 2400),
    (["スタレ"], "スタレ", "スタレ", 0, "proper", 2500),
    (["マイクラ"], "マイクラ", "マイクラ", 0, "proper", 2400),
    (["モンハン"], "モンハン", "モンハン", 0, "proper", 2400),
    (["スマブラ"], "スマブラ", "スマブラ", 0, "proper", 2400),
    (["スプラ"], "スプラ", "スプラ", 1, "proper", 2500),
    (["ボカロ"], "ボカロ", "ボカロ", 0, "noun", 2500),
    (["スパチャ"], "スパチャ", "スパチャ", 0, "noun", 2500),
    (["メン限"], "メンゲン", "メンゲン", 0, "noun", 2500),
    (["推し活"], "オシカツ", "オシカツ", 0, "noun", 2500),
    (["神回"], "カミカイ", "カミカイ", 0, "noun", 2500),
    (["ガチ勢"], "ガチゼイ", "ガチゼイ", 2, "noun", 2500),
    (["エンジョイ勢"], "エンジョイゼイ", "エンジョイゼイ", 5, "noun", 2500),
    (["わこつ"], "ワコツ", "ワコツ", 0, "interj", 2600),
    (["おつかれ"], "オツカレ", "オツカレ", 0, "interj", 2600),
    (["リポスト"], "リポスト", "リポスト", 2, "sahen", 2500),
    (["タイムライン"], "タイムライン", "タイムライン", 4, "noun", 2500),
    (["プロンプト"], "プロンプト", "プロンプト", 2, "noun", 2400),
    (["ハルシネーション"], "ハルシネーション", "ハルシネーション", 5, "noun", 2400),
    (["サブエージェント"], "サブエージェント", "サブエージェント", 3, "noun", 2400),
    (["ファインチューニング"], "ファインチューニング", "ファインチューニング", 5, "sahen", 2400),
    (["量子化"], "リョウシカ", "リョーシカ", 0, "sahen", 2500),
    (["ベンチマーク"], "ベンチマーク", "ベンチマーク", 4, "noun", 2500),
    (["プルリク"], "プルリク", "プルリク", 0, "noun", 2500),
    (["リファクタ"], "リファクタ", "リファクタ", 2, "sahen", 2500),
    (["リファクタリング"], "リファクタリング", "リファクタリング", 4, "sahen", 2500),
    (["レイテンシ"], "レイテンシ", "レイテンシ", 2, "noun", 2400),
    (["スループット"], "スループット", "スループット", 4, "noun", 2400),
    (["ストリーミング"], "ストリーミング", "ストリーミング", 4, "noun", 2400),
    (["マルチスレッド"], "マルチスレッド", "マルチスレッド", 5, "noun", 2400),
    (["フロントエンド"], "フロントエンド", "フロントエンド", 5, "noun", 2400),
    (["バックエンド"], "バックエンド", "バックエンド", 4, "noun", 2400),
    (["フルスタック"], "フルスタック", "フルスタック", 4, "noun", 2400),
    (["サブスク"], "サブスク", "サブスク", 0, "noun", 2400),
    (["コスパ"], "コスパ", "コスパ", 0, "noun", 2400),
    (["タイパ"], "タイパ", "タイパ", 0, "noun", 2400),
    (["ワンチャン"], "ワンチャン", "ワンチャン", 0, "noun", 2500),
    (["リモートワーク"], "リモートワーク", "リモートワーク", 5, "noun", 2400),
    (["メタバース"], "メタバース", "メタバース", 3, "noun", 2400),
    (["グラボ"], "グラボ", "グラボ", 0, "noun", 2400),
    (["マザボ"], "マザボ", "マザボ", 0, "noun", 2400),
    (["スマホ"], "スマホ", "スマホ", 0, "noun", 2400),
    (["ヘッドセット"], "ヘッドセット", "ヘッドセット", 4, "noun", 2400),
    (["複垢"], "フクアカ", "フクアカ", 0, "noun", 2500),
    (["本垢"], "ホンアカ", "ホンアカ", 0, "noun", 2500),
    (["裏垢"], "ウラアカ", "ウラアカ", 0, "noun", 2500),
    # --- 2025-2026 追加分 (v3) ---
    # AI / LLM / Agent
    (["Antigravity", "ANTIGRAVITY", "antigravity"], "アンティグラビティ", "アンティグラビティ", 5, "proper", 2400),
    (["Cursor", "CURSOR", "cursor"], "カーソル", "カーソル", 1, "proper", 2400),
    (["Codex", "CODEX", "codex"], "コーデックス", "コーデックス", 3, "proper", 2400),
    (["Grok", "GROK", "grok"], "グロック", "グロック", 2, "proper", 2400),
    (["xAI", "XAI"], "エックスエーアイ", "エックスエーアイ", 5, "org", 2400),
    (["Perplexity", "perplexity"], "パープレキシティ", "パープレキシティ", 4, "proper", 2400),
    (["Llama", "LLAMA", "llama"], "ラマ", "ラマ", 1, "proper", 2500),
    (["Qwen", "QWEN", "qwen"], "クウェン", "クウェン", 1, "proper", 2400),
    (["Mistral", "mistral"], "ミストラル", "ミストラル", 3, "proper", 2400),
    (["Sora", "sora"], "ソラ", "ソラ", 1, "proper", 2600),
    (["Midjourney", "midjourney"], "ミッドジャーニー", "ミッドジャーニー", 4, "proper", 2400),
    (["Ollama", "ollama"], "オラマ", "オラマ", 2, "proper", 2400),
    (["vLLM", "VLLM", "vllm"], "ブイエルエルエム", "ブイエルエルエム", 5, "proper", 2400),
    (["GGUF", "gguf"], "ジージーユーエフ", "ジージーユーエフ", 5, "noun", 2400),
    (["RAG", "rag"], "ラグ", "ラグ", 1, "noun", 2600),
    (["LoRA", "lora"], "ローラ", "ローラ", 1, "noun", 2500),
    (["HuggingFace", "Hugging Face", "huggingface"], "ハギングフェイス", "ハギングフェイス", 4, "org", 2400),
    (["PyTorch", "pytorch"], "パイトーチ", "パイトーチ", 3, "proper", 2400),
    (["TensorFlow", "tensorflow"], "テンソルフロー", "テンソルフロー", 4, "proper", 2400),
    (["CUDA", "cuda"], "クーダ", "クーダ", 1, "proper", 2500),
    (["DirectML", "directml"], "ダイレクトエムエル", "ダイレクトエムエル", 5, "proper", 2400),
    (["エージェント"], "エージェント", "エージェント", 1, "noun", 2400),
    (["ワークフロー"], "ワークフロー", "ワークフロー", 4, "noun", 2400),
    (["コンテキスト"], "コンテキスト", "コンテキスト", 3, "noun", 2400),
    (["トークン"], "トークン", "トークン", 1, "noun", 2400),
    (["スキル"], "スキル", "スキル", 2, "noun", 2500),
    (["プラグイン"], "プラグイン", "プラグイン", 3, "noun", 2400),
    # Cloud / Modern Dev
    (["Cloudflare", "cloudflare"], "クラウドフレア", "クラウドフレア", 4, "org", 2400),
    (["Wrangler", "wrangler"], "ラングラー", "ラングラー", 1, "proper", 2400),
    (["Vercel", "vercel"], "バーセル", "バーセル", 1, "org", 2400),
    (["Supabase", "supabase"], "スパベース", "スパベース", 3, "org", 2400),
    (["Firebase", "firebase"], "ファイアーベース", "ファイアーベース", 4, "proper", 2400),
    (["Deno", "DENO", "deno"], "ディーノ", "ディーノ", 1, "proper", 2400),
    (["Bun", "bun"], "バン", "バン", 1, "proper", 2700),
    (["Vite", "vite"], "ヴィート", "ヴィート", 1, "proper", 2400),
    (["Svelte", "svelte"], "スベルト", "スベルト", 2, "proper", 2400),
    (["Tailwind", "tailwind"], "テイルウィンド", "テイルウィンド", 3, "proper", 2400),
    (["Playwright", "playwright"], "プレイライト", "プレイライト", 3, "proper", 2400),
    (["Kubernetes", "kubernetes", "K8s", "k8s"], "クーバネティス", "クーバネティス", 4, "proper", 2400),
    (["PostgreSQL", "postgresql", "Postgres"], "ポストグレス", "ポストグレス", 3, "proper", 2400),
    (["SQLite", "sqlite"], "エスキューライト", "エスキューライト", 5, "proper", 2400),
    (["Redis", "redis"], "レディス", "レディス", 1, "proper", 2400),
    (["GraphQL", "graphql"], "グラフキューエル", "グラフキューエル", 5, "proper", 2400),
    (["OAuth", "oauth"], "オーオース", "オーオース", 3, "noun", 2500),
    (["JWT", "jwt"], "ジェイダブリューティー", "ジェイダブリューティー", 7, "noun", 2500),
    (["SSH", "ssh"], "エスエスエイチ", "エスエスエイチ", 5, "noun", 2500),
    (["DNS", "dns"], "ディーエヌエス", "ディーエヌエス", 4, "noun", 2500),
    (["VPN", "vpn"], "ブイピーエヌ", "ブイピーエヌ", 4, "noun", 2500),
    (["Tailscale", "tailscale"], "テールスケール", "テールスケール", 4, "proper", 2400),
    (["WebGPU", "webgpu"], "ウェブジーピーユー", "ウェブジーピーユー", 5, "noun", 2400),
    (["WebAssembly", "webassembly", "Wasm", "wasm"], "ワズム", "ワズム", 1, "proper", 2400),
    (["Cargo", "cargo"], "カーゴ", "カーゴ", 1, "proper", 2500),
    (["npm", "NPM"], "エヌピーエム", "エヌピーエム", 4, "proper", 2500),
    (["pnpm", "PNPM"], "ピーエヌピーエム", "ピーエヌピーエム", 5, "proper", 2500),
    (["uv"], "ユーブイ", "ユーブイ", 3, "proper", 2700),
    (["WSL", "wsl"], "ダブリューエスエル", "ダブリューエスエル", 6, "proper", 2500),
    (["PowerShell", "powershell"], "パワーシェル", "パワーシェル", 3, "proper", 2400),
    (["Markdown", "markdown"], "マークダウン", "マークダウン", 3, "noun", 2400),
    (["UTF-8", "utf-8"], "ユーティーエフエイト", "ユーティーエフエイト", 7, "noun", 2400),
    (["Base64", "base64"], "ベースロクジュウヨン", "ベースロクジュウヨン", 5, "noun", 2400),
    (["GitLab", "gitlab"], "ギットラボ", "ギットラボ", 3, "org", 2400),
    (["Linear", "linear"], "リニア", "リニア", 1, "proper", 2500),
    (["Figma", "figma"], "フィグマ", "フィグマ", 1, "proper", 2400),
    (["Canva", "canva"], "キャンバ", "キャンバ", 1, "proper", 2400),
    (["Obsidian", "obsidian"], "オブシディアン", "オブシディアン", 4, "proper", 2400),
    # Gaming / Streaming / SNS / Everyday
    (["Switch2", "Switch 2", "switch2"], "スイッチツー", "スイッチツー", 4, "proper", 2300),
    (["PS5", "ps5"], "ピーエスファイブ", "ピーエスファイブ", 4, "proper", 2400),
    (["Xbox", "xbox"], "エックスボックス", "エックスボックス", 4, "proper", 2400),
    (["Bluesky", "bluesky"], "ブルースカイ", "ブルースカイ", 3, "proper", 2400),
    (["Threads", "threads"], "スレッズ", "スレッズ", 1, "proper", 2500),
    (["YouTuber", "Youtuber", "youtuber"], "ユーチューバー", "ユーチューバー", 3, "noun", 2400),
    (["VRChat", "vrchat", "VRC", "vrc"], "ブイアールチャット", "ブイアールチャット", 5, "proper", 2400),
    (["OBS", "obs"], "オービーエス", "オービーエス", 4, "proper", 2400),
    (["FFmpeg", "ffmpeg"], "エフエフエムペグ", "エフエフエムペグ", 5, "proper", 2400),
    (["VRM", "vrm"], "ブイアールエム", "ブイアールエム", 4, "noun", 2500),
    (["VVM", "vvm"], "ブイブイエム", "ブイブイエム", 4, "noun", 2500),
    (["Live2D", "live2d"], "ライブツーディー", "ライブツーディー", 5, "proper", 2400),
    (["Unity", "unity"], "ユニティ", "ユニティ", 1, "proper", 2400),
    (["Unreal", "unreal"], "アンリアル", "アンリアル", 3, "proper", 2500),
    (["Blender", "blender"], "ブレンダー", "ブレンダー", 2, "proper", 2400),
    (["ゼンゼロ"], "ゼンゼロ", "ゼンゼロ", 0, "proper", 2300),
    (["鳴潮"], "メイチョウ", "メーチョー", 0, "proper", 2300),
    (["パルワールド"], "パルワールド", "パルワールド", 3, "proper", 2300),
    (["エルデンリング"], "エルデンリング", "エルデンリング", 4, "proper", 2300),
    (["スト6", "スト６"], "ストロク", "ストロク", 0, "proper", 2300),
    (["ポケポケ"], "ポケポケ", "ポケポケ", 0, "proper", 2300),
    (["ウマ娘"], "ウマムスメ", "ウマムスメ", 2, "proper", 2300),
    (["プロセカ"], "プロセカ", "プロセカ", 0, "proper", 2300),
    (["ニコニコ"], "ニコニコ", "ニコニコ", 1, "proper", 2500),
    (["ツイキャス"], "ツイキャス", "ツイキャス", 0, "proper", 2400),
    (["切り抜き"], "キリヌキ", "キリヌキ", 0, "noun", 2400),
    (["配信者"], "ハイシンシャ", "ハイシンシャ", 3, "noun", 2400),
    (["初見さん"], "ショケンサン", "ショケンサン", 0, "noun", 2400),
    (["アーカイブ"], "アーカイブ", "アーカイブ", 3, "noun", 2400),
    (["サムネ"], "サムネ", "サムネ", 0, "noun", 2400),
    (["コラボ"], "コラボ", "コラボ", 1, "sahen", 2400),
    (["バズる"], "バズル", "バズル", 2, "noun", 2500),
    (["ネタバレ"], "ネタバレ", "ネタバレ", 0, "noun", 2400),
    (["エモい"], "エモイ", "エモイ", 2, "noun", 2500),
    (["リセマラ"], "リセマラ", "リセマラ", 0, "sahen", 2400),
    (["アプデ"], "アプデ", "アプデ", 0, "sahen", 2400),
    (["ナーフ"], "ナーフ", "ナーフ", 1, "sahen", 2500),
    (["バフ"], "バフ", "バフ", 1, "sahen", 2600),
    (["聞き専"], "キキセン", "キキセン", 0, "noun", 2400),
    (["スクショ"], "スクショ", "スクショ", 0, "sahen", 2400),
    (["コピペ"], "コピペ", "コピペ", 0, "sahen", 2400),
    (["キャッシュ"], "キャッシュ", "キャッシュ", 1, "noun", 2400),
    (["低遅延"], "テイチエン", "テーチエン", 3, "noun", 2300),
    (["軽量化"], "ケイリョウカ", "ケーリョーカ", 0, "sahen", 2300),
    (["高速化"], "コウソクカ", "コーソクカ", 0, "sahen", 2300),
]

POS_MAP = {
    "proper": (1348, 1348, "名詞", "固有名詞", "一般", "*"),
    "org":    (1352, 1352, "名詞", "固有名詞", "組織", "*"),
    "person": (1349, 1349, "名詞", "固有名詞", "人名", "一般"),
    "noun":   (1345, 1345, "名詞", "一般", "*", "*"),
    "sahen":  (1343, 1343, "名詞", "サ変接続", "*", "*"),
    "interj": (3, 3, "感動詞", "*", "*", "*"),
}


def load_valid_ids(path: Path) -> set[int]:
    ids = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split(" ", 1)
            if parts and parts[0].isdigit():
                ids.add(int(parts[0]))
    return ids


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage Open JTalk system dictionary v3 (NAIST-jdic + deduplicated UniDic-CSJ + modern_v2.csv)."
    )
    parser.add_argument(
        "--base-dic",
        type=Path,
        default=DEFAULT_BASE_DIC_SRC,
        help=f"Source mecab-naist-jdic directory (default: {DEFAULT_BASE_DIC_SRC})",
    )
    parser.add_argument(
        "--stage-dir",
        type=Path,
        default=DEFAULT_STAGE_DIR,
        help=f"Output staging directory (default: {DEFAULT_STAGE_DIR})",
    )
    args = parser.parse_args()
    base_dic_src: Path = args.base_dic
    stage_dir: Path = args.stage_dir

    if not base_dic_src.is_dir():
        print(f"Error: base dictionary directory not found: {base_dic_src}", file=sys.stderr)
        return 1

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    for fname in [
        "char.def", "matrix.def", "unk.def", "feature.def",
        "naist-jdic.csv", "COPYING",
    ]:
        shutil.copy2(base_dic_src / fname, stage_dir / fname)

    for src_name, dst_name in [
        ("_left-id.def", "left-id.def"),
        ("_right-id.def", "right-id.def"),
        ("_pos-id.def", "pos-id.def"),
        ("_rewrite.def", "rewrite.def"),
    ]:
        shutil.copy2(base_dic_src / src_name, stage_dir / dst_name)

    valid_left = load_valid_ids(stage_dir / "left-id.def")
    valid_right = load_valid_ids(stage_dir / "right-id.def")

    seen = set()
    modern_dedup = set()
    rows = []
    for variants, yomi, pron, accent, pos_kind, cost in MODERN_ENTRIES:
        left_id, right_id, pos1, pos2, pos3, pos4 = POS_MAP[pos_kind]
        assert left_id in valid_left, f"Invalid left_id {left_id}"
        assert right_id in valid_right, f"Invalid right_id {right_id}"
        mora = count_mora(pron)
        assert mora > 0, f"Zero mora for {pron}"
        assert 0 <= accent <= mora, f"Invalid accent {accent}/{mora} for {pron}"

        for raw_surf in variants:
            surf = to_fullwidth(raw_surf)
            if "," in surf:
                continue
            key = (surf, pos1)
            if key in seen:
                continue
            seen.add(key)
            modern_dedup.add((surf, pos1, pos2, pron))
            cols = [
                surf, str(left_id), str(right_id), str(cost),
                pos1, pos2, pos3, pos4,
                "*", "*", surf, yomi, pron, f"{accent}/{mora}", "*",
            ]
            assert len(cols) == 15
            rows.append(",".join(cols))

    modern_csv = stage_dir / "modern_v2.csv"
    modern_csv.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")

    # Deduplicate unidic-csj.csv rows whose (surface, pos1, pos2, pron) already exist in naist-jdic.csv or modern_v2.csv
    existing_keys = set(modern_dedup)
    with (base_dic_src / "naist-jdic.csv").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split(",")
            if len(parts) >= 13:
                existing_keys.add((parts[0], parts[4], parts[5], parts[12]))

    total_csj = 0
    kept_csj = 0
    with (base_dic_src / "unidic-csj.csv").open("r", encoding="utf-8") as fin, (
        stage_dir / "unidic-csj.csv"
    ).open("w", encoding="utf-8", newline="\n") as fout:
        for line in fin:
            if not line.strip():
                continue
            total_csj += 1
            parts = line.rstrip("\r\n").split(",")
            if len(parts) >= 13 and (parts[0], parts[4], parts[5], parts[12]) in existing_keys:
                continue
            fout.write(line if line.endswith("\n") else line + "\n")
            kept_csj += 1

    print(
        f"Staged {len(rows)} modern_v2.csv entries in {stage_dir}; deduplicated unidic-csj.csv: {total_csj} -> {kept_csj} rows (dropped {total_csj - kept_csj} exact duplicates)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
