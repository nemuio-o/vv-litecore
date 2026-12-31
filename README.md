<div align="center">

# vv-litecore

**CPU 環境で圧倒的に軽く・速く・自然に話す VOICEVOX CORE 派生パッケージ**

Lightweight, low-latency, CPU-first unofficial derivative of `VOICEVOX CORE 0.17.1`

<p>
  <a href="https://github.com/nemuio-o/vv-litecore/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nemuio-o/vv-litecore/ci.yml?style=flat-square&label=CI" alt="CI Status"></a>
  <a href="https://github.com/nemuio-o/vv-litecore/releases"><img src="https://img.shields.io/github/v/release/nemuio-o/vv-litecore?style=flat-square&label=Release" alt="Latest Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey?style=flat-square" alt="Platform">
  <img src="https://img.shields.io/badge/base-VOICEVOX%20CORE%200.17.1-4bc51d?style=flat-square" alt="Base: VOICEVOX CORE 0.17.1">
</p>

<p>
  <a href="#ベンチマーク">ベンチマーク</a> ·
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#使い方">使い方</a> ·
  <a href="#最適化アーキテクチャ">最適化アーキテクチャ</a> ·
  <a href="#ライセンスクレジット">ライセンス</a>
</p>

</div>

---

> [!IMPORTANT]
> 本リポジトリは **`VOICEVOX/voicevox_core`（`0.17.1`）を CPU 環境向けに軽量化・高速化した非公式の派生版**です。VOICEVOX 公式プロジェクトとは無関係です。

## ベンチマーク

同一 PC（AMD Ryzen 9 5900HX / 16 論理コア / CPU-only / 5 回中央値）における、素の配布元 `VOICEVOX CORE 0.17.1`（標準設定・`1.11` 辞書）との実測比較です。

| 指標 | 公式 `0.17.1`（標準） | `vv-litecore` | 改善幅 |
| :--- | :---: | :---: | :---: |
| **常駐 WS RAM** | `269.8 MB` | **`130.3 MB`** | **-51.7%** |
| **常駐 Private RAM** | `371.8 MB` | **`138.0 MB`** | **-62.9%** |
| **20 文字 TTFA / Total** | `157.7 ms` / `1674.9 ms` | **`38.1 ms`** / **`989.4 ms`** | **4.1× 高速**（RTF `0.290`） |
| **20 文字（句読点なし）TTFA / Total** | `171.0 ms` / `1679.4 ms` | **`37.8 ms`** / **`963.6 ms`** | **4.5× 高速** |
| **100 文字 TTFA / Total** | `314.5 ms` / `9101.0 ms` | **`39.2 ms`** / **`5044.4 ms`** | **8.0× 高速**（RTF `0.264`） |

> 音質・品質維持: 短文テストは SHA-256 ビット一致を確認済み。非破裂音始まりの P8 局所化も全区間推論と同一の立ち上がり RMS を維持しています。また `open_jtalk` / `voicevox_core` / `bot_stream` の全クレートでコンパイラ警告ゼロです。

## 主な特徴

- **省メモリ・低遅延（CPU-only）**
  - 選択的 CPU Arena（軽量セッション OFF / 重いボコーダ ON）
  - `SessionRole::Intonation`（`pi.bin`）・`SessionRole::Duration`（`pd.bin`）を既定 1 スレッド固定
  - CPU 既定 `mem_pattern = false`、`inter_threads = 1`、`opt-level = 3` + LTO
  - P8 先頭局所化（破裂音 `ctx=24` / 非破裂音 `ctx=192`）＋ 2 文目クエリ並列先読み（TTFA 競合ゼロ）
- **自然な発音・プロソディ**
  - Open JTalk NJD ベースの疎な読点（`、`）自動挿入 ＋ 強弱階層・句末伸長 ＋ 文末句点（`。`）の階層補正
  - 公式 `VOICEVOX/voicevox_core` `#1397`（43 モーラ追加）バックポート済み
- **現代語辞書 v3 & テキスト正規化**
  - `modern_v2.csv`（498 語）＋ 重複削除済み `unidic-csj.csv` の辞書構築スクリプト（`sys.dic` 約 103 MB）
  - Discord / チャット向け正規化（URL・メンション・絵文字・単位・日付・同形異音語・改行・箇条書き）
  - 15-tap Blackman 窓ハーフバンド FIR 2× アップサンプラー（`--sample-rate 48000`）
- **クロスプラットフォーム & 自動チューニング**
  - Windows / Linux / macOS（`x86_64` / `ARM64`）対応
  - 依存ゼロの Python 自動チューナーで実行 PC 専用の `vv-ttfa.env` を生成（Python 不在時も `bot_stream --threads 0` で自動最適化）

## クイックスタート

### GitHub Releases から使う（Rust 不要・推奨）

1. [Releases ページ](https://github.com/nemuio-o/vv-litecore/releases) からお使いの OS 向けアーカイブ（`bot_stream` ＋ `open_jtalk_dic_v3` ＋ ライセンス類同梱）をダウンロードして展開します。
2. 初回セットアップを実行します（公式 VOICEVOX ONNX Runtime と `0.vvm` の取得 → CPU 自動チューニングまで完了）。

   **Windows (PowerShell)**
   ```powershell
   .\scripts\setup.ps1
   # 既定を 48 kHz にする場合
   .\scripts\setup.ps1 -SampleRate 48000
   ```

   **Linux / macOS**
   ```bash
   ./scripts/setup.sh
   # 既定を 48 kHz にする場合
   SAMPLE_RATE=48000 ./scripts/setup.sh
   ```

3. 動作確認で WAV を生成します。
   ```bash
   ./bot_stream --text "こんにちは、テストです。" --out out.wav
   ```

> **利用規約への配慮**: VOICEVOX ONNX Runtime と `.vvm` 音声モデルは本リポジトリおよび Release アーカイブに同梱していません。`setup` 実行時に公式 `VOICEVOX/voicevox_core` Downloader（`0.17.1`）経由で直接取得します。

<details>
<summary><b>ソースからビルドする場合（Rust / CMake 環境）</b></summary>

**必要環境**
- Rust ツールチェーン（`1.96.0` 以降推奨）
- Python 3
- CMake・C/C++ コンパイラ（`open_jtalk-sys` ビルド用）

**セットアップ手順**

```powershell
# Windows: 自 PC 専用最適化 (-C target-cpu=native) + 辞書生成 + 自動チューニング
.\scripts\setup.ps1

# 既存の ORT / VVM を使う・48 kHz を既定にする
.\scripts\setup.ps1 -OrtLib C:\path\to\voicevox_onnxruntime.dll -Vvm C:\path\to\0.vvm -SampleRate 48000

# 他 PC 配布用のポータブルビルド (target-cpu=native 無効)
.\scripts\setup.ps1 -Portable -SkipTune
```

```bash
# Linux / macOS
chmod +x scripts/setup.sh scripts/build_all.sh
./scripts/setup.sh

# 既存の ORT / VVM を使う・48 kHz を既定にする
VV_ORT_LIB=/path/to/libvoicevox_onnxruntime.so VV_VVM_PATH=/path/to/0.vvm SAMPLE_RATE=48000 ./scripts/setup.sh

# 他 PC 配布用のポータブルビルド
PORTABLE=1 SKIP_TUNE=1 ./scripts/setup.sh
```

**既定のファイル配置**（環境変数・CLI 引数で任意の場所に変更可能）

```text
dl/
  product/voicevox_core/onnxruntime/lib/<OS別の voicevox_onnxruntime>
  product/voicevox_core/models/vvms/0.vvm
  open_jtalk_dic_v3/   # build_all で生成
```

</details>

## 使い方

### 単発 WAV 生成（24 kHz / 48 kHz）

```bash
# ソースビルド時は ./voicevox_core/target/release/examples/bot_stream
./bot_stream \
  --text "こんにちは、テストです。" \
  --out out.wav \
  --sample-rate 48000
```

### 常駐ストリーミングモード（Bot 向け）

```bash
./bot_stream \
  --serve-stdio \
  --style-id 3 \
  --sample-rate 48000
```

- **入力 (`stdin`)**: 1 行 = 1 発話（UTF-8）
- **出力 (`stdout`)**: `[u32le 長さ][PCM バイト列]` のフレーム列を逐次出力し、発話終了時に `0u32le` を送信

### CPU 自動チューニングの再実行

```bash
python3 tools/autotune.py --ort <ORT_PATH> --vvm <VVM_PATH> --dict-dir dl/open_jtalk_dic_v3
```

論理コア数からスレッド構成・`VV_TTFA_DECODE_THREADS`・`VV_TTFA_FORCE_STOP` を自動探索し、起動時に自動読込される `vv-ttfa.env` と全候補の実測表 `vv-ttfa-profile.json` を出力します。CLI 引数やシェル環境変数が指定されている場合は、そちらが優先されます。

## 最適化アーキテクチャ

```mermaid
flowchart LR
    A["Input Text (UTF-8)"] --> B["Normalize & Dict v3 (modern_v2 + UniDic-CSJ)"]
    B --> C["Open JTalk NJD (Sparse Auto-Comma & Prosody)"]
    C --> D["1st Sentence Query (q0)"]
    D --> E["pd / pi (1 thread, Arena OFF)"]
    E --> F["P8 Localized gfi (ctx=24 / 192)"]
    F --> G["ras Vocoder (Arena ON)"]
    G --> H["2x FIR Upsampler (optional 48 kHz)"]
    H --> I["PCM Stream (TTFA ~38 ms)"]
    D -.->|"Parallel prefetch (no mutex race)"| J["2nd Sentence Query (q1)"]
    J -.-> G
```

## 詳細リファレンス

<details>
<summary><b>CLI 引数・環境変数一覧</b></summary>

| CLI 引数 | 環境変数 | 既定動作 |
| :--- | :--- | :--- |
| `--onnxruntime <PATH>` | `VV_ORT_LIB` | `dl/product/voicevox_core/onnxruntime/lib/` から OS 別ファイル名を自動検出 |
| `--vvm <PATH>` | `VV_VVM_PATH` | `dl/product/voicevox_core/models/vvms/0.vvm` |
| `--dict-dir <PATH>` | `VV_DICT_DIR` | `dl/open_jtalk_dic_v3` → `v2` → `open_jtalk_dic_utf_8-1.11` |
| `--threads <N>` | `VV_THREADS` | `0`（論理コア数から `(cores * 3 / 4).clamp(1, 12)` で自動決定） |
| `--sample-rate <HZ>` | `VV_SAMPLE_RATE` | `24000`（`48000` で 15-tap Blackman FIR 2× アップサンプリング） |

</details>

<details>
<summary><b>チューニング環境変数（上級者向け）</b></summary>

| 環境変数 | 効果 |
| :--- | :--- |
| `VV_TTFA_NO_CPU_ARENA=1` | 全セッションの Arena を OFF にする（メモリ最小化、Total 速度はやや低下） |
| `VV_TTFA_NON_PLOSIVE_CTX=192` | 非破裂音始まりの P8 右文脈フレーム数（破裂音は `24` 固定） |
| `VV_TTFA_AUTO_COMMA=0` | 長文の疎な読点（`、`）自動挿入を無効化 |
| `VV_TTFA_P9_PRESET=balanced` | 自動ポーズ挿入を含む `balanced` プリセットを有効化 |
| `VV_OJT_ENHANCE=0` | Discord / チャット向けテキスト正規化を無効化 |

</details>

<details>
<summary><b>対応環境・ディレクトリ構成</b></summary>

**対応プラットフォーム（Release ビルド対象）**

| OS | アーキテクチャ | アーカイブ |
| :--- | :---: | :--- |
| Windows | `x86_64` | `vv-litecore-windows-x64.zip` |
| Linux | `x86_64` | `vv-litecore-linux-x64.tar.gz` |
| macOS | `ARM64` | `vv-litecore-macos-arm64.tar.gz` |

> Linux `ARM64` / macOS `x86_64` もソースビルドおよび `setup.sh` に対応しています。

**ディレクトリ構成**

```text
voicevox_core/        # カスタマイズ済み VOICEVOX CORE (examples/bot_stream.rs, dic_v2_tool.rs)
ojt-local/
  open_jtalk-rs/      # O(n) ラベル生成対応の Open JTalk Rust バインディング
  open_jtalk/         # パッチ済み Open JTalk C/C++ ソース & 辞書元データ
tools/
  build_openjtalk_dic_v2.py  # 辞書 v3 ステージング
  autotune.py                # 実行 PC 向け TTFA 自動チューナー
  export_rust_licenses.py    # 静的リンク依存クレートのライセンス全文出力
scripts/
  setup.ps1 / setup.sh       # 初回セットアップ（ビルド・DL・自動チューニング）
  build_all.ps1 / build_all.sh
```

</details>

## ライセンス・クレジット

- **本リポジトリのソースコード**: [MIT License](LICENSE)
- **上流コンポーネント・同梱ライセンス**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)（Release アーカイブには `licenses/` 配下に全ライセンス本文を同梱しています）
- **生成音声の公開について**: VOICEVOX の音声モデル（`.vvm`）を使用して生成した音声を公開する場合は、各キャラクターの利用規約を遵守し、必須のクレジット表記（`VOICEVOX:<キャラクター名>`）を行ってください。
