# vv-litecore

> [!IMPORTANT]
> 本リポジトリは **`VOICEVOX/voicevox_core`（`0.17.1`）をベースにした非公式の CPU 最適化フォーク**です。VOICEVOX 公式プロジェクトとは無関係です。

VOICEVOX CORE `0.17.1` ベースの **軽量・省メモリ・低遅延・高品質プロソディ対応** CPU 音声合成パッケージ（Windows / Linux / macOS、x86_64 / ARM64 対応）。

> OS 固有バイナリ（`.dll` / `.so` / `.dylib` / `.vvm` / `target/`）や個人環境パス・固有 CPU 命令セットは含んでいません。Windows / Linux / macOS、x86_64 / ARM64 で独立してビルドできます。

---

## 主な特徴

- **省メモリ・高速（CPU-only）**
  - 選択的 CPU Arena（軽量セッション OFF / 重いボコーダ ON）
  - `SessionRole::Intonation`（`pi.bin`）および `SessionRole::Duration`（`pd.bin`）を既定 1 スレッド固定
  - CPU 既定 `mem_pattern = false`、`inter_threads = 1`、`opt-level = 3` + LTO
  - P8 先頭局所化（破裂音 `ctx=24` / 非破裂音 `ctx=192`）＋ 2 文目クエリ並列先読み（TTFA 競合ゼロ）
  - `bot_stream --threads 0` で論理コア数から自動最適化（`(cores * 3 / 4).clamp(1, 12)`）
- **自然な発音・呼吸・現代語対応**
  - Open JTalk NJD ベースの疎な読点（`、`）自動挿入 ＋ 強弱階層・句末伸長 ＋ 文末句点（`。`）の階層補正
  - 公式 `VOICEVOX/voicevox_core` `#1397`（43 モーラ追加）バックポート済み
  - `modern_v2.csv`（498 語）＋ `unidic-csj.csv` 重複削除済みの辞書構築スクリプト（`sys.dic` 約 103 MB）
  - Discord 向け正規化（URL / メンション / 絵文字 / 単位 / 日付 / 同形異音語 / 改行・箇条書き）
  - 15-tap Blackman 窓ハーフバンド FIR 2× アップサンプラー（`--sample-rate 48000`）
- **コンパイラ警告ゼロ**（`open_jtalk`・`voicevox_core`・`bot_stream`）

---

## クイックスタート（GitHub Releases から使う場合・Rust 不要）

GitHub Releases の OS 別アーカイブ（`bot_stream`＋コンパイル済み `open_jtalk_dic_v3`＋ライセンス類同梱）を展開して `setup` を 1 回実行するだけで、**公式 VOICEVOX ONNX Runtime と `0.vvm` の取得 → CPU 自動チューニング（`vv-ttfa.env` 生成）** まで完了します。

### Windows (PowerShell)
```powershell
.\scripts\setup.ps1
# 既定を 48 kHz にしたい場合
.\scripts\setup.ps1 -SampleRate 48000
```

### Linux / macOS
```bash
./scripts/setup.sh
# 既定を 48 kHz にしたい場合
SAMPLE_RATE=48000 ./scripts/setup.sh
```

> ※ VOICEVOX ONNX Runtime と `.vvm` 音声モデルは各利用規約保護のため本リポジトリの Release には同梱せず、`setup` 実行時に公式 `VOICEVOX/voicevox_core` Downloader（`0.17.1`）経由で自動取得します。Python が入っていない環境でも、`bot_stream` 自身が論理コア数からスレッド数を自動最適化します。

---

## 必要環境（ソースからビルドする場合）

- Rust ツールチェーン（`1.96.0` 以降推奨）
- Python 3
- CMake・C/C++ コンパイラ（`open_jtalk-sys` ビルド用）
- **各 OS 用の VOICEVOX ONNX Runtime と VVM モデルファイル**
  - 公式 [VOICEVOX/voicevox_core Releases](https://github.com/VOICEVOX/voicevox_core/releases) のダウンローダー等で、利用する OS・CPU アーキテクチャ向けの以下を取得してください（ライセンス・利用規約は各配布物に従ってください）。
    - ONNX Runtime:
      - Windows: `voicevox_onnxruntime.dll`（またはバージョン付き）
      - Linux: `libvoicevox_onnxruntime.so.<ver>`
      - macOS: `libvoicevox_onnxruntime.<ver>.dylib`
    - VVM モデル: `0.vvm` など

既定では以下の配置を自動検出します（環境変数または CLI 引数で任意の場所を指定可能）：

```text
dl/
  product/voicevox_core/onnxruntime/lib/<OS別のvoicevox_onnxruntime>
  product/voicevox_core/models/vvms/0.vvm
  open_jtalk_dic_v3/   # build_all で生成される
```

---

## 初回セットアップ（ビルド ＋ 辞書作成 ＋ CPU 自動チューニング）

各 PC の CPU（コア数・SIMD 命令セット）に合わせて、**TTFA 最短（目標 `<= 40 ms`）の設定を自動計測して `vv-ttfa.env` に保存**できます。`bot_stream` は起動時に `vv-ttfa.env` を自動で読み込みます。

### Windows (PowerShell)
```powershell
# 推奨: その PC 専用最適化（-C target-cpu=native）＋ 辞書生成 ＋ CPU 自動チューニング
.\scripts\setup.ps1

# 48 kHz を既定にしたい / 別場所の ORT・VVM を指定したい場合
.\scripts\setup.ps1 -OrtLib C:\path\to\voicevox_onnxruntime.dll -Vvm C:\path\to\0.vvm -SampleRate 48000

# 他 PC へ配布するバイナリを作る場合（target-cpu=native 無効）
.\scripts\setup.ps1 -Portable -SkipTune
```

### Linux / macOS
```bash
chmod +x scripts/setup.sh scripts/build_all.sh
./scripts/setup.sh

# 別場所の ORT・VVM や 48 kHz を指定する場合
VV_ORT_LIB=/path/to/libvoicevox_onnxruntime.so VV_VVM_PATH=/path/to/0.vvm SAMPLE_RATE=48000 ./scripts/setup.sh

# 他 PC 配布用ビルド
PORTABLE=1 SKIP_TUNE=1 ./scripts/setup.sh
```

### CPU 自動チューニングだけやり直す
```bash
python3 tools/autotune.py --ort <ORT_PATH> --vvm <VVM_PATH> --dict-dir dl/open_jtalk_dic_v3
```
- 論理コア数から候補スレッド数・`VV_TTFA_DECODE_THREADS`・`VV_TTFA_FORCE_STOP` を自動探索し、`vv-ttfa.env`（自動読込用）と `vv-ttfa-profile.json`（全候補の実測表）を出力します。
- CLI 引数やシェルの環境変数が指定されている場合は、そちらが `vv-ttfa.env` より優先されます。

---

## 使い方

### 単発 WAV 生成（24 kHz / 48 kHz）
```bash
# Windows: voicevox_core/target/release/examples/bot_stream.exe
./voicevox_core/target/release/examples/bot_stream \
  --text "こんにちは、テストです。" \
  --out out.wav \
  --sample-rate 48000
```

### 常駐ストリーミングモード（Bot 向け）
```bash
./voicevox_core/target/release/examples/bot_stream \
  --serve-stdio \
  --style-id 3 \
  --sample-rate 48000
```
- `stdin` に 1 行 = 1 発話（UTF-8）を送ると、`stdout` に `[u32le 長さ][PCM バイト列]` のフレーム列が逐次返り、発話終了時に `0u32le` が送られます。

### 主なパス指定・環境変数

| CLI 引数 | 環境変数 | 既定動作 |
|---|---|---|
| `--onnxruntime <PATH>` | `VV_ORT_LIB` | `dl/product/voicevox_core/onnxruntime/lib/` から OS 別ファイル名を自動検出 |
| `--vvm <PATH>` | `VV_VVM_PATH` | `dl/product/voicevox_core/models/vvms/0.vvm` |
| `--dict-dir <PATH>` | `VV_DICT_DIR` | `dl/open_jtalk_dic_v3` → `v2` → `open_jtalk_dic_utf_8-1.11` |
| `--threads <N>` | — | `0`（論理コア数から自動最適化） |
| `--sample-rate <HZ>` | — | `24000`（`48000` で高品質 2× FIR アップサンプリング） |

### チューニング環境変数（任意）
- `VV_TTFA_NO_CPU_ARENA=1`: 全セッション Arena OFF（メモリ最小化、Total 速度はやや低下）
- `VV_TTFA_NON_PLOSIVE_CTX=192`: 非破裂音始まりの P8 右文脈フレーム数
- `VV_TTFA_AUTO_COMMA=0`: 長文の疎な読点（`、`）自動挿入を無効化
- `VV_TTFA_P9_PRESET=balanced`: 自動ポーズ挿入を含む balanced プリセット
- `VV_OJT_ENHANCE=0`: Discord 向けテキスト正規化を無効化

---

## ディレクトリ構成

- `voicevox_core/` : カスタマイズ済み VOICEVOX CORE ソース（`examples/bot_stream.rs`, `examples/dic_v2_tool.rs`）
- `ojt-local/open_jtalk-rs/` : O(n) ラベル生成対応の Open JTalk Rust バインディング
- `ojt-local/open_jtalk/` : パッチ済み Open JTalk C/C++ ソースおよび辞書ビルド元データ（`src/mecab-naist-jdic/`）
- `tools/build_openjtalk_dic_v2.py` : 辞書 v3 ステージング（相対パス / `--base-dic` / `--stage-dir` 対応）
- `scripts/build_all.sh` / `scripts/build_all.ps1` : OS 別ビルドスクリプト
- `scripts/setup.sh` / `scripts/setup.ps1` : 初回セットアップ（ビルド＋辞書＋CPU 自動チューニング）
- `tools/autotune.py` : 実行 PC 向け TTFA 自動チューニングスクリプト

---

## 参考ベンチマーク（AMD Ryzen 9 5900HX, CPU-only, 16 論理コア）

素の配布元 `VOICEVOX CORE 0.17.1`（標準設定・`1.11` 辞書）との同一 PC 比較（5 回中央値）：

- 常駐 WS RAM: **`269.8 MB → 130.3 MB`（-51.7%）** / Private RAM: **`371.8 MB → 138.0 MB`（-62.9%）**
- `len20` TTFA / Total: **`157.7 / 1674.9 ms → 38.1 / 989.4 ms`（RTF `0.290`）**
- `len20_no_punc` TTFA / Total: **`171.0 / 1679.4 ms → 37.8 / 963.6 ms`**
- `len100` TTFA / Total: **`314.5 / 9101.0 ms → 39.2 / 5044.4 ms`**

---

## ライセンス・クレジット

- 本リポジトリのソースコード: [MIT License](LICENSE)
- 同梱する上流コンポーネントおよび音声モデルに関する注意事項: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **生成音声の公開について**: VOICEVOX の音声モデル（`.vvm`）を使用して生成した音声を公開する場合は、各キャラクターの利用規約を遵守し、必須のクレジット表記（`VOICEVOX:<キャラクター名>`）を行ってください。
