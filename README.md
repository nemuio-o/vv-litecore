<div align="center">

# vv-litecore

**CPU・GPU（CUDA / DirectML）・ハイブリッド対応。軽く・速く・自然に話す VOICEVOX CORE 派生パッケージ**

Lightweight, low-latency, CPU / GPU (CUDA / DirectML) & multi-environment unofficial derivative of `VOICEVOX CORE 0.17.1`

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
> 本リポジトリは **`VOICEVOX/voicevox_core`（`0.17.1`）を軽量化・高速化した非公式の派生版**です（CPU / GPU / ハイブリッド・マルチ環境対応）。VOICEVOX 公式プロジェクトとは無関係です。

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
- **GPU 最適化 & CPU+GPU 同時併用（v0.2）**
  - **CUDA**: TF32 / ConvBias 融合 / **NHWC（Tensor Core）** / **Conv1D NC1D** / **ConvMaxWorkspace** / `GraphOptimizationLevel::All` / `mem_pattern=false` / `SameAsRequested` VRAM 拡張戦略 / 上限指定（`VV_GPU_MEM_LIMIT_MB`） / デバイス選択（`VV_GPU_DEVICE_ID`）
  - **GPU 適応チャンクサイズ & 1 スレッド化**: GPU モード時は初回チャンク長（TTFA）を維持したまま 2 番目以降のチャンクを拡大（既定 `1.2 s` / `48` モーラ）してカーネル起動・PCIe 転送を削減。GPU セッションのホスト側 CPU スレッドも `1` に抑え、CPU ワーカーとの競合を防止
  - **DirectML**: 既定で `PerformancePreference::HighPerformance` を選択し、dGPU + iGPU 搭載ノート PC でも外部 GPU を自動利用
  - **Hybrid 分離配置**: 小さな `pd.bin` / `pi.bin` は常に CPU 1 スレッド固定（PCIe 転送遅延を回避）。`gfi.bin` も既定は CPU（`--profile hybrid` / `VV_GPU_GFI=0`）、重負荷時は `--profile gpu` / `VV_GPU_GFI=1` で GPU へオフロード可能
  - **Dual CPU+GPU 同時実行（`--device dual` / `--profile dual`）**: GPU エンジンと CPU エンジンを同時保持（Open JTalk 辞書 103 MB は `Arc` 共有で重複メモリゼロ）。長文では **1 文目を GPU で配信しながら 2 文目を CPU で同時レンダリング**、`--stdin-dir` バッチでは **GPU + CPU の 2 ワーカーで別々の WAV を並列生成**、JSON リクエストでは発話ごとの `"device": "cpu" | "gpu" | "auto"` ルーティングが可能

| 実行モード | `--device` / `--profile` | 仕組み・使いどころ |
| :--- | :--- | :--- |
| **CPU** | `cpu` / `balanced`・`low-ram`・`max-speed` | GPU 不要・最小メモリ。省電力サーバー / ノート PC 向け |
| **Hybrid** | `gpu` / `hybrid` | `pd`・`pi`・`gfi` を CPU、重いボコーダ（`ras`）だけ GPU |
| **Full GPU** | `gpu` / `gpu` | `gfi` と `ras` を GPU へオフロード（高スループット向け） |
| **Dual (CPU+GPU)** | `dual` / `dual` | **GPU エンジンと CPU エンジンを同時並列稼働**（長文 2 文同時・バッチ 2 並列・発話単位振り分け） |
- **初回セットアップ GPU 実機キャリブレーション（v0.2.1）**
  - `CUDA Graph`・`ORT I/O Binding`・`TensorRT + FP16`（ディスクキャッシュ `dl/_trt_cache` 付き）・動的チャンクサイズ（`0.6s/24m`・`1.2s/48m`・`2.0s/64m`）を**初回セットアップ時に実機 GPU で計測**し、音声長サニティ検証（`±15%`）に合格して実際に速かった設定のみ `vv-ttfa.env` へ保存。2 回目以降の起動は即座に完了します。
  - 例: `.\scripts\setup.ps1 -Device cuda -TryTrt`（Windows） / `DEVICE=cuda TRY_TRT=1 ./scripts/setup.sh`（Linux）
  - 簡易チューニングだけにしたい場合は `-FastTune` / `FAST_TUNE=1` を指定してください。
- **マルチ環境最適化 & 自動チューニング（v0.2）**
  - 実行プロファイル（`auto` / `low-ram` / `balanced` / `max-speed` / `hybrid` / `gpu`）
  - **Linux コンテナ対応**: cgroup v1 / v2 の CPU クォータ（`cpu.max` / `cfs_quota_us`）を自動検出してスレッド数を適正クランプ
  - 複数 VVM モデル同時ロード（`--vvm 0.vvm --vvm 1.vvm`、または `VV_VVM_PATH` カンマ区切り）
  - `--serve-stdio` の発話単位 JSON リクエスト対応（話者 ID・速度・音高・抑揚・音量を動的に切替可能、平文行とも後方互換）
  - Windows / Linux / macOS（`x86_64` / `ARM64`）対応・依存ゼロの自動チューナーで CPU / Hybrid / GPU を実測比較して `vv-ttfa.env` を生成

## クイックスタート

### GitHub Releases から使う（Rust 不要・推奨）

1. [Releases ページ](https://github.com/nemuio-o/vv-litecore/releases) からお使いの OS 向けアーカイブ（`bot_stream` ＋ `open_jtalk_dic_v3` ＋ ライセンス類同梱）をダウンロードして展開します。
2. 初回セットアップを実行します（公式 VOICEVOX ONNX Runtime と `0.vvm` の取得 → CPU 自動チューニングまで完了）。

   **Windows (PowerShell)**
   ```powershell
   # CPU（既定）
   .\scripts\setup.ps1
   # GPU（CUDA / DirectML / 自動判定）
   .\scripts\setup.ps1 -Device cuda
   .\scripts\setup.ps1 -Device directml
   .\scripts\setup.ps1 -Device auto -Profile hybrid
   # 既定を 48 kHz にする場合
   .\scripts\setup.ps1 -SampleRate 48000
   ```

   **Linux / macOS**
   ```bash
   # CPU（既定）
   ./scripts/setup.sh
   # Linux NVIDIA GPU（CUDA / 自動判定）
   DEVICE=cuda ./scripts/setup.sh
   DEVICE=auto PROFILE=hybrid ./scripts/setup.sh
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

- **入力 (`stdin`)**: 1 行 = 1 発話（UTF-8 平文、または JSON）
  - 平文例: `こんにちは、テストです。`
  - JSON 例（発話単位の話者・プロソディ・デバイス制御）: `{"text":"こんにちは！","style_id":3,"speed":1.1,"pitch":0.02,"intonation":1.1,"volume":1.0,"device":"auto"}`（`device` は Dual モード時に `cpu` / `gpu` / `auto` で振り分け可）
- **出力 (`stdout`)**: `[u32le 長さ][PCM バイト列]` のフレーム列を逐次出力し、発話終了時に `0u32le` を送信
- **複数 VVM の同時ロード**: `--vvm dl/.../0.vvm --vvm dl/.../1.vvm`（環境変数 `VV_VVM_PATH` ではカンマ区切り）
- **デバイス一覧確認**: `./bot_stream --list-devices`（`{"cpu":true,"cuda":...,"dml":...}` を JSON 出力）

### 複数発話の同時並列ストリーミング（`--serve-mux`）

※ 既存の直列 `--serve-stdio` はプロトコル・挙動とも変更していません。複数の読み上げを同時にさばきたい場合は `--serve-mux` を使ってください。

```bash
# GPU + CPU 並列（Dual）
./bot_stream --serve-mux --device dual --workers 2 --sample-rate 48000

# CPU のみ並列（スレッド数をワーカー間で自動分割してコア競合を回避）
./bot_stream --serve-mux --workers 2
```

- **入力 (`stdin`)**: 1 行 = 1 リクエスト（JSON または平文）
  - JSON 例: `{"id":1,"text":"こんにちは！","style_id":3,"device":"auto","priority":0}`（`device`: `cpu` / `gpu` / `auto`、`priority`: 大きいほど優先）
  - **リアルタイム中断（barge-in）**: `{"cancel":1}` を送ると待機中・実行中の該当 ID を即座にキャンセルし、`[id][0]` を返してワーカーを解放（キュー満杯時でもブロックされません）
- **出力 (`stdout`)**: `[u32le id][u32le 長さ][PCM バイト列]` のフレーム列を逐次返却し、各発話の終了時に `[u32le id][0u32le]` を送信（ワーカーごとの再利用バッファによる単一 `write_all` 書き出し）
- **スケジューリング**: 既定で **優先度（`priority`）→ 短文優先（SJF）** のため、長文の後ろに短い返答や緊急通知が詰まりません（FIFO にしたい場合は `--no-sjf`）。ワーカー間で Open JTalk 辞書は `Arc` 共有され、起動時に全ワーカーを並列ウォームアップします。
- **複数 GPU ワーカー & バックプレッシャー**: `--gpu-workers 2 --workers 4` で複数 GPU ストリーム + CPU ワーカーを同時運用でき、`--max-queue 64` でリクエスト洪水時の OOM を防ぎます。
- **CPU プール競合ゼロ**: 複数 CPU ワーカー実行時は入れ子先読みスレッドを自動抑止し、コアあたりの実効スループットを最大化します。
- バッチ生成（`--stdin-dir`）でも `--workers 2` 以上を指定すると複数 WAV を並列生成します。

### 自動チューニングの再実行（CPU / GPU / ハイブリッド）

```bash
python3 tools/autotune.py --ort <ORT_PATH> --vvm <VVM_PATH> --dict-dir dl/open_jtalk_dic_v3 --device auto --profile auto
```

論理コア数と利用可能デバイスを自動検出し、低コア環境（`<= 4` コア）・デスクトップ・GPU 環境それぞれに合わせて最適な構成（CPU / Hybrid / GPU・スレッド数・`VV_TTFA_DECODE_THREADS`・`VV_TTFA_FORCE_STOP`・`VV_TTFA_NO_CPU_ARENA`）を実測探索します。結果は起動時に自動読込される `vv-ttfa.env` と全候補の実測表 `vv-ttfa-profile.json` に保存されます。CLI 引数やシェル環境変数が指定されている場合は、そちらが優先されます。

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
| `--vvm <PATH>`（複数回可） | `VV_VVM_PATH`（カンマ区切り可） | `dl/product/voicevox_core/models/vvms/0.vvm` |
| `--dict-dir <PATH>` | `VV_DICT_DIR` | `dl/open_jtalk_dic_v3` → `v2` → `open_jtalk_dic_utf_8-1.11` |
| `--device <MODE>` | `VV_DEVICE` | `cpu`（`auto` / `cpu` / `gpu` / `dual`） |
| `--gpu-backend <BACKEND>` | `VV_GPU_BACKEND` | `auto`（`auto` / `cuda` / `dml`） |
| `--gpu-device-id <ID>` | `VV_GPU_DEVICE_ID` | `0`（DirectML 未指定時は `HighPerformance` GPU 自動選択） |
| `--profile <NAME>` | `VV_PROFILE` | `auto`（`auto` / `low-ram` / `balanced` / `max-speed` / `hybrid` / `gpu` / `dual`） |
| `--serve-mux` | — | 複数発話の同時並列ストリーミング（`[id][len][PCM]`、直列 `--serve-stdio` は不変） |
| `--workers <N>` | `VV_WORKERS` | `0`（直列は `1`、`--serve-mux` / `dual` は自動 `2`、上限 `8`） |
| `--gpu-workers <N>` | `VV_GPU_WORKERS` | `0`（GPU 利用可能時に `1`、上限 `4`） |
| `--max-queue <N>` | `VV_MAX_QUEUE` | `64`（`--serve-mux` キュー上限・バックプレッシャー制御） |
| `--no-sjf` | — | `--serve-mux` の短文優先（SJF）を無効化して FIFO 順にする |
| `--list-devices` | — | 利用可能な CPU / CUDA / DirectML を JSON 出力して終了 |
| `--threads <N>` | `VV_THREADS` | `0`（cgroup クォータ考慮の論理コア数から自動決定） |
| `--sample-rate <HZ>` | `VV_SAMPLE_RATE` | `24000`（`48000` で 15-tap Blackman FIR 2× アップサンプリング） |

</details>

<details>
<summary><b>チューニング・GPU 環境変数（上級者向け）</b></summary>

| 環境変数 | 効果 |
| :--- | :--- |
| `VV_GPU_GFI=1` | GPU モード時に `gfi.bin` も GPU へオフロード（既定 `0` = ハイブリッド CPU+GPU） |
| `VV_GPU_ARENA_STRATEGY` | CUDA VRAM 拡張戦略（既定 `same` / `next_pow2`） |
| `VV_GPU_MEM_LIMIT_MB` | CUDA VRAM アリーナ上限（MB、未指定で制限なし） |
| `VV_CUDA_CONV_SEARCH` | CUDA 畳み込みアルゴリズム探索（既定 `heuristic` / `exhaustive` / `default`） |
| `VV_GPU_TF32=0` | CUDA TF32 演算を無効化（既定 `1` 有効） |
| `VV_GPU_FUSE_CONV_BIAS=0` | CUDA Conv+Bias 融合を無効化（既定 `1` 有効） |
| `VV_GPU_PREFER_NHWC=0` | CUDA NHWC（Tensor Core）レイアウト優先を無効化（既定 `1` 有効） |
| `VV_GPU_CONV1D_NC1D=0` | CUDA Conv1D NC1D 最適化を無効化（既定 `1` 有効） |
| `VV_GPU_CONV_MAX_WORKSPACE=0` | CUDA cuDNN 最大ワークスペース許可を無効化（既定 `1` 有効） |
| `VV_GPU_SEGMENT_SECS` | GPU モード時の 2 番目以降チャンク長秒（既定 `1.2`） |
| `VV_GPU_UNIT_MORAS` | GPU モード時の単位モーラ数（既定 `48`） |
| `VV_GPU_IO_BINDING=1` | ORT I/O Binding を有効化（既定 `0`、Phase 4 で実測判定） |
| `VV_GPU_CUDA_GRAPH=1` | CUDA Graph を有効化（既定 `0`、Phase 4 で動的長安定性を実測判定） |
| `VV_GPU_TRT=1` | TensorRT Execution Provider を有効化（失敗時は自動 CUDA フォールバック） |
| `VV_GPU_FP16=0` | TensorRT 有効時の FP16 を無効化（既定 `1` 有効、LayerNorm は FP32 フォールバック） |
| `VV_GPU_TRT_CACHE_DIR` | TensorRT エンジン・タイミングキャッシュ保存先（既定 `dl/_trt_cache`） |
| `VV_TTFA_NO_CPU_ARENA=1` | 全セッションの CPU Arena を OFF（メモリ最小化、Total 速度はやや低下） |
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
