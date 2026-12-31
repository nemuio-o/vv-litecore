# Third-Party Licenses & Attribution

This repository contains modified source code and dictionary source data derived from the following upstream projects. All bundled source and dictionary components use permissive licenses (MIT or BSD 3-Clause). Please retain all copyright notices and disclaimers when redistributing source or binaries.

## Upstream Components Included

| Component | Path | License | Copyright Holder |
|---|---|---|---|
| **VOICEVOX/voicevox_core** (`0.17.1` + `#1397` backport) | `voicevox_core/` | MIT License | Copyright (c) 2021 Hiroshiba Kazuyuki |
| **VOICEVOX/open_jtalk-rs** | `ojt-local/open_jtalk-rs/` | BSD 3-Clause License | Copyright (c) 2022, qwerty2501 |
| **Open JTalk** (`1.11` base) | `ojt-local/open_jtalk/` | BSD 3-Clause License | Copyright (c) 2008-2016 Nagoya Institute of Technology |
| **MeCab** (embedded in Open JTalk) | `ojt-local/open_jtalk/src/mecab/` | BSD 3-Clause License | Copyright (c) 2001-2008 Taku Kudo; Copyright (c) 2004-2008 NTT |
| **mecab-naist-jdic** | `ojt-local/open_jtalk/src/mecab-naist-jdic/naist-jdic.csv` | BSD 3-Clause License | Copyright (c) 2009 Nara Institute of Science and Technology (NAIST) |
| **UniDic-CSJ** | `ojt-local/open_jtalk/src/mecab-naist-jdic/unidic-csj.csv` | BSD 3-Clause License | Copyright (c) 2011-2017 The UniDic Consortium |

Full upstream license texts are preserved in:
- `voicevox_core/LICENSE`
- `ojt-local/open_jtalk-rs/LICENCE`
- `ojt-local/open_jtalk/src/COPYING`
- `ojt-local/open_jtalk/src/mecab/COPYING`
- `ojt-local/open_jtalk/src/mecab-naist-jdic/COPYING`

Prebuilt GitHub Release archives also bundle `LICENSE`, `THIRD_PARTY_LICENSES.md`, and `licenses/` (`COPYING-openjtalk-naist-unidic`, `COPYING-mecab`, `LICENCE-open_jtalk-rs`, `THIRD_PARTY_RUST_LICENSES.txt`) to comply with BSD 3-Clause / Apache-2.0 / MIT binary redistribution terms.

## Not Bundled (Downloaded Separately via Official Downloader)

The following runtime binaries and voice models are intentionally **excluded** from this repository and its Release archives. When running `scripts/setup.ps1` or `scripts/setup.sh`, they are fetched directly from the official `VOICEVOX/voicevox_core` release:

- **VOICEVOX Voice Models (`.vvm`)**: Subject to each character's and VOICEVOX's terms of use (see the README downloaded with the models).
- **VOICEVOX ONNX Runtime (`voicevox_onnxruntime.dll` / `.so` / `.dylib`)**: Subject to the VOICEVOX ONNX Runtime terms of use.
