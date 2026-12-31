# Third-Party Licenses & Attribution

This repository contains modified source code and dictionary source data derived from the following upstream projects. Please follow each project's license and terms of use.

## Upstream Components Included as Source

| Component | Path | License | Notes |
|---|---|---|---|
| **VOICEVOX/voicevox_core** (`0.17.1` + `#1397` backport) | `voicevox_core/` | MIT License | Modified for lower CPU RAM/latency, prosody, and streaming |
| **VOICEVOX/open_jtalk-rs** | `ojt-local/open_jtalk-rs/` | MIT License | Added zero-alloc NJD node iterator & lifetime fix |
| **Open JTalk** (`1.11` base) | `ojt-local/open_jtalk/` | Modified BSD License (Nagoya Institute of Technology) | O(n) label generation & local build integration |
| **mecab-naist-jdic** | `ojt-local/open_jtalk/src/mecab-naist-jdic/naist-jdic.csv` | BSD License | Base Japanese morphological dictionary |
| **UniDic-CSJ** | `ojt-local/open_jtalk/src/mecab-naist-jdic/unidic-csj.csv` | BSD License / UniDic license (see `COPYING`) | Spoken Japanese dictionary entries (deduplicated at build time) |

See also the upstream license files located inside `voicevox_core/` and `ojt-local/open_jtalk/src/mecab-naist-jdic/COPYING`.

## Not Bundled (Download Separately)

The following runtime binaries and models are intentionally **excluded** from this repository:

- **VOICEVOX Voice Models (`.vvm`)**: Subject to each character's and VOICEVOX's terms of use.
- **VOICEVOX ONNX Runtime (`voicevox_onnxruntime.dll` / `.so` / `.dylib`)**: Download the OS/architecture-matching binary from official [VOICEVOX/voicevox_core Releases](https://github.com/VOICEVOX/voicevox_core/releases).
