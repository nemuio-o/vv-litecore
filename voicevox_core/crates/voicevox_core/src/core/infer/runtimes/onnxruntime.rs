// TODO: `VoiceModelFile`のように、次のような設計にする。
//
// ```
// pub(crate) mod blocking {
//     pub struct Onnxruntime(Inner<SingleTasked>);
//     // …
// }
// pub(crate) mod nonblocking {
//     pub struct Onnxruntime(Inner<BlockingThreadPool>);
//     // …
// }
// ```

use std::{
    ffi::CStr,
    fmt::{Debug, Display},
    mem,
    sync::{Arc, LazyLock},
    vec,
};

use anyhow::{Context as _, anyhow, bail, ensure};
use duplicate::duplicate_item;
use ndarray::{Array, Dimension};
use ort::{
    environment::Environment,
    ep::{
        ArenaExtendStrategy, CPUExecutionProvider, CUDAExecutionProvider,
        DirectMLExecutionProvider, ExecutionProvider as _, TensorRT, cuda::ConvAlgorithmSearch,
        directml::PerformancePreference,
    },
    memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
    session::{RunOptions, builder::GraphOptimizationLevel},
    value::{PrimitiveTensorElementType, TensorElementType, ValueType},
};
use tracing::warn;

use crate::error::ErrorRepr;

use super::super::{
    super::{
        devices::{DeviceSpec, GpuSpec, SupportedDevices},
        voice_model::ModelBytes,
    },
    InferenceRuntime, InferenceSessionOptions, InputScalarKind, OutputScalarKind, OutputTensor,
    ParamInfo, PushInputTensor, SessionRole,
};

const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = ort::sys::ORT_API_VERSION;
const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

static SINGLETON: once_cell::sync::OnceCell<Inner> = once_cell::sync::OnceCell::new();

#[derive(Debug)]
struct Inner {
    #[cfg(feature = "load-onnxruntime")]
    _lib: libloading::Library,
}

impl Inner {
    fn get() -> Option<&'static Self> {
        SINGLETON.get()
    }

    #[cfg(feature = "load-onnxruntime")]
    fn get_or_try_init(filename: &std::ffi::OsStr) -> crate::Result<&'static Self> {
        use anyhow::Context as _;
        use libloading::Library;

        SINGLETON
            .get_or_try_init(|| {
                // SAFETY: Users' responsibility!
                let lib = unsafe { Library::new(filename)? };
                let ort_get_api_base = unsafe {
                    lib.get::<unsafe extern "C" fn() -> *const ort::sys::OrtApiBase>(
                        b"OrtGetApiBase",
                    )
                }
                .with_context(|| "`OrtGetApiBase` not found")?;

                // SAFETY: `OrtGetApiBase` should require no preconditions,
                // and should return a valid `OrtApiBase`.
                let api_base = unsafe { ({ ort_get_api_base })() };
                assert!(!api_base.is_null() && api_base.is_aligned());
                let api_base = unsafe { &*api_base };

                setup(
                    api_base,
                    #[cfg(windows)]
                    TargetLibOnnxruntimeInfo { dll: &lib },
                    #[cfg(not(windows))]
                    TargetLibOnnxruntimeInfo { filename },
                )?;

                Ok(Self { _lib: lib })
            })
            .map_err(|source| {
                ErrorRepr::InitInferenceRuntime {
                    runtime_display_name: "ONNX Runtime",
                    source,
                }
                .into()
            })
    }

    #[cfg(not(feature = "load-onnxruntime"))]
    fn get_or_try_init() -> crate::Result<&'static Self> {
        use std::marker::PhantomData;

        SINGLETON
            .get_or_try_init(|| {
                // SAFETY: `OrtGetApiBase` should require no preconditions,
                // and should return a valid `OrtApiBase`.
                let api_base = unsafe { ort::sys::OrtGetApiBase() };
                assert!(!api_base.is_null() && api_base.is_aligned());
                let api_base = unsafe { &*api_base };

                setup(
                    api_base,
                    TargetLibOnnxruntimeInfo {
                        _marker: PhantomData,
                    },
                )?;

                Ok(Self {})
            })
            .map_err(|source| {
                ErrorRepr::InitInferenceRuntime {
                    runtime_display_name: "ONNX Runtime",
                    source,
                }
                .into()
            })
    }
}

fn setup(
    api_base: &ort::sys::OrtApiBase,
    lib_info: TargetLibOnnxruntimeInfo<'_>,
) -> anyhow::Result<()> {
    const EXPECTED_MAJOR_VERSION: u64 = 1;

    // SAFETY: `GetVersionString` should require no preconditions,
    // and should return a valid string.
    let version_string = unsafe { ((api_base).GetVersionString)() };
    let version_string = unsafe { CStr::from_ptr(version_string) };

    let (major_version, minor_version) = version_string
        .to_str()
        .ok()
        .and_then(|version_string| {
            let mut version_string = version_string.split('.');
            let major_version = version_string.next()?.parse::<u64>().ok()?;
            let minor_version = version_string
                .next()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            Some((major_version, minor_version))
        })
        .with_context(|| "could not parse the version string")?;

    ensure!(
        major_version == EXPECTED_MAJOR_VERSION,
        "invalid major version",
    );

    match minor_version.try_into() {
        Ok(..LIB_MIN_REQUIRED_MINOR_VERSION) => bail!(
            "{message_for_version}。\
             ONNX Runtimeはバージョン1.{LIB_MIN_REQUIRED_MINOR_VERSION}以降でなくてはなりません",
            message_for_version = lib_info.message_for_version(version_string.to_string_lossy()),
        ),
        Ok(LIB_MIN_REQUIRED_MINOR_VERSION..=LIB_MAX_SUPPORTED_MINOR_VERSION) => {}
        Ok(_) | Err(_) => warn!(
            "{message_for_version}。\
             サポートされているONNX Runtimeのバージョンは1.{LIB_MAX_SUPPORTED_MINOR_VERSION}までなので、\
             互換性の問題があるかもしれません",
            message_for_version = lib_info.message_for_version(version_string.to_string_lossy()),
        ),
    }

    // SAFETY: `GetApi` should require no preconditions, and should return a valid `OrtApi`.
    let api = unsafe { (api_base.GetApi)(ort::sys::ORT_API_VERSION) };
    assert!(!api.is_null() && api.is_aligned());
    let api = unsafe { api.read() };

    let inserted = ort::set_api(api);
    if !inserted {
        warn!("`ort::set_api` already executed");
    }

    let configured = ort::init().with_name(env!("CARGO_PKG_NAME")).commit();
    if !configured {
        warn!("`ort::environment::EnvironmentBuilder` was already configured");
    }

    let env = Environment::current()?;

    // `Environment`の数がゼロだとC API側で謎のdouble freeが起きてSEGVするため、プロセスの終了までゼロにならないようワークアラウンド。
    // TODO: このワークアラウンドによる microsoft/onnxruntime#24579 の可能性が否定しきれないため要調査。
    mem::forget(env);

    Ok(())
}

#[derive(Clone, Copy)]
struct TargetLibOnnxruntimeInfo<'a> {
    #[cfg(all(feature = "load-onnxruntime", windows))]
    dll: &'a libloading::Library,

    #[cfg(all(feature = "load-onnxruntime", not(windows)))]
    filename: &'a std::ffi::OsStr,

    #[cfg(not(feature = "load-onnxruntime"))]
    _marker: std::marker::PhantomData<&'a ()>,
}

impl TargetLibOnnxruntimeInfo<'_> {
    #[cfg(all(feature = "load-onnxruntime", windows))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { dll } = self;
        format!("`{dll:?}`はバージョン{version_string}のONNX Runtimeです")
    }

    #[cfg(all(feature = "load-onnxruntime", not(windows)))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { filename } = self;
        let filename = filename.to_string_lossy();
        format!("`{filename}`で指定されたONNX Runtimeはバージョン{version_string}です")
    }

    #[cfg(not(feature = "load-onnxruntime"))]
    fn message_for_version(self, version_string: impl Display) -> String {
        let Self { _marker } = self;
        format!("リンクされたONNX Runtimeはバージョン{version_string}です")
    }
}

pub(crate) struct ManagedSession {
    session: ort::session::Session,
    use_io_binding: bool,
    output_names: Vec<String>,
}

impl InferenceRuntime for self::blocking::Onnxruntime {
    type Session = async_lock::Mutex<ManagedSession>; // WASMでは`ort`を利用しないので、ここはasync-lockを用いてよいはず
    type RunContext = OnnxruntimeRunContext;

    const DISPLAY_NAME: &'static str = if cfg!(feature = "load-onnxruntime") {
        "現在ロードされているONNX Runtime"
    } else if cfg!(feature = "link-onnxruntime") {
        "現在リンクされているONNX Runtime"
    } else {
        panic!("either `load-onnxruntime` or `link-onnxruntime` must be enabled");
    };

    fn supported_devices(&self) -> crate::Result<SupportedDevices> {
        (|| {
            let cpu = CPUExecutionProvider::default().is_available()?;
            let cuda = CUDAExecutionProvider::default().is_available()?;
            let dml = DirectMLExecutionProvider::default().is_available()?;

            ensure!(cpu, "missing `CPUExecutionProvider`");

            Ok(SupportedDevices {
                cpu: true,
                cuda,
                dml,
            })
        })()
        .map_err(ErrorRepr::GetSupportedDevices)
        .map_err(Into::into)
    }

    fn test_gpu(&self, gpu: GpuSpec) -> anyhow::Result<()> {
        let sess_builder = &mut ort::session::builder::SessionBuilder::new()?;
        match gpu {
            GpuSpec::Cuda => build_cuda_ep().register(sess_builder),
            GpuSpec::Dml => build_dml_ep().register(sess_builder),
        }
        .map_err(Into::into)
    }

    fn new_session(
        &self,
        model: &ModelBytes,
        options: InferenceSessionOptions,
    ) -> anyhow::Result<(
        Self::Session,
        Vec<ParamInfo<InputScalarKind>>,
        Vec<ParamInfo<OutputScalarKind>>,
    )> {
        static IS_VOICEVOX_ONNXRUNTIME: LazyLock<bool> =
            LazyLock::new(|| ort::info().starts_with("VOICEVOX ORT Build Info: "));

        let is_cpu = matches!(options.device, DeviceSpec::Cpu);
        let is_cuda = matches!(options.device, DeviceSpec::Gpu(GpuSpec::Cuda));
        // 重いモデル（ボコーダ/decode）だけを個別に上書きできるようにする。
        // `VV_TTFA_DECODE_*` が優先で、未設定なら全体設定（`VV_TTFA_*`）または既定にフォールバックする。
        let role_prefix = match options.role {
            SessionRole::Heavy => Some("VV_TTFA_DECODE"),
            SessionRole::Intonation => Some("VV_TTFA_INTONATION"),
            SessionRole::Duration => Some("VV_TTFA_DURATION"),
            SessionRole::Normal => Some("VV_TTFA_NORMAL"),
        };
        let env_for = |suffix: &str, global: &str| -> Option<String> {
            if let Some(prefix) = role_prefix
                && let Ok(v) = std::env::var(format!("{prefix}_{suffix}"))
                && !v.is_empty()
            {
                return Some(v);
            }
            std::env::var(global).ok().filter(|v| !v.is_empty())
        };
        // CPU / CUDA 実行時の既定値: GraphOptimizationLevel::All（ORT_ENABLE_ALL、Level3相当）。
        // DirectML は互換性重視で Level1 既定。実験用に VV_TTFA_GRAPH_OPT=0|1|2|3 で上書き可能。
        let opt_level =
            match env_for("GRAPH_OPT", "VV_TTFA_GRAPH_OPT").as_deref() {
                Some("0") => GraphOptimizationLevel::Disable,
                Some("1") => GraphOptimizationLevel::Level1,
                Some("2") => GraphOptimizationLevel::Level2,
                Some("3") => GraphOptimizationLevel::All,
                _ if is_cpu || is_cuda => GraphOptimizationLevel::All,
                _ => GraphOptimizationLevel::Level1,
            };
        let cpu_num_threads = match env_for("THREADS", "VV_TTFA_THREADS")
            .and_then(|v| v.parse::<u16>().ok())
        {
            Some(n) => n,
            // GPU セッションはホスト側 intra-op スレッドを 1 に抑え、Dual / --serve-mux 時の CPU ワーカーとの競合を防ぐ。
            None if !is_cpu => 1,
            // 音高・継続長モデル（pd/pi）は小さな演算が多く、明示指定がない限り1スレッドが最速かつ省メモリ。
            // gfi (SessionRole::Normal) は 12 スレッド維持が最速（VV_TTFA_NORMAL_THREADS で上書き可）。
            None => match options.role {
                SessionRole::Intonation | SessionRole::Duration => 1,
                _ => options.cpu_num_threads,
            },
        };
        let mut builder = ort::session::Session::builder()?
            .with_optimization_level(opt_level)
            .map_err(ort::Error::<()>::from)?
            .with_intra_threads(cpu_num_threads.into())
            .map_err(ort::Error::<()>::from)?;
        // TTFA実験用（未コミット）: VV_TTFA_SPIN=0|1 で intra-op スレッドの空回り待ちを切り替える。
        if let Some(spin) = env_for("SPIN", "VV_TTFA_SPIN") {
            builder = builder
                .with_config_entry("session.intra_op.allow_spinning", if spin == "0" { "0" } else { "1" })
                .map_err(ort::Error::<()>::from)?;
        }
        // CPU実行時の既定値: 各推論の終了時にスレッドの空回りを止める（TTFA改善・全生成時間は維持/改善）。
        // 実験用に VV_TTFA_FORCE_STOP=0|1（重いモデルは VV_TTFA_DECODE_FORCE_STOP）で上書き可能。
        let force_spinning_stop = match env_for("FORCE_STOP", "VV_TTFA_FORCE_STOP").as_deref() {
            Some("0") => false,
            Some("1") => true,
            _ => is_cpu,
        };
        if force_spinning_stop {
            builder = builder
                .with_config_entry("session.force_spinning_stop", "1")
                .map_err(ort::Error::<()>::from)?;
        }
        if env_for("DENORMAL_ZERO", "VV_TTFA_DENORMAL_ZERO").as_deref() == Some("1") {
            builder = builder
                .with_config_entry("session.set_denormal_as_zero", "1")
                .map_err(ort::Error::<()>::from)?;
        }
        let use_mem_pattern = match env_for("MEM_PATTERN", "VV_TTFA_MEM_PATTERN").as_deref() {
            Some("0") => false,
            Some("1") => true,
            // P8 で初回スペクトログラムが局所化され入力形状が動的に変わるため、
            // CPU / CUDA / DirectML 共通で mem_pattern=false を既定とし、VRAM/RAM 断片化と再計画を抑制する。
            _ => false,
        };
        builder = builder
            .with_memory_pattern(use_mem_pattern)
            .map_err(ort::Error::<()>::from)?;
        if let Some(use_env_alloc) = env_for("USE_ENV_ALLOC", "VV_TTFA_USE_ENV_ALLOC") {
            builder = builder
                .with_config_entry(
                    "session.use_env_allocators",
                    if use_env_alloc == "0" { "0" } else { "1" },
                )
                .map_err(ort::Error::<()>::from)?;
        }
        if let Some(cpu_arena) = env_for("CPU_MEM_ARENA", "VV_TTFA_CPU_MEM_ARENA") {
            builder = builder
                .with_config_entry(
                    "session.use_device_allocator_for_initializers",
                    if cpu_arena == "0" { "0" } else { "1" },
                )
                .map_err(ort::Error::<()>::from)?;
        }
        let inter_threads = env_for("INTER_THREADS", "VV_TTFA_INTER_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .or(Some(1));
        if let Some(inter_threads) = inter_threads {
            builder = builder
                .with_inter_threads(inter_threads)
                .map_err(ort::Error::<()>::from)?;
        }
        if let Some(disable_prepack) = env_for("DISABLE_PREPACK", "VV_TTFA_DISABLE_PREPACK") {
            builder = builder
                .with_config_entry(
                    "session.disable_prepacking",
                    if disable_prepack == "1" { "1" } else { "0" },
                )
                .map_err(ort::Error::<()>::from)?;
        }
        if let Some(arena_shrink) = env_for("ARENA_SHRINK", "VV_TTFA_ARENA_SHRINK") {
            builder = builder
                .with_config_entry("memory.enable_memory_arena_shrinkage", &arena_shrink)
                .map_err(ort::Error::<()>::from)?;
        }
        let disable_cpu_arena = match env_for("NO_CPU_ARENA", "VV_TTFA_NO_CPU_ARENA").as_deref() {
            Some("1") => true,
            Some("0") => false,
            // GitHub VOICEVOX/voicevox_core #1495 由来 + 実測最適化:
            // 軽量セッション (pd/pi/gfi) は CPU Arena OFF で速度劣化ゼロのまま WS -22.6MB / Private -36.5MB。
            // 重いボコーダ (Heavy) だけ Arena ON を維持して推論速度を確保する。
            _ => is_cpu && options.role != SessionRole::Heavy,
        };
        if disable_cpu_arena {
            builder = builder
                .with_execution_providers([CPUExecutionProvider::default()
                    .with_arena_allocator(false)
                    .build()])
                .map_err(ort::Error::<()>::from)?;
        }
        if let Some(dynamic_block_base) = env_for("DYNAMIC_BLOCK_BASE", "VV_TTFA_DYNAMIC_BLOCK_BASE") {
            if !dynamic_block_base.is_empty() {
                builder = builder
                    .with_config_entry("session.dynamic_block_base", dynamic_block_base)
                    .map_err(ort::Error::<()>::from)?;
            }
        }
        if options.role == SessionRole::Heavy
            && let Ok(profile_file) = std::env::var("VV_TTFA_DECODE_PROFILE")
            && !profile_file.is_empty()
        {
            builder = builder
                .with_profiling(profile_file)
                .map_err(ort::Error::<()>::from)?;
        }

        match options.device {
            DeviceSpec::Cpu => {}
            DeviceSpec::Gpu(GpuSpec::Cuda) => {
                if parse_bool_default_false(std::env::var("VV_GPU_TRT").ok().as_deref()) {
                    if let Err(err) = build_trt_ep().register(&mut builder) {
                        warn!("TensorRT EP registration failed, falling back to CUDA EP: {err}");
                    }
                }
                build_cuda_ep().register(&mut builder)?;
            }
            DeviceSpec::Gpu(GpuSpec::Dml) => {
                builder = builder
                    .with_parallel_execution(false)
                    .map_err(ort::Error::<()>::from)?
                    .with_memory_pattern(false)
                    .map_err(ort::Error::<()>::from)?;
                build_dml_ep().register(&mut builder)?;
            }
        };

        let sess = match model {
            ModelBytes::Onnx(onnx) => builder.commit_from_memory(onnx),
            ModelBytes::VvBin(bin) => {
                ensure!(
                    *IS_VOICEVOX_ONNXRUNTIME,
                    "This ONNX Runtime does not support \"vv-bin\" format \
                     (note: load/link `voicevox_onnxruntime` instead of ` onnxruntime`)",
                );
                builder
                    .with_config_entry("session.use_vv_bin", "1")
                    .map_err(ort::Error::<()>::from)?
                    .commit_from_memory(bin)
            }
        }?;

        let input_param_infos = sess
            .inputs()
            .iter()
            .map(|info| {
                let ValueType::Tensor { ty, .. } = info.dtype() else {
                    bail!(
                        "unexpected input value type for `{}`. currently `ONNX_TYPE_TENSOR` and \
                         `ONNX_TYPE_SPARSETENSOR` is supported",
                        info.name(),
                    );
                };

                let dt = match ty {
                    TensorElementType::Float32 => Ok(InputScalarKind::Float32),
                    TensorElementType::Uint8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8"),
                    TensorElementType::Int8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8"),
                    TensorElementType::Uint16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16"),
                    TensorElementType::Int16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16"),
                    TensorElementType::Int32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32"),
                    TensorElementType::Int64 => Ok(InputScalarKind::Int64),
                    TensorElementType::String => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING"),
                    TensorElementType::Bfloat16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16"),
                    TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                    TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                    TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                    TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                    TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                    TensorElementType::Complex64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64"),
                    TensorElementType::Complex128 => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128")
                    }
                    TensorElementType::Float8E4M3FN => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                    }
                    TensorElementType::Float8E4M3FNUZ => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                    }
                    TensorElementType::Float8E5M2 => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2")
                    }
                    TensorElementType::Float8E5M2FNUZ => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                    }
                    TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                    TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                    TensorElementType::Undefined => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED"),
                }
                .map_err(|actual| {
                    anyhow!(
                        "unsupported input datatype `{actual}` for `{}`",
                        info.name(),
                    )
                })?;

                Ok(ParamInfo {
                    name: info.name().to_owned().into(),
                    dt,
                    ndim: info.dtype().tensor_shape().map(|s| s.len()),
                })
            })
            .collect::<anyhow::Result<_>>()?;

        let output_param_infos = sess
            .outputs()
            .iter()
            .map(|info| {
                let ValueType::Tensor { ty, .. } = info.dtype() else {
                    bail!(
                        "unexpected output value type for `{}`. currently `ONNX_TYPE_TENSOR` and \
                         `ONNX_TYPE_SPARSETENSOR` is supported",
                        info.name(),
                    );
                };

                let dt = match ty {
                    TensorElementType::Float32 => Ok(OutputScalarKind::Float32),
                    TensorElementType::Uint8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8"),
                    TensorElementType::Int8 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8"),
                    TensorElementType::Uint16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16"),
                    TensorElementType::Int16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16"),
                    TensorElementType::Int32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32"),
                    TensorElementType::Int64 => Ok(OutputScalarKind::Int64),
                    TensorElementType::String => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING"),
                    TensorElementType::Bfloat16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16"),
                    TensorElementType::Float16 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16"),
                    TensorElementType::Float64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE"),
                    TensorElementType::Uint32 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32"),
                    TensorElementType::Uint64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64"),
                    TensorElementType::Bool => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL"),
                    TensorElementType::Complex64 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64"),
                    TensorElementType::Complex128 => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128")
                    }
                    TensorElementType::Float8E4M3FN => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FN")
                    }
                    TensorElementType::Float8E4M3FNUZ => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E4M3FNUZ")
                    }
                    TensorElementType::Float8E5M2 => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2")
                    }
                    TensorElementType::Float8E5M2FNUZ => {
                        Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT8E5M2FNUZ")
                    }
                    TensorElementType::Uint4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT4"),
                    TensorElementType::Int4 => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_INT4"),
                    TensorElementType::Undefined => Err("ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED"),
                }
                .map_err(|actual| {
                    anyhow!(
                        "unsupported output datatype `{actual}` for `{}`",
                        info.name(),
                    )
                })?;

                Ok(ParamInfo {
                    name: info.name().to_owned().into(),
                    dt,
                    ndim: info.dtype().tensor_shape().map(|s| s.len()),
                })
            })
            .collect::<anyhow::Result<_>>()?;

        let output_names: Vec<String> = sess
            .outputs()
            .iter()
            .map(|info| info.name().to_owned())
            .collect();
        let use_io_binding = !is_cpu
            && parse_bool_default_false(env_for("IO_BINDING", "VV_GPU_IO_BINDING").as_deref());
        let managed = ManagedSession {
            session: sess,
            use_io_binding,
            output_names,
        };
        Ok((managed.into(), input_param_infos, output_param_infos))
    }

    fn run_blocking(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        run_managed_blocking(&mut sess.lock_blocking(), inputs)
    }

    async fn run_async(
        OnnxruntimeRunContext { sess, inputs }: Self::RunContext,
        cancellable: bool,
    ) -> anyhow::Result<Vec<OutputTensor>> {
        if cancellable {
            extract_outputs(
                &sess
                    .lock()
                    .await
                    .session
                    .run_async(inputs, &RunOptions::new()?)?
                    .await?,
            )
        } else {
            ::blocking::unblock(move || run_managed_blocking(&mut sess.lock_blocking(), inputs))
                .await
        }
    }
}

fn run_managed_blocking(
    ms: &mut ManagedSession,
    inputs: Vec<(&'static str, ort::session::SessionInputValue<'static>)>,
) -> anyhow::Result<Vec<OutputTensor>> {
    if ms.use_io_binding {
        let mut binding = ms.session.create_binding()?;
        for (name, val) in &inputs {
            binding.bind_input(*name, &**val)?;
        }
        let cpu_mem = MemoryInfo::new(
            AllocationDevice::CPU,
            0,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        for out_name in &ms.output_names {
            binding.bind_output_to_device(out_name, &cpu_mem)?;
        }
        let outputs = ms.session.run_binding(&binding)?;
        binding.synchronize_outputs()?;
        extract_outputs(&outputs)
    } else {
        extract_outputs(&ms.session.run(inputs)?)
    }
}

pub(crate) struct OnnxruntimeRunContext {
    sess: Arc<async_lock::Mutex<ManagedSession>>,
    inputs: Vec<(&'static str, ort::session::SessionInputValue<'static>)>,
}

impl OnnxruntimeRunContext {
    fn push_input(
        &mut self,
        name: &'static str,
        input: Array<
            impl PrimitiveTensorElementType + Debug + Clone + 'static,
            impl Dimension + 'static,
        >,
    ) -> anyhow::Result<()> {
        let input = ort::value::Value::from_array(input)?.into();
        self.inputs.push((name, input));
        Ok(())
    }
}

impl From<Arc<async_lock::Mutex<ManagedSession>>> for OnnxruntimeRunContext {
    fn from(sess: Arc<async_lock::Mutex<ManagedSession>>) -> Self {
        Self {
            sess,
            inputs: vec![],
        }
    }
}

impl PushInputTensor for OnnxruntimeRunContext {
    #[duplicate_item(
        method           T;
        [ push_int64 ]   [ i64 ];
        [ push_float32 ] [ f32 ];
    )]
    fn method(
        &mut self,
        name: &'static str,
        tensor: Array<T, impl Dimension + 'static>,
    ) -> anyhow::Result<()> {
        self.push_input(name, tensor)
    }
}

// FIXME: use ouroboros to reduce copies
fn extract_outputs(
    outputs: &ort::session::SessionOutputs<'_>,
) -> anyhow::Result<Vec<OutputTensor>> {
    (0..outputs.len())
        .map(|i| {
            let output = &outputs[i];

            let ValueType::Tensor { ty, .. } = output.dtype() else {
                bail!(
                    "unexpected output. currently `ONNX_TYPE_TENSOR` and `ONNX_TYPE_SPARSETENSOR`
                     is supported",
                );
            };

            match ty {
                TensorElementType::Int64 => {
                    let output = output.try_extract_array::<i64>()?;
                    Ok(OutputTensor::Int64(output.into_owned()))
                }
                TensorElementType::Float32 => {
                    let output = output.try_extract_array::<f32>()?;
                    Ok(OutputTensor::Float32(output.into_owned()))
                }
                _ => bail!("unexpected output tensor element data type"),
            }
        })
        .collect()
}

pub(crate) mod blocking {
    use ref_cast::{RefCastCustom, ref_cast_custom};

    use crate::{SupportedDevices, assert::assert_send_sync};

    use super::{super::super::InferenceRuntime, Inner};

    /// ONNX Runtime。
    ///
    /// シングルトンであり、インスタンスは高々一つ。インスタンスは[非同期版の`Onnxruntime`]と共有される。
    ///
    /// [非同期版の`Onnxruntime`]: crate::nonblocking::Onnxruntime
    #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
    #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
    /// # fn main() -> anyhow::Result<()> {
    /// # voicevox_core::blocking::Onnxruntime::load_once()
    /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
    /// #     .perform()?;
    /// #
    /// use std::ptr;
    ///
    /// let ort1 = voicevox_core::blocking::Onnxruntime::load_once().perform()?;
    /// let ort2 = voicevox_core::nonblocking::Onnxruntime::get().expect("`ort1`と同一のはず");
    /// assert!(ptr::addr_eq(ort1, ort2));
    /// # Ok(())
    /// # }
    /// ```
    #[cfg_attr(doc, doc(alias = "VoicevoxOnnxruntime"))]
    #[derive(Debug, RefCastCustom)]
    #[repr(transparent)]
    pub struct Onnxruntime(Inner);

    impl Onnxruntime {
        /// 必要なONNX Runtime 1.xの最小マイナーバージョン。
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_min_required_minor_version")
        )]
        pub const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = 17;

        /// サポートされるONNX Runtime 1.xの最大マイナーバージョン。
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_max_supported_minor_version")
        )]
        pub const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

        /// 推奨されるONNX Runtimeのライブラリ名。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_NAME: &'static str = "voicevox_onnxruntime";

        /// 推奨されるONNX Runtimeのバージョン。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSION: &'static str =
            include_str!("../../../../onnxruntime-recommended-version.txt");

        /// [`LIB_RECOMMENDED_NAME`]と[`LIB_RECOMMENDED_VERSION`]からなる動的ライブラリのファイル名。
        ///
        /// WindowsとAndroidでは[`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]と同じ。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        /// [`LIB_RECOMMENDED_VERSION`]: Self::LIB_RECOMMENDED_VERSION
        /// [`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]: Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_recommended_versioned_filename")
        )]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSIONED_FILENAME: &'static str = if cfg!(target_os = "linux") {
            const_format::concatcp!(
                "lib",
                Onnxruntime::LIB_RECOMMENDED_NAME,
                ".so.",
                Onnxruntime::LIB_RECOMMENDED_VERSION,
            )
        } else if cfg!(any(target_os = "macos", target_os = "ios")) {
            const_format::concatcp!(
                "lib",
                Onnxruntime::LIB_RECOMMENDED_NAME,
                ".",
                Onnxruntime::LIB_RECOMMENDED_VERSION,
                ".dylib",
            )
        } else {
            Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        };

        /// [`LIB_RECOMMENDED_NAME`]からなる動的ライブラリのファイル名。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        #[cfg_attr(
            doc,
            doc(alias = "voicevox_get_onnxruntime_lib_recommended_unversioned_filename")
        )]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_UNVERSIONED_FILENAME: &'static str = const_format::concatcp!(
            std::env::consts::DLL_PREFIX,
            Onnxruntime::LIB_RECOMMENDED_NAME,
            std::env::consts::DLL_SUFFIX,
        );

        #[ref_cast_custom]
        const fn new(inner: &Inner) -> &Self;

        /// インスタンスが既に作られているならそれを得る。
        ///
        /// 作られていなければ`None`を返す。
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_get"))]
        pub fn get() -> Option<&'static Self> {
            Inner::get().map(Self::new)
        }

        /// ONNX Runtimeをロードして初期化する。
        ///
        /// 対象のONNX Runtimeはバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>以降のものでなければならない。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しいONNX Runtimeに対しては[警告]を出す。
        ///
        /// 一度成功したら、以後は引数を無視して同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_load_once"))]
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub fn load_once() -> LoadOnce {
            LoadOnce::default()
        }

        /// ONNX Runtimeを初期化する。
        ///
        /// リンクされているONNX Runtimeがバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>よりも古い場合失敗する。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しい場合は[警告]を出す。
        ///
        /// 一度成功したら以後は同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_init_once"))]
        #[cfg(feature = "link-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "link-onnxruntime")))]
        pub fn init_once() -> crate::Result<&'static Self> {
            Inner::get_or_try_init().map(Onnxruntime::new)
        }

        #[cfg(test)]
        pub(crate) fn from_test_util_data() -> anyhow::Result<&'static Self> {
            #[cfg(feature = "load-onnxruntime")]
            {
                Self::load_once()
                    .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
                    .perform()
                    .map_err(Into::into)
            }

            #[cfg(feature = "link-onnxruntime")]
            {
                Self::init_once().map_err(Into::into)
            }
        }

        /// ONNX Runtimeとして利用可能なデバイスの情報を取得する。
        #[cfg_attr(doc, doc(alias = "voicevox_onnxruntime_create_supported_devices_json"))]
        pub fn supported_devices(&self) -> crate::Result<SupportedDevices> {
            <Self as InferenceRuntime>::supported_devices(self)
        }
    }

    const _: () = assert!(
        Onnxruntime::LIB_MIN_REQUIRED_MINOR_VERSION == super::LIB_MIN_REQUIRED_MINOR_VERSION,
    );
    const _: () = assert!(
        Onnxruntime::LIB_MAX_SUPPORTED_MINOR_VERSION == super::LIB_MAX_SUPPORTED_MINOR_VERSION,
    );
    assert_send_sync!(Onnxruntime);

    /// [`Onnxruntime::load_once`]のビルダー。
    #[cfg(feature = "load-onnxruntime")]
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    #[derive(Debug)]
    pub struct LoadOnce {
        filename: std::ffi::OsString,
    }

    #[cfg(feature = "load-onnxruntime")]
    impl Default for LoadOnce {
        fn default() -> Self {
            let filename = Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME.into();
            Self { filename }
        }
    }

    #[cfg(feature = "load-onnxruntime")]
    impl LoadOnce {
        /// ONNX Runtimeのファイル名（モジュール名）もしくはファイルパスを指定する。
        ///
        /// `dlopen`/[`LoadLibraryExW`]の引数に使われる。デフォルトは[`Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME`]。
        ///
        /// [`LoadLibraryExW`]:
        /// https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw
        pub fn filename(mut self, filename: impl Into<std::ffi::OsString>) -> Self {
            self.filename = filename.into();
            self
        }

        /// 実行する。
        pub fn perform(self) -> crate::Result<&'static Onnxruntime> {
            Inner::get_or_try_init(&self.filename).map(Onnxruntime::new)
        }
    }
}

pub(crate) mod nonblocking {
    use ref_cast::{RefCastCustom, ref_cast_custom};

    use crate::{SupportedDevices, assert::assert_send_sync};

    /// ONNX Runtime。
    ///
    /// シングルトンであり、インスタンスは高々一つ。インスタンスは[ブロッキング版の`Onnxruntime`]と共有される。
    ///
    /// [ブロッキング版の`Onnxruntime`]: crate::blocking::Onnxruntime
    #[cfg_attr(feature = "load-onnxruntime", doc = "```")]
    #[cfg_attr(not(feature = "load-onnxruntime"), doc = "```compile_fail")]
    /// # #[pollster::main]
    /// # async fn main() -> anyhow::Result<()> {
    /// # voicevox_core::blocking::Onnxruntime::load_once()
    /// #     .filename(test_util::ONNXRUNTIME_DYLIB_PATH)
    /// #     .perform()?;
    /// #
    /// use std::ptr;
    ///
    /// let ort1 = voicevox_core::nonblocking::Onnxruntime::load_once()
    ///     .perform()
    ///     .await?;
    /// let ort2 = voicevox_core::blocking::Onnxruntime::get().expect("`ort1`と同一のはず");
    /// assert!(ptr::addr_eq(ort1, ort2));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Performance
    ///
    /// [blocking]クレートにより動いている。詳しくは[`nonblocking`モジュールのドキュメント]を参照。
    ///
    /// [blocking]: https://docs.rs/crate/blocking
    /// [`nonblocking`モジュールのドキュメント]: crate::nonblocking
    #[derive(Debug, RefCastCustom)]
    #[repr(transparent)]
    pub struct Onnxruntime(pub(crate) super::blocking::Onnxruntime);

    impl Onnxruntime {
        /// 必要なONNX Runtime 1.xの最小マイナーバージョン。
        pub const LIB_MIN_REQUIRED_MINOR_VERSION: u32 = 17;

        /// サポートされるONNX Runtime 1.xの最大マイナーバージョン。
        pub const LIB_MAX_SUPPORTED_MINOR_VERSION: u32 = 29;

        /// 推奨されるONNX Runtimeのライブラリ名。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        // ブロッキング版と等しいことはテストで担保
        pub const LIB_RECOMMENDED_NAME: &'static str = "voicevox_onnxruntime";

        /// 推奨されるONNX Runtimeのバージョン。
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        // ブロッキング版と等しいことはテストで担保
        pub const LIB_RECOMMENDED_VERSION: &'static str =
            include_str!("../../../../onnxruntime-recommended-version.txt");

        /// [`LIB_RECOMMENDED_NAME`]と[`LIB_RECOMMENDED_VERSION`]からなる動的ライブラリのファイル名。
        ///
        /// WindowsとAndroidでは[`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]と同じ。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        /// [`LIB_RECOMMENDED_VERSION`]: Self::LIB_RECOMMENDED_VERSION
        /// [`LIB_RECOMMENDED_UNVERSIONED_FILENAME`]: Self::LIB_RECOMMENDED_UNVERSIONED_FILENAME
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_VERSIONED_FILENAME: &'static str =
            super::blocking::Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME;

        /// [`LIB_RECOMMENDED_NAME`]からなる動的ライブラリのファイル名。
        ///
        /// [`LIB_RECOMMENDED_NAME`]: Self::LIB_RECOMMENDED_NAME
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub const LIB_RECOMMENDED_UNVERSIONED_FILENAME: &'static str =
            super::blocking::Onnxruntime::LIB_RECOMMENDED_UNVERSIONED_FILENAME;

        #[ref_cast_custom]
        pub(crate) const fn from_blocking(blocking: &super::blocking::Onnxruntime) -> &Self;

        /// インスタンスが既に作られているならそれを得る。
        ///
        /// 作られていなければ`None`を返す。
        pub fn get() -> Option<&'static Self> {
            super::blocking::Onnxruntime::get().map(Self::from_blocking)
        }

        /// ONNX Runtimeをロードして初期化する。
        ///
        /// 対象のONNX Runtimeはバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>以降のものでなければならない。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しいONNX Runtimeに対しては[警告]を出す。
        ///
        /// 一度成功したら、以後は引数を無視して同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg(feature = "load-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "load-onnxruntime")))]
        pub fn load_once() -> LoadOnce {
            LoadOnce::default()
        }

        /// ONNX Runtimeを初期化する。
        ///
        /// リンクされているONNX Runtimeがバージョン<code>1.[LIB_MIN_REQUIRED_MINOR_VERSION]</code>よりも古い場合失敗する。バージョン<code>1.[LIB_MAX_SUPPORTED_MINOR_VERSION]</code>よりも新しい場合は[警告]を出す。
        ///
        /// 一度成功したら以後は同じ参照を返す。
        ///
        /// [LIB_MIN_REQUIRED_MINOR_VERSION]: Self::LIB_MIN_REQUIRED_MINOR_VERSION
        /// [LIB_MAX_SUPPORTED_MINOR_VERSION]: Self::LIB_MAX_SUPPORTED_MINOR_VERSION
        /// [警告]: tracing::warn
        #[cfg(feature = "link-onnxruntime")]
        #[cfg_attr(docsrs, doc(cfg(feature = "link-onnxruntime")))]
        pub async fn init_once() -> crate::Result<&'static Self> {
            let inner = crate::task::asyncify(super::blocking::Onnxruntime::init_once).await?;
            Ok(Self::from_blocking(inner))
        }

        #[cfg(test)]
        pub(crate) async fn from_test_util_data() -> anyhow::Result<&'static Self> {
            crate::task::asyncify(super::blocking::Onnxruntime::from_test_util_data)
                .await
                .map(Self::from_blocking)
        }

        /// ONNX Runtimeとして利用可能なデバイスの情報を取得する。
        pub fn supported_devices(&self) -> crate::Result<SupportedDevices> {
            self.0.supported_devices()
        }
    }

    const _: () = assert!(
        Onnxruntime::LIB_MIN_REQUIRED_MINOR_VERSION == super::LIB_MIN_REQUIRED_MINOR_VERSION,
    );
    const _: () = assert!(
        Onnxruntime::LIB_MAX_SUPPORTED_MINOR_VERSION == super::LIB_MAX_SUPPORTED_MINOR_VERSION,
    );
    assert_send_sync!(Onnxruntime);

    /// [`Onnxruntime::load_once`]のビルダー。
    #[cfg(feature = "load-onnxruntime")]
    #[derive(Default, derive_more::Debug)]
    #[debug("{_0:?}")]
    #[must_use = "this is a builder. it does nothing until `perform`ed"]
    pub struct LoadOnce(super::blocking::LoadOnce);

    #[cfg(feature = "load-onnxruntime")]
    impl LoadOnce {
        /// ONNX Runtimeのファイル名（モジュール名）もしくはファイルパスを指定する。
        ///
        /// `dlopen`/[`LoadLibraryExW`]の引数に使われる。デフォルトは[`Onnxruntime::LIB_RECOMMENDED_VERSIONED_FILENAME`]。
        ///
        /// [`LoadLibraryExW`]:
        /// https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-loadlibraryexw
        pub fn filename(self, filename: impl Into<std::ffi::OsString>) -> Self {
            Self(self.0.filename(filename))
        }

        /// 実行する。
        pub async fn perform(self) -> crate::Result<&'static Onnxruntime> {
            let inner = crate::task::asyncify(|| self.0.perform()).await?;
            Ok(Onnxruntime::from_blocking(inner))
        }
    }
}

fn parse_gpu_device_id(val: Option<&str>) -> Option<i32> {
    val.and_then(|s| s.trim().parse::<i32>().ok())
}

fn parse_arena_extend_strategy(val: Option<&str>) -> ArenaExtendStrategy {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("next_pow2") => ArenaExtendStrategy::NextPowerOfTwo,
        _ => ArenaExtendStrategy::SameAsRequested,
    }
}

fn parse_gpu_mem_limit_bytes(val: Option<&str>) -> Option<usize> {
    val.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&mb| mb > 0)
        .and_then(|mb| mb.checked_mul(1024 * 1024))
}

fn parse_conv_algorithm_search(val: Option<&str>) -> ConvAlgorithmSearch {
    match val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("exhaustive") => ConvAlgorithmSearch::Exhaustive,
        Some("default") => ConvAlgorithmSearch::Default,
        _ => ConvAlgorithmSearch::Heuristic,
    }
}

fn parse_bool_default_true(val: Option<&str>) -> bool {
    val.map(|s| s.trim()) != Some("0")
}

fn parse_bool_default_false(val: Option<&str>) -> bool {
    val.map(|s| s.trim()) == Some("1")
}

fn resolve_trt_cache_dir(val: Option<&str>) -> String {
    val.map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("dl/_trt_cache")
        .to_string()
}

fn build_cuda_ep() -> CUDAExecutionProvider {
    let device_id = parse_gpu_device_id(std::env::var("VV_GPU_DEVICE_ID").ok().as_deref()).unwrap_or(0);
    let arena_strategy =
        parse_arena_extend_strategy(std::env::var("VV_GPU_ARENA_STRATEGY").ok().as_deref());
    let mem_limit = parse_gpu_mem_limit_bytes(std::env::var("VV_GPU_MEM_LIMIT_MB").ok().as_deref());
    let conv_search =
        parse_conv_algorithm_search(std::env::var("VV_CUDA_CONV_SEARCH").ok().as_deref());
    let tf32 = parse_bool_default_true(std::env::var("VV_GPU_TF32").ok().as_deref());
    let fuse_conv_bias =
        parse_bool_default_true(std::env::var("VV_GPU_FUSE_CONV_BIAS").ok().as_deref());
    let prefer_nhwc =
        parse_bool_default_true(std::env::var("VV_GPU_PREFER_NHWC").ok().as_deref());
    let conv1d_nc1d =
        parse_bool_default_true(std::env::var("VV_GPU_CONV1D_NC1D").ok().as_deref());
    let conv_max_ws =
        parse_bool_default_true(std::env::var("VV_GPU_CONV_MAX_WORKSPACE").ok().as_deref());
    let cuda_graph =
        parse_bool_default_false(std::env::var("VV_GPU_CUDA_GRAPH").ok().as_deref());

    let mut ep = CUDAExecutionProvider::default()
        .with_device_id(device_id)
        .with_arena_extend_strategy(arena_strategy)
        .with_conv_algorithm_search(conv_search)
        .with_tf32(tf32)
        .with_fuse_conv_bias(fuse_conv_bias)
        .with_prefer_nhwc(prefer_nhwc)
        .with_conv1d_pad_to_nc1d(conv1d_nc1d)
        .with_conv_max_workspace(conv_max_ws)
        .with_cuda_graph(cuda_graph);
    if let Some(limit) = mem_limit {
        ep = ep.with_memory_limit(limit);
    }
    ep
}

fn build_trt_ep() -> TensorRT {
    let device_id = parse_gpu_device_id(std::env::var("VV_GPU_DEVICE_ID").ok().as_deref()).unwrap_or(0);
    let fp16 = parse_bool_default_true(std::env::var("VV_GPU_FP16").ok().as_deref());
    let cuda_graph =
        parse_bool_default_false(std::env::var("VV_GPU_CUDA_GRAPH").ok().as_deref());
    let cache_dir = resolve_trt_cache_dir(std::env::var("VV_GPU_TRT_CACHE_DIR").ok().as_deref());
    let _ = std::fs::create_dir_all(&cache_dir);

    TensorRT::default()
        .with_device_id(device_id)
        .with_fp16(fp16)
        .with_layer_norm_fp32_fallback(true)
        .with_engine_cache(true)
        .with_engine_cache_path(&cache_dir)
        .with_timing_cache(true)
        .with_timing_cache_path(&cache_dir)
        .with_cuda_graph(cuda_graph)
}

fn build_dml_ep() -> DirectMLExecutionProvider {
    let ep = DirectMLExecutionProvider::default();
    if let Some(device_id) = parse_gpu_device_id(std::env::var("VV_GPU_DEVICE_ID").ok().as_deref())
    {
        ep.with_device_id(device_id)
    } else {
        ep.with_performance_preference(PerformancePreference::HighPerformance)
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    #[cfg(feature = "load-onnxruntime")]
    #[test]
    fn assert_same_lib_names_and_versions() {
        use pretty_assertions::assert_eq;

        assert_eq!(
            super::blocking::Onnxruntime::LIB_RECOMMENDED_NAME,
            super::nonblocking::Onnxruntime::LIB_RECOMMENDED_NAME,
        );
        assert_eq!(
            super::blocking::Onnxruntime::LIB_RECOMMENDED_VERSION,
            super::nonblocking::Onnxruntime::LIB_RECOMMENDED_VERSION,
        );
    }

    #[test]
    fn gpu_env_parsers_match_expected_defaults() {
        use ort::ep::{ArenaExtendStrategy, cuda::ConvAlgorithmSearch};

        assert_eq!(super::parse_gpu_device_id(None), None);
        assert_eq!(super::parse_gpu_device_id(Some(" 1 ")), Some(1));
        assert_eq!(super::parse_gpu_device_id(Some("bad")), None);

        assert!(matches!(
            super::parse_arena_extend_strategy(None),
            ArenaExtendStrategy::SameAsRequested
        ));
        assert!(matches!(
            super::parse_arena_extend_strategy(Some("next_pow2")),
            ArenaExtendStrategy::NextPowerOfTwo
        ));

        assert_eq!(super::parse_gpu_mem_limit_bytes(None), None);
        assert_eq!(super::parse_gpu_mem_limit_bytes(Some("0")), None);
        assert_eq!(
            super::parse_gpu_mem_limit_bytes(Some("512")),
            Some(512 * 1024 * 1024)
        );

        assert!(matches!(
            super::parse_conv_algorithm_search(None),
            ConvAlgorithmSearch::Heuristic
        ));
        assert!(matches!(
            super::parse_conv_algorithm_search(Some("exhaustive")),
            ConvAlgorithmSearch::Exhaustive
        ));
        assert!(matches!(
            super::parse_conv_algorithm_search(Some("DEFAULT")),
            ConvAlgorithmSearch::Default
        ));

        assert!(super::parse_bool_default_true(None));
        assert!(super::parse_bool_default_true(Some("1")));
        assert!(!super::parse_bool_default_true(Some("0")));

        assert!(!super::parse_bool_default_false(None));
        assert!(!super::parse_bool_default_false(Some("0")));
        assert!(super::parse_bool_default_false(Some("1")));

        assert_eq!(super::resolve_trt_cache_dir(None), "dl/_trt_cache");
        assert_eq!(super::resolve_trt_cache_dir(Some("  ")), "dl/_trt_cache");
        assert_eq!(
            super::resolve_trt_cache_dir(Some(" /tmp/trt ")),
            "/tmp/trt"
        );

        // Verify EP builders construct cleanly without physical GPU hardware.
        let _ = super::build_cuda_ep();
        let _ = super::build_dml_ep();
        let _ = super::build_trt_ep();
    }

    #[rstest]
    fn supported_devices_works() {
        let result = super::blocking::Onnxruntime::from_test_util_data()
            .and_then(|o| o.supported_devices().map_err(Into::into));
        // 環境によって結果が変わるので、関数呼び出しが成功するかどうかの確認のみ行う
        assert!(result.is_ok(), "{result:?}");
    }
}
