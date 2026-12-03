pub mod gguf;
pub mod transformer;

use gguf::{active_simd_backend, generate_demo_bitnet_gguf, GgufMetadata, MappedGguf, TensorInfo};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use transformer::{generate_bitnet, GenerateReport};

#[derive(Clone, Debug, Serialize)]
pub struct GgufBenchReport {
    pub gguf_path: String,
    pub model_name: String,
    pub architecture: String,
    pub tensor_name: String,
    pub quant_type: String,
    pub dims: Vec<u64>,
    pub total_weights: usize,
    pub tensor_mb: f64,
    pub fp32_equivalent_mb: f64,
    pub compression_ratio: f64,
    pub tensor_scale: f32,
    pub simd_backend: String,
    pub elapsed_ms: f64,
    pub gops_per_sec: f64,
    pub scalar_elapsed_ms: f64,
    pub scalar_gops_per_sec: f64,
    pub speedup_x: f64,
    pub checksum: f64,
    pub checksum_match: bool,
    pub rss_mb_after: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SiliconStatus {
    pub mapped: bool,
    pub gguf_path: String,
    pub file_mb: f64,
    pub architecture: String,
    pub model_name: String,
    pub tensor_count: u64,
    pub simd_backend: String,
    pub idle_timeout_secs: u64,
    pub idle_for_secs: u64,
    pub rss_mb: f64,
    pub meta: Option<GgufMetadata>,
    pub sample_tensors: Vec<TensorInfo>,
}

struct InnerState {
    gguf_path: PathBuf,
    mapped: Option<MappedGguf>,
    last_used: Instant,
}

#[derive(Clone)]
pub struct SiliconRuntime {
    idle_timeout_secs: u64,
    inner: Arc<Mutex<InnerState>>,
}

impl SiliconRuntime {
    pub fn new(default_gguf_path: PathBuf, idle_timeout_secs: u64) -> Self {
        Self {
            idle_timeout_secs,
            inner: Arc::new(Mutex::new(InnerState {
                gguf_path: default_gguf_path,
                mapped: None,
                last_used: Instant::now(),
            })),
        }
    }

    pub fn set_gguf_path(&self, path: PathBuf) -> Result<GgufMetadata, String> {
        let model = MappedGguf::open(&path)?;
        let meta = model.meta.clone();
        let mut st = self.inner.lock().map_err(|_| "lock failed".to_string())?;
        st.gguf_path = path;
        st.mapped = Some(model);
        st.last_used = Instant::now();
        Ok(meta)
    }

    pub fn generate(&self, prompt: &str, max_new_tokens: usize) -> Result<GenerateReport, String> {
        let mut st = self.inner.lock().map_err(|_| "lock failed".to_string())?;
        if !st.gguf_path.is_file() {
            return Err(format!("GGUF not found at {}", st.gguf_path.display()));
        }
        if st.mapped.is_none() {
            st.mapped = Some(MappedGguf::open(&st.gguf_path)?);
        }
        st.last_used = Instant::now();
        let model = st.mapped.as_ref().unwrap();
        generate_bitnet(model, prompt, max_new_tokens)
    }

    pub fn run_gguf_ternary_pass(&self, tensor_name: Option<&str>) -> Result<GgufBenchReport, String> {
        let mut st = self.inner.lock().map_err(|_| "lock failed".to_string())?;
        if !st.gguf_path.is_file() {
            generate_demo_bitnet_gguf(&st.gguf_path, 2560, 6912)?;
        }
        if st.mapped.is_none() {
            st.mapped = Some(MappedGguf::open(&st.gguf_path)?);
        }
        st.last_used = Instant::now();

        let model = st.mapped.as_ref().unwrap();
        let tensor = match tensor_name {
            Some(n) if !n.trim().is_empty() => model
                .tensor_by_name(n.trim())
                .ok_or_else(|| format!("Tensor '{n}' not found in GGUF"))?,
            _ => model
                .first_ternary_tensor()
                .ok_or_else(|| "No 2D BitNet I2_S (36) or TQ2_0 (35) tensor found in GGUF".to_string())?,
        }
        .clone();

        let cols = tensor.dims[0] as usize;
        let rows = tensor.dims[1] as usize;
        let input: Vec<i8> = (0..cols).map(|i| ((i % 127) as i8).wrapping_sub(63)).collect();
        let mut out_scalar = vec![0.0f32; rows];
        let mut out_simd = vec![0.0f32; rows];

        let _ = model.matvec_ternary_i8(&tensor, &input, &mut out_simd)?;

        let t_scalar = Instant::now();
        let (sum_scalar, _) = model.matvec_ternary_i8_scalar(&tensor, &input, &mut out_scalar)?;
        let scalar_dur = t_scalar.elapsed();

        let t_simd = Instant::now();
        let (sum_simd, scale) = model.matvec_ternary_i8(&tensor, &input, &mut out_simd)?;
        let simd_dur = t_simd.elapsed();

        let total_weights = rows * cols;
        let elapsed_ms = simd_dur.as_secs_f64() * 1000.0;
        let gops_per_sec = (total_weights as f64 / 1e9) / simd_dur.as_secs_f64().max(1e-9);
        let scalar_elapsed_ms = scalar_dur.as_secs_f64() * 1000.0;
        let scalar_gops_per_sec = (total_weights as f64 / 1e9) / scalar_dur.as_secs_f64().max(1e-9);
        let speedup_x = scalar_dur.as_secs_f64() / simd_dur.as_secs_f64().max(1e-9);

        let tensor_mb = tensor.byte_len as f64 / (1024.0 * 1024.0);
        let fp32_mb = (total_weights * 4) as f64 / (1024.0 * 1024.0);
        let checksum_match = (sum_simd - sum_scalar).abs() < 1e-3;

        Ok(GgufBenchReport {
            gguf_path: st.gguf_path.display().to_string(),
            model_name: model.meta.model_name.clone(),
            architecture: model.meta.architecture.clone(),
            tensor_name: tensor.name,
            quant_type: tensor.type_name,
            dims: tensor.dims,
            total_weights,
            tensor_mb: (tensor_mb * 100.0).round() / 100.0,
            fp32_equivalent_mb: (fp32_mb * 100.0).round() / 100.0,
            compression_ratio: ((fp32_mb / tensor_mb.max(0.001)) * 10.0).round() / 10.0,
            tensor_scale: scale,
            simd_backend: active_simd_backend().into(),
            elapsed_ms: (elapsed_ms * 100.0).round() / 100.0,
            gops_per_sec: (gops_per_sec * 100.0).round() / 100.0,
            scalar_elapsed_ms: (scalar_elapsed_ms * 100.0).round() / 100.0,
            scalar_gops_per_sec: (scalar_gops_per_sec * 100.0).round() / 100.0,
            speedup_x: (speedup_x * 100.0).round() / 100.0,
            checksum: (sum_simd * 100.0).round() / 100.0,
            checksum_match,
            rss_mb_after: read_process_rss_mb(),
        })
    }

    pub fn unmap_now(&self) -> bool {
        if let Ok(mut st) = self.inner.lock() {
            let was = st.mapped.is_some();
            st.mapped = None;
            return was;
        }
        false
    }

    pub fn reap_if_idle(&self) -> bool {
        if let Ok(mut st) = self.inner.lock() {
            if st.mapped.is_some() && st.last_used.elapsed().as_secs() >= self.idle_timeout_secs {
                st.mapped = None;
                return true;
            }
        }
        false
    }

    pub fn status(&self) -> SiliconStatus {
        let st = self.inner.lock().unwrap();
        let backend = active_simd_backend().to_string();
        match &st.mapped {
            Some(m) => SiliconStatus {
                mapped: true,
                gguf_path: st.gguf_path.display().to_string(),
                file_mb: ((m.meta.file_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
                architecture: m.meta.architecture.clone(),
                model_name: m.meta.model_name.clone(),
                tensor_count: m.meta.tensor_count,
                simd_backend: backend,
                idle_timeout_secs: self.idle_timeout_secs,
                idle_for_secs: st.last_used.elapsed().as_secs(),
                rss_mb: read_process_rss_mb(),
                meta: Some(m.meta.clone()),
                sample_tensors: m.tensors.iter().take(12).cloned().collect(),
            },
            None => SiliconStatus {
                mapped: false,
                gguf_path: st.gguf_path.display().to_string(),
                file_mb: 0.0,
                architecture: "unmapped".into(),
                model_name: Path::new(&st.gguf_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("none")
                    .into(),
                tensor_count: 0,
                simd_backend: backend,
                idle_timeout_secs: self.idle_timeout_secs,
                idle_for_secs: 0,
                rss_mb: read_process_rss_mb(),
                meta: None,
                sample_tensors: Vec::new(),
            },
        }
    }
}

pub fn read_process_rss_mb() -> f64 {
    let Ok(txt) = fs::read_to_string("/proc/self/status") else { return 0.0 };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<f64>() {
                    return ((kb / 1024.0) * 100.0).round() / 100.0;
                }
            }
        }
    }
    0.0
}
