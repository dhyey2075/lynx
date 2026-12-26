use anyhow::{Context, Result, anyhow, bail};
use half::f16;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::{Tensor, TensorElementType, Value, ValueType};
use std::path::Path;
use std::sync::OnceLock;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

fn ort_env() -> Result<&'static Environment> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init()
        .with_name("imgsearch")
        .build()
        .map_err(|e| anyhow!("Failed to initialize ONNX Runtime environment: {e}"))?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV.get().expect("ORT environment initialized"))
}

use crate::manifest::Manifest;
use crate::preprocess::{TextTokenizer, l2_normalize};

pub struct TextEncoder {
    session: Session,
    tokenizer: TextTokenizer,
    dim: usize,
    provider: String,
    input_ids_name: String,
    attention_mask_name: Option<String>,
    output_name: String,
    output_is_f16: bool,
}

impl TextEncoder {
    pub fn load(models_dir: &Path, manifest: &Manifest) -> Result<Self> {
        let model_path = manifest.text_path(models_dir);
        let tok_path = manifest.tokenizer_path(models_dir);

        if !model_path.is_file() {
            bail!("Text model not found at {}", model_path.display());
        }
        if !tok_path.is_file() {
            bail!("Tokenizer not found at {}", tok_path.display());
        }

        let tokenizer = TextTokenizer::from_manifest(&tok_path, manifest)?;

        let session = Session::builder(ort_env()?)
            .map_err(|e| anyhow!("Failed to create ORT session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set ORT optimization level: {e}"))?
            .commit_from_file(&model_path)
            .map_err(|e| anyhow!("Failed to load text model {}: {e}", model_path.display()))?;

        let (input_ids_name, attention_mask_name) = inspect_text_inputs(&session)?;
        let (output_name, output_is_f16) = inspect_embedding_output(&session, "pooler_output", "text_embeds")?;

        tracing::info!(
            "Loaded text encoder {} (provider=CPU, inputs=[{}, {:?}], output={}, f16_out={})",
            model_path.display(),
            input_ids_name,
            attention_mask_name,
            output_name,
            output_is_f16
        );

        Ok(Self {
            session,
            tokenizer,
            dim: manifest.dim,
            provider: "CPU".to_string(),
            input_ids_name,
            attention_mask_name,
            output_name,
            output_is_f16,
        })
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn encode(&mut self, query: &str) -> Result<Vec<f32>> {
        let (input_ids, attention_mask) = self.tokenizer.encode(query)?;
        let seq_len = input_ids.len();

        let ids_tensor = Tensor::from_array(([1usize, seq_len], input_ids))
            .map_err(|e| anyhow!("Failed to build input_ids tensor: {e}"))?;

        let mut inputs = ort::inputs![
            self.input_ids_name.as_str() => ids_tensor,
        ];
        if let Some(mask_name) = &self.attention_mask_name {
            let mask_tensor = Tensor::from_array(([1usize, seq_len], attention_mask))
                .map_err(|e| anyhow!("Failed to build attention_mask tensor: {e}"))?;
            inputs.push((mask_name.as_str().into(), mask_tensor.into()));
        }

        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| anyhow!("Text encoder inference failed: {e}"))?;

        let out_val = outputs
            .get(&self.output_name)
            .ok_or_else(|| anyhow!("Missing output tensor '{}'", self.output_name))?;

        let mut emb = extract_embedding_batch(out_val, 1, self.dim, self.output_is_f16)?;
        l2_normalize(&mut emb);
        Ok(emb)
    }
}

pub struct VisionEncoder {
    session: Session,
    image_size: usize,
    dim: usize,
    provider: String,
    input_name: String,
    input_is_f16: bool,
    output_name: String,
    output_is_f16: bool,
}

impl VisionEncoder {
    /// Load the vision encoder.
    /// When `use_cpu` is false, requires GPU acceleration (CUDA on Windows/Linux, CoreML Metal on macOS)
    /// with NO silent CPU fallback.
    pub fn load(models_dir: &Path, manifest: &Manifest, use_cpu: bool) -> Result<Self> {
        let model_path = manifest.vision_path(models_dir);
        if !model_path.is_file() {
            bail!("Vision model not found at {}", model_path.display());
        }

        let mut builder = Session::builder(ort_env()?)
            .map_err(|e| anyhow!("Failed to create ORT session builder: {e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set ORT optimization level: {e}"))?;

        let provider = if use_cpu {
            "CPU".to_string()
        } else {
            #[cfg(feature = "cuda")]
            {
                use ort::ep::{CUDA, ExecutionProvider};
                let cuda_ep = CUDA::default();
                if !CUDA::is_available().unwrap_or(false) {
                    bail!(
                        "CUDA execution provider is not available. Ensure CUDA 13, matching cuDNN 9, and NVIDIA drivers are installed (and DLLs are on PATH), or pass --cpu explicitly."
                    );
                }
                builder = builder
                    .with_execution_providers([cuda_ep.build().error_on_failure()])
                    .map_err(|e| {
                        anyhow!(
                            "Failed to register CUDA execution provider (refusing silent CPU fallback). Pass --cpu to run on CPU explicitly. Details: {e}"
                        )
                    })?;
                "CUDA".to_string()
            }
            #[cfg(all(feature = "coreml", not(feature = "cuda")))]
            {
                use ort::ep::coreml::{ComputeUnits, CoreML, ModelFormat};
                use ort::ep::ExecutionProvider;
                if !CoreML::is_available().unwrap_or(false) {
                    bail!(
                        "CoreML (Metal GPU) execution provider is not available on this system. Pass --cpu explicitly to run on CPU."
                    );
                }
                let cache_dir = models_dir.join("coreml_cache");
                let _ = std::fs::create_dir_all(&cache_dir);
                let coreml_ep = CoreML::default()
                    .with_compute_units(ComputeUnits::CPUAndGPU)
                    .with_model_format(ModelFormat::MLProgram)
                    .with_low_precision_accumulation_on_gpu(true)
                    .with_model_cache_dir(cache_dir.display());
                builder = builder
                    .with_execution_providers([coreml_ep.build().error_on_failure()])
                    .map_err(|e| {
                        anyhow!(
                            "Failed to register CoreML (Metal GPU) execution provider (refusing silent CPU fallback). Pass --cpu to run on CPU explicitly. Details: {e}"
                        )
                    })?;
                "CoreML (Metal)".to_string()
            }
            #[cfg(all(not(feature = "cuda"), not(feature = "coreml")))]
            {
                bail!(
                    "This binary was built without a GPU execution provider (`cuda` or `coreml`). Pass --cpu explicitly."
                );
            }
        };

        let session = builder
            .commit_from_file(&model_path)
            .map_err(|e| {
                anyhow!(
                    "Failed to load vision model {} on {}: {e}",
                    model_path.display(),
                    provider
                )
            })?;

        let (input_name, input_is_f16) = inspect_vision_input(&session)?;
        let (output_name, output_is_f16) =
            inspect_embedding_output(&session, "pooler_output", "image_embeds")?;

        tracing::info!(
            "Loaded vision encoder {} (provider={}, input={}, f16_in={}, output={}, f16_out={})",
            model_path.display(),
            provider,
            input_name,
            input_is_f16,
            output_name,
            output_is_f16
        );

        Ok(Self {
            session,
            image_size: manifest.image_size,
            dim: manifest.dim,
            provider,
            input_name,
            input_is_f16,
            output_name,
            output_is_f16,
        })
    }

    pub fn provider(&self) -> &str {
        &self.provider
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Encode a batch of NCHW float32 images of shape `[batch_size, 3, image_size, image_size]`.
    /// Returns flattened L2-normalized float32 embeddings of shape `[batch_size, dim]`.
    pub fn encode_batch(&mut self, batch_nchw: &[f32], batch_size: usize) -> Result<Vec<f32>> {
        let expected = batch_size * 3 * self.image_size * self.image_size;
        if batch_nchw.len() != expected {
            bail!(
                "Invalid batch buffer length: got {}, expected {} (batch_size={batch_size})",
                batch_nchw.len(),
                expected
            );
        }

        let shape = [batch_size, 3usize, self.image_size, self.image_size];
        let inputs = if self.input_is_f16 {
            let f16_data: Vec<f16> = batch_nchw.iter().map(|&v| f16::from_f32(v)).collect();
            let tensor = Tensor::from_array((shape, f16_data))
                .map_err(|e| anyhow!("Failed to create f16 pixel_values tensor: {e}"))?;
            ort::inputs![self.input_name.as_str() => tensor]
        } else {
            let tensor = Tensor::from_array((shape, batch_nchw.to_vec()))
                .map_err(|e| anyhow!("Failed to create f32 pixel_values tensor: {e}"))?;
            ort::inputs![self.input_name.as_str() => tensor]
        };

        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| anyhow!("Vision encoder inference failed: {e}"))?;

        let out_val = outputs
            .get(&self.output_name)
            .ok_or_else(|| anyhow!("Missing output tensor '{}'", self.output_name))?;

        let mut embs = extract_embedding_batch(out_val, batch_size, self.dim, self.output_is_f16)?;
        for chunk in embs.chunks_exact_mut(self.dim) {
            l2_normalize(chunk);
        }
        Ok(embs)
    }
}

pub fn is_oom_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}").to_ascii_lowercase();
    msg.contains("out of memory")
        || msg.contains("cuda_error_out_of_memory")
        || msg.contains("bfcarena")
        || msg.contains("failed to allocate memory")
        || msg.contains("cudamalloc")
}

fn inspect_vision_input(session: &Session) -> Result<(String, bool)> {
    let input = session
        .inputs()
        .first()
        .ok_or_else(|| anyhow!("Vision model has no inputs"))?;
    let name = input.name().to_string();
    let is_f16 = match input.dtype() {
        ValueType::Tensor { ty, .. } => matches!(ty, TensorElementType::Float16),
        _ => false,
    };
    Ok((name, is_f16))
}

fn inspect_text_inputs(session: &Session) -> Result<(String, Option<String>)> {
    let mut input_ids = None;
    let mut attention_mask = None;
    for inp in session.inputs() {
        let name = inp.name();
        if name.contains("input_ids") {
            input_ids = Some(name.to_string());
        } else if name.contains("attention_mask") {
            attention_mask = Some(name.to_string());
        }
    }
    let ids_name = input_ids
        .or_else(|| session.inputs().first().map(|i| i.name().to_string()))
        .ok_or_else(|| anyhow!("Text model has no inputs"))?;
    Ok((ids_name, attention_mask))
}

fn inspect_embedding_output(
    session: &Session,
    preferred_a: &str,
    preferred_b: &str,
) -> Result<(String, bool)> {
    let mut chosen = None;
    for out in session.outputs() {
        let n = out.name();
        if n == preferred_a || n == preferred_b {
            chosen = Some(out);
            break;
        }
    }
    let out = chosen
        .or_else(|| session.outputs().first())
        .ok_or_else(|| anyhow!("Model has no outputs"))?;
    let name = out.name().to_string();
    let is_f16 = match out.dtype() {
        ValueType::Tensor { ty, .. } => matches!(ty, TensorElementType::Float16),
        _ => false,
    };
    Ok((name, is_f16))
}

fn extract_embedding_batch(
    value: &Value,
    batch_size: usize,
    dim: usize,
    is_f16: bool,
) -> Result<Vec<f32>> {
    if is_f16 {
        let (shape, data) = value
            .try_extract_tensor::<f16>()
            .context("Failed to extract f16 output tensor")?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        slice_to_batch_f32(&dims, data.len(), batch_size, dim, |i| data[i].to_f32())
    } else {
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .context("Failed to extract f32 output tensor")?;
        let dims: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        slice_to_batch_f32(&dims, data.len(), batch_size, dim, |i| data[i])
    }
}

fn slice_to_batch_f32<F>(
    dims: &[usize],
    len: usize,
    batch_size: usize,
    dim: usize,
    get: F,
) -> Result<Vec<f32>>
where
    F: Fn(usize) -> f32,
{
    match dims {
        [b, d] if *b == batch_size && *d == dim => {
            let mut out = Vec::with_capacity(batch_size * dim);
            for i in 0..len {
                out.push(get(i));
            }
            Ok(out)
        }
        [b, seq, d] if *b == batch_size && *d == dim && *seq > 0 => {
            // Fallback: take the last token of last_hidden_state if no pooled output exists.
            let mut out = Vec::with_capacity(batch_size * dim);
            for bi in 0..batch_size {
                let offset = (bi * seq + (seq - 1)) * dim;
                for di in 0..dim {
                    out.push(get(offset + di));
                }
            }
            Ok(out)
        }
        other => bail!("Unexpected embedding output shape {other:?} (expected [{batch_size}, {dim}])"),
    }
}
