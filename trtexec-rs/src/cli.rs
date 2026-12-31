use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::Parser;
use clap_complete::Shell;

#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// ONNX (.onnx) or WebNN (.webnn) files to compile and execute
    pub inputs: Vec<PathBuf>,

    /// Directory to store/cache engines
    #[arg(long, value_enum)]
    pub engine_dir: PathBuf,

    /// Save engine to file path
    #[arg(long, short)]
    pub save_engine: Vec<PathBuf>,

    /// Generate shell completion to stdout
    #[arg(long, value_enum)]
    pub shell_completion: Option<Shell>,

    /// Number of inferences
    #[arg(long, short, default_value_t = 100)]
    pub num_inferences: u64,

    /// Use cuda graphs
    #[arg(long)]
    pub cuda_graph: bool,

    /// Don't use engines from cache
    #[arg(long)]
    pub no_cache: bool,

    /// Expose all WebNN constants as engine inputs
    ///
    /// This option is only valid when every input is a WebNN (.webnn) file.
    #[arg(long)]
    pub weights_as_inputs: bool,

    /// Don't run inference
    #[arg(long)]
    pub skip_inference: bool,

    /// Which CUDA device index to use
    #[arg(long, default_value_t = 0)]
    pub cuda_device_idx: usize,

    /// Fail on dynamic input shapes instead of prompting (for scripts/CI)
    #[arg(long)]
    pub non_interactive: bool,

    #[cfg(unix)]
    #[arg(short, long)]
    /// Capture TensorRT API usage to JSON for possible later replay
    ///
    /// See <https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/inference-library/capture-replay.html#capture-replay>
    pub api_capture: Option<PathBuf>,

    /// Report layer time
    #[arg(long)]
    pub report_layer_time: bool,

    /// Write TensorRT layer timing profile JSON (trtexec-style); implies layer profiling
    #[arg(long, value_name = "PATH")]
    pub profile_json: Option<PathBuf>,
}

pub(super) fn is_webnn_path(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|extension| extension.to_str()),
        Some("webnn")
    )
}

pub(super) fn validate_model_inputs(
    weights_as_inputs: bool,
    inputs: &[impl AsRef<Path>],
) -> Result<()> {
    if let Some(path) = inputs.iter().map(AsRef::as_ref).find(|path| {
        path.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
    }) {
        bail!("Unsupported model {}. Use .webnn or .onnx", path.display());
    }
    if weights_as_inputs
        && (inputs.is_empty() || inputs.iter().any(|path| !is_webnn_path(path.as_ref())))
    {
        bail!("--weights-as-inputs is only valid with WebNN (.webnn) input files");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_model_inputs;

    #[test]
    fn validate_model_input_extensions() {
        for promote in [true, false] {
            validate_model_inputs(promote, &["a.webnn", "b.webnn"]).unwrap();
            for path in ["graph.json", "graph.JSON"] {
                assert!(validate_model_inputs(promote, &["a.webnn", path]).is_err());
            }
        }
        validate_model_inputs(false, &["a.onnx"]).unwrap();
        validate_model_inputs(false, &["a.webnn", "b.onnx"]).unwrap();
        assert!(validate_model_inputs(true, &[] as &[&str]).is_err());
        assert!(validate_model_inputs(true, &["a.webnn", "b.onnx"]).is_err());
        assert!(validate_model_inputs(true, &["a.onnx"]).is_err());
    }
}
