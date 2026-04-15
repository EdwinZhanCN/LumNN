use ort::{ep, ep::ExecutionProviderDispatch, init};
use std::sync::OnceLock;
use thiserror::Error;

static ORT_ENV_MODE: OnceLock<OrtEnvMode> = OnceLock::new();

type ExecutionProviderPlan = (Vec<ExecutionProviderDispatch>, Vec<&'static str>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OrtEnvMode {
    CpuOnly,
    Accelerated,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OrtEnvInitError {
    #[error(
        "accelerated ONNX Runtime initialization requested on unsupported target `{target}`; expected one of TensorRT/CUDA on Linux/Windows x86_64 or Linux aarch64, DirectML on Windows, XNNPACK on x86_64/aarch64/arm Linux or Android, or CoreML on Apple targets"
    )]
    UnsupportedTarget { target: String },
    #[error(
        "ONNX Runtime environment is already initialized for CPU-only execution; accelerated execution must be configured before any session or default environment is created"
    )]
    AlreadyInitializedCpuOnly,
    #[error(
        "ONNX Runtime environment was already configured before lumnn could commit its execution-provider configuration"
    )]
    AlreadyConfigured,
}

pub fn init_ort_env(accelerated: bool) -> Result<(), OrtEnvInitError> {
    let requested_mode = if accelerated {
        OrtEnvMode::Accelerated
    } else {
        OrtEnvMode::CpuOnly
    };

    if let Some(existing_mode) = ORT_ENV_MODE.get().copied() {
        return match (existing_mode, requested_mode) {
            (OrtEnvMode::CpuOnly, OrtEnvMode::Accelerated) => {
                Err(OrtEnvInitError::AlreadyInitializedCpuOnly)
            }
            _ => Ok(()),
        };
    }

    tracing::info!("Initializing ONNX Runtime global environment...");

    let mut builder = init().with_name("lumnn_ort_backend");

    if accelerated {
        let (execution_providers, provider_names) = accelerated_execution_providers()?;
        tracing::info!(
            providers = ?provider_names,
            "Preparing native accelerated execution..."
        );
        builder = builder.with_execution_providers(execution_providers);
    }

    if !builder.commit() {
        return Err(OrtEnvInitError::AlreadyConfigured);
    }

    let _ = ORT_ENV_MODE.set(requested_mode);
    Ok(())
}

fn accelerated_execution_providers() -> Result<ExecutionProviderPlan, OrtEnvInitError> {
    let mut providers = Vec::new();
    let mut provider_names = Vec::new();

    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    {
        providers.push(ep::TensorRT::default().build());
        provider_names.push("TensorRT");
    }

    #[cfg(target_os = "windows")]
    {
        providers.push(ep::DirectML::default().build());
        provider_names.push("DirectML");
    }

    #[cfg(any(
        all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ),
        all(target_os = "windows", target_arch = "x86_64")
    ))]
    {
        providers.push(ep::CUDA::default().build());
        provider_names.push("CUDA");
    }

    #[cfg(target_vendor = "apple")]
    {
        providers.push(ep::CoreML::default().build());
        provider_names.push("CoreML");
    }

    #[cfg(any(
        target_arch = "aarch64",
        all(target_arch = "arm", any(target_os = "linux", target_os = "android")),
        target_arch = "x86_64"
    ))]
    {
        providers.push(ep::XNNPACK::default().build());
        provider_names.push("XNNPACK");
    }

    if providers.is_empty() {
        return Err(OrtEnvInitError::UnsupportedTarget {
            target: target_triple(),
        });
    }

    Ok((providers, provider_names))
}

fn target_triple() -> String {
    format!(
        "{}-{}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        std::env::consts::FAMILY
    )
}
