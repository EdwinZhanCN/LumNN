use crate::core::packet::{HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Default)]
pub struct MLContextOptions;

#[derive(Debug)]
struct MLRuntime {
    accelerated: bool,
}

static SHARED_RUNTIME: OnceLock<Result<Arc<MLRuntime>, String>> = OnceLock::new();

/// Shared execution environment for machine-learning workloads.
///
/// A context owns no graph structure by itself. It provides access to the shared runtime
/// and acts as the factory / ownership domain for packets that flow between nodes.
#[derive(Debug, Clone)]
pub struct MLContext {
    runtime: Arc<MLRuntime>,
}

impl MLContext {
    pub fn new(_options: MLContextOptions) -> Result<Arc<Self>, String> {
        let runtime = shared_runtime()?;
        Ok(Arc::new(Self { runtime }))
    }

    pub fn accelerated(&self) -> bool {
        self.runtime.accelerated
    }

    pub fn packet_from_host_tensor(
        self: &Arc<Self>,
        descriptor: MLPacketDescriptor,
        tensor: HostTensor,
    ) -> Result<MLPacket, String> {
        MLPacket::from_host_tensor(Arc::clone(self), descriptor, tensor)
    }

    pub fn packet_from_f32(
        self: &Arc<Self>,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<MLPacket, String> {
        self.packet_from_host_tensor(
            MLPacketDescriptor {
                dtype: MLPacketDataType::Float32,
                shape,
            },
            HostTensor::Float32(data),
        )
    }
}

fn shared_runtime() -> Result<Arc<MLRuntime>, String> {
    match SHARED_RUNTIME.get_or_init(|| initialize_runtime().map(Arc::new)) {
        Ok(runtime) => Ok(Arc::clone(runtime)),
        Err(err) => Err(err.clone()),
    }
}

fn initialize_runtime() -> Result<MLRuntime, String> {
    crate::ort::env::init_ort_env(false)
        .map_err(|err| format!("failed to initialize CPU-only ONNX Runtime: {err}"))?;
    Ok(MLRuntime { accelerated: false })
}
