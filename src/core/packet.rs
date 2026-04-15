use crate::core::context::MLContext;
use half::f16;
use std::{any::Any, sync::Arc};
use tokio::sync::Mutex;

/// Supported data types for machine learning packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MLPacketDataType {
    Float32,
    Float16,
    Int32,
    Uint32,
    Int64,
    Uint64,
    Int8,
    Uint8,
}

impl MLPacketDataType {
    /// Returns the size in bytes of one element of this data type.
    pub fn byte_size(&self) -> usize {
        match self {
            MLPacketDataType::Float32 | MLPacketDataType::Int32 | MLPacketDataType::Uint32 => 4,
            MLPacketDataType::Float16 => 2,
            MLPacketDataType::Int64 | MLPacketDataType::Uint64 => 8,
            MLPacketDataType::Int8 | MLPacketDataType::Uint8 => 1,
        }
    }
}

/// Describes the data type and shape of an MLPacket.
#[derive(Debug, Clone)]
pub struct MLPacketDescriptor {
    pub dtype: MLPacketDataType,
    pub shape: Vec<usize>,
}

impl MLPacketDescriptor {
    /// Returns the total number of elements in the tensor described by this descriptor.
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// Returns the total byte length of the tensor described by this descriptor.
    pub fn byte_length(&self) -> usize {
        self.element_count() * self.dtype.byte_size()
    }

    /// 校验当前描述符是否能接受另一个实际描述符。
    ///
    /// 这里把 `self` 视为契约中的“期望值”，`actual` 视为运行时收到的真实数据描述。
    pub fn validate_compatibility(&self, actual: &Self, packet_name: &str) -> Result<(), String> {
        if actual.dtype != self.dtype {
            return Err(format!(
                "input `{packet_name}` dtype mismatch: expected {:?}, got {:?}",
                self.dtype, actual.dtype
            ));
        }

        if actual.shape != self.shape {
            return Err(format!(
                "input `{packet_name}` shape mismatch: expected {:?}, got {:?}",
                self.shape, actual.shape
            ));
        }

        Ok(())
    }
}

/// Represents the runtime type where the packet payload resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimeType {
    Cpu,
    Ort(&'static str),
    Unknown,
}

/// A tensor stored in host memory, supporting various data types.
#[derive(Debug, Clone)]
pub enum HostTensor {
    Float32(Vec<f32>),
    Float16(Vec<f16>),
    Int32(Vec<i32>),
    Uint32(Vec<u32>),
    Int64(Vec<i64>),
    Uint64(Vec<u64>),
    Int8(Vec<i8>),
    Uint8(Vec<u8>),
}

impl HostTensor {
    /// Returns the data type of this host tensor.
    pub fn dtype(&self) -> MLPacketDataType {
        match self {
            HostTensor::Float32(_) => MLPacketDataType::Float32,
            HostTensor::Float16(_) => MLPacketDataType::Float16,
            HostTensor::Int32(_) => MLPacketDataType::Int32,
            HostTensor::Uint32(_) => MLPacketDataType::Uint32,
            HostTensor::Int64(_) => MLPacketDataType::Int64,
            HostTensor::Uint64(_) => MLPacketDataType::Uint64,
            HostTensor::Int8(_) => MLPacketDataType::Int8,
            HostTensor::Uint8(_) => MLPacketDataType::Uint8,
        }
    }

    /// Returns the number of elements in this tensor.
    pub fn element_count(&self) -> usize {
        match self {
            HostTensor::Float32(values) => values.len(),
            HostTensor::Float16(values) => values.len(),
            HostTensor::Int32(values) => values.len(),
            HostTensor::Uint32(values) => values.len(),
            HostTensor::Int64(values) => values.len(),
            HostTensor::Uint64(values) => values.len(),
            HostTensor::Int8(values) => values.len(),
            HostTensor::Uint8(values) => values.len(),
        }
    }

    /// Validates that this tensor matches the given descriptor.
    pub fn validate_against(
        &self,
        descriptor: &MLPacketDescriptor,
        packet_name: &str,
    ) -> Result<(), String> {
        if self.dtype() != descriptor.dtype {
            return Err(format!(
                "input `{packet_name}` payload dtype mismatch: expected {:?}, got {:?}",
                descriptor.dtype,
                self.dtype()
            ));
        }

        if self.element_count() != descriptor.element_count() {
            return Err(format!(
                "input `{packet_name}` element count mismatch: expected {}, got {}",
                descriptor.element_count(),
                self.element_count()
            ));
        }

        Ok(())
    }

    /// Creates a HostTensor from a boxed Any, given the data type.
    pub fn from_any(
        data: Box<dyn Any + Send + Sync>,
        dtype: MLPacketDataType,
    ) -> Result<Self, String> {
        match dtype {
            MLPacketDataType::Float32 => downcast_boxed_vec::<f32>(data).map(HostTensor::Float32),
            MLPacketDataType::Float16 => downcast_boxed_vec::<f16>(data).map(HostTensor::Float16),
            MLPacketDataType::Int32 => downcast_boxed_vec::<i32>(data).map(HostTensor::Int32),
            MLPacketDataType::Uint32 => downcast_boxed_vec::<u32>(data).map(HostTensor::Uint32),
            MLPacketDataType::Int64 => downcast_boxed_vec::<i64>(data).map(HostTensor::Int64),
            MLPacketDataType::Uint64 => downcast_boxed_vec::<u64>(data).map(HostTensor::Uint64),
            MLPacketDataType::Int8 => downcast_boxed_vec::<i8>(data).map(HostTensor::Int8),
            MLPacketDataType::Uint8 => downcast_boxed_vec::<u8>(data).map(HostTensor::Uint8),
        }
    }
}

/// Trait for payloads in an MLPacket that can be materialized as host tensors.
pub trait PacketPayload: Send + Sync + Any {
    /// Returns the runtime type of this payload.
    fn runtime(&self) -> RuntimeType;
    /// Returns this payload as a reference to Any.
    fn as_any(&self) -> &(dyn Any + Send + Sync);
    /// Consumes this payload into a Box<Any>.
    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync>;
    /// Converts this payload to a host tensor.
    fn to_host_tensor(&self) -> Result<HostTensor, String>;
}

impl PacketPayload for HostTensor {
    fn runtime(&self) -> RuntimeType {
        RuntimeType::Cpu
    }

    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any + Send + Sync> {
        self
    }

    fn to_host_tensor(&self) -> Result<HostTensor, String> {
        Ok(self.clone())
    }
}

/// A packet containing machine learning data, including descriptor and payload.
pub struct MLPacket {
    pub descriptor: MLPacketDescriptor,
    context: Arc<MLContext>,
    data: Mutex<Option<Box<dyn PacketPayload>>>,
}

impl MLPacket {
    /// Creates a new MLPacket from raw data.
    pub fn new(
        context: Arc<MLContext>,
        descriptor: MLPacketDescriptor,
        data: Box<dyn Any + Send + Sync>,
    ) -> Result<Self, String> {
        let host_tensor = HostTensor::from_any(data, descriptor.dtype)?;
        host_tensor.validate_against(&descriptor, "packet")?;

        Ok(Self::from_payload(
            context,
            descriptor,
            Box::new(host_tensor),
        ))
    }

    /// Creates a new MLPacket from a host tensor.
    pub fn from_host_tensor(
        context: Arc<MLContext>,
        descriptor: MLPacketDescriptor,
        tensor: HostTensor,
    ) -> Result<Self, String> {
        tensor.validate_against(&descriptor, "packet")?;
        Ok(Self::from_payload(context, descriptor, Box::new(tensor)))
    }

    /// Creates a new MLPacket from a payload.
    pub fn from_payload(
        context: Arc<MLContext>,
        descriptor: MLPacketDescriptor,
        payload: Box<dyn PacketPayload>,
    ) -> Self {
        Self {
            descriptor,
            context,
            data: Mutex::new(Some(payload)),
        }
    }

    /// Destroys the payload in this packet.
    pub async fn destroy(&self) {
        let mut data_guard = self.data.lock().await;
        *data_guard = None;
    }

    /// Returns the runtime type of the current payload, allowing the caller to dispatch fast or slow paths.
    pub async fn runtime(&self) -> Result<RuntimeType, String> {
        let data_guard = self.data.lock().await;
        let payload = data_guard
            .as_ref()
            .ok_or_else(|| "MLPacket payload has already been destroyed".to_string())?;
        Ok(payload.runtime())
    }

    /// Materializes the current payload into a standard host tensor.
    /// For payloads that are already host tensors, this is just a lightweight clone.
    /// For backend-specific payloads, this may trigger actual data transfer.
    pub async fn to_host_tensor(&self) -> Result<HostTensor, String> {
        let data_guard = self.data.lock().await;
        let payload = data_guard
            .as_ref()
            .ok_or_else(|| "MLPacket payload has already been destroyed".to_string())?;
        payload.to_host_tensor()
    }

    /// Consumes the current packet and returns the context, descriptor, and underlying payload.
    pub fn into_parts(
        self,
    ) -> Result<(Arc<MLContext>, MLPacketDescriptor, Box<dyn PacketPayload>), String> {
        let Self {
            descriptor,
            context,
            data,
        } = self;

        let payload = data
            .into_inner()
            .ok_or_else(|| "MLPacket payload has already been destroyed".to_string())?;

        Ok((context, descriptor, payload))
    }
}

/// Attempts to downcast a boxed Any to a Vec<T>.
fn downcast_boxed_vec<T: Send + Sync + 'static>(
    data: Box<dyn Any + Send + Sync>,
) -> Result<Vec<T>, String> {
    match data.downcast::<Vec<T>>() {
        Ok(values) => Ok(*values),
        Err(data) => match data.downcast::<Box<[T]>>() {
            Ok(values) => Ok(Vec::from(*values)),
            Err(_) => Err("payload type does not match descriptor dtype".to_string()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::context::{MLContext, MLContextOptions};
    use std::sync::Arc;

    fn test_context() -> Arc<MLContext> {
        MLContext::new(MLContextOptions::default()).expect("context creation should succeed")
    }

    #[test]
    fn test_descriptor_memory_size() {
        let desc = MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![1, 3, 224, 224], // Mock Image Input
        };
        assert_eq!(desc.element_count(), 150528);
        assert_eq!(desc.byte_length(), 602112); // 150528 * 4 bytes
    }

    #[test]
    fn test_packet_any_downcast() {
        // 1. Prepare data (simulating an image tensor read from external source)
        let raw_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];

        // 2. Pack: Put into Packet
        let desc = MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![1, 4],
        };
        let packet = MLPacket::new(test_context(), desc, Box::new(raw_data))
            .expect("packet creation should succeed");

        // 3. Unpack: Simulate the next node taking data (using async block for testing)
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let data_guard = packet.data.lock().await;

            // 确保里面有数据
            let payload = data_guard.as_ref().expect("Packet data should not be None");
            let any_data = payload.as_any();

            // 核心测试：尝试把它强转回 Vec<f32>
            let extracted = any_data
                .downcast_ref::<HostTensor>()
                .expect("Downcast to HostTensor failed!");

            match extracted {
                HostTensor::Float32(values) => {
                    assert_eq!(values[0], 1.0);
                    assert_eq!(values.len(), 4);
                }
                other => panic!("unexpected host tensor variant: {other:?}"),
            }
        });
    }

    #[test]
    fn test_packet_runtime_and_to_host_tensor() {
        let packet = MLPacket::from_host_tensor(
            test_context(),
            MLPacketDescriptor {
                dtype: MLPacketDataType::Float32,
                shape: vec![1, 4],
            },
            HostTensor::Float32(vec![1.0, 2.0, 3.0, 4.0]),
        )
        .expect("packet creation should succeed");

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            assert_eq!(
                packet.runtime().await.expect("runtime should exist"),
                RuntimeType::Cpu
            );

            let host_tensor = packet
                .to_host_tensor()
                .await
                .expect("host tensor materialization should succeed");

            match host_tensor {
                HostTensor::Float32(values) => assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]),
                other => panic!("unexpected host tensor variant: {other:?}"),
            }
        });
    }

    #[test]
    fn test_packet_runtime_after_destroy_returns_error() {
        let packet = MLPacket::from_host_tensor(
            test_context(),
            MLPacketDescriptor {
                dtype: MLPacketDataType::Uint8,
                shape: vec![4],
            },
            HostTensor::Uint8(vec![1, 2, 3, 4]),
        )
        .expect("packet creation should succeed");

        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            packet.destroy().await;

            let runtime_err = packet
                .runtime()
                .await
                .expect_err("destroyed packet should not expose runtime");
            assert!(runtime_err.contains("destroyed"));

            let host_err = packet
                .to_host_tensor()
                .await
                .expect_err("destroyed packet should not materialize host tensor");
            assert!(host_err.contains("destroyed"));
        });
    }
}
