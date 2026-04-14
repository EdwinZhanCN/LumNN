use crate::core::context::MLContext;
use std::{any::Any, sync::Arc};
use tokio::sync::Mutex;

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
    pub fn byte_size(&self) -> usize {
        match self {
            MLPacketDataType::Float32 | MLPacketDataType::Int32 | MLPacketDataType::Uint32 => 4,
            MLPacketDataType::Float16 => 2,
            MLPacketDataType::Int64 | MLPacketDataType::Uint64 => 8,
            MLPacketDataType::Int8 | MLPacketDataType::Uint8 => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MLPacketDescriptor {
    pub dtype: MLPacketDataType,
    pub shape: Vec<usize>,
}

impl MLPacketDescriptor {
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_length(&self) -> usize {
        self.element_count() * self.dtype.byte_size()
    }

    /// 校验当前描述符是否能接受另一个实际描述符。
    ///
    /// 这里把 `self` 视为契约中的“期望值”，`actual` 视为运行时收到的真实数据描述。
    pub fn validate_compatibility(
        &self,
        actual: &Self,
        packet_name: &str,
    ) -> Result<(), String> {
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

pub struct MLPacket {
    pub descriptor: MLPacketDescriptor,
    context: Arc<MLContext>,
    data: Mutex<Option<Box<dyn Any + Send + Sync>>>,
}

impl MLPacket {
    pub fn new(
        context: Arc<MLContext>,
        descriptor: MLPacketDescriptor,
        data: Box<dyn Any + Send + Sync>,
    ) -> Self {
        Self {
            descriptor,
            context,
            data: Mutex::new(Some(data)),
        }
    }

    pub async fn destroy(&self) {
        let mut data_guard = self.data.lock().await;
        *data_guard = None;
    }

    /// 消费当前 packet，并返回上下文、描述符和底层 payload。
    pub fn into_parts(
        self,
    ) -> Result<
        (
            Arc<MLContext>,
            MLPacketDescriptor,
            Box<dyn Any + Send + Sync>,
        ),
        String,
    > {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    struct MockContext {
        name: String,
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
        // 1. 准备数据 (模拟从外界读入的图片张量)
        let raw_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];

        // 2. 装箱：放进 Packet
        let desc = MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![1, 4],
        };
        // 注意这里的 Box::new(raw_data) 作为 Any
        let packet = MLPacket {
            descriptor: desc,
            context: Arc::new(MLContext {}), // 填入你的 Context
            data: tokio::sync::Mutex::new(Some(Box::new(raw_data))),
        };

        // 3. 拆箱：模拟下一个节点拿数据的过程 (使用异步代码块测试)
        let rt = tokio::runtime::Runtime::new().unwrap();
        rt.block_on(async {
            let data_guard = packet.data.lock().await;

            // 确保里面有数据
            let any_data = data_guard.as_ref().expect("Packet data should not be None");

            // 核心测试：尝试把它强转回 Vec<f32>
            let extracted = any_data
                .downcast_ref::<Vec<f32>>()
                .expect("Downcast to Vec<f32> failed!");

            assert_eq!(extracted[0], 1.0);
            assert_eq!(extracted.len(), 4);
        });
    }
}
