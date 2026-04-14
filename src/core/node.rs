use async_trait::async_trait;
use std::collections::HashMap;

use crate::core::context::MLContext;
use crate::core::packet::{MLPacket, MLPacketDescriptor};

#[async_trait]
pub trait MLNode: Send + Sync {
    /// 节点名称
    fn name(&self) -> &str;

    /// 告诉外界：我要干活，必须给我提供哪些规格的 MLPacket
    fn input_descriptors(&self) -> &HashMap<String, MLPacketDescriptor>;

    /// 告诉外界：我干完活，会吐出哪些规格的 MLPacket
    fn output_descriptors(&self) -> &HashMap<String, MLPacketDescriptor>;

    /// 核心执行逻辑
    async fn execute(
        &self,
        inputs: HashMap<String, MLPacket>,
        context: &MLContext,
    ) -> Result<HashMap<String, MLPacket>, String>;
}
