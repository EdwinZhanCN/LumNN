use crate::core::{context::MLContext, node::MLNode, packet::MLPacket};
use std::{collections::HashMap, sync::Arc};

/// A linear pipeline that executes nodes sequentially in a shared context.
pub struct MLPipeline {
    name: String,
    context: Arc<MLContext>,
    nodes: Vec<Box<dyn MLNode>>,
}

impl MLPipeline {
    pub fn new(
        name: impl Into<String>,
        context: Arc<MLContext>,
        nodes: Vec<Box<dyn MLNode>>,
    ) -> Self {
        Self {
            name: name.into(),
            context,
            nodes,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn context(&self) -> &Arc<MLContext> {
        &self.context
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub async fn run(
        &self,
        inputs: HashMap<String, MLPacket>,
    ) -> Result<HashMap<String, MLPacket>, String> {
        if self.nodes.is_empty() {
            return Err(format!("pipeline `{}` has no nodes", self.name));
        }

        let mut packets = inputs;
        for node in &self.nodes {
            packets = node.execute(packets, self.context.as_ref()).await?;
        }

        Ok(packets)
    }
}
