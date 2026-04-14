use crate::core::context::MLContext;
use crate::core::node::MLNode;
use crate::core::packet::{MLPacket, MLPacketDescriptor};
use crate::ort::convert::{
    collect_session_outputs, descriptors_from_outlets, prepare_session_inputs,
};
use async_trait::async_trait;
use ort::session::Session;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

pub struct OrtNode {
    name: String,
    /// 真实的 ONNX Runtime session。
    ///
    /// `ort::Session::run` 需要可变借用，而 `MLNode::execute` 只提供 `&self`，
    /// 因此这里用 `Mutex` 包一层来提供安全的内部可变性。
    session: Mutex<Session>,
    /// 缓存模型输入契约，避免每次执行都重新解析模型元数据。
    input_descriptors: HashMap<String, MLPacketDescriptor>,
    /// 缓存模型输出契约，供外界查询节点能力。
    output_descriptors: HashMap<String, MLPacketDescriptor>,
}

impl OrtNode {
    /// 加载 ONNX 模型，并缓存输入输出契约。
    pub fn new(model_path: &str, name: String) -> Result<Self, String> {
        let session = Session::builder()
            .map_err(|err| format!("failed to create ORT session builder: {err}"))?
            .commit_from_file(model_path)
            .map_err(|err| format!("failed to load ONNX model `{model_path}`: {err}"))?;

        let input_descriptors = descriptors_from_outlets(session.inputs(), "input")?;
        let output_descriptors = descriptors_from_outlets(session.outputs(), "output")?;

        Ok(Self {
            name,
            session: Mutex::new(session),
            input_descriptors,
            output_descriptors,
        })
    }
}

#[async_trait]
impl MLNode for OrtNode {
    fn name(&self) -> &str {
        &self.name
    }

    fn input_descriptors(&self) -> &HashMap<String, MLPacketDescriptor> {
        &self.input_descriptors
    }

    fn output_descriptors(&self) -> &HashMap<String, MLPacketDescriptor> {
        &self.output_descriptors
    }

    async fn execute(
        &self,
        inputs: HashMap<String, MLPacket>,
        context: &MLContext,
    ) -> Result<HashMap<String, MLPacket>, String> {
        let ort_inputs = prepare_session_inputs(inputs, &self.input_descriptors)?;

        let mut session = self
            .session
            .lock()
            .map_err(|_| "failed to lock ORT session".to_string())?;
        let outputs = session
            .run(ort_inputs)
            .map_err(|err| format!("failed to execute ORT session: {err}"))?;

        collect_session_outputs(outputs, Arc::new(context.clone()))
    }
}
