use async_trait::async_trait;
use lumnn::core::{
    context::{MLContext, MLContextOptions},
    node::MLNode,
    packet::{HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor, RuntimeType},
    pipeline::MLPipeline,
};
use std::collections::HashMap;

type TransformFn = Box<dyn Fn(Vec<f32>) -> Vec<f32> + Send + Sync>;

struct MockNode {
    name: String,
    input_name: String,
    output_name: String,
    input_descriptors: HashMap<String, MLPacketDescriptor>,
    output_descriptors: HashMap<String, MLPacketDescriptor>,
    transform: TransformFn,
}

impl MockNode {
    fn new(
        name: impl Into<String>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        descriptor: MLPacketDescriptor,
        transform: TransformFn,
    ) -> Self {
        let input_name = input_name.into();
        let output_name = output_name.into();

        Self {
            name: name.into(),
            input_name: input_name.clone(),
            output_name: output_name.clone(),
            input_descriptors: HashMap::from([(input_name, descriptor.clone())]),
            output_descriptors: HashMap::from([(output_name, descriptor)]),
            transform,
        }
    }
}

#[async_trait]
impl MLNode for MockNode {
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
        mut inputs: HashMap<String, MLPacket>,
        _context: &MLContext,
    ) -> Result<HashMap<String, MLPacket>, String> {
        let packet = inputs
            .remove(&self.input_name)
            .ok_or_else(|| format!("missing required input `{}`", self.input_name))?;

        if !inputs.is_empty() {
            return Err("unexpected extra inputs".to_string());
        }

        let (context, descriptor, payload) = packet.into_parts()?;
        assert_eq!(payload.runtime(), RuntimeType::Cpu);

        let values = match payload.to_host_tensor()? {
            HostTensor::Float32(values) => values,
            other => return Err(format!("expected Float32 host tensor, got {other:?}")),
        };

        let output_values = (self.transform)(values);
        let output_packet =
            MLPacket::from_host_tensor(context, descriptor, HostTensor::Float32(output_values))?;

        Ok(HashMap::from([(self.output_name.clone(), output_packet)]))
    }
}

#[tokio::test]
async fn test_pipeline_orchestration() {
    let context = MLContext::new(MLContextOptions::default()).expect("context should initialize");
    let descriptor = MLPacketDescriptor {
        dtype: MLPacketDataType::Float32,
        shape: vec![2, 2],
    };

    let node_a = MockNode::new(
        "add_ten",
        "image",
        "features",
        descriptor.clone(),
        Box::new(|values| values.into_iter().map(|value| value + 10.0).collect()),
    );
    let node_b = MockNode::new(
        "identity",
        "features",
        "result",
        descriptor.clone(),
        Box::new(|values| values),
    );
    let pipeline = MLPipeline::new(
        "mock_pipeline",
        context.clone(),
        vec![Box::new(node_a), Box::new(node_b)],
    );

    let initial_packet = context
        .packet_from_host_tensor(descriptor, HostTensor::Float32(vec![1.0, 2.0, 3.0, 4.0]))
        .expect("initial packet creation should succeed");

    let mut outputs = pipeline
        .run(HashMap::from([("image".to_string(), initial_packet)]))
        .await
        .expect("pipeline should run");
    let final_out = outputs.remove("result").expect("result should exist");

    assert_eq!(
        final_out
            .runtime()
            .await
            .expect("final packet should have runtime"),
        RuntimeType::Cpu
    );

    match final_out
        .to_host_tensor()
        .await
        .expect("final packet should materialize to host")
    {
        HostTensor::Float32(values) => assert_eq!(values, vec![11.0, 12.0, 13.0, 14.0]),
        other => panic!("unexpected final host tensor variant: {other:?}"),
    }
}

#[tokio::test]
async fn test_empty_pipeline_returns_error() {
    let context = MLContext::new(MLContextOptions::default()).expect("context should initialize");
    let pipeline = MLPipeline::new("empty", context, Vec::new());

    let error = match pipeline.run(HashMap::new()).await {
        Ok(_) => panic!("empty pipeline should fail"),
        Err(error) => error,
    };

    assert!(error.contains("has no nodes"));
}
