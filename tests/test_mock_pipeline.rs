use lumnn::core::context::{MLContext, MLContextOptions};
use lumnn::core::packet::{
    HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor, RuntimeType,
};

/// A mock model node that processes an MLPacket and returns a Result.
type MockModelNode = Box<dyn Fn(MLPacket) -> Result<MLPacket, String> + Send + Sync>;

/// Tests the orchestration of a simple pipeline with two mock nodes.
#[tokio::test]
async fn test_pipeline_orchestration() {
    // Node A: Simulates a feature extractor that adds 10 to each element.
    let node_a: MockModelNode = Box::new(|packet| {
        let (context, descriptor, payload) = packet.into_parts()?;

        println!(
            "Node A: Processing packet with shape {:?}",
            descriptor.shape
        );
        assert_eq!(payload.runtime(), RuntimeType::Cpu);

        let transformed = match payload.to_host_tensor()? {
            HostTensor::Float32(values) => {
                HostTensor::Float32(values.into_iter().map(|value| value + 10.0).collect())
            }
            other => {
                return Err(format!(
                    "Node A expected Float32 host tensor, got {other:?}"
                ));
            }
        };

        MLPacket::from_host_tensor(context, descriptor, transformed)
    });

    // Node B: Simulates a classifier.
    let node_b: MockModelNode = Box::new(|packet| {
        let (context, descriptor, payload) = packet.into_parts()?;

        println!("Node B: Received packet. Validating dtype...");
        assert_eq!(descriptor.dtype, MLPacketDataType::Float32);

        let host_tensor = payload.to_host_tensor()?;
        match &host_tensor {
            HostTensor::Float32(values) => {
                assert_eq!(values, &vec![11.0, 12.0, 13.0, 14.0]);
            }
            other => {
                return Err(format!(
                    "Node B expected Float32 host tensor, got {other:?}"
                ));
            }
        }

        MLPacket::from_host_tensor(context, descriptor, host_tensor)
    });

    // Assemble and run the pipeline
    let context = MLContext::new(MLContextOptions::default()).expect("context should initialize");
    let descriptor = MLPacketDescriptor {
        dtype: MLPacketDataType::Float32,
        shape: vec![2, 2], // Simple 2x2 matrix
    };
    let initial_packet = context
        .packet_from_host_tensor(descriptor, HostTensor::Float32(vec![1.0, 2.0, 3.0, 4.0]))
        .expect("initial packet creation should succeed");

    let out_a = node_a(initial_packet).expect("node A should succeed");
    let final_out = node_b(out_a).expect("node B should succeed");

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

    println!("Pipeline executed successfully!");
}
