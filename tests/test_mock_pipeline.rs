use lumnn::core::context::MLContext;
use lumnn::core::packet::{
    HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor, RuntimeType,
};
use std::sync::Arc;

// 定义一个通用的“算子/模型”接口。
// 这里直接返回 `Result`，让测试能明确暴露 packet 组装或校验失败。
type MockModelNode = Box<dyn Fn(MLPacket) -> Result<MLPacket, String> + Send + Sync>;

#[tokio::test]
async fn test_pipeline_orchestration() {
    // 节点 A：模拟一个特征提取器，把所有元素 +10。
    let node_a: MockModelNode = Box::new(|packet| {
        let (context, descriptor, payload) = packet.into_parts()?;

        println!("Node A: Processing packet with shape {:?}", descriptor.shape);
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

    // 节点 B：模拟一个分类器。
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

    // --- 组装并运行流水线 ---
    let context = Arc::new(MLContext::default());
    let descriptor = MLPacketDescriptor {
        dtype: MLPacketDataType::Float32,
        shape: vec![2, 2], // 简单的 2x2 矩阵
    };
    let initial_packet = MLPacket::from_host_tensor(
        context,
        descriptor,
        HostTensor::Float32(vec![1.0, 2.0, 3.0, 4.0]),
    )
    .expect("initial packet creation should succeed");

    let out_a = node_a(initial_packet).expect("node A should succeed");
    let final_out = node_b(out_a).expect("node B should succeed");

    assert_eq!(
        final_out.runtime().await.expect("final packet should have runtime"),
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
