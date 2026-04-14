use lumnn::core::context::MLContext;
use lumnn::core::packet::{MLPacket, MLPacketDataType, MLPacketDescriptor};
use std::any::Any;
use std::sync::Arc;

// 定义一个通用的“算子/模型”接口
type MockModelNode = Box<dyn Fn(MLPacket) -> MLPacket + Send + Sync>;

#[tokio::test]
async fn test_pipeline_orchestration() {
    // 节点 A：模拟一个特征提取器 (它在内部给所有数据 +10)
    let node_a: MockModelNode = Box::new(|packet| {
        // 1. 解包数据
        // (省略了 lock().await 的写法，假设是同步模拟)

        // 2. 模拟计算并打包成新的 Packet 输出
        println!(
            "Node A: Processing packet with shape {:?}",
            packet.descriptor.shape
        );
        packet // 原样传出，或者包装新的数据
    });

    // 节点 B：模拟一个分类器
    let node_b: MockModelNode = Box::new(|packet| {
        println!("Node B: Received packet. Validating dtype...");
        assert_eq!(packet.descriptor.dtype, MLPacketDataType::Float32);
        packet
    });

    // --- 组装并运行流水线 ---
    // 创建初始 packet
    let context = Arc::new(MLContext::default());
    let descriptor = MLPacketDescriptor {
        dtype: MLPacketDataType::Float32,
        shape: vec![2, 2], // 简单的 2x2 矩阵
    };
    let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
    let initial_packet = MLPacket::new(
        context,
        descriptor,
        Box::new(data) as Box<dyn Any + Send + Sync>,
    );

    // 像接水管一样接起来
    let out_a = node_a(initial_packet);
    let final_out = node_b(out_a);

    println!("Pipeline executed successfully!");
}
