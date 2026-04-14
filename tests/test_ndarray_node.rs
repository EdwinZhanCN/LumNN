use lumnn::core::{
    context::MLContext,
    ndarray_node::NdArrayNode,
    node::MLNode,
    packet::{HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor, RuntimeType},
};
use std::{collections::HashMap, sync::Arc};

#[tokio::test]
async fn test_ndarray_node_runs_on_cpu_runtime() {
    let node = NdArrayNode::new(
        "normalize",
        "input",
        "output",
        MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![2, 2],
        },
        MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![2, 2],
        },
        Box::new(|view| Ok(view.mapv(|value| value / 2.0).into_dyn())),
    )
    .expect("node creation should succeed");

    let packet = MLPacket::from_host_tensor(
        Arc::new(MLContext::default()),
        MLPacketDescriptor {
            dtype: MLPacketDataType::Float32,
            shape: vec![2, 2],
        },
        HostTensor::Float32(vec![2.0, 4.0, 6.0, 8.0]),
    )
    .expect("packet creation should succeed");

    let outputs = node
        .execute(
            HashMap::from([("input".to_string(), packet)]),
            &MLContext::default(),
        )
        .await
        .expect("ndarray node should execute successfully");

    let output = outputs
        .get("output")
        .expect("output packet should exist");
    assert_eq!(
        output.runtime().await.expect("runtime should be available"),
        RuntimeType::Cpu
    );

    match output
        .to_host_tensor()
        .await
        .expect("output should materialize to host")
    {
        HostTensor::Float32(values) => assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0]),
        other => panic!("unexpected output tensor: {other:?}"),
    }
}
