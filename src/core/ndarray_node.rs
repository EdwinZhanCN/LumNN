use crate::core::{
    context::MLContext,
    node::MLNode,
    packet::{HostTensor, MLPacket, MLPacketDataType, MLPacketDescriptor, RuntimeType},
};
use async_trait::async_trait;
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use std::collections::HashMap;

/// 基于 `ndarray` 的 CPU 节点执行函数。
///
/// 该函数以只读视图的形式接收输入，避免在节点内部额外复制输入缓冲区；
/// 输出返回一个拥有所有权的数组，便于后续重新打包成 `MLPacket`。
type ComputeFn = Box<dyn Fn(ArrayViewD<'_, f32>) -> Result<ArrayD<f32>, String> + Send + Sync>;

/// 一个显式声明“运行在 CPU / ndarray runtime”上的节点。
///
/// 输入优先消费 `HostTensor::Float32` 快路径；如果上游是其它 runtime，
/// 则退化到 `to_host_tensor()` 慢路径，把数据物化为宿主内存后再进入 `ndarray`。
pub struct NdArrayNode {
    name: String,
    input_name: String,
    output_name: String,
    input_descriptors: HashMap<String, MLPacketDescriptor>,
    output_descriptors: HashMap<String, MLPacketDescriptor>,
    compute: ComputeFn,
}

impl NdArrayNode {
    /// 创建一个单输入、单输出的 `ndarray` CPU 节点。
    ///
    /// 当前实现只支持 `Float32`，因为计算闭包以 `ArrayViewD<f32>` 作为输入。
    pub fn new(
        name: impl Into<String>,
        input_name: impl Into<String>,
        output_name: impl Into<String>,
        input_desc: MLPacketDescriptor,
        output_desc: MLPacketDescriptor,
        compute: ComputeFn,
    ) -> Result<Self, String> {
        if input_desc.dtype != MLPacketDataType::Float32 {
            return Err(format!(
                "NdArrayNode only supports Float32 input, got {:?}",
                input_desc.dtype
            ));
        }
        if output_desc.dtype != MLPacketDataType::Float32 {
            return Err(format!(
                "NdArrayNode only supports Float32 output, got {:?}",
                output_desc.dtype
            ));
        }

        let input_name = input_name.into();
        let output_name = output_name.into();

        Ok(Self {
            name: name.into(),
            input_name: input_name.clone(),
            output_name: output_name.clone(),
            input_descriptors: HashMap::from([(input_name, input_desc)]),
            output_descriptors: HashMap::from([(output_name, output_desc)]),
            compute,
        })
    }
}

#[async_trait]
impl MLNode for NdArrayNode {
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
            let mut unknown_inputs = inputs.into_keys().collect::<Vec<_>>();
            unknown_inputs.sort();
            return Err(format!(
                "unexpected inputs provided: {}",
                unknown_inputs.join(", ")
            ));
        }

        let (context, actual_desc, payload) = packet.into_parts()?;
        let expected_desc = self
            .input_descriptors
            .get(&self.input_name)
            .expect("input descriptor should exist");
        expected_desc.validate_compatibility(&actual_desc, &self.input_name)?;

        let input_values = if payload.runtime() == RuntimeType::Cpu {
            match payload.into_any().downcast::<HostTensor>() {
                Ok(host_tensor) => match *host_tensor {
                    HostTensor::Float32(values) => values,
                    other => {
                        return Err(format!(
                            "NdArrayNode expected Float32 host tensor, got {other:?}"
                        ));
                    }
                },
                Err(_) => {
                    return Err(
                        "NdArrayNode received Cpu runtime payload that was not HostTensor"
                            .to_string(),
                    );
                }
            }
        } else {
            match payload.to_host_tensor()? {
                HostTensor::Float32(values) => values,
                other => {
                    return Err(format!(
                        "NdArrayNode expected Float32 host tensor, got {other:?}"
                    ));
                }
            }
        };

        let input_shape = IxDyn(&expected_desc.shape);
        let input_view = ArrayViewD::from_shape(input_shape, &input_values).map_err(|err| {
            format!(
                "failed to create ndarray view for input `{}`: {err}",
                self.input_name
            )
        })?;

        let output_array = (self.compute)(input_view)?;
        // 统一拉平成连续宿主缓冲区，避免依赖 `ndarray` 的内部布局细节。
        let output_values = output_array.iter().copied().collect::<Vec<_>>();
        let output_desc = self
            .output_descriptors
            .get(&self.output_name)
            .expect("output descriptor should exist")
            .clone();
        let output_packet =
            MLPacket::from_host_tensor(context, output_desc, HostTensor::Float32(output_values))?;

        Ok(HashMap::from([(self.output_name.clone(), output_packet)]))
    }
}
