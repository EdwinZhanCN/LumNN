use crate::core::{
    context::MLContext,
    packet::{MLPacket, MLPacketDataType, MLPacketDescriptor},
};
use half::f16;
use ort::{
    session::{SessionInputValue, SessionOutputs},
    value::{DynValue, Outlet, Tensor, TensorElementType, ValueType},
};
use std::{
    any::Any,
    collections::HashMap,
    sync::Arc,
};

/// 从 ORT 的输入/输出定义中提取框架内部使用的静态契约描述。
pub(crate) fn descriptors_from_outlets(
    outlets: &[Outlet],
    kind: &str,
) -> Result<HashMap<String, MLPacketDescriptor>, String> {
    let mut descriptors = HashMap::with_capacity(outlets.len());

    for outlet in outlets {
        let descriptor = descriptor_from_ort_value_type(outlet.dtype())
            .map_err(|err| format!("invalid {kind} `{}`: {err}", outlet.name()))?;
        descriptors.insert(outlet.name().to_string(), descriptor);
    }

    Ok(descriptors)
}

/// 把上游传入的 `MLPacket` 集合校验并转换成 ORT 可执行的输入。
pub(crate) fn prepare_session_inputs(
    inputs: HashMap<String, MLPacket>,
    expected_descriptors: &HashMap<String, MLPacketDescriptor>,
) -> Result<Vec<(String, SessionInputValue<'static>)>, String> {
    let mut remaining_inputs = inputs;
    let mut ort_inputs = Vec::with_capacity(expected_descriptors.len());

    for (name, expected_descriptor) in expected_descriptors {
        let packet = remaining_inputs
            .remove(name)
            .ok_or_else(|| format!("missing required input `{name}`"))?;

        expected_descriptor.validate_compatibility(&packet.descriptor, name)?;

        let ort_value = packet_to_ort_value(name, packet)?;
        ort_inputs.push((name.clone(), SessionInputValue::from(ort_value)));
    }

    if !remaining_inputs.is_empty() {
        let mut unknown_inputs = remaining_inputs.into_keys().collect::<Vec<_>>();
        unknown_inputs.sort();
        return Err(format!(
            "unexpected inputs provided: {}",
            unknown_inputs.join(", ")
        ));
    }

    Ok(ort_inputs)
}

/// 把 ORT 推理结果转换回框架的 `MLPacket` 集合。
pub(crate) fn collect_session_outputs(
    outputs: SessionOutputs<'_>,
    context: Arc<MLContext>,
) -> Result<HashMap<String, MLPacket>, String> {
    let mut result = HashMap::with_capacity(outputs.len());

    for (name, value) in outputs {
        let packet = ort_value_to_packet(name, value, Arc::clone(&context))
            .map_err(|err| format!("failed to convert output `{name}`: {err}"))?;
        result.insert(name.to_string(), packet);
    }

    Ok(result)
}

/// 把 ORT 的值类型转换成当前框架可表达的张量描述。
pub(crate) fn descriptor_from_ort_value_type(
    value_type: &ValueType,
) -> Result<MLPacketDescriptor, String> {
    let tensor_type = value_type
        .tensor_type()
        .ok_or_else(|| "only tensor inputs/outputs are supported".to_string())?;
    let shape = value_type
        .tensor_shape()
        .ok_or_else(|| "tensor shape metadata is missing".to_string())?;

    Ok(MLPacketDescriptor {
        dtype: ort_dtype_to_ml_dtype(tensor_type)?,
        shape: ort_shape_to_packet_shape(shape.iter().copied())?,
    })
}

/// 把 ORT 的张量元素类型映射到框架内部的数据类型。
pub(crate) fn ort_dtype_to_ml_dtype(
    dtype: TensorElementType,
) -> Result<MLPacketDataType, String> {
    match dtype {
        TensorElementType::Float32 => Ok(MLPacketDataType::Float32),
        TensorElementType::Float16 => Ok(MLPacketDataType::Float16),
        TensorElementType::Int32 => Ok(MLPacketDataType::Int32),
        TensorElementType::Uint32 => Ok(MLPacketDataType::Uint32),
        TensorElementType::Int64 => Ok(MLPacketDataType::Int64),
        TensorElementType::Uint64 => Ok(MLPacketDataType::Uint64),
        TensorElementType::Int8 => Ok(MLPacketDataType::Int8),
        TensorElementType::Uint8 => Ok(MLPacketDataType::Uint8),
        other => Err(format!("unsupported tensor element type `{other}`")),
    }
}

/// 把 ORT 的 `i64` 维度转换为内部 `usize` 形状。
///
/// 当前框架的 `MLPacketDescriptor` 只支持静态正整数维度，所以这里会拒绝动态维度。
pub(crate) fn ort_shape_to_packet_shape(
    dims: impl IntoIterator<Item = i64>,
) -> Result<Vec<usize>, String> {
    dims.into_iter()
        .enumerate()
        .map(|(index, dim)| match dim {
            dim if dim < 0 => Err(format!(
                "dynamic dimension at axis {index} is not supported by MLPacketDescriptor"
            )),
            dim => usize::try_from(dim)
                .map_err(|_| format!("dimension at axis {index} is too large for usize")),
        })
        .collect()
}

/// 把内部 packet 转成 ORT 可直接消费的张量值。
pub(crate) fn packet_to_ort_value(
    input_name: &str,
    packet: MLPacket,
) -> Result<DynValue, String> {
    let (_, descriptor, payload) = packet.into_parts()?;

    match descriptor.dtype {
        MLPacketDataType::Float32 => {
            build_owned_tensor_value::<f32>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Float16 => {
            build_owned_tensor_value::<f16>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Int32 => {
            build_owned_tensor_value::<i32>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Uint32 => {
            build_owned_tensor_value::<u32>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Int64 => {
            build_owned_tensor_value::<i64>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Uint64 => {
            build_owned_tensor_value::<u64>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Int8 => {
            build_owned_tensor_value::<i8>(input_name, descriptor.shape, payload)
        }
        MLPacketDataType::Uint8 => {
            build_owned_tensor_value::<u8>(input_name, descriptor.shape, payload)
        }
    }
}

/// 把 ORT 输出值重新装箱成框架自己的 `MLPacket`。
pub(crate) fn ort_value_to_packet(
    output_name: &str,
    value: DynValue,
    context: Arc<MLContext>,
) -> Result<MLPacket, String> {
    let descriptor = descriptor_from_ort_value_type(value.dtype())?;

    match descriptor.dtype {
        MLPacketDataType::Float32 => extract_tensor_packet::<f32>(output_name, value, context),
        MLPacketDataType::Float16 => extract_tensor_packet::<f16>(output_name, value, context),
        MLPacketDataType::Int32 => extract_tensor_packet::<i32>(output_name, value, context),
        MLPacketDataType::Uint32 => extract_tensor_packet::<u32>(output_name, value, context),
        MLPacketDataType::Int64 => extract_tensor_packet::<i64>(output_name, value, context),
        MLPacketDataType::Uint64 => extract_tensor_packet::<u64>(output_name, value, context),
        MLPacketDataType::Int8 => extract_tensor_packet::<i8>(output_name, value, context),
        MLPacketDataType::Uint8 => extract_tensor_packet::<u8>(output_name, value, context),
    }
}

/// 从 `Box<dyn Any>` 中还原具体 `Vec<T>` 或 `Box<[T]>`，再构造成 ORT tensor。
fn build_owned_tensor_value<T>(
    input_name: &str,
    shape: Vec<usize>,
    payload: Box<dyn Any + Send + Sync>,
) -> Result<DynValue, String>
where
    T: ort::value::PrimitiveTensorElementType
        + std::fmt::Debug
        + Clone
        + Send
        + Sync
        + 'static,
{
    let expected_len = shape.iter().product::<usize>();

    let payload = match payload.downcast::<Vec<T>>() {
        Ok(values) => *values,
        Err(payload) => match payload.downcast::<Box<[T]>>() {
            Ok(values) => Vec::from(*values),
            Err(_) => {
                return Err(format!(
                    "input `{input_name}` payload type does not match descriptor dtype"
                ));
            }
        },
    };

    if payload.len() != expected_len {
        return Err(format!(
            "input `{input_name}` element count mismatch: expected {expected_len}, got {}",
            payload.len()
        ));
    }

    Tensor::from_array((shape, payload))
        .map(DynValue::from)
        .map_err(|err| format!("failed to build ORT tensor for `{input_name}`: {err}"))
}

/// 从 ORT tensor 中拷贝出一份拥有所有权的 `Vec<T>`，再交给 `MLPacket` 持有。
fn extract_tensor_packet<T>(
    output_name: &str,
    value: DynValue,
    context: Arc<MLContext>,
) -> Result<MLPacket, String>
where
    T: ort::value::PrimitiveTensorElementType + Clone + Send + Sync + 'static,
{
    let descriptor = MLPacketDescriptor {
        dtype: ort_dtype_to_ml_dtype(
            value
                .dtype()
                .tensor_type()
                .ok_or_else(|| format!("output `{output_name}` is not a tensor"))?,
        )?,
        shape: ort_shape_to_packet_shape(
            value
                .dtype()
                .tensor_shape()
                .ok_or_else(|| format!("output `{output_name}` is missing shape metadata"))?
                .iter()
                .copied(),
        )?,
    };

    let (_, data) = value
        .try_extract_tensor::<T>()
        .map_err(|err| format!("failed to extract tensor for `{output_name}`: {err}"))?;

    Ok(MLPacket::new(context, descriptor, Box::new(data.to_vec())))
}
