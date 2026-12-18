use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};
use deformator_pt::DeFormerCheckpoint;

use crate::{EngineError, Precision};

pub struct WeightLoader<'a> {
    ckpt: &'a mut DeFormerCheckpoint,
    device: Device,
    dtype: DType,
}

impl<'a> WeightLoader<'a> {
    pub fn new(ckpt: &'a mut DeFormerCheckpoint, device: Device, precision: Precision) -> Self {
        Self {
            ckpt,
            device,
            dtype: precision.to_dtype(),
        }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    fn make_tensor<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        let td = TensorData::new(data, shape);
        let opts = TensorCreationOptions::new(self.device.clone()).with_dtype(self.dtype);
        Tensor::<D>::from_data(td, opts)
    }

    fn make_tensor_f32<const D: usize>(&self, data: Vec<f32>, shape: [usize; D]) -> Tensor<D> {
        let td = TensorData::new(data, shape);
        let opts = TensorCreationOptions::new(self.device.clone()).with_dtype(DType::F32);
        Tensor::<D>::from_data(td, opts)
    }

    pub fn load_1d(&mut self, name: &str) -> Result<Tensor<1>, EngineError> {
        let (data, shape) = self.ckpt.read_tensor_f32(name)?;
        if shape.len() != 1 {
            return Err(EngineError::ShapeMismatch {
                name: name.to_string(),
                expected: "1D".into(),
                got: shape,
            });
        }
        Ok(self.make_tensor(data, [shape[0]]))
    }

    pub fn load_1d_f32(&mut self, name: &str) -> Result<Tensor<1>, EngineError> {
        let (data, shape) = self.ckpt.read_tensor_f32(name)?;
        if shape.len() != 1 {
            return Err(EngineError::ShapeMismatch {
                name: name.to_string(),
                expected: "1D".into(),
                got: shape,
            });
        }
        Ok(self.make_tensor_f32(data, [shape[0]]))
    }

    /// Load a PyTorch `nn.Linear` weight `[out_features, in_features]` and transpose it
    /// to Burn's `[in_features, out_features]` convention.
    pub fn load_linear_weight(&mut self, name: &str) -> Result<Tensor<2>, EngineError> {
        let (data, shape) = self.ckpt.read_tensor_f32(name)?;
        if shape.len() != 2 {
            return Err(EngineError::ShapeMismatch {
                name: name.to_string(),
                expected: "2D".into(),
                got: shape,
            });
        }
        let (out_f, in_f) = (shape[0], shape[1]);
        let mut transposed = vec![0.0f32; out_f * in_f];
        for o in 0..out_f {
            let row_off = o * in_f;
            for i in 0..in_f {
                transposed[i * out_f + o] = data[row_off + i];
            }
        }
        Ok(self.make_tensor(transposed, [in_f, out_f]))
    }

    pub fn load_3d(&mut self, name: &str) -> Result<Tensor<3>, EngineError> {
        let (data, shape) = self.ckpt.read_tensor_f32(name)?;
        if shape.len() != 3 {
            return Err(EngineError::ShapeMismatch {
                name: name.to_string(),
                expected: "3D".into(),
                got: shape,
            });
        }
        Ok(self.make_tensor(data, [shape[0], shape[1], shape[2]]))
    }

    pub fn load_4d(&mut self, name: &str) -> Result<Tensor<4>, EngineError> {
        let (data, shape) = self.ckpt.read_tensor_f32(name)?;
        if shape.len() != 4 {
            return Err(EngineError::ShapeMismatch {
                name: name.to_string(),
                expected: "4D".into(),
                got: shape,
            });
        }
        Ok(self.make_tensor(data, [shape[0], shape[1], shape[2], shape[3]]))
    }
}
