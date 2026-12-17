use burn::module::Module;
use burn::nn::{Gelu, Linear, LinearConfig};
use burn::prelude::*;

#[derive(Module, Debug)]
struct ExampleNeuralNetworkLayer {
    linear1: Linear,
    linear2: Linear,
    activation: Gelu,
}

impl ExampleNeuralNetworkLayer {
    pub fn new(layer_size1: usize, layer_size2: usize, device: &Device) -> Self {
        let linear1 = LinearConfig::new(layer_size1, layer_size2).init(device);
        let linear2 = LinearConfig::new(layer_size2, layer_size1).init(device);
        let activation = Gelu::new();
        Self {
            linear1,
            linear2,
            activation,
        }
    }

    fn forward(&self, input: burn::Tensor<2>) -> burn::Tensor<2> {
        let x = self.linear1.forward(input);
        let x = self.activation.forward(x);
        self.linear2.forward(x)
    }

    pub fn get_device(&self) -> Device {
        self.linear1.devices()[0].clone()
    }
}

#[derive(Module, Debug)]
pub struct ExampleDeepNeuralNetwork {
    use_shortcut: bool,
    layers: Vec<ExampleNeuralNetworkLayer>,
}

impl ExampleDeepNeuralNetwork {
    pub fn new(layer_sizes: &[usize], use_shortcut: bool, device: &Device) -> Self {
        let mut layers = Vec::new();
        for i in 1..layer_sizes.len() {
            layers.push(ExampleNeuralNetworkLayer::new(
                layer_sizes[i - 1],
                layer_sizes[i],
                device,
            ));
        }
        Self {
            use_shortcut: use_shortcut,
            layers,
        }
    }

    pub fn forward(&self, input: burn::Tensor<2>) -> burn::Tensor<2> {
        let mut x = input;
        for layer in &self.layers {
            let layer_output = layer.forward(x.clone());
            if self.use_shortcut {
                x = x + layer_output;
            } else {
                x = layer_output;
            }
        }
        x
    }

    pub fn get_device(&self) -> Device {
        self.layers[0].get_device()
    }
}
