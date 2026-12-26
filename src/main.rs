mod data;
use rand::seq::SliceRandom;
use rand::Rng;

struct Layer {
    weights: Vec<Vec<f64>>,
    biases: Vec<f64>,
}

impl Layer {
    fn new(input_size: usize, output_size: usize) -> Self {
        let mut rng = rand::thread_rng();

        let weights = (0..output_size)
            .map(|_| (0..input_size).map(|_| rng.gen_range(-1.0..1.0)).collect())
            .collect();

        let biases = (0..output_size)
            .map(|_| rng.gen_range(-1.0..1.0))
            .collect();

        Self { weights, biases }
    }
}

struct NeuralNetwork {
    layers: Vec<Layer>,
    learning_rate: f64,
}

impl NeuralNetwork {
    fn new(layer_sizes: &[usize], learning_rate: f64) -> Self {
        let mut layers = Vec::new();
        for window in layer_sizes.windows(2) {
            layers.push(Layer::new(window[0], window[1]));
        }

        Self {
            layers,
            learning_rate,
        }
    }

    fn forward(&self, input: &[f64]) -> Vec<Vec<f64>> {
        let mut activations = vec![input.to_vec()];
        let last_idx = self.layers.len() - 1;

        for (l, layer) in self.layers.iter().enumerate() {
            let prev = activations.last().unwrap();
            let is_output = l == last_idx;

            let next: Vec<f64> = layer
                .weights
                .iter()
                .zip(layer.biases.iter())
                .map(|(weights, bias)| {
                    let sum: f64 = prev
                        .iter()
                        .zip(weights.iter())
                        .map(|(x, w)| x * w)
                        .sum::<f64>()
                        + bias;
                    if is_output { sigmoid(sum) } else { relu(sum) }
                })
                .collect();

            activations.push(next);
        }
        activations
    }

    fn predict(&self, input: &[f64]) -> Vec<f64> {
        self.forward(input).pop().unwrap()
    }
    
    fn train(&mut self, inputs: &[Vec<f64>], outputs: &[f64], epochs: usize) {
        let num_layers = self.layers.len();
        let mut indices: Vec<usize> = (0..inputs.len()).collect();
        let mut rng = rand::thread_rng();

        for epoch in 0..epochs {
            indices.shuffle(&mut rng);
            let mut total_loss = 0.0;

            for &i in &indices {
                let input = &inputs[i];
                let target = outputs[i];
                let activations = self.forward(input);
                let mut deltas: Vec<Vec<f64>> = vec![Vec::new(); num_layers];

                // 1. Output layer delta (BCE + Sigmoid simplifies to target - pred)
                let out_idx = num_layers - 1;
                let pred = activations[out_idx + 1][0].clamp(1e-15, 1.0 - 1e-15);
                total_loss += -(target * pred.ln() + (1.0 - target) * (1.0 - pred).ln());
                deltas[out_idx] = vec![target - pred];

                // 2. Hidden layer deltas (walking backward with ReLU)
                for l in (0..out_idx).rev() {
                    let act = &activations[l + 1];
                    let next_layer = &self.layers[l + 1];
                    let next_deltas = &deltas[l + 1];

                    deltas[l] = (0..act.len())
                        .map(|j| {
                            let error: f64 = next_layer
                                .weights
                                .iter()
                                .zip(next_deltas.iter())
                                .map(|(weights, &d)| weights[j] * d)
                                .sum();
                            error * relu_derivative(act[j])
                        })
                        .collect();
                }

                // 3. Update weights and biases
                for l in 0..num_layers {
                    let prev_act = &activations[l];
                    let layer = &mut self.layers[l];
                    for (j, neuron_weights) in layer.weights.iter_mut().enumerate() {
                        let d = deltas[l][j];
                        for (k, weight) in neuron_weights.iter_mut().enumerate() {
                            *weight += self.learning_rate * d * prev_act[k];
                        }
                        layer.biases[j] += self.learning_rate * d;
                    }
                }
            }

            if epoch % 50 == 0 {
                let avg_loss = total_loss / inputs.len() as f64;
                println!("Epoch {:>3} | BCE Loss: {:.6}", epoch, avg_loss);
            }
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn relu(x: f64) -> f64 {
    if x > 0.0 { x } else { 0.0 }
}

fn relu_derivative(activated: f64) -> f64 {
    if activated > 0.0 { 1.0 } else { 0.0 }
}

fn main() {
    let d = data::get_wine_data("./winequality-white.csv").unwrap();
    let mut neural_net = NeuralNetwork::new(&[11, 24, 12, 1], 0.01);

    // Train the network
    neural_net.train(&d.training_inputs, &d.training_outputs, 500);

    // Precompute predictions once
        let predictions: Vec<(f64, u8)> = d
            .test_inputs
            .iter()
            .zip(d.test_outputs.iter())
            .map(|(input, &target)| (neural_net.predict(input)[0], target as u8))
            .collect();

        println!("\nThreshold | Accuracy | Precision | Recall   | TP / FP / FN");
        println!("----------|----------|-----------|----------|-------------");

        for threshold in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
            let (mut tp, mut fp, mut tn, mut fn_) = (0, 0, 0, 0);

            for &(pred, target) in &predictions {
                let predicted_class = if pred >= threshold { 1 } else { 0 };
                match (predicted_class, target) {
                    (1, 1) => tp += 1,
                    (1, 0) => fp += 1,
                    (0, 0) => tn += 1,
                    (0, 1) => fn_ += 1,
                    _ => {}
                }
            }

            let accuracy = (tp + tn) as f64 / predictions.len() as f64 * 100.0;
            let precision = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 * 100.0 } else { 0.0 };
            let recall = if tp + fn_ > 0 { tp as f64 / (tp + fn_) as f64 * 100.0 } else { 0.0 };

            println!(
                "  {:>4.1}    | {:>6.2}%  |  {:>6.2}%  | {:>6.2}%  | {:>3} / {:>3} / {:>3}",
                threshold, accuracy, precision, recall, tp, fp, fn_
            );
        }
}