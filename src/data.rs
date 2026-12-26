use rand::seq::SliceRandom;
use std::error::Error;
use std::fs;

pub struct Data {
    pub training_inputs: Vec<Vec<f64>>,
    pub training_outputs: Vec<f64>,
    pub test_inputs: Vec<Vec<f64>>,
    pub test_outputs: Vec<f64>,
}

pub fn get_wine_data(path: &str) -> Result<Data, Box<dyn Error>> {
    let contents = fs::read_to_string(path)?;
    let mut rows: Vec<(Vec<f64>, f64)> = Vec::new();

    for line in contents.lines().skip(1) {
        let parts: Vec<&str> = line.split(';').collect();
        if parts.len() != 12 {
            continue;
        }
        let features: Vec<f64> = parts[0..11]
            .iter()
            .map(|s| s.trim().parse::<f64>().unwrap())
            .collect();
        let quality: f64 = parts[11].trim().parse::<f64>().unwrap();
        let label = if quality >= 7.0 { 1.0 } else { 0.0 };
        rows.push((features, label));
    }

    // Min-max normalize each of the 11 features to [0.0, 1.0]
    for f in 0..11 {
        let min = rows.iter().map(|(x, _)| x[f]).fold(f64::INFINITY, f64::min);
        let max = rows
            .iter()
            .map(|(x, _)| x[f])
            .fold(f64::NEG_INFINITY, f64::max);
        let range = max - min;
        if range > 0.0 {
            for (x, _) in rows.iter_mut() {
                x[f] = (x[f] - min) / range;
            }
        }
    }

    let mut rng = rand::thread_rng();
    rows.shuffle(&mut rng);

    let split = (rows.len() as f64 * 0.8) as usize;
    let (train, test) = rows.split_at(split);

    Ok(Data {
        training_inputs: train.iter().map(|(x, _)| x.clone()).collect(),
        training_outputs: train.iter().map(|(_, y)| *y).collect(),
        test_inputs: test.iter().map(|(x, _)| x.clone()).collect(),
        test_outputs: test.iter().map(|(_, y)| *y).collect(),
    })
}
