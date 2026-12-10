use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use rand::Rng;
use std::fs;

use crate::config::BrainConfig;
use crate::data::CharDataset;
use crate::model::BrainNet;

pub fn run(dir: &str, prompt: &str, n: usize, temperature: f64, rep: f32) -> Result<()> {
    let device = Device::new_cpu();
    let cfg_str = fs::read_to_string(format!("{}/config.json", dir))?;
    let cfg: BrainConfig = serde_json::from_str(&cfg_str)?;
    let ds = CharDataset::load()?;

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = BrainNet::new(&cfg, vb.pp("model"))?;
    varmap.load(format!("{}/model.safetensors", dir))?;
    println!("loaded {}/model.safetensors", dir);

    let mut idx: Vec<u32> = prompt
        .chars()
        .map(|c| ds.stoi.get(&c).copied().unwrap_or(0))
        .collect();
    let mut rng = rand::thread_rng();

    for _ in 0..n {
        let max_ctx = 256.min(idx.len());
        let ctx: Vec<u32> = idx[idx.len() - max_ctx..].to_vec();
        let x = Tensor::new(ctx.as_slice(), &device)?.unsqueeze(0)?;
        let (logits, _) = model.forward(&x, false)?;
        let last = logits
            .squeeze(0)?
            .narrow(1, ctx.len() - 1, 1)?
            .squeeze(1)?
            .squeeze(0)?;
        let mut v = last.to_vec1::<f32>()?;

        let recent = idx.len().saturating_sub(64);
        for &p in &idx[recent..] {
            let pi = p as usize;
            v[pi] = if v[pi] > 0.0 { v[pi] / rep } else { v[pi] * rep };
        }

        let t = temperature as f32;
        let max_v = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = v.iter().map(|x| ((x - max_v) / t).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|e| e / sum).collect();

        let r: f32 = rng.gen();
        let mut cum = 0.0;
        let mut choice = 0usize;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if r < cum { choice = i; break; }
        }
        idx.push(choice as u32);
    }

    let out: String = idx.iter().map(|&i| *ds.itos.get(&i).unwrap_or(&'?')).collect();
    println!("\n{}", out);
    Ok(())
}
