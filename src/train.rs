use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::{
    ops::log_softmax,
    optim::{AdamW, ParamsAdamW},
    VarBuilder, VarMap,
};
use rand::Rng;
use std::fs;

use crate::config::BrainConfig;
use crate::data::CharDataset;
use crate::model::BrainNet;

pub fn run(max_steps: usize, out: &str) -> Result<()> {
    let device = Device::new_cpu();
    let ds = CharDataset::load()?;
    let cfg = BrainConfig::small(ds.chars.len());
    println!("vocab: {} | data: {} chars", cfg.vocab, ds.data.len());

    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = BrainNet::new(&cfg, vb.pp("model"))?;

    let n: usize = varmap.all_vars().iter().map(|v| v.elem_count()).sum();
    println!("params: {:.2}M", n as f64 / 1e6);

    let params = ParamsAdamW { lr: 3e-4, weight_decay: 0.1, ..Default::default() };
    let mut opt = AdamW::new(varmap.all_vars(), params)?;

    let block = 128;
    let batch = 16;
    let max_start = ds.data.len() - block - 1;
    let mut rng = rand::thread_rng();

    for step in 0..max_steps {
        let mut xs: Vec<Vec<u32>> = Vec::with_capacity(batch);
        let mut ys: Vec<Vec<u32>> = Vec::with_capacity(batch);
        for _ in 0..batch {
            let start = rng.gen_range(0..max_start);
            let (x, y) = ds.sample(start, block);
            xs.push(x);
            ys.push(y);
        }
        let xs_ref: Vec<&[u32]> = xs.iter().map(|v| v.as_slice()).collect();
        let ys_ref: Vec<&[u32]> = ys.iter().map(|v| v.as_slice()).collect();
        let x_t = Tensor::new(xs_ref.as_slice(), &device)?;
        let y_t = Tensor::new(ys_ref.as_slice(), &device)?;

        let (logits, _doubt) = model.forward(&x_t, true)?;
        let (b, t, v) = logits.dims3()?;
        let flat = logits.reshape((b * t, v))?;
        let y_flat = y_t.reshape(b * t)?;

        let logp = log_softmax(&flat, 1)?;
        let picked = logp.gather(&y_flat.unsqueeze(1)?, 1)?.squeeze(1)?.neg()?;
        let loss = picked.mean_all()?;

        opt.backward_step(&loss)?;

        if step % 25 == 0 {
            let l: f32 = loss.to_scalar()?;
            println!("step {:5} | lm {:.3}", step, l);
        }
    }

    fs::create_dir_all(out)?;
    varmap.save(format!("{}/model.safetensors", out))?;
    fs::write(format!("{}/config.json", out), serde_json::to_string_pretty(&cfg)?)?;
    println!("saved {}/model.safetensors + config.json", out);
    Ok(())
}
