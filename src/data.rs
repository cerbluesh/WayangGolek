use anyhow::Result;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

const URL: &str = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt";
const CACHE: &str = "shakespeare.txt";

pub struct CharDataset {
    pub chars: Vec<char>,
    pub stoi: BTreeMap<char, u32>,
    pub itos: BTreeMap<u32, char>,
    pub data: Vec<u32>,
}

impl CharDataset {
    pub fn load() -> Result<Self> {
        if !Path::new(CACHE).exists() {
            println!("downloading shakespeare...");
            let resp = reqwest::blocking::get(URL)?.text()?;
            fs::write(CACHE, &resp)?;
        }
        let text = fs::read_to_string(CACHE)?;
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();
        let stoi: BTreeMap<char, u32> =
            chars.iter().enumerate().map(|(i, &c)| (c, i as u32)).collect();
        let itos: BTreeMap<u32, char> =
            chars.iter().enumerate().map(|(i, &c)| (i as u32, c)).collect();
        let data: Vec<u32> = text.chars().map(|c| stoi[&c]).collect();
        Ok(Self { chars, stoi, itos, data })
    }
    pub fn sample(&self, start: usize, block: usize) -> (Vec<u32>, Vec<u32>) {
        let x = self.data[start..start + block].to_vec();
        let y = self.data[start + 1..start + block + 1].to_vec();
        (x, y)
    }
}
