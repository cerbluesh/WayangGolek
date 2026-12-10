use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_experts: usize,
    pub n_active_experts: usize,
    pub expert_hidden: usize,
    pub n_cerebrum_blocks: usize,
    pub n_heads: usize,
    pub n_cerebellum_blocks: usize,
    pub max_memory: usize,
}

impl BrainConfig {
    pub fn small(vocab: usize) -> Self {
        Self {
            vocab,
            d_model: 128,
            n_experts: 4,
            n_active_experts: 2,
            expert_hidden: 384,
            n_cerebrum_blocks: 2,
            n_heads: 4,
            n_cerebellum_blocks: 1,
            max_memory: 64,
        }
    }
}
