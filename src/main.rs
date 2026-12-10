use anyhow::Result;
use clap::{Parser, Subcommand};

mod config;
mod data;
mod generate;
mod model;
mod train;

#[derive(Parser)]
#[command(name = "wayang")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Train {
        #[arg(long, default_value_t = 500)]
        steps: usize,
        #[arg(long, default_value = "checkpoints")]
        out: String,
    },
    Generate {
        #[arg(long, default_value = "checkpoints")]
        dir: String,
        #[arg(long, default_value = "ROMEO:")]
        prompt: String,
        #[arg(long, default_value_t = 200)]
        n: usize,
        #[arg(long, default_value_t = 0.6)]
        temperature: f64,
        #[arg(long, default_value_t = 1.3)]
        rep: f32,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Train { steps, out } => train::run(steps, &out),
        Commands::Generate { dir, prompt, n, temperature, rep } => {
            generate::run(&dir, &prompt, n, temperature, rep)
        }
    }
}
