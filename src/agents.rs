use anyhow::{bail, Context, Result};
use clap::Subcommand;
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{env, fs, time::Duration};

const MAX_PROVIDERS: usize = 20;

#[derive(Debug, Serialize, Deserialize)]
pub struct Registry {
    pub providers: Vec<Provider>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Provider {
    pub name: String,
    pub kind: String,
    pub base_url: String,
    pub model: String,
    pub api_key_env: Option<String>,
    pub enabled: bool,
    pub timeout_secs: Option<u64>,
    pub max_tokens: Option<u32>,
}

#[derive(Subcommand)]
pub enum AgentCommand {
    List {
        #[arg(long, default_value = "agents/providers.json")]
        config: String,
    },
    Ask {
        #[arg(long)]
        provider: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "agents/providers.json")]
        config: String,
    },
}

fn load_registry(path: &str) -> Result<Registry> {
    let raw =
        fs::read_to_string(path).with_context(|| format!("Tidak bisa membaca registry: {path}"))?;
    let registry: Registry = serde_json::from_str(&raw)?;

    if registry.providers.len() > MAX_PROVIDERS {
        bail!("Maksimal hanya {MAX_PROVIDERS} provider.");
    }

    let mut names = std::collections::HashSet::new();

    for p in &registry.providers {
        if p.name.trim().is_empty() || !names.insert(p.name.to_lowercase()) {
            bail!("Nama provider kosong atau duplikat: {}", p.name);
        }

        if !matches!(
            p.kind.as_str(),
            "openai" | "anthropic" | "gemini" | "ollama" | "custom_json"
        ) {
            bail!("Adapter tidak dikenal: {}", p.kind);
        }
    }

    Ok(registry)
}

fn api_key(provider: &Provider) -> Result<Option<String>> {
    match &provider.api_key_env {
        Some(variable) => {
            let value = env::var(variable)
                .with_context(|| format!("Environment variable {variable} belum diatur"))?;
            if value.trim().is_empty() {
                bail!("API key kosong: {variable}");
            }
            Ok(Some(value))
        }
        None => Ok(None),
    }
}

fn extract_text(kind: &str, data: &Value) -> Result<String> {
    let value = match kind {
        "openai" => data.pointer("/choices/0/message/content"),
        "anthropic" => data.pointer("/content/0/text"),
        "gemini" => data.pointer("/candidates/0/content/parts/0/text"),
        "ollama" => data.pointer("/message/content"),
        "custom_json" => data
            .get("response")
            .or_else(|| data.get("output"))
            .or_else(|| data.get("text"))
            .or_else(|| data.get("content")),
        _ => None,
    };

    value
        .and_then(Value::as_str)
        .map(str::to_owned)
        .context("Respons provider tidak memiliki teks pada format yang diharapkan")
}

pub fn ask(path: &str, provider_name: &str, prompt: &str) -> Result<String> {
    let registry = load_registry(path)?;

    let provider = registry
        .providers
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(provider_name))
        .context("Provider tidak ditemukan")?;

    if !provider.enabled {
        bail!("Provider sedang dinonaktifkan");
    }

    let key = api_key(provider)?;
    let timeout = provider.timeout_secs.unwrap_or(60);
    let max_tokens = provider.max_tokens.unwrap_or(1024);

    let client = Client::builder()
        .timeout(Duration::from_secs(timeout))
        .build()?;

    let (url, body) = match provider.kind.as_str() {
        "openai" => (
            provider.base_url.clone(),
            json!({
                "model": provider.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens
            }),
        ),
        "anthropic" => (
            provider.base_url.clone(),
            json!({
                "model": provider.model,
                "max_tokens": max_tokens,
                "messages": [{"role": "user", "content": prompt}]
            }),
        ),
        "gemini" => (
            format!(
                "{}/{}:generateContent",
                provider.base_url.trim_end_matches('/'),
                provider.model
            ),
            json!({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_tokens}
            }),
        ),
        "ollama" => (
            provider.base_url.clone(),
            json!({
                "model": provider.model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": false
            }),
        ),
        "custom_json" => (
            provider.base_url.clone(),
            json!({
                "task": "chat",
                "prompt": prompt,
                "input": prompt,
                "model": provider.model
            }),
        ),
        _ => bail!("Adapter tidak didukung"),
    };

    let mut request = client.post(&url).json(&body);

    match provider.kind.as_str() {
        "anthropic" => {
            let token = key.as_deref().context("Anthropic membutuhkan API key")?;
            request = request
                .header("x-api-key", token)
                .header("anthropic-version", "2023-06-01");
        }
        "gemini" => {
            let token = key.as_deref().context("Gemini membutuhkan API key")?;
            request = request.query(&[("key", token)]);
        }
        "openai" | "custom_json" | "ollama" => {
            if let Some(token) = key.as_deref() {
                request = request.bearer_auth(token);
            }
        }
        _ => {}
    }

    let response = request.send()?;
    let status = response.status();
    let raw = response.text()?;

    if !status.is_success() {
        bail!(
            "Provider {} mengembalikan HTTP {}: {}",
            provider.name,
            status,
            raw.chars().take(1200).collect::<String>()
        );
    }

    let data: Value =
        serde_json::from_str(&raw).context("Provider mengembalikan JSON tidak valid")?;

    extract_text(&provider.kind, &data)
}

pub fn run(command: AgentCommand) -> Result<()> {
    match command {
        AgentCommand::List { config } => {
            let registry = load_registry(&config)?;
            println!("Providers: {}/{}", registry.providers.len(), MAX_PROVIDERS);

            for p in registry.providers {
                println!(
                    "{} | {} | {} | {}",
                    p.name,
                    p.kind,
                    p.model,
                    if p.enabled { "enabled" } else { "disabled" }
                );
            }
            Ok(())
        }
        AgentCommand::Ask {
            provider,
            prompt,
            config,
        } => {
            let answer = ask(&config, &provider, &prompt)?;
            println!("{answer}");
            Ok(())
        }
    }
}
