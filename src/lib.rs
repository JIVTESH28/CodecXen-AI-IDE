use pyo3::prelude::*;
use pyo3::exceptions::PyException;
use reqwest;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;

// Error handling
#[derive(Debug)]
pub struct ClaudeError(String);

impl std::fmt::Display for ClaudeError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "Claude API Error: {}", self.0)
    }
}

impl std::error::Error for ClaudeError {}

impl From<ClaudeError> for PyErr {
    fn from(err: ClaudeError) -> PyErr {
        PyException::new_err(err.to_string())
    }
}

// Message structure
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass]
pub struct Message {
    #[pyo3(get, set)]
    pub role: String,
    #[pyo3(get, set)]
    pub content: String,
}

#[pymethods]
impl Message {
    #[new]
    fn new(role: String, content: String) -> Self {
        Message { role, content }
    }
    
    fn __repr__(&self) -> String {
        format!("Message(role='{}', content='{}')", self.role, self.content)
    }
}

// Response structure
#[derive(Debug, Clone, Serialize, Deserialize)]
#[pyclass]
pub struct ClaudeResponse {
    #[pyo3(get)]
    pub content: String,
    #[pyo3(get)]
    pub model: String,
    #[pyo3(get)]
    pub usage: Option<HashMap<String, i32>>,
    #[pyo3(get)]
    pub stop_reason: Option<String>,
}

#[pymethods]
impl ClaudeResponse {
    fn __repr__(&self) -> String {
        format!("ClaudeResponse(content='{}...', model='{}')", 
                &self.content[..self.content.len().min(50)], self.model)
    }
}

// Configuration structure
#[derive(Debug, Clone)]
#[pyclass]
pub struct ClaudeConfig {
    #[pyo3(get, set)]
    pub api_key: Option<String>,
    #[pyo3(get, set)]
    pub api_url: String,
    #[pyo3(get, set)]
    pub model: String,
    #[pyo3(get, set)]
    pub max_tokens: i32,
    #[pyo3(get, set)]
    pub temperature: f64,
    #[pyo3(get, set)]
    pub timeout: u64,
}

#[pymethods]
impl ClaudeConfig {
    #[new]
    #[pyo3(signature = (
        api_key = None,
        api_url = "https://api.anthropic.com/v1/messages".to_string(),
        model = "claude-sonnet-4-20250514".to_string(),
        max_tokens = 4000,
        temperature = 0.7,
        timeout = 30
    ))]
    fn new(
        api_key: Option<String>,
        api_url: String,
        model: String,
        max_tokens: i32,
        temperature: f64,
        timeout: u64,
    ) -> Self {
        ClaudeConfig {
            api_key,
            api_url,
            model,
            max_tokens,
            temperature,
            timeout,
        }
    }

    fn load_from_env(&mut self) -> PyResult<()> {
        if self.api_key.is_none() {
            self.api_key = env::var("CLAUDE_API_KEY").ok()
                .or_else(|| env::var("ANTHROPIC_API_KEY").ok());
        }
        
        if let Ok(url) = env::var("CLAUDE_API_URL") {
            self.api_url = url;
        }
        
        if let Ok(model) = env::var("CLAUDE_MODEL") {
            self.model = model;
        }
        
        if let Ok(max_tokens) = env::var("CLAUDE_MAX_TOKENS") {
            if let Ok(parsed) = max_tokens.parse::<i32>() {
                self.max_tokens = parsed;
            }
        }
        
        if let Ok(temp) = env::var("CLAUDE_TEMPERATURE") {
            if let Ok(parsed) = temp.parse::<f64>() {
                self.temperature = parsed;
            }
        }
        
        if let Ok(timeout) = env::var("CLAUDE_TIMEOUT") {
            if let Ok(parsed) = timeout.parse::<u64>() {
                self.timeout = parsed;
            }
        }
        
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!("ClaudeConfig(model='{}', api_url='{}', max_tokens={}, temperature={}, has_api_key={})", 
                self.model, self.api_url, self.max_tokens, self.temperature, self.api_key.is_some())
    }
}

// Main Claude client
#[pyclass]
pub struct ClaudeConnection {
    config: ClaudeConfig,
    client: reqwest::Client,
    conversation_history: Vec<Message>,
    system_prompt: Option<String>,
    is_connected: bool,
}

#[pymethods]
impl ClaudeConnection {
    #[new]
    fn new(config: Option<ClaudeConfig>) -> PyResult<Self> {
        let mut config = config.unwrap_or_else(|| ClaudeConfig::new(
            None,
            "https://api.anthropic.com/v1/messages".to_string(),
            "claude-sonnet-4-20250514".to_string(),
            4000,
            0.7,
            30,
        ));
        
        config.load_from_env()?;
        
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(config.timeout))
            .build()
            .map_err(|e| ClaudeError(format!("Failed to create HTTP client: {}", e)))?;
            
        Ok(ClaudeConnection {
            config,
            client,
            conversation_history: Vec::new(),
            system_prompt: None,
            is_connected: false,
        })
    }

    fn open(&mut self) -> PyResult<bool> {
        // Validate configuration
        if self.config.api_key.is_none() {
            return Err(ClaudeError("API key not provided. Set CLAUDE_API_KEY or ANTHROPIC_API_KEY environment variable.".to_string()).into());
        }
        
        // Test connection with a minimal request
        let test_result = pyo3_asyncio::tokio::get_runtime().block_on(async {
            self._test_connection().await
        });
        
        match test_result {
            Ok(_) => {
                self.is_connected = true;
                Ok(true)
            }
            Err(e) => Err(e)
        }
    }

    fn is_connected(&self) -> bool {
        self.is_connected && self.config.api_key.is_some()
    }

    fn set_system_prompt(&mut self, prompt: String) {
        self.system_prompt = Some(prompt);
    }

    fn get_system_prompt(&self) -> Option<String> {
        self.system_prompt.clone()
    }

    fn add_message(&mut self, role: String, content: String) {
        self.conversation_history.push(Message::new(role, content));
    }

    fn clear_history(&mut self) {
        self.conversation_history.clear();
    }

    fn get_history(&self) -> Vec<Message> {
        self.conversation_history.clone()
    }

    fn send_message(&mut self, message: String) -> PyResult<ClaudeResponse> {
        if !self.is_connected() {
            return Err(ClaudeError("Connection not opened. Call open() first.".to_string()).into());
        }

        pyo3_asyncio::tokio::get_runtime().block_on(async {
            self._send_message_async(message).await
        })
    }

    fn chat(&mut self, user_message: String) -> PyResult<ClaudeResponse> {
        if !self.is_connected() {
            return Err(ClaudeError("Connection not opened. Call open() first.".to_string()).into());
        }

        self.add_message("user".to_string(), user_message.clone());
        let response = self.send_message(user_message)?;
        self.add_message("assistant".to_string(), response.content.clone());
        Ok(response)
    }

    // Streaming method placeholder (requires async support)
    fn send_message_stream(&mut self, message: String, callback: PyObject) -> PyResult<()> {
        if !self.is_connected() {
            return Err(ClaudeError("Connection not opened. Call open() first.".to_string()).into());
        }

        // This would require implementing async streaming
        // For now, we'll provide a sync version that calls the callback with chunks
        let response = self.send_message(message)?;
        
        // Simulate streaming by splitting the response into owned String chunks
        let chunks: Vec<String> = response.content.chars()
            .collect::<Vec<char>>()
            .chunks(50)
            .map(|chunk| chunk.iter().collect::<String>())
            .collect();
            
        Python::with_gil(|py| {
            for s in chunks.iter() {
                // pass &str to callback by borrowing from the owned String
                callback.call1(py, (s.as_str(),))?;
            }
            Ok::<(), PyErr>(())
        })?;
        
        Ok(())
    }

    fn configure(&mut self, 
                model: Option<String>,
                max_tokens: Option<i32>, 
                temperature: Option<f64>,
                timeout: Option<u64>) {
        if let Some(m) = model {
            self.config.model = m;
        }
        if let Some(mt) = max_tokens {
            self.config.max_tokens = mt;
        }
        if let Some(t) = temperature {
            self.config.temperature = t;
        }
        if let Some(to) = timeout {
            self.config.timeout = to;
            // Recreate client with new timeout
            if let Ok(client) = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(self.config.timeout))
                .build() {
                self.client = client;
            }
        }
    }

    fn get_config(&self) -> ClaudeConfig {
        self.config.clone()
    }

    fn close(&mut self) {
        self.is_connected = false;
    }

    fn __repr__(&self) -> String {
        format!("ClaudeConnection(model='{}', connected={}, messages={})", 
                self.config.model, 
                self.is_connected(),
                self.conversation_history.len())
    }
}

impl ClaudeConnection {
    async fn _test_connection(&self) -> PyResult<()> {
        let api_key = self.config.api_key.as_ref()
            .ok_or_else(|| ClaudeError("API key not set".to_string()))?;

        // Send a minimal test message
        let test_payload = json!({
            "model": self.config.model,
            "max_tokens": 10,
            "messages": [{
                "role": "user",
                "content": "Hi"
            }]
        });

        let response = self.client
            .post(&self.config.api_url)
            .header("Content-Type", "application/json")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&test_payload)
            .send()
            .await
            .map_err(|e| ClaudeError(format!("Connection test failed: {}", e)))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ClaudeError(format!("API test failed ({}): {}", status, error_text)).into());
        }

        Ok(())
    }

    async fn _send_message_async(&self, message: String) -> PyResult<ClaudeResponse> {
        let api_key = self.config.api_key.as_ref()
            .ok_or_else(|| ClaudeError("API key not set".to_string()))?;

        let mut messages = self.conversation_history.clone();
        messages.push(Message::new("user".to_string(), message));

        let mut payload = json!({
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": messages.iter().map(|m| {
                json!({
                    "role": m.role,
                    "content": m.content
                })
            }).collect::<Vec<Value>>()
        });

        if let Some(ref system_prompt) = self.system_prompt {
            payload["system"] = json!(system_prompt);
        }

        let response = self.client
            .post(&self.config.api_url)
            .header("Content-Type", "application/json")
            .header("x-api-key", api_key)
            .header("anthropic-version", "2023-06-01")
            .json(&payload)
            .send()
            .await
            .map_err(|e| ClaudeError(format!("Request failed: {}", e)))?;

        // capture status BEFORE consuming the response body
        let status = response.status();
        if !status.is_success() {
            let error_text = response.text().await.unwrap_or_else(|_| "Unknown error".to_string());
            return Err(ClaudeError(format!("API error ({}): {}", status, error_text)).into());
        }

        let response_json: Value = response.json().await
            .map_err(|e| ClaudeError(format!("Failed to parse response: {}", e)))?;

        // Handle different response formats
        let content = if let Some(content_array) = response_json["content"].as_array() {
            if let Some(first_content) = content_array.first() {
                first_content["text"].as_str().unwrap_or("").to_string()
            } else {
                String::new()
            }
        } else {
            response_json["content"].as_str().unwrap_or("").to_string()
        };

        let usage = response_json.get("usage").and_then(|u| {
            let mut usage_map = HashMap::new();
            if let Some(input_tokens) = u["input_tokens"].as_i64() {
                usage_map.insert("input_tokens".to_string(), input_tokens as i32);
            }
            if let Some(output_tokens) = u["output_tokens"].as_i64() {
                usage_map.insert("output_tokens".to_string(), output_tokens as i32);
            }
            if !usage_map.is_empty() {
                Some(usage_map)
            } else {
                None
            }
        });

        let stop_reason = response_json["stop_reason"].as_str().map(|s| s.to_string());

        Ok(ClaudeResponse {
            content,
            model: self.config.model.clone(),
            usage,
            stop_reason,
        })
    }
}

// Utility functions
#[pyfunction]
fn load_env_file(path: Option<String>) -> PyResult<()> {
    let env_path = path.unwrap_or_else(|| ".env".to_string());
    
    match std::fs::read_to_string(&env_path) {
        Ok(content) => {
            for line in content.lines() {
                let line = line.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                
                if let Some((key, value)) = line.split_once('=') {
                    let key = key.trim();
                    let value = value.trim().trim_matches('"').trim_matches('\'');
                    env::set_var(key, value);
                }
            }
        }
        Err(e) => {
            // Don't fail if .env doesn't exist
            eprintln!("Warning: Could not read .env file '{}': {}", env_path, e);
        }
    }
    
    Ok(())
}

#[pyfunction]
fn create_message(role: String, content: String) -> Message {
    Message::new(role, content)
}

#[pyfunction] 
fn get_available_models() -> Vec<String> {
    vec![
        // Claude 4 models (latest)
        "claude-opus-4-1-20250805".to_string(),
        "claude-opus-4-20250514".to_string(), 
        "claude-sonnet-4-20250514".to_string(),
        // Claude 3.x models
        "claude-3-7-sonnet-20250219".to_string(),
        "claude-3-5-haiku-20241022".to_string(),
        "claude-3-haiku-20240307".to_string(),
        // Aliases (convenience)
        "claude-opus-4-1".to_string(),
        "claude-opus-4-0".to_string(),
        "claude-sonnet-4-0".to_string(),
        "claude-3-7-sonnet-latest".to_string(),
        "claude-3-5-haiku-latest".to_string(),
    ]
}

// Module definition
#[pymodule]
fn claude_llm_sdk(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<ClaudeConnection>()?;
    m.add_class::<ClaudeConfig>()?;
    m.add_class::<Message>()?;
    m.add_class::<ClaudeResponse>()?;
    
    m.add_function(wrap_pyfunction!(load_env_file, m)?)?;
    m.add_function(wrap_pyfunction!(create_message, m)?)?;
    m.add_function(wrap_pyfunction!(get_available_models, m)?)?;
    
    Ok(())
}