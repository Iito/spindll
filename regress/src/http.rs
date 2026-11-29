// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Iito <https://github.com/Iito> and sarmientoF <https://github.com/sarmientoF>

//! Calls to the server under test: JSON in and out, and server-sent events.

use std::io::{BufRead, BufReader};
use std::net::TcpListener;
use std::time::Duration;

use anyhow::{Context, Result};
use reqwest::blocking::Client;
use serde_json::Value;

pub fn client() -> Result<Client> {
    Ok(Client::builder().timeout(Duration::from_secs(300)).build()?)
}

/// A port nothing listens on right now. Another process could take it before
/// the server does, but on a test machine that is rare enough.
pub fn free_port() -> Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

/// This machine's address on its network, if it has one: the source address
/// of a route to a documentation-only address. A UDP `connect` sends nothing.
pub fn lan_address() -> Option<std::net::IpAddr> {
    let socket = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    let ip = socket.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

/// Whether something answers a TCP connection at `ip:port` within two seconds.
pub fn answers(ip: std::net::IpAddr, port: u16) -> bool {
    std::net::TcpStream::connect_timeout(&(ip, port).into(), Duration::from_secs(2)).is_ok()
}

/// POST a JSON body; returns the status and the parsed reply (`Null` if the
/// reply isn't JSON).
pub fn post_json(client: &Client, url: &str, body: &Value) -> Result<(u16, Value)> {
    let resp = client
        .post(url)
        .header("content-type", "application/json")
        .body(serde_json::to_vec(body)?)
        .send()
        .with_context(|| format!("POST {url}"))?;
    let status = resp.status().as_u16();
    let bytes = resp.bytes()?;
    Ok((status, serde_json::from_slice(&bytes).unwrap_or(Value::Null)))
}

pub fn get_json(client: &Client, url: &str) -> Result<(u16, Value)> {
    let resp = client.get(url).send().with_context(|| format!("GET {url}"))?;
    let status = resp.status().as_u16();
    let bytes = resp.bytes()?;
    Ok((status, serde_json::from_slice(&bytes).unwrap_or(Value::Null)))
}

/// POST a JSON body and read the reply as server-sent events: the payload of
/// every `data:` line, in order, `[DONE]` included.
pub fn post_sse(client: &Client, url: &str, body: &Value) -> Result<(u16, Vec<String>)> {
    let resp = client
        .post(url)
        .header("content-type", "application/json")
        .header("accept", "text/event-stream")
        .body(serde_json::to_vec(body)?)
        .send()
        .with_context(|| format!("POST {url}"))?;
    let status = resp.status().as_u16();
    let mut events = Vec::new();
    for line in BufReader::new(resp).lines() {
        let line = line?;
        if let Some(data) = line.strip_prefix("data:") {
            events.push(data.trim().to_string());
        }
    }
    Ok((status, events))
}

/// The text of an OpenAI chat completion, streamed or not.
pub fn chat_text(reply: &Value) -> Option<String> {
    reply["choices"][0]["message"]["content"].as_str().map(str::to_string)
}

/// The text of a stream of chat-completion chunks, joined.
pub fn streamed_text(events: &[String]) -> String {
    events
        .iter()
        .filter_map(|e| serde_json::from_str::<Value>(e).ok())
        .filter_map(|chunk| chunk["choices"][0]["delta"]["content"].as_str().map(str::to_string))
        .collect()
}

/// The text of an Anthropic Messages reply.
pub fn messages_text(reply: &Value) -> Option<String> {
    let blocks = reply["content"].as_array()?;
    Some(blocks.iter().filter_map(|b| b["text"].as_str()).collect())
}

/// The text of an OpenAI Responses reply: `output_text` when the server sets
/// it, else the text parts of its message items.
pub fn responses_text(reply: &Value) -> Option<String> {
    if let Some(text) = reply["output_text"].as_str() {
        return Some(text.to_string());
    }
    let items = reply["output"].as_array()?;
    Some(
        items
            .iter()
            .filter_map(|item| item["content"].as_array())
            .flatten()
            .filter_map(|part| part["text"].as_str())
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_each_dialect() {
        assert_eq!(
            chat_text(&json!({"choices": [{"message": {"content": "Paris"}}]})).as_deref(),
            Some("Paris")
        );
        let events = vec![
            r#"{"choices":[{"delta":{"role":"assistant"}}]}"#.to_string(),
            r#"{"choices":[{"delta":{"content":"Par"}}]}"#.to_string(),
            r#"{"choices":[{"delta":{"content":"is"}}]}"#.to_string(),
            "[DONE]".to_string(),
        ];
        assert_eq!(streamed_text(&events), "Paris");
        assert_eq!(
            messages_text(&json!({"content": [{"type": "text", "text": "Paris"}]})).as_deref(),
            Some("Paris")
        );
        assert_eq!(
            responses_text(&json!({"output": [{"type": "message", "content": [{"type": "output_text", "text": "Paris"}]}]}))
                .as_deref(),
            Some("Paris")
        );
        assert_eq!(responses_text(&json!({"output_text": "Paris"})).as_deref(), Some("Paris"));
    }
}
