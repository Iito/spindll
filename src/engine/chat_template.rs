//! Faithful chat-template rendering for GGUF models.
//!
//! GGUF bakes the model's exact training template into the `tokenizer.chat_template`
//! metadata key — a Hugging Face Jinja template. llama.cpp's legacy
//! `llama_chat_apply_template` only substring-detects ~55 hard-coded formats and
//! returns `-1` on anything else, so it cannot render an arbitrary embedded
//! template (its own header says it *"does not use a jinja parser"*). We render
//! the real template with [minijinja] instead — the path llama-cpp-2's own docs
//! recommend — which matches what the MLX backend already does via
//! swift-transformers, closing the GGUF/MLX parity gap.
//!
//! [`render`] is intentionally free of any llama.cpp types so it can be unit
//! tested against real template strings without loading a model. The caller
//! ([`super::apply_chat_template_with_fallback`]) supplies the `bos`/`eos` token
//! strings and falls back to the legacy formatter when a model ships no template
//! or uses a Jinja feature minijinja can't handle.
//!
//! [minijinja]: https://github.com/mitsuhiko/minijinja

use minijinja::{Environment, Error, ErrorKind, Value, context};

/// Render a Hugging Face Jinja chat template to a prompt string.
///
/// `messages` are `(role, content)` pairs; `bos_token`/`eos_token` are the
/// model's special-token strings (templates reference them directly, e.g.
/// `{{ bos_token }}`). With `add_generation_prompt` the template appends the
/// opening of an assistant turn so the model continues from there.
///
/// `tools`, when `Some`, is the OpenAI `[{"type":"function","function":{…}}]`
/// array bound to the template's `tools` variable so tool-aware templates emit
/// the model's trained tool-calling format.
pub(crate) fn render(
    template: &str,
    messages: &[(String, String)],
    tools: Option<&serde_json::Value>,
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
) -> anyhow::Result<String> {
    let mut env = Environment::new();

    // Match Hugging Face's `apply_chat_template`, which renders with
    // `trim_blocks=True, lstrip_blocks=True`. Without these the whitespace of
    // the rendered prompt diverges from what the model was trained on.
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);

    // HF templates are written for Python Jinja2 and call Python str/list
    // methods (`.strip()`, `.startswith()`, `.split()`, …). pycompat routes
    // those method calls to Python-compatible implementations.
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);

    // Templates call `raise_exception(...)` to reject unsupported message
    // shapes (e.g. a standalone system role). Surface it as a render error.
    env.add_function("raise_exception", raise_exception);

    env.add_template("chat", template)
        .map_err(|e| anyhow::anyhow!("invalid chat template: {}", render_error_chain(&e)))?;
    let tmpl = env
        .get_template("chat")
        .map_err(|e| anyhow::anyhow!("chat template unavailable: {e}"))?;

    // A template that only loops over typed parts renders a plain-string
    // message as nothing, so give it parts. A multimodal turn's image marker
    // is part of its text already, so it survives as a text part, the way
    // llama-server passes images to such templates.
    let typed = needs_typed_content(&tmpl, bos_token, eos_token);
    let msgs: Vec<serde_json::Value> = messages
        .iter()
        .map(|(role, content)| {
            if typed {
                serde_json::json!({ "role": role, "content": [{ "type": "text", "text": content }] })
            } else {
                serde_json::json!({ "role": role, "content": content })
            }
        })
        .collect();

    // `tools` (the OpenAI `[{type, function}]` array) is exposed only when
    // present; left undefined otherwise so `{% if tools %}` is falsy and
    // tool-aware templates render their model-native tool preamble.
    let tools_ctx = tools.map(Value::from_serialize).unwrap_or(Value::UNDEFINED);

    tmpl.render(context! {
        messages => Value::from_serialize(&msgs),
        tools => tools_ctx,
        add_generation_prompt => add_generation_prompt,
        bos_token => bos_token,
        eos_token => eos_token,
    })
    .map_err(|e| anyhow::anyhow!("chat template render failed: {}", render_error_chain(&e)))
}

/// Whether the template drops a message whose content is a plain string but
/// renders the same text given as a typed part. ggml-org's SmolVLM GGUF, for
/// one, only loops over `message['content']` as parts, so a string renders as
/// nothing: the text and any image marker vanish.
fn needs_typed_content(tmpl: &minijinja::Template<'_, '_>, bos_token: &str, eos_token: &str) -> bool {
    const PROBE: &str = "spindllprobe7c1e";
    let renders_probe = |content: serde_json::Value| {
        let msgs = [serde_json::json!({ "role": "user", "content": content })];
        tmpl.render(context! {
            messages => Value::from_serialize(&msgs),
            tools => Value::UNDEFINED,
            add_generation_prompt => false,
            bos_token => bos_token,
            eos_token => eos_token,
        })
        .is_ok_and(|out| out.contains(PROBE))
    };
    !renders_probe(serde_json::json!(PROBE))
        && renders_probe(serde_json::json!([{ "type": "text", "text": PROBE }]))
}

/// Jinja `raise_exception(msg)` — templates call it to reject inputs they can't
/// represent. Maps to a minijinja error so [`render`] returns `Err`.
fn raise_exception(msg: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, msg))
}

/// minijinja errors carry their real cause in `.source()`; the top-level
/// `Display` alone is often just "invalid operation". Walk the chain so the
/// fallback log says *why* a template failed.
fn render_error_chain(err: &Error) -> String {
    use std::error::Error as _;
    let mut out = err.to_string();
    let mut src = err.source();
    while let Some(e) = src {
        out.push_str(&format!(": {e}"));
        src = e.source();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal ChatML template (Qwen2.5 / many others ship this shape).
    const CHATML: &str = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}";

    fn msgs(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(r, c)| (r.to_string(), c.to_string()))
            .collect()
    }

    /// The chat template in ggml-org/SmolVLM-256M-Instruct-GGUF, as shipped:
    /// it only loops over `message['content']` as typed parts.
    const SMOLVLM_GGUF: &str = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

    /// The same model's template in its source repo, which takes strings too.
    const SMOLVLM_SOURCE: &str = "<|im_start|>{% for message in messages %}{{message['role'] | capitalize}}{% if message['content'] is string %}{{': ' + message['content']}}{% else %}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}{% endif %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}";

    #[test]
    fn a_template_that_only_renders_typed_parts_gets_parts() {
        let out = render(SMOLVLM_GGUF, &msgs(&[("user", "What is the capital of France?")]), None, "", "", true)
            .unwrap();
        assert_eq!(out, "<|im_start|>User: What is the capital of France?<end_of_utterance>\nAssistant:");
    }

    #[test]
    fn an_image_marker_survives_a_typed_parts_template() {
        // mtmd counts this marker against the images it was given.
        let out = render(SMOLVLM_GGUF, &msgs(&[("user", "<__media__>What color is the circle?")]), None, "", "", true)
            .unwrap();
        assert!(out.contains("User: <__media__>What color is the circle?"), "{out}");
    }

    #[test]
    fn templates_that_take_strings_still_get_strings() {
        assert!(!needs_typed_content(&template_of(CHATML), "", ""));
        assert!(!needs_typed_content(&template_of(SMOLVLM_SOURCE), "", ""));
        assert!(needs_typed_content(&template_of(SMOLVLM_GGUF), "", ""));
        // Both spellings of SmolVLM's template now render the same prompt.
        let pairs = msgs(&[("user", "Hi")]);
        assert_eq!(
            render(SMOLVLM_SOURCE, &pairs, None, "", "", true).unwrap(),
            render(SMOLVLM_GGUF, &pairs, None, "", "", true).unwrap()
        );
    }

    fn template_of(source: &'static str) -> minijinja::Template<'static, 'static> {
        let env: &'static mut Environment<'static> = Box::leak(Box::new(Environment::new()));
        env.add_template("t", source).unwrap();
        env.get_template("t").unwrap()
    }

    #[test]
    fn renders_chatml_with_generation_prompt() {
        let out = render(
            CHATML,
            &msgs(&[("system", "You are helpful."), ("user", "Hi")]),
            None,
            "<s>",
            "</s>",
            true,
        )
        .unwrap();
        assert_eq!(
            out,
            "<|im_start|>system\nYou are helpful.<|im_end|>\n\
             <|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n"
        );
    }

    #[test]
    fn omits_generation_prompt_when_disabled() {
        let out = render(CHATML, &msgs(&[("user", "Hi")]), None, "<s>", "</s>", false).unwrap();
        assert_eq!(out, "<|im_start|>user\nHi<|im_end|>\n");
    }

    #[test]
    fn pycompat_supplies_python_string_methods() {
        // `.strip()` and `.upper()` are Python str methods, not native Jinja.
        let out = render(
            "{{ messages[0]['content'].strip().upper() }}",
            &msgs(&[("user", "  hi there  ")]),
            None,
            "<s>",
            "</s>",
            false,
        )
        .unwrap();
        assert_eq!(out, "HI THERE");
    }

    #[test]
    fn bos_token_is_available_to_template() {
        let out = render(
            "{{ bos_token }}{{ messages[0]['content'] }}",
            &msgs(&[("user", "x")]),
            None,
            "<|begin_of_text|>",
            "</s>",
            false,
        )
        .unwrap();
        assert_eq!(out, "<|begin_of_text|>x");
    }

    #[test]
    fn raise_exception_becomes_render_error() {
        let tmpl = "{% if messages[0]['role'] == 'system' %}\
                    {{ raise_exception('System role not supported') }}{% endif %}ok";
        let err = render(tmpl, &msgs(&[("system", "hello")]), None, "<s>", "</s>", false)
            .unwrap_err();
        assert!(
            err.to_string().contains("System role not supported"),
            "error should carry the template's message, got: {err}"
        );
    }

    #[test]
    fn trim_blocks_removes_block_line_newlines() {
        // trim_blocks (a Hugging Face default) drops the newline immediately
        // after a `%}`, so block tags on their own lines don't inject blank
        // lines between turns.
        let tmpl = "{% for m in messages %}\n{{ m['content'] }}\n{% endfor %}";
        let out = render(tmpl, &msgs(&[("user", "a"), ("assistant", "b")]), None, "<s>", "</s>", false)
            .unwrap();
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn lstrip_blocks_strips_indent_before_block_tags() {
        // lstrip_blocks (a Hugging Face default) strips leading whitespace before
        // a `{%` block tag — but NOT before a `{{` expression — so indented
        // control blocks contribute no spaces to the output.
        let out = render(
            "x\n    {% if true %}y{% endif %}",
            &msgs(&[("user", "unused")]),
            None,
            "<s>",
            "</s>",
            false,
        )
        .unwrap();
        assert_eq!(out, "x\ny");
    }

    #[test]
    fn invalid_template_is_an_error_not_a_panic() {
        let err = render("{% for x in %}", &msgs(&[("user", "hi")]), None, "<s>", "</s>", false)
            .unwrap_err();
        assert!(err.to_string().contains("chat template"));
    }

    #[test]
    fn tools_are_exposed_to_tool_aware_templates() {
        // A tool-aware template renders the model-native tool preamble from the
        // `tools` array (OpenAI `{type, function}` shape).
        let tmpl = "{% if tools %}{% for t in tools %}<tool>{{ t.function.name }}</tool>{% endfor %}{% endif %}{{ messages[0]['content'] }}";
        let tools = serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
        ]);
        let out = render(
            tmpl,
            &msgs(&[("user", "hi")]),
            Some(&tools),
            "<s>",
            "</s>",
            false,
        )
        .unwrap();
        assert_eq!(out, "<tool>get_weather</tool>hi");
    }

    #[test]
    fn absent_tools_are_falsy_not_an_error() {
        // With no tools, `{% if tools %}` must be false (undefined, not an empty
        // sequence that errors) so ordinary turns render unchanged.
        let tmpl = "{% if tools %}TOOLS{% endif %}{{ messages[0]['content'] }}";
        let out = render(tmpl, &msgs(&[("user", "hi")]), None, "<s>", "</s>", false).unwrap();
        assert_eq!(out, "hi");
    }
}
