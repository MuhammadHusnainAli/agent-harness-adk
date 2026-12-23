//! Guardrails that live in a service of your own, over REST or gRPC.
//!
//! ```
//! use agent_harness::guardrails::{AgentGuardrails, HTTPGuard};
//!
//! # fn main() -> agent_harness::Result<()> {
//! let pii = HTTPGuard::new("https://guards.internal/v1/pii")?.token("from your vault");
//! let rails = AgentGuardrails::default().input(pii.clone()).output(pii);
//! assert_eq!(rails.input[0].name, "pii");
//! # Ok(())
//! # }
//! ```
//!
//! They stand in the same lists as your functions, and do the same three things:
//! let the text through, replace it, or refuse it. An [`HTTPGuard`] posts
//!
//! ```json
//! {"text": "...", "where": "input", "agent": "...", "run_id": "...", "user_id": null, "tenant_id": null}
//! ```
//!
//! (and `task`, on the way out) and reads `{"allowed": true}`,
//! `{"allowed": false, "reason": "..."}` or
//! `{"allowed": true, "text": "use this instead"}`. A service that already
//! speaks another way is described, not rewritten: see [`HTTPGuard::template`],
//! [`HTTPGuard::refused`] and [`HTTPGuard::verdict`].
//!
//! **When the service is down** the call is tried again, then the text is
//! refused. [`OnError::Allow`] lets it through instead, with a warning in the
//! log. That is only for an outage: a wrong address, a refused key or an answer
//! that makes no sense still refuses, because it would otherwise switch the
//! guard off for good.

use std::fmt;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use futures::future::BoxFuture;
use serde_json::{Map, Value, json};

use super::functions::{Failure, Guard, GuardContext, GuardVerdict};
use super::llm::OnError;
use crate::errors::{Error, Result};
use crate::llm_providers::base::install_tls;
use crate::llm_providers::resilience::{RetryPolicy, retry_after};

/// Why one try did not work.
enum Miss {
    /// The service could not answer now, and how long it asked us to wait.
    Outage(String, Option<f64>),
    /// Trying again will not help.
    Broken(Failure),
}

/// How hard to try, and what an outage means. Shared by both kinds of service.
#[derive(Clone)]
struct Trying {
    timeout: f64,
    retry: RetryPolicy,
    on_error: OnError,
}

impl Default for Trying {
    fn default() -> Self {
        let retry = RetryPolicy { max_retries: 2, initial_delay: 0.2, max_delay: 2.0, max_retry_after: 5.0, ..Default::default() };
        Self { timeout: 5.0, retry, on_error: OnError::Block }
    }
}

impl Trying {
    /// The answer, or `None` when the service is down and that lets a text through.
    async fn run<T, Fut>(&self, name: &str, ask: impl Fn() -> Fut) -> std::result::Result<Option<T>, Failure>
    where
        Fut: Future<Output = std::result::Result<T, Miss>>,
    {
        let mut attempt = 0;
        loop {
            let made = match tokio::time::timeout(Duration::from_secs_f64(self.timeout), ask()).await {
                Ok(made) => made,
                Err(_) => Err(Miss::Outage(format!("no answer in {}s", self.timeout), None)),
            };
            let (said, asked) = match made {
                Ok(answer) => return Ok(Some(answer)),
                Err(Miss::Broken(why)) => return Err(why),
                Err(Miss::Outage(said, asked)) => (said, asked),
            };
            let wait = asked.unwrap_or_else(|| self.retry.backoff(attempt));
            if attempt < self.retry.max_retries && wait <= self.retry.max_retry_after {
                attempt += 1;
                tokio::time::sleep(Duration::from_secs_f64(wait.max(0.0))).await;
                continue;
            }
            if self.on_error == OnError::Allow {
                tracing::warn!(guardrail = %name, "guardrail let a text through unchecked: {said}");
                return Ok(None);
            }
            return Err(Failure::Service(said));
        }
    }
}

/// Seconds for one try; anything that is not a usable length of time is the default.
fn seconds(given: f64) -> f64 {
    if given > 0.0 && Duration::try_from_secs_f64(given).is_ok() { given } else { Trying::default().timeout }
}

/// `results.0.flagged`, through objects and arrays.
fn dig<'a>(answer: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(answer, |at, part| match at {
        Value::Array(items) => part.parse::<usize>().ok().and_then(|n| items.get(n)),
        other => other.get(part),
    })
}

fn fields(text: &str, ctx: &GuardContext) -> Map<String, Value> {
    // On the way in, `ctx.task` is what was asked before the guards ahead of
    // this one rewrote it. What they took out does not leave the process.
    let task = if ctx.place == "output" { &ctx.task } else { text };
    let Value::Object(map) = json!({
        "text": text, "where": ctx.place, "agent": ctx.agent, "run_id": ctx.run_id,
        "user_id": ctx.user_id, "tenant_id": ctx.tenant_id, "task": task,
    }) else {
        unreachable!("an object literal")
    };
    map
}

/// Fill `{text}` and the rest into a template, once: never into what was filled in.
fn fill(template: &Value, fields: &Map<String, Value>) -> Value {
    match template {
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), fill(v, fields))).collect()),
        Value::Array(a) => a.iter().map(|v| fill(v, fields)).collect(),
        Value::String(s) => {
            if let Some(whole) = s.strip_prefix('{').and_then(|s| s.strip_suffix('}')).and_then(|name| fields.get(name)) {
                return whole.clone();
            }
            let (mut out, mut rest) = (String::new(), s.as_str());
            while let Some(open) = rest.find('{') {
                out.push_str(&rest[..open]);
                rest = &rest[open..];
                let found = rest.find('}').and_then(|close| fields.get(&rest[1..close]).map(|v| (close, v)));
                match found {
                    Some((close, value)) => {
                        out.push_str(value.as_str().unwrap_or(""));
                        rest = &rest[close + 1..];
                    }
                    None => {
                        out.push('{');
                        rest = &rest[1..];
                    }
                }
            }
            Value::String(out + rest)
        }
        other => other.clone(),
    }
}

type HeaderFn = Arc<dyn Fn() -> BoxFuture<'static, Result<Vec<(String, String)>>> + Send + Sync>;
type RequestFn = Arc<dyn Fn(&str, &GuardContext) -> Value + Send + Sync>;
type VerdictFn = Arc<dyn Fn(&Value) -> GuardVerdict + Send + Sync>;

/// A guardrail behind a REST endpoint. It goes wherever a [`Guard`] does.
#[derive(Clone)]
pub struct HTTPGuard {
    name: String,
    url: reqwest::Url,
    client: Option<reqwest::Client>,
    token: Option<String>,
    headers: Vec<(String, String)>,
    fresh: Option<HeaderFn>,
    request: Option<RequestFn>,
    verdict: Option<VerdictFn>,
    allowed: Option<String>,
    refused: Option<String>,
    reason: String,
    replacement: String,
    trying: Trying,
}

impl HTTPGuard {
    /// Where to POST. The last part of the address names the guard, unless
    /// [`name`](Self::name) does.
    pub fn new(url: &str) -> Result<Self> {
        let parsed = reqwest::Url::parse(url)
            .ok()
            .filter(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
            .ok_or_else(|| Error::config(format!("a guard service needs an http:// or https:// address — got '{url}'")))?;
        let last = parsed.path().trim_end_matches('/').rsplit('/').next().unwrap_or("");
        Ok(Self {
            name: if last.is_empty() { parsed.host_str().unwrap_or("") } else { last }.to_string(),
            url: parsed,
            client: None,
            token: None,
            headers: vec![],
            fresh: None,
            request: None,
            verdict: None,
            allowed: Some("allowed".into()),
            refused: None,
            reason: "reason".into(),
            replacement: "text".into(),
            trying: Trying::default(),
        })
    }

    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Sent as `Authorization: Bearer …`.
    pub fn token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Sent with every call.
    pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }

    /// Headers made for each call, for a token that expires.
    pub fn headers_with<Fut>(mut self, make: impl Fn() -> Fut + Send + Sync + 'static) -> Self
    where
        Fut: Future<Output = Result<Vec<(String, String)>>> + Send + 'static,
    {
        self.fresh = Some(Arc::new(move || make().boxed()));
        self
    }

    /// The JSON to send, made from the text.
    pub fn request(mut self, make: impl Fn(&str, &GuardContext) -> Value + Send + Sync + 'static) -> Self {
        self.request = Some(Arc::new(make));
        self
    }

    /// The JSON to send, with `{text}`, `{where}`, `{agent}`, `{task}`,
    /// `{run_id}`, `{user_id}` and `{tenant_id}` filled in.
    pub fn template(self, template: Value) -> Self {
        self.request(move |text, ctx| fill(&template, &fields(text, ctx)))
    }

    /// Where the answer says it may pass, as a dotted path. `allowed` by default.
    pub fn allowed(mut self, path: impl Into<String>) -> Self {
        (self.allowed, self.refused) = (Some(path.into()), None);
        self
    }

    /// Where the answer says it may not, for a service that flags:
    /// `results.0.flagged`. Used instead of [`allowed`](Self::allowed).
    pub fn refused(mut self, path: impl Into<String>) -> Self {
        self.refused = Some(path.into());
        self
    }

    /// For a service that has no yes or no, and only returns the text to use.
    pub fn only_rewrites(mut self) -> Self {
        (self.allowed, self.refused) = (None, None);
        self
    }

    /// Where the answer says why. `reason` by default.
    pub fn reason(mut self, path: impl Into<String>) -> Self {
        self.reason = path.into();
        self
    }

    /// Where the answer has the text to use instead. `text` by default.
    pub fn replacement(mut self, path: impl Into<String>) -> Self {
        self.replacement = path.into();
        self
    }

    /// Read the answer yourself, in place of the four paths.
    pub fn verdict<V: Into<GuardVerdict>>(mut self, read: impl Fn(&Value) -> V + Send + Sync + 'static) -> Self {
        self.verdict = Some(Arc::new(move |answer| read(answer).into()));
        self
    }

    /// Seconds for each try. 5 by default.
    pub fn timeout(mut self, given: f64) -> Self {
        self.trying.timeout = seconds(given);
        self
    }

    /// How often to try again when the service is down or throttling. 2 by default.
    pub fn retries(mut self, retries: u32) -> Self {
        self.trying.retry.max_retries = retries;
        self
    }

    /// What it means that the service is still down after that. `Block` by default.
    pub fn on_error(mut self, what: OnError) -> Self {
        self.trying.on_error = what;
        self
    }

    /// Your own client, for mTLS or a proxy. Build it with redirects off: they
    /// would carry the text to an address nobody chose.
    pub fn client(mut self, client: reqwest::Client) -> Self {
        self.client = Some(client);
        self
    }

    async fn ask(&self, client: &reqwest::Client, body: &Value) -> std::result::Result<Value, Miss> {
        let mut call = client.post(self.url.clone()).json(body);
        let fresh = match &self.fresh {
            Some(make) => make().await.map_err(|e| Miss::Broken(e.into()))?,
            None => vec![],
        };
        for (name, value) in self.headers.iter().chain(&fresh) {
            call = call.header(name, value);
        }
        if let Some(token) = &self.token {
            call = call.bearer_auth(token);
        }
        let broken = |said: String| Miss::Broken(Failure::Service(said));
        // The error itself may name the address, and so whatever is in it.
        let unreached = |e: reqwest::Error| if e.is_builder() { broken("its request could not be built".into()) } else { Miss::Outage("it could not be reached".into(), None) };
        let reply = call.send().await.map_err(unreached)?;
        let status = reply.status();
        if self.trying.retry.should_retry_status(status.as_u16()) {
            let wait = retry_after(Some(reply.headers()), None, status.as_u16() == 429);
            return Err(Miss::Outage(format!("it answered {}", status.as_u16()), wait));
        }
        if !status.is_success() {
            return Err(broken(format!("it answered {}", status.as_u16())));
        }
        let bytes = reply.bytes().await.map_err(unreached)?;
        serde_json::from_slice(&bytes).map_err(|_| broken("its answer is not JSON".into()))
    }

    fn read(&self, answer: &Value) -> std::result::Result<GuardVerdict, Failure> {
        if let Some(read) = &self.verdict {
            return Ok(read(answer));
        }
        let says = self.refused.as_ref().or(self.allowed.as_ref());
        if let Some(path) = says {
            let Some(found) = dig(answer, path).and_then(Value::as_bool) else {
                return Err(Failure::Service(format!("its answer has no true or false at '{path}'")));
            };
            if found == self.refused.is_some() {
                let why = match dig(answer, &self.reason) {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.chars().take(500).collect(),
                    Some(other) => other.to_string().chars().take(500).collect(),
                };
                return Ok(GuardVerdict::Refuse(why));
            }
        }
        match dig(answer, &self.replacement) {
            Some(Value::String(new)) => Ok(GuardVerdict::Replace(new.clone())),
            None | Some(Value::Null) if says.is_some() => Ok(GuardVerdict::Pass),
            None | Some(Value::Null) => Err(Failure::Service(format!("its answer has no text at '{}'", self.replacement))),
            Some(_) => Err(Failure::Service(format!("what it has at '{}' is not text", self.replacement))),
        }
    }

    /// A guard service as a file names it: its address, or a mapping with `url`
    /// and the options above. Secrets are named (`token_env`, `headers_env`),
    /// never written in the file.
    pub(crate) fn from_config(config: &Value) -> Result<Self> {
        let mut options = match config {
            Value::String(url) => return Self::new(url),
            Value::Object(o) => o.clone(),
            other => return Err(Error::config(format!("a guard service is an address or a mapping — got {other}"))),
        };
        let secret = |variable: &Value| {
            let variable = variable.as_str().unwrap_or_default();
            std::env::var(variable).ok().filter(|v| !v.is_empty()).ok_or_else(|| Error::config(format!("the environment variable {variable} is not set")))
        };
        let Some(Value::String(url)) = options.remove("url") else {
            return Err(Error::config("a guard service needs a `url`"));
        };
        let mut guard = Self::new(&url)?;
        for (key, value) in options {
            let wrong = |wanted: &str| Error::config(format!("{url}: {key} must be {wanted} — got {value}"));
            let text = || value.as_str().map(str::to_string).ok_or_else(|| wrong("text"));
            guard = match key.as_str() {
                "name" => guard.name(text()?),
                "token_env" => guard.token(secret(&value)?),
                "headers" | "headers_env" => {
                    for (header, held) in value.as_object().ok_or_else(|| wrong("a mapping"))? {
                        let held = if key == "headers_env" { secret(held)? } else { held.as_str().ok_or_else(|| wrong("a mapping of text"))?.to_string() };
                        guard = guard.header(header, held);
                    }
                    guard
                }
                "request" => guard.template(value.clone()),
                "allowed" if value.is_null() => guard.only_rewrites(),
                // Whatever the order in the file, `refused` is used when it is there.
                "allowed" => {
                    guard.allowed = Some(text()?);
                    guard
                }
                "refused" => guard.refused(text()?),
                "reason" => guard.reason(text()?),
                "replacement" => guard.replacement(text()?),
                "timeout" => guard.timeout(value.as_f64().filter(|t| *t > 0.0).ok_or_else(|| wrong("a number above 0"))?),
                "retries" => guard.retries(value.as_u64().and_then(|n| u32::try_from(n).ok()).ok_or_else(|| wrong("a whole number"))?),
                "on_error" => match value.as_str() {
                    Some("block") => guard.on_error(OnError::Block),
                    Some("allow") => guard.on_error(OnError::Allow),
                    _ => return Err(wrong("'block' or 'allow'")),
                },
                _ => {
                    return Err(Error::config(format!(
                        "a guard service has no option '{key}'; it takes url, token_env, headers_env, allowed, headers, name, on_error, reason, refused, replacement, request, retries, timeout"
                    )));
                }
            };
        }
        Ok(guard)
    }
}

impl From<HTTPGuard> for Guard {
    fn from(mut guard: HTTPGuard) -> Self {
        let client = guard.client.take().unwrap_or_else(|| {
            install_tls();
            // No redirects: they would carry the text to an address nobody chose.
            reqwest::Client::builder().redirect(reqwest::redirect::Policy::none()).build().expect("reqwest client")
        });
        let (name, guard) = (guard.name.clone(), Arc::new(guard));
        Guard::from_service(name, move |text, ctx| {
            let (guard, client) = (guard.clone(), client.clone());
            async move {
                let body = match &guard.request {
                    Some(make) => make(&text, &ctx),
                    None => {
                        let mut all = fields(&text, &ctx);
                        if ctx.place != "output" {
                            all.shift_remove("task");
                        }
                        Value::Object(all)
                    }
                };
                match guard.trying.run(&guard.name, || guard.ask(&client, &body)).await? {
                    Some(answer) => guard.read(&answer),
                    None => Ok(GuardVerdict::Pass),
                }
            }
            .boxed()
        })
    }
}

impl fmt::Debug for HTTPGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HTTPGuard").field("name", &self.name).finish_non_exhaustive() // never the token
    }
}

type CallFn = Arc<dyn Fn(String, GuardContext) -> BoxFuture<'static, std::result::Result<GuardVerdict, i32>> + Send + Sync>;

/// A guardrail behind a gRPC method, called through your own generated client.
///
/// The function makes the call and says what the reply means, or returns the
/// status code of the failure. With `tonic`:
///
/// ```ignore
/// let toxicity = GRPCGuard::new("toxicity", move |text, _| {
///     let mut client = client.clone();
///     async move {
///         let reply = client.check(CheckRequest { text }).await.map_err(|s| s.code() as i32)?;
///         let reply = reply.into_inner();
///         Ok((reply.allowed, reply.reason))
///     }
/// });
/// ```
///
/// The channel is yours, and so are its TLS and credentials. This crate does
/// not depend on `tonic`.
#[derive(Clone)]
pub struct GRPCGuard {
    name: String,
    call: CallFn,
    trying: Trying,
}

impl GRPCGuard {
    pub fn new<V, Fut>(name: impl Into<String>, call: impl Fn(String, GuardContext) -> Fut + Send + Sync + 'static) -> Self
    where
        V: Into<GuardVerdict>,
        Fut: Future<Output = std::result::Result<V, i32>> + Send + 'static,
    {
        Self { name: name.into(), call: Arc::new(move |text, ctx| call(text, ctx).map(|made| made.map(Into::into)).boxed()), trying: Trying::default() }
    }

    /// Seconds for each try. 5 by default.
    pub fn timeout(mut self, given: f64) -> Self {
        self.trying.timeout = seconds(given);
        self
    }

    /// How often to try again when the service is down or throttling. 2 by default.
    pub fn retries(mut self, retries: u32) -> Self {
        self.trying.retry.max_retries = retries;
        self
    }

    /// What it means that the service is still down after that. `Block` by default.
    pub fn on_error(mut self, what: OnError) -> Self {
        self.trying.on_error = what;
        self
    }
}

impl From<GRPCGuard> for Guard {
    fn from(guard: GRPCGuard) -> Self {
        let (name, guard) = (guard.name.clone(), Arc::new(guard));
        Guard::from_service(name, move |text, ctx| {
            let guard = guard.clone();
            async move {
                let ask = || {
                    (guard.call)(text.clone(), ctx.clone()).map(|made| {
                        made.map_err(|code| match code {
                            // The service is in trouble, not the call wrong.
                            2 => Miss::Outage("it answered UNKNOWN".into(), None),
                            4 => Miss::Outage("it answered DEADLINE_EXCEEDED".into(), None),
                            8 => Miss::Outage("it answered RESOURCE_EXHAUSTED".into(), None),
                            13 => Miss::Outage("it answered INTERNAL".into(), None),
                            14 => Miss::Outage("it answered UNAVAILABLE".into(), None),
                            other => Miss::Broken(Failure::Service(format!("it answered gRPC status {other}"))),
                        })
                    })
                };
                Ok(guard.trying.run(&guard.name, ask).await?.unwrap_or(GuardVerdict::Pass))
            }
            .boxed()
        })
    }
}

impl fmt::Debug for GRPCGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GRPCGuard").field("name", &self.name).finish_non_exhaustive()
    }
}
