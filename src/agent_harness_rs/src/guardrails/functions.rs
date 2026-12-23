//! Your own functions as guardrails, on what comes in and on what goes out.
//!
//! ```
//! use agent_harness::guardrails::{AgentGuardrails, Guard};
//!
//! let rails = AgentGuardrails::default()
//!     .input(Guard::new("on_topic", |text: &str| (!text.contains("lawsuit"), "legal questions go to a person")))
//!     .output(Guard::new("no_names", |text: &str| text.replace("Alice", "[name]")));
//! assert_eq!((rails.input.len(), rails.output.len()), (1, 1));
//! ```
//!
//! A function takes the text and returns:
//!
//! | it returns | what happens |
//! |---|---|
//! | `()`, `true` or `None` | the text goes on as it is |
//! | a `String` | that string goes on in its place |
//! | `false` or `(false, "why")` | the text is refused |
//!
//! They run in order, each on what the one before it returned. One that fails
//! or panics refuses the text: a guard that is broken is not a guard that
//! passed. The checks this library ships can stand in the same lists, with
//! [`Guard::check`], and so can a service of yours: see [`super::remote`].

use std::fmt;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, RwLock};

use futures::FutureExt;
use futures::future::BoxFuture;
use indexmap::IndexMap;

use super::checks::{Check, CompletionContext, Violation};
use crate::errors::{Error, Result};
use crate::types::RunResult;

/// Where the text comes from.
#[derive(Debug, Clone, Default)]
pub struct GuardContext {
    pub agent: String,
    /// `input` or `output`.
    pub place: String,
    /// What the agent was asked. On the way in, the text itself.
    pub task: String,
    pub run_id: String,
    pub user_id: Option<String>,
    pub tenant_id: Option<String>,
    /// The run so far, on the way out: its tool calls, cost and messages.
    pub result: Option<RunResult>,
}

/// What a guard made of a text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GuardVerdict {
    Pass,
    /// Use this text instead.
    Replace(String),
    /// Refused, and why ("" for no reason given).
    Refuse(String),
}

impl From<()> for GuardVerdict {
    fn from((): ()) -> Self {
        Self::Pass
    }
}

impl From<bool> for GuardVerdict {
    fn from(ok: bool) -> Self {
        if ok { Self::Pass } else { Self::Refuse(String::new()) }
    }
}

impl From<String> for GuardVerdict {
    fn from(text: String) -> Self {
        Self::Replace(text)
    }
}

impl From<Option<String>> for GuardVerdict {
    fn from(text: Option<String>) -> Self {
        text.map_or(Self::Pass, Self::Replace)
    }
}

impl<S: Into<String>> From<(bool, S)> for GuardVerdict {
    fn from((ok, why): (bool, S)) -> Self {
        if ok { Self::Pass } else { Self::Refuse(why.into()) }
    }
}

/// What all the functions together made of a text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GuardOutcome {
    pub text: String,
    pub violations: Vec<Violation>,
    /// A function failed rather than refused: answering again will not help.
    pub broken: bool,
}

/// What stands in a conversation where a refused text was.
pub(crate) fn withheld(name: &str) -> String {
    format!("[withheld by guardrail {name}]")
}

/// Why a guard did not do its job.
pub(crate) enum Failure {
    Error(Error),
    /// A guard service's. What it says never quotes the text.
    Service(String),
}

impl From<Error> for Failure {
    fn from(e: Error) -> Self {
        Self::Error(e)
    }
}

/// Guards that may be given by name. Filled by [`register`].
static NAMED: RwLock<Option<IndexMap<String, Guard>>> = RwLock::new(None);

const SHIPPED: [&str; 5] = ["no_injection", "no_pii", "no_repetition", "no_secrets", "not_toxic"];

/// Let a guard be given by its name: in a blueprint, in a sub-agent's spec, or
/// with [`Guard::named`]. A name that is taken is refused, so one module cannot
/// quietly replace another's guardrail.
pub fn register(guard: impl Into<Guard>) -> Result<()> {
    let guard = guard.into();
    let mut held = NAMED.write().unwrap_or_else(|p| p.into_inner());
    let held = held.get_or_insert_default();
    if SHIPPED.contains(&guard.name.as_str()) || held.contains_key(&guard.name) {
        return Err(Error::config(format!("a guardrail named '{}' already exists; give this one another name", guard.name)));
    }
    held.insert(guard.name.clone(), guard);
    Ok(())
}

/// Every name [`Guard::named`] knows.
pub fn guardrail_names() -> Vec<String> {
    let held = NAMED.read().unwrap_or_else(|p| p.into_inner());
    let mut names: Vec<String> = held.iter().flat_map(|h| h.keys().cloned()).chain(SHIPPED.iter().map(|s| s.to_string())).collect();
    names.sort();
    names
}

/// A sub-agent's spec can be written by a model, so it may not say where to send text.
pub(crate) fn no_service() -> Error {
    Error::config(
        "a guard service is given as HTTPGuard::new(url) in code, or by its url in a blueprint; \
         to use one here, register it with guardrails::register(HTTPGuard::new(url)?.name(..)) and give that name",
    )
}

type GuardFn = Arc<dyn Fn(String, GuardContext) -> BoxFuture<'static, std::result::Result<GuardVerdict, Failure>> + Send + Sync>;

/// One function on the text, with the name it is reported under.
#[derive(Clone)]
pub struct Guard {
    pub name: String,
    f: GuardFn,
}

impl Guard {
    /// A plain function of the text.
    pub fn new<V: Into<GuardVerdict>>(name: impl Into<String>, f: impl Fn(&str) -> V + Send + Sync + 'static) -> Self {
        Self::with_context(name, move |text, _| f(text))
    }

    /// A function that also looks at where the text comes from.
    pub fn with_context<V: Into<GuardVerdict>>(name: impl Into<String>, f: impl Fn(&str, &GuardContext) -> V + Send + Sync + 'static) -> Self {
        let f = Arc::new(f);
        Self {
            name: name.into(),
            f: Arc::new(move |text, ctx| {
                let f = f.clone();
                async move { Ok(f(&text, &ctx).into()) }.boxed()
            }),
        }
    }

    /// An async function, which may fail. A failure refuses the text.
    pub fn future<V, Fut>(name: impl Into<String>, f: impl Fn(String, GuardContext) -> Fut + Send + Sync + 'static) -> Self
    where
        V: Into<GuardVerdict>,
        Fut: Future<Output = Result<V>> + Send + 'static,
    {
        Self { name: name.into(), f: Arc::new(move |text, ctx| f(text, ctx).map(|made| made.map(Into::into).map_err(Failure::Error)).boxed()) }
    }

    /// A guard that asks a service. See [`super::remote`].
    pub(crate) fn from_service(
        name: String,
        f: impl Fn(String, GuardContext) -> BoxFuture<'static, std::result::Result<GuardVerdict, Failure>> + Send + Sync + 'static,
    ) -> Self {
        Self { name, f: Arc::new(f) }
    }

    /// A guard by its name: one that was [`register`]ed, or a shipped detector
    /// (`no_pii`, `no_secrets`, `no_injection`, `not_toxic`, `no_repetition`).
    pub fn named(name: &str) -> Result<Self> {
        use super::standard::{NoInjection, NoPII, NoRepetition, NoSecrets, NotToxic};
        if let Some(g) = NAMED.read().unwrap_or_else(|p| p.into_inner()).as_ref().and_then(|h| h.get(name)) {
            return Ok(g.clone());
        }
        if name.starts_with("http://") || name.starts_with("https://") {
            return Err(no_service());
        }
        Ok(match name {
            "no_pii" => Self::check(NoPII::default()),
            "no_secrets" => Self::check(NoSecrets::default()),
            "no_injection" => Self::check(NoInjection::default()),
            "not_toxic" => Self::check(NotToxic::default()),
            "no_repetition" => Self::check(NoRepetition::default()),
            _ => {
                return Err(Error::config(format!(
                    "there is no guardrail named '{name}'. Register it first with guardrails::register(Guard::new(\"{name}\", ..)). Known: {}",
                    guardrail_names().join(", ")
                )));
            }
        })
    }

    /// A check this library ships (`NoPII`, an `LLMGuard`), on the text.
    pub fn check(check: impl Check + 'static) -> Self {
        let check = Arc::new(check);
        Self {
            name: check.name().to_string(),
            f: Arc::new(move |text, ctx| {
                let check = check.clone();
                async move {
                    let seen = CompletionContext { agent: ctx.agent, output: text, result: ctx.result, ..Default::default() };
                    let found = if check.needs_await() { check.check_async(&seen).await? } else { check.check(&seen)? };
                    Ok(found.map_or(GuardVerdict::Pass, |v| GuardVerdict::Refuse(v.line())))
                }
                .boxed()
            }),
        }
    }

    pub(crate) async fn run(&self, text: String, ctx: &GuardContext) -> GuardOutcome {
        let (f, given, seen) = (self.f.clone(), text.clone(), ctx.clone());
        // Called inside the future, so a plain function that panics is caught too.
        let made = AssertUnwindSafe(async move { f(given, seen).await }).catch_unwind().await;
        let refuse = |detail: String, broken: bool| GuardOutcome { text: text.clone(), violations: vec![Violation::new(&self.name, detail, "")], broken };
        match made {
            Ok(Ok(GuardVerdict::Pass)) => GuardOutcome { text, ..Default::default() },
            Ok(Ok(GuardVerdict::Replace(new))) => GuardOutcome { text: new, ..Default::default() },
            Ok(Ok(GuardVerdict::Refuse(why))) => refuse(if why.is_empty() { format!("the {} guardrail refused this", self.name) } else { why }, false),
            // Refusing by returning the error for it is refusing.
            Ok(Err(Failure::Error(Error::GuardrailTripped { message, .. }))) => refuse(message, false),
            // Only the kind of error is passed on: its message may quote the text.
            Ok(Err(Failure::Service(said))) => {
                tracing::warn!(guardrail = %self.name, "guardrail failed: {said}");
                refuse(format!("the guardrail {} itself failed ({said})", self.name), true)
            }
            Ok(Err(Failure::Error(e))) => {
                tracing::warn!(guardrail = %self.name, error = %e, "guardrail failed");
                refuse(format!("the guardrail {} itself failed ({})", self.name, e.kind_name()), true)
            }
            Err(_) => refuse(format!("the guardrail {} itself failed (panic)", self.name), true),
        }
    }
}

impl fmt::Debug for Guard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Guard").field("name", &self.name).finish_non_exhaustive()
    }
}
