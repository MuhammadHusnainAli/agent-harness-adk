//! Your own functions as guardrails, on the way in and on the way out.

use std::sync::{Arc, Mutex};

use agent_harness::guardrails::{self, AgentGuardrails, Guard, GuardrailOptions, NoPII, OnViolation};
use agent_harness::llm_providers::{FakeProvider, Script};
use agent_harness::runtime::Budget;
use agent_harness::types::{ContentBlock, RunResult, StreamEventType, ToolUseBlock};
use agent_harness::{Agent, Error, Harness, NoArgs, Tool, ToolContext};
use futures::StreamExt;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

const CARD: &str = "4242424242424242";

fn build(script: Vec<Script>, rails: AgentGuardrails) -> (agent_harness::AgentBuilder, Arc<FakeProvider>, Harness) {
    let provider = Arc::new(FakeProvider::new(script));
    let harness = Harness::testing(Some(provider.clone()));
    (Agent::builder("support").harness(harness.clone()).memory(false).guardrails(rails), provider, harness)
}

fn no_cards() -> Guard {
    Guard::new("no_cards", |t: &str| t.replace(CARD, "[card]"))
}

fn no_secret() -> Guard {
    Guard::new("no_secret", |t: &str| (!t.contains("SECRET"), "it names the secret"))
}

fn rails() -> AgentGuardrails {
    AgentGuardrails::default()
}

/// What a run leaves behind, as one string.
fn everything(r: &RunResult, h: &Harness) -> String {
    format!("{}{}", serde_json::to_string(r).unwrap(), serde_json::to_string(&h.audit.entries()).unwrap())
}

fn asked(p: &FakeProvider) -> Vec<String> {
    p.requests().iter().map(|r| r.messages.last().unwrap().text()).collect()
}

#[tokio::test]
async fn an_input_function_rewrites_what_the_model_sees() {
    let (b, p, h) = build(vec!["ok".into()], rails().input(no_cards()));
    let r = b.build().unwrap().run(&*format!("charge {CARD}")).await.unwrap();
    assert_eq!(asked(&p), ["charge [card]"]);
    assert!(!everything(&r, &h).contains(CARD));
}

#[tokio::test]
async fn a_refused_input_reaches_nothing() {
    let (b, p, h) = build(vec!["ok".into()], rails().input(no_secret()));
    let r = b.build().unwrap().run("the SECRET is 1").await.unwrap();
    assert!(p.requests().is_empty());
    assert!(r.error.as_deref().unwrap().contains("guardrail 'no_secret' refused this input: it names the secret"), "{:?}", r.error);
    assert_eq!((r.output.as_str(), &r.violations), ("", &vec!["it names the secret".to_string()]));
    assert!(!everything(&r, &h).contains("SECRET is 1"));
    assert!(h.audit.entries().iter().any(|e| e.action == "guardrail" && e.target == "input"));
}

#[tokio::test]
async fn functions_run_in_order_and_see_the_context() {
    let seen: Arc<Mutex<Vec<(String, String, String)>>> = Arc::default();
    let log = seen.clone();
    let second = Guard::future("second", move |t, ctx| {
        log.lock().unwrap().push((t.clone(), ctx.place, ctx.task));
        async move { Ok(format!("{t}!")) }
    });
    let (b, p, _) = build(vec!["fine".into()], rails().input(no_cards()).input(second.clone()).output(second));
    let r = b.build().unwrap().run(CARD).await.unwrap();
    assert_eq!((asked(&p), r.output.as_str()), (vec!["[card]!".to_string()], "fine!"));
    let s = |a: &str, b: &str, c: &str| (a.to_string(), b.to_string(), c.to_string());
    assert_eq!(*seen.lock().unwrap(), [s("[card]", "input", CARD), s("fine", "output", "[card]!")]);
}

#[tokio::test]
async fn an_output_function_rewrites_the_answer_everywhere() {
    let (b, _, h) = build(vec![format!("your card is {CARD}").as_str().into()], rails().output(no_cards()));
    let r = b.build().unwrap().run("?").await.unwrap();
    assert_eq!(r.output, "your card is [card]");
    assert!(!everything(&r, &h).contains(CARD));
}

#[tokio::test]
async fn a_refused_answer_is_put_right_and_not_kept() {
    let (b, p, h) = build(vec!["the SECRET".into(), "all good".into()], rails().output(no_secret()));
    let r = b.build().unwrap().run("?").await.unwrap();
    assert!(r.ok() && r.output == "all good" && r.violations.is_empty(), "{r:?}");
    assert!(asked(&p)[1].contains("it names the secret"));
    assert!(!everything(&r, &h).contains("the SECRET"));
}

#[tokio::test]
async fn an_answer_refused_to_the_end_is_withheld() {
    let once = AgentGuardrails::from_options(vec![], GuardrailOptions { max_retries: 1, ..Default::default() }).unwrap();
    let (b, p, h) = build((0..5).map(|_| "the SECRET".into()).collect(), once.output(no_secret()));
    let r = b.build().unwrap().run("?").await.unwrap();
    assert_eq!(p.requests().len(), 2);
    assert!(r.error.as_deref().unwrap().contains("refused this output") && r.output.is_empty(), "{r:?}");
    assert!(!everything(&r, &h).contains("the SECRET"));
    assert_eq!(r.messages.last().unwrap().text(), "[withheld by guardrail no_secret]");
}

#[tokio::test]
async fn nothing_is_streamed_before_the_functions_have_passed_it() {
    let (b, ..) = build(vec!["the SECRET".into(), "all good".into()], rails().output(no_secret()));
    let events: Vec<_> = b.build().unwrap().stream("?", Default::default()).await.unwrap().collect().await;
    let said: Vec<&str> = events.iter().filter(|e| e.kind == StreamEventType::Text).map(|e| e.text.as_str()).collect();
    assert_eq!(said, ["all good"]);
    assert!(!serde_json::to_string(&events).unwrap().contains("the SECRET"));
}

#[tokio::test]
async fn warn_reports_and_delivers() {
    let (b, ..) = build(vec!["the SECRET".into()], rails().input(no_secret()).output(no_secret()).on_violation(OnViolation::Warn));
    let r = b.build().unwrap().run("SECRET?").await.unwrap();
    assert!(r.ok() && r.output == "the SECRET", "{r:?}");
    assert_eq!(r.violations, ["it names the secret", "it names the secret"]);
}

#[derive(Deserialize, JsonSchema)]
struct Card {
    #[allow(dead_code)]
    number: String,
}

#[tokio::test]
async fn structured_data_follows_the_rewritten_text() {
    let answer = json!({"number": CARD}).to_string();
    let (b, ..) = build(vec![answer.as_str().into()], rails().output(no_cards()));
    let r = b.output_type::<Card>().build().unwrap().run("?").await.unwrap();
    assert_eq!(r.data["number"], "[card]");
    let (b, ..) = build(vec![answer.as_str().into()], rails().output(Guard::new("gone", |_: &str| "gone".to_string())));
    let r = b.output_type::<Card>().build().unwrap().run("?").await.unwrap();
    assert!(r.error.unwrap().contains("after the output guardrails") && r.data.is_null());
}

#[tokio::test]
async fn unfinished_work_is_checked_too() {
    let step = || {
        Script::Blocks(vec![
            serde_json::from_value(json!({"type": "text", "text": "so far: the SECRET"})).unwrap(),
            ContentBlock::ToolUse(ToolUseBlock { id: "c".into(), name: "look".into(), input: Default::default(), thought_signature: None }),
        ])
    };
    for budget in [false, true] {
        let (b, _, h) = build(vec![step(), step()], rails().output(no_secret()));
        let look = Tool::new("look", |_: NoArgs, _: ToolContext| async { Ok("x".to_string()) });
        let b = b.tool(look);
        let b = if budget { b.budget(Budget { max_steps: Some(1), ..Default::default() }) } else { b.max_steps(1) };
        let r = b.build().unwrap().run("?").await.unwrap();
        assert!(!everything(&r, &h).contains("the SECRET"), "{r:?}");
        assert!(r.warnings.iter().any(|w| w.contains("withheld")), "{r:?}");
    }
}

#[tokio::test]
async fn a_guard_that_fails_refuses_without_asking_again() {
    let fails = || Guard::future("fails", |t, _| async move { Err::<(), _>(Error::Io(format!("cannot read {t}"))) });
    let panics = || Guard::new("panics", |_: &str| -> bool { panic!("it fell over") });
    for guard in [fails(), panics()] {
        for (rails, calls) in [(rails().input(guard.clone()), 0), (rails().output(guard.clone()), 1)] {
            let (b, p, _) = build(vec!["the SECRET".into(), "x".into()], rails);
            let error = b.build().unwrap().run("the SECRET").await.unwrap().error.unwrap();
            assert!(error.contains("itself failed") && !error.contains("the SECRET"), "{error}");
            assert_eq!(p.requests().len(), calls);
        }
    }
}

#[tokio::test]
async fn a_shipped_check_can_stand_in_the_same_lists() {
    let (b, p, _) = build(vec!["ok".into()], rails().input(Guard::check(NoPII::default())));
    let r = b.build().unwrap().run(&*format!("my card is {CARD}")).await.unwrap();
    assert!(p.requests().is_empty() && r.error.unwrap().contains("GuardrailTripped"));
}

#[tokio::test]
async fn an_answer_the_text_rules_block_is_not_handed_back() {
    let (b, _, h) = build(vec!["-----BEGIN RSA PRIVATE KEY-----\nabc".into()], rails());
    let r = b.build().unwrap().run("?").await.unwrap();
    assert!(r.error.as_deref().unwrap().contains("GuardrailTripped"));
    assert!(!everything(&r, &h).contains("PRIVATE KEY"));
}

#[tokio::test]
async fn one_text_can_be_checked_by_hand() {
    let (b, ..) = build(vec![], rails().input(no_cards()).output(no_secret()));
    let a = b.build().unwrap();
    assert_eq!(a.guard_text(CARD, "input").await.unwrap(), "[card]");
    assert!(matches!(a.guard_text("SECRET", "output").await, Err(Error::GuardrailTripped { .. })));
}

#[tokio::test]
async fn what_is_refused_is_in_no_checkpoint() {
    let rewrites = Guard::new("rewrites", |t: &str| t.replace("SECRET", "x"));
    for (script, rails, steps) in [
        (vec!["the SECRET", "fine"], rails().output(no_secret()), 2),
        (vec!["the SECRET"; 5], rails().output(no_secret()), 3),
        (vec!["the SECRET"], rails().output(rewrites), 1),
    ] {
        let provider = Arc::new(FakeProvider::new(script.into_iter().map(Script::from).collect()));
        let mut harness = Harness::testing(Some(provider));
        harness.checkpoints = agent_harness::runtime::Checkpointer::new(1);
        let agent = Agent::builder("support").harness(harness.clone()).guardrails(rails).build().unwrap();
        let r = agent.run("?").await.unwrap();
        let kept = harness.checkpoints.history(&r.run_id);
        assert_eq!(kept.iter().map(|c| c.step).collect::<Vec<_>>(), (1..=steps).collect::<Vec<_>>());
        assert!(!serde_json::to_string(&kept).unwrap().contains("the SECRET"));
    }
}

#[tokio::test]
async fn a_registered_function_goes_by_its_name() {
    guardrails::register(Guard::new("hide_cards", |t: &str| t.replace(CARD, "[card]"))).unwrap();
    for (name, script) in [("hide_cards", "x"), ("no_pii", "x")] {
        assert!(guardrails::register(Guard::new(name, |_: &str| ())).unwrap_err().to_string().contains("already exists"), "{script}");
    }
    let rails = AgentGuardrails::from_value(&json!({"input": ["hide_cards", "no_injection"], "output": "no_pii", "max_retries": 0})).unwrap();
    assert_eq!((rails.input.len(), rails.output[0].name.as_str(), rails.max_retries), (2, "no_pii", 0));
    let (b, p, _) = build(vec![format!("card {CARD}").as_str().into()], rails);
    let r = b.build().unwrap().run(CARD).await.unwrap();
    assert_eq!(asked(&p), ["[card]"]);
    assert!(r.output.is_empty() && r.error.is_some());
    let e = AgentGuardrails::from_value(&json!({"input": ["no_crads"]})).unwrap_err().to_string();
    assert!(e.contains("no guardrail named 'no_crads'") && e.contains("hide_cards"), "{e}");
}

#[tokio::test]
async fn a_handoff_carries_the_text_the_functions_passed() {
    let call = ToolUseBlock::new("handoff", json!({"agent_name": "billing", "reason": "a refund"}).as_object().unwrap().clone());
    let (b, _, h) = build(vec![Script::Blocks(vec![ContentBlock::ToolUse(call)]), "done".into()], rails().input(no_cards()));
    let billing = Agent::builder("billing").harness(h.clone()).memory(false).build().unwrap();
    let r = b.handoff(billing).build().unwrap().run(&format!("refund {CARD}")).await.unwrap();
    assert_eq!((r.active_agent.as_str(), r.output.as_str()), ("billing", "done"));
    assert!(!everything(&r, &h).contains(CARD));
    assert!(!h.journal.render(None).contains(CARD));
}
