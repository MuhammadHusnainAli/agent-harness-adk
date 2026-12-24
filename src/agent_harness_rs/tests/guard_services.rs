//! Guardrails that live in a service of your own, over REST and gRPC.

use std::sync::{Arc, Mutex};

use agent_harness::blueprint::Blueprint;
use agent_harness::guardrails::llm::OnError;
use agent_harness::guardrails::{self, AgentGuardrails, GRPCGuard, Guard, GuardContext, GuardOutcome, HTTPGuard};
use agent_harness::llm_providers::FakeProvider;
use agent_harness::{Agent, Harness};
use axum::http::{HeaderMap, StatusCode};
use serde_json::{Value, json};

type Seen = Arc<Mutex<Vec<(HeaderMap, Value)>>>;

/// A scripted service, its address, and what it was sent. The last answer is
/// given for good.
async fn service(answers: Vec<(u16, &str)>) -> (String, Seen) {
    let seen: Seen = Arc::default();
    let left = Arc::new(Mutex::new(answers.into_iter().map(|(s, b)| (s, b.to_string())).collect::<Vec<_>>()));
    let kept = seen.clone();
    let app = axum::Router::new().route(
        "/v1/pii",
        axum::routing::post(move |headers: HeaderMap, body: String| {
            kept.lock().unwrap().push((headers, serde_json::from_str(&body).unwrap()));
            let mut left = left.lock().unwrap();
            let (status, said) = if left.len() > 1 { left.remove(0) } else { left[0].clone() };
            async move { (StatusCode::from_u16(status).unwrap(), [("retry-after", "0"), ("location", "/elsewhere")], said) }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/v1/pii", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (url, seen)
}

async fn ask(guard: impl Into<Guard>, text: &str) -> GuardOutcome {
    let ctx = GuardContext { place: "input".into(), user_id: Some("u1".into()), ..Default::default() };
    AgentGuardrails::default().input(guard).check_text(text, &ctx).await
}

fn why(o: &GuardOutcome) -> &str {
    &o.violations[0].detail
}

#[tokio::test]
async fn a_service_guards_both_ways_beside_a_closure() {
    let (url, seen) = service(vec![(200, r#"{"allowed": true, "text": "clean"}"#), (200, r#"{"allowed": true, "text": null}"#)]).await;
    let guard = HTTPGuard::new(&url).unwrap().token("t0ken");
    assert!(!format!("{guard:?}").contains("t0ken"));
    let provider = Arc::new(FakeProvider::new(vec!["fine".into()]));
    let rails = AgentGuardrails::default().input(Guard::new("cards", |t: &str| t.replace("4242", "[card]"))).input(guard.clone()).output(guard);
    let agent = Agent::builder("support").harness(Harness::testing(Some(provider.clone()))).memory(false).guardrails(rails).build().unwrap();
    let r = agent.run("my 4242").await.unwrap();
    assert_eq!((provider.requests()[0].messages.last().unwrap().text().as_str(), r.output.as_str()), ("clean", "fine"));
    let seen = seen.lock().unwrap();
    // What the guard before it took out is not sent, not even as the task.
    assert_eq!(seen[0].1, json!({"text": "my [card]", "where": "input", "agent": "support", "run_id": r.run_id, "user_id": null, "tenant_id": null}));
    assert_eq!((&seen[1].1["where"], &seen[1].1["text"], &seen[1].1["task"]), (&json!("output"), &json!("fine"), &json!("clean")));
    assert_eq!(seen[0].0["authorization"], "Bearer t0ken");
}

#[tokio::test]
async fn a_refusal_says_why() {
    let (url, _) = service(vec![(200, r#"{"allowed": false, "reason": "it names a customer"}"#)]).await;
    let o = ask(HTTPGuard::new(&url).unwrap(), "hello").await;
    assert_eq!((o.violations[0].check.as_str(), why(&o), o.broken), ("pii", "it names a customer", false));
}

#[tokio::test]
async fn a_service_that_speaks_another_way_is_described() {
    let (url, seen) = service(vec![(200, r#"{"results": [{"flagged": true, "category": "violence"}]}"#), (200, r#"{"results": [{"flagged": false}]}"#)]).await;
    let guard = HTTPGuard::new(&url)
        .unwrap()
        .template(json!({"input": "{text}", "meta": {"who": "user {user_id} {x}", "org": "{tenant_id}"}}))
        .refused("results.0.flagged")
        .reason("results.0.category");
    assert_eq!(why(&ask(guard.clone(), "a {agent}").await), "violence");
    // Only the template is filled in, never the text that went into it.
    assert_eq!(seen.lock().unwrap()[0].1, json!({"input": "a {agent}", "meta": {"who": "user u1 {x}", "org": null}}));
    assert!(ask(guard, "hello").await.violations.is_empty());

    let (url, seen) = service(vec![(200, r#"{"score": 0.9, "redacted": "h***"}"#)]).await;
    let guard = HTTPGuard::new(&url).unwrap();
    let scored = guard.clone().request(|text, ctx| json!({"q": text, "in": ctx.place})).verdict(|a| (a["score"].as_f64().unwrap() < 0.5, "too risky"));
    assert_eq!(why(&ask(scored, "hello").await), "too risky");
    assert_eq!(seen.lock().unwrap()[0].1, json!({"q": "hello", "in": "input"}));
    assert_eq!(ask(guard.only_rewrites().replacement("redacted"), "hello").await.text, "h***");
}

#[tokio::test]
async fn headers_can_be_made_for_each_call() {
    let (url, seen) = service(vec![(200, r#"{"allowed": true}"#)]).await;
    let count = Arc::new(Mutex::new(0));
    let guard = HTTPGuard::new(&url).unwrap().headers_with(move || {
        *count.lock().unwrap() += 1;
        let n = *count.lock().unwrap();
        async move { Ok(vec![("x-token".to_string(), format!("n{n}"))]) }
    });
    ask(guard.clone(), "hello").await;
    ask(guard, "hello").await;
    let seen = seen.lock().unwrap();
    assert_eq!((&seen[0].0["x-token"], &seen[1].0["x-token"]), (&"n1".parse().unwrap(), &"n2".parse().unwrap()));
}

#[tokio::test]
async fn an_outage_is_tried_again_then_refuses_unless_told_otherwise() {
    let (url, seen) = service(vec![(503, ""), (429, ""), (200, r#"{"allowed": true}"#)]).await;
    assert!(ask(HTTPGuard::new(&url).unwrap(), "hello").await.violations.is_empty());
    assert_eq!(seen.lock().unwrap().len(), 3);

    let (url, seen) = service(vec![(503, "hello")]).await;
    let guard = HTTPGuard::new(&url).unwrap().retries(1);
    let o = ask(guard.clone(), "hello").await;
    assert!(o.broken && why(&o).contains("it answered 503"), "{o:?}");
    assert_eq!(seen.lock().unwrap().len(), 2);
    let o = ask(guard.on_error(OnError::Allow), "hello").await;
    assert!(o.violations.is_empty() && o.text == "hello");

    let nobody = HTTPGuard::new("http://127.0.0.1:1/pii").unwrap().retries(0);
    assert!(why(&ask(nobody, "hello").await).contains("could not be reached"));
    let slow = GRPCGuard::new("tone", |_, _| std::future::pending::<Result<bool, i32>>()).timeout(0.02).retries(0);
    assert!(why(&ask(slow, "hello").await).contains("no answer in 0.02s"));
}

#[tokio::test]
async fn what_is_wrong_for_good_refuses_even_when_outages_pass() {
    for (status, answer, said) in [
        (401, "", "answered 401"),
        (302, "", "answered 302"),
        (200, "<html>", "not JSON"),
        (200, r#"{"ok": true}"#, "no true or false at 'allowed'"),
        (200, r#"{"allowed": "yes"}"#, "no true or false at 'allowed'"),
        (200, r#"{"allowed": true, "text": 7}"#, "is not text"),
    ] {
        let (url, seen) = service(vec![(status, answer)]).await;
        let o = ask(HTTPGuard::new(&url).unwrap().on_error(OnError::Allow), "hello").await;
        assert!(o.broken && why(&o).contains(said), "{o:?}");
        assert_eq!(seen.lock().unwrap().len(), 1);
    }
}

#[tokio::test]
async fn a_grpc_method_is_a_guardrail() {
    let tries = Arc::new(Mutex::new(0));
    let count = tries.clone();
    let tone = GRPCGuard::new("tone", move |text: String, _| {
        *count.lock().unwrap() += 1;
        let first = *count.lock().unwrap() == 1;
        async move { if first { Err(14) } else { Ok((!text.contains("rude"), "it is rude")) } }
    });
    assert!(ask(tone.clone(), "hello").await.violations.is_empty());
    assert_eq!(*tries.lock().unwrap(), 2);
    assert_eq!(why(&ask(tone, "rude").await), "it is rude");

    for (code, passes) in [(14, true), (16, false)] {
        let guard = GRPCGuard::new("tone", move |_, _| async move { Err::<bool, _>(code) }).retries(0);
        assert!(ask(guard.clone(), "hello").await.broken);
        assert_eq!(ask(guard.on_error(OnError::Allow), "hello").await.violations.is_empty(), passes);
    }
}

#[test]
fn a_blueprint_names_services_by_address() {
    let rails = |place: Value| {
        let b = Blueprint::from_value(json!({"agents": {"support": {"instructions": "x", "guardrails": {"input": place}}}})).unwrap();
        b.build("support", &[], Some(Harness::testing(None))).map(|a| a.guardrails().unwrap().input.iter().map(|g| g.name.clone()).collect::<Vec<_>>())
    };
    let url = "https://guards.internal/v1/pii";
    // PATH stands for a secret: it is always set.
    let service = json!({"url": url, "name": "company_pii", "token_env": "PATH", "headers_env": {"X-Key": "PATH"}, "refused": "flagged", "timeout": 2});
    assert_eq!(rails(json!([url, service, "no_pii"])).unwrap(), ["pii", "company_pii", "no_pii"]);
    for (wrong, said) in [
        (json!({"url": url, "token_env": "AH_NO_SUCH_TOKEN"}), "AH_NO_SUCH_TOKEN is not set"),
        (json!({"url": url, "timout": 2}), "no option 'timout'"),
        (json!({"url": url, "on_error": "raise"}), "'block' or 'allow'"),
        (json!({"url": "guards.internal"}), "needs an http"),
        (json!({"name": "x"}), "needs a `url`"),
    ] {
        let e = rails(wrong).err().unwrap().to_string();
        assert!(e.contains(said), "{e}");
    }
}

#[test]
fn a_sub_agents_spec_may_not_say_where_to_send_text() {
    let url = "https://guards.internal/v1/pii";
    for place in [json!(url), json!([url]), json!({"url": url}), json!([{"url": url}])] {
        let e = AgentGuardrails::from_value(&json!({"input": place})).unwrap_err().to_string();
        assert!(e.contains("register it"), "{e}");
    }
    guardrails::register(HTTPGuard::new(url).unwrap().name("spec_pii")).unwrap();
    assert_eq!(AgentGuardrails::from_value(&json!({"input": "spec_pii"})).unwrap().input[0].name, "spec_pii");
}
