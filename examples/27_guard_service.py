"""A company's own guardrail service, over REST, beside a plain function.

    python examples/27_guard_service.py

The service here is a few lines of standard library standing in for yours. It
answers in its own way, so the agent is told how to read it.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from agent_harness import Agent, FakeProvider, Harness, HTTPGuard


class Service(BaseHTTPRequestHandler):
    """POST {"input": ...} -> {"result": {"flagged": ..., "why": ..., "masked": ...}}"""

    def do_POST(self) -> None:
        text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["input"]
        allowed = self.headers["Authorization"] == "Bearer demo-token"
        body = json.dumps({"result": {
            "flagged": "lawsuit" in text, "why": "legal questions go to a person",
            "masked": text.replace("Alice", "[name]")}}).encode()
        self.send_response(200 if allowed else 401)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


async def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    company = HTTPGuard(f"http://127.0.0.1:{server.server_port}/v1/company_policy",
                        token="demo-token", request={"input": "{text}"},
                        refused="result.flagged", reason="result.why",
                        replacement="result.masked")

    provider = FakeProvider(["Hello Alice, it ships on Friday."])
    agent = Agent("support", "Answer order questions.", provider=provider,
                  model="claude-sonnet-5", harness=Harness.testing(provider), memory=False,
                  guardrails={"input": [lambda text: text.strip(), company],
                              "output": [company]})

    result = await agent.run("  Alice here: when does my order ship?  ")
    print("the model saw:", provider.requests[0].messages[0].text)
    print("the answer:   ", result.output)
    print("refused:      ", (await agent.run("I am filing a lawsuit.")).error)

    server.shutdown()
    server.server_close()
    await company.aclose()
    print("service down: ", (await agent.run("Hello?")).error)


if __name__ == "__main__":
    asyncio.run(main())
