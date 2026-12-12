"""Stand-in for gufo.exe in the package test: `diagnose` and `serve ... llm ...`. Synthetic only."""
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if sys.argv[1:2] == ["diagnose"]:
    print("extensions:\n  gemma4 0.3.0 (external) ready" if os.environ.get("FAKE_NO_GEMMA") != "1" else "extensions:\n  qwen36")
    sys.exit(0)
args = sys.argv[1:]
port = int(args[args.index("--port") + 1]); served = args[args.index("--served-model-name") + 1]
with open(os.environ["FAKE_ARGV"], "w") as f: json.dump(args, f)
seen = {"long": 0}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body):
        data = json.dumps(body).encode(); self.send_response(code)
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send(200, {"status": "ready"} if self.path == "/ready" else {"data": [{"id": served}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = " ".join(m["content"] for m in body["messages"])
        usage = {"prompt_tokens": len(prompt) // 4, "completion_tokens": 5}
        question = prompt[-300:]
        if "reference code" in question:
            code = "PELICAN-47" if "PELICAN-47" in prompt else "unknown"
            text = f"{code}. A community garden planning meeting."; time.sleep(0.4)
        elif "line 0010" in question:
            text = "11"; usage["prompt_tokens_details"] = {"cached_tokens": len(prompt) // 4 - 30}; time.sleep(0.05)
        elif "300 words" in prompt:
            text = "word " * 300; usage["completion_tokens"] = 400; time.sleep(0.2)
        else:
            text = "ready"
        if body["model"] != served: return self.send(404, {"error": "model"})
        if os.environ.get("FAKE_LOG_FAIL") == "1":
            with open(os.environ["FAKE_SERVER_LOG"], "a") as f: f.write("event=cache_copy_failed size=1\n")
        self.send(200, {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": usage})

ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
