import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from httpx import HTTPStatusError
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

ENV_FILE = Path(__file__).resolve().with_name(".env")
load_dotenv(ENV_FILE)

HOST = "127.0.0.1"
PORT = 8000
MAX_REQUEST_SIZE = 64 * 1024


class Movie(BaseModel):
    title: str = Field(description="Movie title or 'Unknown'")
    genre: List[str] = Field(description="List of genres")
    director: str = Field(description="Director name or 'Unknown'")
    cast: List[str] = Field(description="List of actors")
    release_year: Optional[int] = Field(default=None, description="Release year if available")
    rating: Optional[str] = Field(default="Not mentioned", description="Rating if mentioned")
    sentiment: Optional[str] = Field(description="Positive, Negative, Mixed, or Neutral")
    summary: str = Field(description="2-3 sentence original summary")
    key_points: List[str] = Field(description="Key takeaways or bullet points")


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Movie Sage</title>
  <style>
    :root { color-scheme: dark; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }
    body { margin: 0; min-height: 100vh; background: #10131d; color: #eef0f7; }
    main { width: min(760px, calc(100% - 32px)); margin: 8vh auto; }
    h1 { margin-bottom: 8px; font-size: clamp(2rem, 6vw, 3.3rem); }
    p { color: #aeb5c8; line-height: 1.6; }
    textarea { box-sizing: border-box; width: 100%; min-height: 190px; resize: vertical;
      padding: 16px; border: 1px solid #34394b; border-radius: 12px; background: #191d2a;
      color: inherit; font: inherit; }
    button { margin-top: 14px; padding: 12px 20px; border: 0; border-radius: 9px;
      background: #a78bfa; color: #171326; font: inherit; font-weight: 700; cursor: pointer; }
    button:disabled { opacity: .6; cursor: wait; }
    #status { min-height: 1.6em; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; padding: 20px; border-radius: 12px;
      background: #191d2a; border: 1px solid #34394b; line-height: 1.55; }
  </style>
</head>
<body>
  <main>
    <h1>Movie Sage</h1>
    <p>Paste a movie description, review, or discussion to extract structured details and a concise summary.</p>
    <form id="form">
      <textarea id="movie" maxlength="60000" required
        placeholder="Paste text about a movie here..."></textarea>
      <button id="submit" type="submit">Analyze movie</button>
    </form>
    <p id="status" role="status" aria-live="polite"></p>
    <pre id="result" hidden></pre>
  </main>
  <script>
    const form = document.querySelector("#form");
    const button = document.querySelector("#submit");
    const status = document.querySelector("#status");
    const result = document.querySelector("#result");
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      button.disabled = true;
      status.textContent = "Analyzing...";
      result.hidden = true;
      try {
        const response = await fetch("/api/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: document.querySelector("#movie").value })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Analysis failed.");
        result.textContent = JSON.stringify(data, null, 2);
        result.hidden = false;
        status.textContent = "Analysis complete.";
      } catch (error) {
        status.textContent = error.message;
      } finally {
        button.disabled = false;
      }
    });
  </script>
</body>
</html>
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are Movie Sage, an AI that extracts structured metadata and summaries from movie text.",
        ),
        ("human", "{raw_text}"),
    ]
)


class MovieSageHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        body = PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/api/analyze":
            self.send_error(404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid request size."})
            return
        if length <= 0 or length > MAX_REQUEST_SIZE:
            self._send_json(413, {"error": "Request must be between 1 byte and 64 KB."})
            return
        try:
            request = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._send_json(400, {"error": "Request body must be valid JSON."})
            return
        text = request.get("text") if isinstance(request, dict) else None
        if not isinstance(text, str) or not text.strip():
            self._send_json(400, {"error": "Enter text about a movie to analyze."})
            return
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key.lower().startswith(("your_", "replace_", "paste_")):
            self._send_json(
                503,
                {
                    "error": (
                        "GROQ_API_KEY is missing or still a placeholder. "
                        "Add your Groq key to gen-ai/.env, then restart the server."
                    )
                },
            )
            return

        try:
            model = ChatGroq(model="openai/gpt-oss-120b").with_structured_output(Movie)
            movie = (PROMPT | model).invoke({"raw_text": text.strip()})
        except HTTPStatusError as exc:
            status_code = exc.response.status_code
            if status_code in (401, 403):
                self._send_json(
                    502,
                    {
                        "error": (
                            "Groq rejected the API key. Check GROQ_API_KEY in gen-ai/.env."
                        )
                    },
                )
                return
            if status_code == 402:
                self._send_json(
                    402,
                    {"error": "Groq reports that this account has no API budget. Check your Groq account limits."},
                )
                return
            logging.exception(
                "Movie Sage analysis request failed with HTTP %s",
                status_code,
            )
            self._send_json(502, {"error": "Groq rejected the request. Check the server log and try again."})
            return
        except Exception:
            logging.exception("Movie Sage analysis request failed")
            self._send_json(502, {"error": "Movie analysis failed. Check the server log and try again."})
            return

        self._send_json(200, movie.model_dump())

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    server = ThreadingHTTPServer((HOST, PORT), MovieSageHandler)
    print(f"Movie Sage is running at http://localhost:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Movie Sage.")
    finally:
        server.server_close()
