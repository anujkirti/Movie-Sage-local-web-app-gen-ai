# Generative-Ai

## Movie Sage (local web app)

From the workspace root, install the project dependencies if needed:

```sh
./.venv/bin/python -m pip install -r gen-ai/requirements.txt
```

Create a local environment file from the template and add your Groq API key.
You can create a key at [Groq Console](https://console.groq.com/keys).

```sh
cp gen-ai/.env.example gen-ai/.env
```

Edit `gen-ai/.env` and replace the placeholder with your key. The `.env` file is
loaded relative to the app, so the app finds it regardless of the directory you
launch it from. It is excluded from Git.

Then start the app:

```sh
./.venv/bin/python gen-ai/movie_sage_web.py
```

Open [http://localhost:8000](http://localhost:8000). The app only listens on
the local machine. Stop it with `Ctrl+C`. Groq API usage is subject to your
account's rate and usage limits.
