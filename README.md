# Weather Chatbot

A Streamlit chatbot for live current weather and five-day forecasts. It uses LangChain tools, Grok 4.7 through `langchain-xai`, and OpenWeather.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use Python 3.14, the version used for development. From the repository root in PowerShell, run:

```powershell
uv venv --python 3.14
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` locally and set `XAI_API_KEY` and `OPENWEATHER_API_KEY`. The xAI key needs access to Grok 4.7, and the OpenWeather key needs access to geocoding, current weather, and the five-day forecast. Restart Streamlit after changing keys.

```powershell
uv run --no-project --python .venv/Scripts/python.exe streamlit run app.py
```

Open [the local app](http://localhost:8501). On macOS and Linux, use `.venv/bin/python` and replace `Copy-Item` with `cp`.

- `Current weather in Amarillo, TX, US`
- `Five-day forecast in London, GB in Celsius`
- `Weather and forecast in Tokyo, JP`
- `Forecast in Celsius` uses the last successful city in the browser session.

## Architecture

- `app.py` loads the dotenv file, initializes the API clients, and stores up to 40 messages and the last successful city per browser session.
- `chatbot.py` validates weather requests before contacting Grok. Grok receives only the requested tool names, city and units. The app checks the entire response against those authorized calls, then renders the tool results in plain text.
- `weather.py` defines two structured LangChain tools. Both resolve city names with [OpenWeather Geocoding](https://openweathermap.org/api/geocoding-api). Current weather includes temperature, feels-like temperature, humidity, wind speed and conditions. The forecast groups all available three-hour samples by local date and reports sampled lows, highs and the most frequent condition. A five-day window may span parts of six local calendar dates. [Current Weather API](https://openweathermap.org/api/current) · [Five-Day Forecast API](https://openweathermap.org/api/forecast5)

## Security reflection

Prompt instructions are only one layer. An allowlist of request patterns, a curated set of blocked instruction phrases, Unicode normalization, and length and character checks reject unsupported or suspicious input before the model call. City names are data and can still resemble prose. The execution boundary therefore checks the full tool names and arguments against the original authorized request and discards model prose. Provider results never go back to the model.

To prevent API hijacking, the tools only issue GET requests to fixed OpenWeather HTTPS endpoints, with validated city names passed as encoded query parameters. The app uses a fixed xAI HTTPS endpoint and disables HTTP redirects and environment proxy discovery. The API keys stay server-side in the clients and `.env` is ignored by Git. Provider exceptions are replaced with safe messages. Each turn allows one Grok call and up to two weather tool calls. Sliding-window limits allow six submissions per minute per session and 30 provider-bound turns per minute per process.

## Tests

```powershell
uv run --no-project --python .venv/Scripts/python.exe python -m unittest discover -s tests -v
```

Tests use mocked API responses and require no keys. They cover current conditions, forecast aggregation, follow-ups, request filtering, unauthorized tool calls, redirect handling, rate limits, and the ChatXAI tool-call format.

## Limitations

The filter accepts a constrained set of English weather requests. OpenWeather returns the first matching city, so include a state or country code for ambiguous names. Forecasts use the provider's fixed UTC offset and sample-level temperatures. Conversation history and rate limits are in memory, and multiple app processes each have their own shared limit.
