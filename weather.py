"""Read-only OpenWeather tools."""

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Literal

import httpx
from langchain_core.tools import tool

Units = Literal["metric", "imperial"]
PLACE = re.compile(r"[^\W\d_][^\W\d_ .’'-]*(?:[ .’'-]+[^\W\d_]+)*(?:, ?[^\W\d_]+(?:[ .’'-]+[^\W\d_]+)*){0,2}")
HOST = "https://api.openweathermap.org"


def valid_city(city):
    return isinstance(city, str) and len(city) <= 80 and bool(PLACE.fullmatch(city))


class WeatherError(Exception):
    """An error safe to display to the user."""


def weather_tools(api_key, client):
    def fetch(path, **params):
        try:
            response = client.get(HOST + path, params={**params, "appid": api_key})
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in (401, 403):
                raise WeatherError(
                    "OpenWeather rejected the API key. Check OPENWEATHER_API_KEY in .env "
                    "and confirm it is active."
                ) from None
            if status == 429:
                raise WeatherError("OpenWeather rate-limited the request. Try again shortly.") from None
            raise WeatherError("OpenWeather is temporarily unavailable.") from None
        except (httpx.HTTPError, ValueError):
            raise WeatherError("OpenWeather is temporarily unavailable.") from None

    def lookup(path, city, units):
        if not valid_city(city) or units not in ("metric", "imperial"):
            raise WeatherError("Enter a city such as Amarillo, TX, US.")
        matches = fetch("/geo/1.0/direct", q=city, limit=1)
        if matches == []:
            raise WeatherError("City not found. Try adding the state or country code.")
        place = matches[0]
        data = fetch(path, lat=float(place["lat"]), lon=float(place["lon"]), units=units)
        return city, data

    def conditions(entry):
        # Only display the provider's short weather label as plain text.
        description = entry["weather"][0]["description"]
        if not isinstance(description, str) or not re.fullmatch(r"[a-zA-Z -]{1,60}", description):
            raise WeatherError("OpenWeather returned an invalid condition.")
        return description

    @tool
    def current_weather(city: str, units: Units) -> str:
        """Get live temperature, feels-like temperature, humidity, wind and conditions for a city."""
        location, data = lookup("/data/2.5/weather", city, units)
        temp_unit, wind_unit = ("°C", "m/s") if units == "metric" else ("°F", "mph")
        main = data["main"]
        return (
            f"Current weather in {location}\n"
            f"{float(main['temp']):g}{temp_unit}, {conditions(data)}\n"
            f"Feels like {float(main['feels_like']):g}{temp_unit}\n"
            f"Humidity {float(main['humidity']):g}%\n"
            f"Wind {float(data['wind']['speed']):g} {wind_unit}"
        )

    @tool
    def five_day_forecast(city: str, units: Units) -> str:
        """Summarize OpenWeather's five-day forecast for a city using three-hour samples."""
        location, data = lookup("/data/2.5/forecast", city, units)
        local_zone = timezone(timedelta(seconds=data["city"]["timezone"]))
        days = {}
        for entry in sorted(data["list"][:40], key=lambda item: item["dt"]):
            date = datetime.fromtimestamp(entry["dt"], local_zone).date()
            days.setdefault(date, []).append(entry)
        if not days:
            raise WeatherError("OpenWeather returned no forecast.")
        unit = "°C" if units == "metric" else "°F"
        lines = [f"Five-day forecast for {location} (local dates, three-hour samples)"]
        for date, entries in days.items():
            lows = [float(item["main"]["temp_min"]) for item in entries]
            highs = [float(item["main"]["temp_max"]) for item in entries]
            common = Counter(map(conditions, entries)).most_common(1)[0][0]
            lines.append(f"{date:%a, %b %d} · {min(lows):g} to {max(highs):g}{unit} · {common}")
        return "\n".join(lines)

    return current_weather, five_day_forecast
