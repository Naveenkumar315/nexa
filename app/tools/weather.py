"""Weather forecasts from Open-Meteo: free, no API key, worldwide.

Try it: python -m app.tools.weather Chennai 1
"""

import ssl
import sys
from datetime import date

import httpx
import truststore

from app.core.config import get_settings
from app.core.logging import get_logger
from app.tools.base import Tool, ToolError

log = get_logger(__name__)

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
MAX_DAYS_AHEAD = 6

# WMO weather interpretation codes, as Open-Meteo documents them.
WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with light hail",
    99: "thunderstorm with heavy hail",
}


def whole_number(value: object) -> int:
    """days_ahead as the model sent it (1, 1.0 or "1") -> 1; 1.5, True or "x" -> ToolError."""
    if isinstance(value, bool):
        raise ToolError(f"days_ahead must be a whole number, not {value!r}")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ToolError(f"days_ahead must be a whole number, not {value!r}") from exc
    if not number.is_integer():
        raise ToolError(f"days_ahead must be a whole number, not {value!r}")
    return int(number)


def describe(code: object) -> str:
    try:
        return WEATHER_CODES.get(int(code), "unknown conditions")  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "unknown conditions"


class WeatherService:
    def __init__(
        self,
        home_city: str | None = None,
        timeout_seconds: float = 6.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.home_city = (home_city or "").strip() or None
        self._client = httpx.Client(
            timeout=timeout_seconds,
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            transport=transport,
        )

    def forecast(self, city: str | None = None, days_ahead: int | None = 0) -> str:
        """A short plain-text forecast for the LLM to turn into a spoken answer."""
        city = (city or "").strip() or self.home_city
        if not city:
            raise ToolError("no city was given and HOME_CITY is not set; ask the user which city")
        # Some models send an explicit null for an optional argument: today.
        days_ahead = 0 if days_ahead is None else whole_number(days_ahead)
        if not 0 <= days_ahead <= MAX_DAYS_AHEAD:
            raise ToolError(f"forecasts only go {MAX_DAYS_AHEAD} days ahead")

        place = self._find_place(city)
        try:
            latitude, longitude = float(place["latitude"]), float(place["longitude"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ToolError("the weather service sent a reply I could not read") from exc
        data = self._get(
            FORECAST_URL,
            {
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,apparent_temperature,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": days_ahead + 1,
            },
        )
        try:
            return self._summary(place, data, days_ahead)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            log.warning("weather.unexpected_response", error=repr(exc))
            raise ToolError("the weather service sent a reply I could not read") from exc

    def tool(self) -> Tool:
        home = f" Defaults to {self.home_city} if no city is given." if self.home_city else ""
        return Tool(
            name="get_weather",
            description=(
                "Current weather and the daily forecast (conditions, min and max "
                "temperature, chance of rain) for a city, up to 6 days ahead." + home
            ),
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, optionally with country, e.g. 'Chennai' "
                        "or 'Paris, France'.",
                    },
                    "days_ahead": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_DAYS_AHEAD,
                        "description": "0 = today, 1 = tomorrow, and so on.",
                    },
                },
                "required": [] if self.home_city else ["city"],
            },
            run=self.forecast,
        )

    def close(self) -> None:
        self._client.close()

    def _find_place(self, city: str) -> dict:
        # The geocoder matches the name alone, so "Paris, France" is searched as
        # "Paris" and "France" picks among the results.
        name, _, region = city.partition(",")
        data = self._get(
            GEOCODING_URL,
            {"name": name.strip(), "count": 10, "language": "en", "format": "json"},
        )
        results = data.get("results")
        results = [p for p in results if isinstance(p, dict)] if isinstance(results, list) else []
        if not results:
            raise ToolError(f"I could not find a place called {city!r}")

        region = region.strip().casefold()
        if region:
            for place in results:
                fields = (place.get("country"), place.get("admin1"), place.get("country_code"))
                if any(region == str(f).casefold() for f in fields if f):
                    return place
        return results[0]

    def _get(self, url: str, params: dict) -> dict:
        try:
            response = self._client.get(url, params=params)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            log.warning("weather.http_error", status=exc.response.status_code)
            raise ToolError("the weather service refused the request") from exc
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("weather.unreachable", error=repr(exc))
            raise ToolError("the weather service is not reachable right now") from exc
        if not isinstance(data, dict):
            raise ToolError("the weather service sent a reply I could not read")
        return data

    @staticmethod
    def _summary(place: dict, data: dict, days_ahead: int) -> str:
        where = ", ".join(
            str(part)
            for part in (place.get("name"), place.get("admin1"), place.get("country"))
            if part
        )
        daily = data["daily"]
        i = days_ahead
        day = date.fromisoformat(daily["time"][i])
        label = {0: "Today", 1: "Tomorrow"}.get(days_ahead, day.strftime("%A"))
        rain = daily.get("precipitation_probability_max", [None] * (i + 1))[i]
        low = round(daily["temperature_2m_min"][i])
        high = round(daily["temperature_2m_max"][i])
        forecast = (
            f"{label} ({day.strftime('%A')} {day.day} {day.strftime('%B')}): "
            f"{describe(daily['weather_code'][i])}, {low} to {high}°C"
        )
        if rain is not None:
            forecast += f", {round(rain)}% chance of rain"
        parts = [f"{where}.", f"{forecast}."]

        current = data.get("current")
        if days_ahead == 0 and current:
            parts.append(
                f"Right now: {round(current['temperature_2m'])}°C "
                f"(feels like {round(current['apparent_temperature'])}°C), "
                f"{describe(current['weather_code'])}."
            )
        return " ".join(parts)


def main() -> None:
    city = sys.argv[1] if len(sys.argv) > 1 else None
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    service = WeatherService(home_city=get_settings().home_city)
    try:
        print(service.forecast(city, days))
    except ToolError as exc:
        print(f"Error: {exc}")


if __name__ == "__main__":
    main()
