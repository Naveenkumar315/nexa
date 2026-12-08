import json

import httpx
import pytest

from app.tools.base import ToolBox, ToolError
from app.tools.weather import MAX_DAYS_AHEAD, WeatherService, describe

GEOCODER = "geocoding-api.open-meteo.com"
FORECASTER = "api.open-meteo.com"

CHENNAI = {
    "name": "Chennai",
    "latitude": 13.08,
    "longitude": 80.27,
    "admin1": "Tamil Nadu",
    "country": "India",
    "country_code": "IN",
}
PARIS_TEXAS = {
    "name": "Paris",
    "latitude": 33.66,
    "longitude": -95.55,
    "admin1": "Texas",
    "country": "United States",
    "country_code": "US",
}
PARIS_FRANCE = {
    "name": "Paris",
    "latitude": 48.85,
    "longitude": 2.35,
    "admin1": "Île-de-France",
    "country": "France",
    "country_code": "FR",
}

# 2026-12-08 is a Tuesday.
DAYS = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]


def forecast_body(days=4, rain=(10, 80, None, 40), current=True):
    body = {
        "daily": {
            "time": DAYS[:days],
            "weather_code": [0, 63, 95, 3][:days],
            "temperature_2m_min": [24.6, 23.2, 22.0, 21.4][:days],
            "temperature_2m_max": [31.4, 29.8, 28.0, 27.6][:days],
            "precipitation_probability_max": list(rain)[:days],
        }
    }
    if current:
        body["current"] = {"temperature_2m": 29.6, "apparent_temperature": 33.2, "weather_code": 2}
    return body


class FakeOpenMeteo:
    """Answers by host, like the two Open-Meteo services, and records each request."""

    def __init__(self, places=(CHENNAI,), forecast=None, geo_reply=None, forecast_reply=None):
        self.places = list(places)
        self.forecast = forecast if forecast is not None else forecast_body()
        self.geo_reply = geo_reply
        self.forecast_reply = forecast_reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == GEOCODER:
            reply = self.geo_reply or httpx.Response(200, json={"results": self.places})
        elif request.url.host == FORECASTER:
            reply = self.forecast_reply or httpx.Response(200, json=self.forecast)
        else:
            raise AssertionError(f"unexpected host {request.url.host}")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def params(self, host) -> dict[str, str]:
        (request,) = [r for r in self.requests if r.url.host == host]
        return dict(request.url.params)


def make(fake: FakeOpenMeteo, home_city=None) -> WeatherService:
    return WeatherService(home_city=home_city, transport=httpx.MockTransport(fake))


def test_today_has_forecast_and_current_conditions():
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai")

    assert summary == (
        "Chennai, Tamil Nadu, India. "
        "Today (Tuesday 8 December): clear sky, 25 to 31°C, 10% chance of rain. "
        "Right now: 30°C (feels like 33°C), partly cloudy."
    )


def test_requests_go_to_geocoder_then_forecast_with_the_place_coordinates():
    fake = FakeOpenMeteo()
    make(fake).forecast("Chennai")

    assert [r.url.host for r in fake.requests] == [GEOCODER, FORECASTER]
    geo = fake.params(GEOCODER)
    assert geo["name"] == "Chennai"
    assert geo["count"] == "10"
    params = fake.params(FORECASTER)
    assert float(params["latitude"]) == pytest.approx(13.08)
    assert float(params["longitude"]) == pytest.approx(80.27)
    assert params["forecast_days"] == "1"
    assert "precipitation_probability_max" in params["daily"]
    assert params["timezone"] == "auto"


def test_tomorrow_is_labelled_and_has_no_current_conditions():
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai", days_ahead=1)

    assert "Tomorrow (Wednesday 9 December): rain, 23 to 30°C, 80% chance of rain." in summary
    assert "Right now" not in summary
    assert "Today" not in summary
    assert fake.params(FORECASTER)["forecast_days"] == "2"


def test_later_day_is_labelled_by_weekday():
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai", days_ahead=3)

    assert "Friday (Friday 11 December): overcast, 21 to 28°C, 40% chance of rain." in summary
    assert "Right now" not in summary
    assert fake.params(FORECASTER)["forecast_days"] == "4"


def test_null_rain_chance_is_left_out():
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai", days_ahead=2)

    assert "Thursday (Thursday 10 December): thunderstorm, 22 to 28°C." in summary
    assert "chance of rain" not in summary


def test_missing_rain_field_is_left_out():
    body = forecast_body()
    del body["daily"]["precipitation_probability_max"]
    summary = make(FakeOpenMeteo(forecast=body)).forecast("Chennai")
    assert "Today (Tuesday 8 December): clear sky, 25 to 31°C." in summary
    assert "chance of rain" not in summary


def test_today_without_current_block_still_gives_the_daily_forecast():
    summary = make(FakeOpenMeteo(forecast=forecast_body(current=False))).forecast("Chennai")
    assert "Today (Tuesday 8 December)" in summary
    assert "Right now" not in summary


def test_country_after_comma_picks_the_matching_place():
    fake = FakeOpenMeteo(places=[PARIS_TEXAS, PARIS_FRANCE])
    summary = make(fake).forecast("Paris, France")

    assert fake.params(GEOCODER)["name"] == "Paris"
    assert summary.startswith("Paris, Île-de-France, France.")
    assert float(fake.params(FORECASTER)["latitude"]) == pytest.approx(48.85)


def test_region_match_ignores_case_and_accepts_state_or_country_code():
    for city, expected in [("Paris, texas", 33.66), ("paris, fr", 48.85), ("Paris,US", 33.66)]:
        fake = FakeOpenMeteo(places=[PARIS_FRANCE, PARIS_TEXAS])
        make(fake).forecast(city)
        assert float(fake.params(FORECASTER)["latitude"]) == pytest.approx(expected), city


def test_unmatched_region_falls_back_to_the_first_result():
    fake = FakeOpenMeteo(places=[PARIS_TEXAS, PARIS_FRANCE])
    summary = make(fake).forecast("Paris, Narnia")
    assert summary.startswith("Paris, Texas, United States.")


def test_unknown_place_is_a_tool_error_and_skips_the_forecast():
    fake = FakeOpenMeteo(places=[])
    with pytest.raises(ToolError, match="could not find a place called 'Atlantis'"):
        make(fake).forecast("Atlantis")
    assert [r.url.host for r in fake.requests] == [GEOCODER]


def test_geocoder_reply_without_results_key_is_unknown_place():
    fake = FakeOpenMeteo(geo_reply=httpx.Response(200, json={"generationtime_ms": 0.5}))
    with pytest.raises(ToolError, match="could not find a place"):
        make(fake).forecast("Atlantis")


def test_no_city_and_no_home_city_is_a_tool_error():
    fake = FakeOpenMeteo()
    for city in (None, "", "   "):
        with pytest.raises(ToolError, match="no city was given"):
            make(fake).forecast(city)
    assert fake.requests == []


def test_home_city_is_used_when_city_is_blank():
    for city in (None, "", "  "):
        fake = FakeOpenMeteo()
        make(fake, home_city="  Chennai ").forecast(city)
        assert fake.params(GEOCODER)["name"] == "Chennai"


def test_given_city_wins_over_home_city():
    fake = FakeOpenMeteo(places=[PARIS_FRANCE])
    make(fake, home_city="Chennai").forecast("Paris")
    assert fake.params(GEOCODER)["name"] == "Paris"


def test_days_ahead_as_numeric_string_is_accepted():
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai", days_ahead="1")
    assert summary.startswith("Chennai, Tamil Nadu, India. Tomorrow")
    assert fake.params(FORECASTER)["forecast_days"] == "2"


def test_last_allowed_day_is_accepted():
    body = forecast_body()
    for key in ("time", "weather_code", "temperature_2m_min", "temperature_2m_max"):
        body["daily"][key] = body["daily"][key] + body["daily"][key][1:]  # 7 days
    body["daily"]["time"] = [f"2026-12-{d:02d}" for d in range(8, 15)]
    body["daily"]["precipitation_probability_max"] = [0] * 7
    fake = FakeOpenMeteo(forecast=body)
    summary = make(fake).forecast("Chennai", days_ahead=MAX_DAYS_AHEAD)
    assert "Monday (Monday 14 December)" in summary
    assert fake.params(FORECASTER)["forecast_days"] == "7"


def test_days_ahead_out_of_range_is_a_tool_error_without_any_request():
    fake = FakeOpenMeteo()
    for days in (MAX_DAYS_AHEAD + 1, 7, -1):
        with pytest.raises(ToolError, match="only go 6 days ahead"):
            make(fake).forecast("Chennai", days_ahead=days)
    assert fake.requests == []


def test_non_numeric_days_ahead_is_a_tool_error():
    fake = FakeOpenMeteo()
    for days in ("tomorrow", None, "1.5"):
        with pytest.raises(ToolError, match="whole number"):
            make(fake).forecast("Chennai", days_ahead=days)
    assert fake.requests == []


def test_http_error_from_geocoder_is_a_tool_error():
    fake = FakeOpenMeteo(geo_reply=httpx.Response(500, text="boom"))
    with pytest.raises(ToolError, match="refused the request"):
        make(fake).forecast("Chennai")


def test_http_error_from_forecast_is_a_tool_error():
    fake = FakeOpenMeteo(forecast_reply=httpx.Response(500, text="boom"))
    with pytest.raises(ToolError, match="refused the request"):
        make(fake).forecast("Chennai")


def test_connection_failure_is_a_tool_error():
    fake = FakeOpenMeteo(geo_reply=httpx.ConnectError("no route to host"))
    with pytest.raises(ToolError, match="not reachable"):
        make(fake).forecast("Chennai")


def test_timeout_on_forecast_is_a_tool_error():
    fake = FakeOpenMeteo(forecast_reply=httpx.ReadTimeout("too slow"))
    with pytest.raises(ToolError, match="not reachable"):
        make(fake).forecast("Chennai")


def test_non_json_reply_is_a_tool_error():
    fake = FakeOpenMeteo(forecast_reply=httpx.Response(200, text="<html>oops</html>"))
    with pytest.raises(ToolError):
        make(fake).forecast("Chennai")


def test_json_that_is_not_an_object_is_a_tool_error():
    fake = FakeOpenMeteo(forecast_reply=httpx.Response(200, json=[1, 2, 3]))
    with pytest.raises(ToolError, match="could not read"):
        make(fake).forecast("Chennai")


@pytest.mark.parametrize(
    "body",
    [
        {},  # no daily block
        {"daily": {"time": ["2026-12-08"]}},  # missing temperatures
        {"daily": {**forecast_body()["daily"], "time": ["not a date"]}},
        {"daily": {**forecast_body()["daily"], "temperature_2m_max": [None] * 4}},
    ],
)
def test_malformed_forecast_is_a_tool_error(body):
    with pytest.raises(ToolError, match="could not read"):
        make(FakeOpenMeteo(forecast=body)).forecast("Chennai")


def test_forecast_shorter_than_requested_day_is_a_tool_error():
    fake = FakeOpenMeteo(forecast=forecast_body(days=1))
    with pytest.raises(ToolError, match="could not read"):
        make(fake).forecast("Chennai", days_ahead=2)


def test_tool_spec_requires_city_without_home_city():
    tool = make(FakeOpenMeteo()).tool()
    spec = tool.spec()["function"]
    assert spec["name"] == "get_weather"
    assert spec["parameters"]["required"] == ["city"]
    assert set(spec["parameters"]["properties"]) == {"city", "days_ahead"}
    assert spec["parameters"]["properties"]["days_ahead"]["maximum"] == MAX_DAYS_AHEAD
    assert "Defaults to" not in spec["description"]


def test_tool_spec_with_home_city_makes_city_optional_and_says_so():
    spec = make(FakeOpenMeteo(), home_city="Chennai").tool().spec()["function"]
    assert spec["parameters"]["required"] == []
    assert "Defaults to Chennai" in spec["description"]


def test_tool_works_through_the_toolbox():
    fake = FakeOpenMeteo()
    box = ToolBox([make(fake, home_city="Chennai").tool()])

    assert box.call("get_weather", "{}").startswith("Chennai, Tamil Nadu, India. Today")
    assert box.call("get_weather", json.dumps({"days_ahead": 1})).startswith(
        "Chennai, Tamil Nadu, India. Tomorrow"
    )
    assert box.call("get_weather", '{"days_ahead": 9}') == ("Error: forecasts only go 6 days ahead")
    assert box.call("get_weather", '{"town": "Paris"}').startswith(
        "Error: wrong arguments for get_weather:"
    )


def test_toolbox_reports_service_outage_as_text():
    fake = FakeOpenMeteo(geo_reply=httpx.ConnectError("offline"))
    box = ToolBox([make(fake).tool()])
    assert box.call("get_weather", '{"city": "Chennai"}') == (
        "Error: the weather service is not reachable right now"
    )


def test_close_closes_the_http_client():
    service = make(FakeOpenMeteo())
    service.close()
    with pytest.raises(RuntimeError):
        service.forecast("Chennai")


@pytest.mark.parametrize(
    ("code", "text"),
    [
        (0, "clear sky"),
        (95, "thunderstorm"),
        ("61", "light rain"),
        (3.0, "overcast"),
        (4, "unknown conditions"),
        (-1, "unknown conditions"),
        (None, "unknown conditions"),
        ("fog", "unknown conditions"),
        ([0], "unknown conditions"),
    ],
)
def test_describe(code, text):
    assert describe(code) == text


def test_fractional_days_ahead_is_rejected():
    fake = FakeOpenMeteo()
    with pytest.raises(ToolError, match="whole number"):
        make(fake).forecast("Chennai", days_ahead=1.5)


def test_geocoder_result_without_coordinates_is_a_tool_error():
    fake = FakeOpenMeteo(places=[{"name": "Chennai", "country": "India"}])
    with pytest.raises(ToolError):
        make(fake).forecast("Chennai")


def test_explicit_null_days_ahead_means_today():
    # Some models send null for an optional argument instead of leaving it out.
    fake = FakeOpenMeteo()
    summary = make(fake).forecast("Chennai", days_ahead=None)
    assert "Today (" in summary
    assert fake.params(FORECASTER)["forecast_days"] == "1"


def test_explicit_null_days_ahead_through_the_toolbox():
    box = ToolBox([make(FakeOpenMeteo()).tool()])
    result = box.call("get_weather", '{"city": "Chennai", "days_ahead": null}')
    assert result.startswith("Chennai, Tamil Nadu, India. Today")
