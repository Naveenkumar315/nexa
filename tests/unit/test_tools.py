from app.tools.base import Tool, ToolBox, ToolError

SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "times": {"type": "integer"}},
    "required": ["text"],
}


class Recorder:
    """A tool body that records each call and replies with a fixed outcome."""

    def __init__(self, outcome="done"):
        self.outcome = outcome
        self.calls: list[dict] = []

    def __call__(self, text: str, times: int = 1) -> str:
        self.calls.append({"text": text, "times": times})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def make(run, name="echo") -> ToolBox:
    return ToolBox([Tool(name, f"The {name} tool.", SCHEMA, run)])


def test_success_returns_the_tool_result_and_passes_arguments():
    run = Recorder("echoed")
    box = make(run)
    assert box.call("echo", '{"text": "hi", "times": 3}') == "echoed"
    assert run.calls == [{"text": "hi", "times": 3}]


def test_optional_argument_can_be_left_out():
    run = Recorder()
    assert make(run).call("echo", '{"text": "hi"}') == "done"
    assert run.calls == [{"text": "hi", "times": 1}]


def test_empty_arguments_mean_no_arguments():
    box = ToolBox([Tool("now", "The time.", {"type": "object", "properties": {}}, lambda: "noon")])
    assert box.call("now", "") == "noon"
    assert box.call("now", "{}") == "noon"


def test_unknown_tool_is_reported_not_raised():
    run = Recorder()
    result = make(run).call("launch_rockets", '{"text": "hi"}')
    assert result == "Error: there is no tool called 'launch_rockets'."
    assert run.calls == []


def test_invalid_json_is_reported():
    run = Recorder()
    result = make(run).call("echo", '{"text": "hi"')
    assert result == "Error: the arguments for echo were not valid JSON."
    assert run.calls == []


def test_non_object_json_is_reported():
    run = Recorder()
    for arguments in ('["hi"]', '"hi"', "42", "null"):
        result = make(run).call("echo", arguments)
        assert result == "Error: the arguments for echo must be a JSON object.", arguments
    assert run.calls == []


def test_unexpected_argument_name_is_reported_without_running_the_tool():
    run = Recorder()
    result = make(run).call("echo", '{"text": "hi", "colour": "red"}')
    assert result.startswith("Error: wrong arguments for echo:")
    assert "colour" in result
    assert run.calls == []


def test_missing_required_argument_is_reported_without_running_the_tool():
    run = Recorder()
    result = make(run).call("echo", '{"times": 2}')
    assert result.startswith("Error: wrong arguments for echo:")
    assert "text" in result
    assert run.calls == []


def test_tool_error_message_is_passed_through():
    run = Recorder(ToolError("the printer is on fire"))
    assert make(run).call("echo", '{"text": "hi"}') == "Error: the printer is on fire"
    assert len(run.calls) == 1


def test_unexpected_exception_is_reported_with_its_type():
    run = Recorder(ZeroDivisionError("secret internals"))
    result = make(run).call("echo", '{"text": "hi"}')
    assert result == "Error: echo failed unexpectedly (ZeroDivisionError)."
    assert "secret internals" not in result


def test_type_error_inside_the_tool_is_a_crash_not_wrong_arguments():
    run = Recorder(TypeError("unsupported operand type(s)"))
    result = make(run).call("echo", '{"text": "hi"}')
    assert result == "Error: echo failed unexpectedly (TypeError)."
    assert len(run.calls) == 1  # the arguments were fine, the body ran


def test_tool_accepting_any_keywords_takes_any_names():
    def anything(**kwargs) -> str:
        return ",".join(sorted(kwargs))

    box = ToolBox([Tool("any", "Anything.", {"type": "object"}, anything)])
    assert box.call("any", '{"b": 1, "a": 2}') == "a,b"


def test_bound_methods_work_as_tools():
    class Counter:
        def __init__(self):
            self.total = 0

        def add(self, amount: int) -> str:
            self.total += amount
            return f"total {self.total}"

    counter = Counter()
    box = ToolBox([Tool("add", "Add.", {"type": "object"}, counter.add)])
    assert box.call("add", '{"amount": 2}') == "total 2"
    assert box.call("add", '{"amount": 3}') == "total 5"
    assert box.call("add", '{"self": 1, "amount": 3}').startswith("Error: wrong arguments")


def test_spec_is_openai_function_format():
    tool = Tool("echo", "Repeat text.", SCHEMA, Recorder())
    assert tool.spec() == {
        "type": "function",
        "function": {"name": "echo", "description": "Repeat text.", "parameters": SCHEMA},
    }


def test_toolbox_names_and_specs_keep_tool_order():
    first = Tool("first", "One.", SCHEMA, Recorder())
    second = Tool("second", "Two.", {"type": "object", "properties": {}}, lambda: "x")
    box = ToolBox([first, second])
    assert box.names == ["first", "second"]
    assert box.specs() == [first.spec(), second.spec()]


def test_empty_toolbox():
    box = ToolBox()
    assert box.names == []
    assert box.specs() == []
    assert box.call("anything", "{}") == "Error: there is no tool called 'anything'."
