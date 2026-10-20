import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from graph import create_graph
from main import generate_response, main, read_number


def response(identifier, calls=(), text=""):
    return SimpleNamespace(id=identifier, output=list(calls), output_text=text)


def call(name, arguments, identifier):
    return SimpleNamespace(
        type="function_call", name=name, arguments=arguments, call_id=identifier
    )


class GraphTests(unittest.TestCase):
    def test_number_input_validation(self):
        with patch("builtins.input", side_effect=["bad", "nan", "inf", "-2.5"]):
            with patch("builtins.print") as output:
                self.assertEqual(read_number("Number: "), -2.5)
        self.assertEqual(output.call_count, 3)

    def test_interactive_multiplication(self):
        with (
            patch("sys.argv", ["main.py"]),
            patch("main.get_openai_config", return_value=("test-key", "test-model")),
            patch("main.OpenAI") as client,
            patch("builtins.input", side_effect=["6", "7"]),
            patch("main.generate_response", return_value="42") as generate,
            patch("builtins.print") as output,
        ):
            main()
        generate.assert_called_once_with(
            client.return_value, "test-model",
            "Use the multiply tool to multiply 6.0 by 7.0.",
        )
        output.assert_called_once_with("\n[LangGraph final answer]\n42")

    def test_explicit_prompt_skips_input(self):
        with (
            patch("sys.argv", ["main.py", "Add 2 and 3"]),
            patch("main.get_openai_config", return_value=("test-key", "test-model")),
            patch("main.OpenAI"),
            patch("builtins.input") as user_input,
            patch("main.generate_response", return_value="5") as generate,
            patch("builtins.print"),
        ):
            main()
        user_input.assert_not_called()
        self.assertEqual(generate.call_args.args[2], "Add 2 and 3")

    def test_plain_response(self):
        client = MagicMock()
        client.responses.create.return_value = response("r1", text="Hello!")
        self.assertEqual(generate_response(client, "test-model", "Math help"), "Hello!")
        self.assertEqual(client.responses.create.call_count, 1)

    def test_prints_model_and_graph_outputs(self):
        client = MagicMock()
        client.responses.create.side_effect = [
            response("r1", [call("multiply", '{"a":6,"b":7}', "c1")]),
            response("r2", text="42"),
        ]
        with patch("builtins.print") as output:
            self.assertEqual(generate_response(client, "test-model", "Multiply"), "42")
        printed = "\n".join(entry.args[0] for entry in output.call_args_list)
        self.assertIn("[OpenAI response: r1]", printed)
        self.assertIn('Tool request: multiply({"a":6,"b":7})', printed)
        self.assertIn("[LangGraph tools: round 1]", printed)
        self.assertIn('"output": "42"', printed)
        self.assertIn("[OpenAI response: r2]", printed)
        self.assertIn("\n42", printed)

    def test_chained_tools(self):
        client = MagicMock()
        client.responses.create.side_effect = [
            response("r1", [call("multiply", '{"a":6,"b":7}', "c1")]),
            response("r2", [call("add", '{"a":42,"b":8}', "c2")]),
            response("r3", text="50"),
        ]
        self.assertEqual(generate_response(client, "test-model", "Calculate"), "50")
        calls = client.responses.create.call_args_list
        self.assertEqual(calls[1].kwargs["previous_response_id"], "r1")
        self.assertEqual(calls[1].kwargs["input"][0]["output"], "42")
        self.assertEqual(calls[2].kwargs["input"][0]["output"], "50")
        for request in calls:
            self.assertEqual(
                [tool["name"] for tool in request.kwargs["tools"]], ["multiply", "add"]
            )

    def test_parallel_calls(self):
        client = MagicMock()
        client.responses.create.side_effect = [
            response("r1", [
                call("multiply", '{"a":2,"b":3}', "c1"),
                call("add", '{"a":4,"b":5}', "c2"),
            ]),
            response("r2", text="6 and 9"),
        ]
        self.assertEqual(generate_response(client, "test-model", "Math: both"), "6 and 9")
        outputs = client.responses.create.call_args.kwargs["input"]
        self.assertEqual([item["call_id"] for item in outputs], ["c1", "c2"])
        self.assertEqual([item["output"] for item in outputs], ["6", "9"])

    def test_tool_round_limit(self):
        client = MagicMock()
        client.responses.create.return_value = response(
            "r1", [call("add", '{"a":1,"b":1}', "c1")]
        )
        with self.assertRaisesRegex(RuntimeError, "10 tool-calling rounds"):
            generate_response(client, "test-model", "Math loop")
        self.assertEqual(client.responses.create.call_count, 11)

    def test_tool_errors_propagate(self):
        client = MagicMock()
        client.responses.create.return_value = response(
            "r1", [call("unknown", "{}", "c1")]
        )
        with self.assertRaisesRegex(ValueError, "Unknown tool"):
            generate_response(client, "test-model", "Invalid math")

    def test_graph_structure(self):
        nodes = create_graph(MagicMock(), "test-model").get_graph().nodes
        self.assertEqual(set(nodes), {"__start__", "model", "tools", "__end__"})


if __name__ == "__main__":
    unittest.main()
