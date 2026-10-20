import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from main import generate_response
from router_agent import INSTRUCTIONS, create_router_graph, select_agent


class RouterTests(unittest.TestCase):
    def test_routes(self):
        for prompt, expected in [
            ("Multiply 6 by 7", "math"),
            ("2 + 3", "math"),
            ("Write a Python function to multiply numbers", "code"),
            ("I have fever and chest pain", "doctor"),
            ("Explain GST tax deductions", "ca"),
            ("Explain a balance sheet", "ca"),
            ("CODE help", "code"),
            ("medical tax", "doctor"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(select_agent(prompt), expected)

    def test_unmatched_and_substrings(self):
        for prompt in ("Hello", "", "educational showcase"):
            with self.subTest(prompt=prompt):
                with self.assertRaisesRegex(ValueError, "No matching specialist"):
                    select_agent(prompt)

    def test_specialist_calls(self):
        for agent, prompt in [
            ("code", "Write Python code"),
            ("doctor", "Explain fever symptoms"),
            ("ca", "Explain GST tax"),
        ]:
            with self.subTest(agent=agent):
                client = MagicMock()
                client.responses.create.return_value = SimpleNamespace(
                    id="r1", output_text="Specialist answer"
                )
                self.assertEqual(
                    generate_response(client, "test-model", prompt), "Specialist answer"
                )
                client.responses.create.assert_called_once_with(
                    model="test-model", instructions=INSTRUCTIONS[agent], input=prompt
                )

    def test_graph_nodes(self):
        nodes = create_router_graph(MagicMock(), "test-model").get_graph().nodes
        self.assertEqual(
            set(nodes), {"__start__", "router", "math", "code", "doctor", "ca", "__end__"}
        )


if __name__ == "__main__":
    unittest.main()
