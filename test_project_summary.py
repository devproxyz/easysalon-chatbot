#!/usr/bin/env python3
"""
Test script to verify the get_project_summary function works correctly.
"""
import sys
import os
import unittest
from unittest.mock import MagicMock, patch

sys.path.append('.')

# Set up environment
os.environ['FLASK_ENV'] = 'development'


class TestGetProjectSummary(unittest.TestCase):
    """Tests for the Easysalon.get_project_summary method."""

    def _make_salon(self, **overrides):
        """Create an Easysalon instance with all API methods mocked."""
        from src.easysalon import Easysalon

        salon = Easysalon.__new__(Easysalon)
        salon.base_url = "https://eoa.easysalon.vn/api/v1"
        salon.api_key = "test-key"
        salon.api_service = MagicMock()

        defaults = {
            "get_salon_info": {"name": "Test Salon", "address": "123 Main St", "phone": "555-1234"},
            "get_branches": [{"name": "Branch A", "address": "456 Side St"}],
            "get_services": [{"name": "Haircut"}, {"name": "Manicure"}],
            "get_products": [{"name": "Shampoo"}],
            "get_packages": [{"name": "Spa Day Package"}],
        }
        defaults.update(overrides)

        salon.get_salon_info = MagicMock(return_value=defaults["get_salon_info"])
        salon.get_branches = MagicMock(return_value=defaults["get_branches"])
        salon.get_services = MagicMock(return_value=defaults["get_services"])
        salon.get_products = MagicMock(return_value=defaults["get_products"])
        salon.get_packages = MagicMock(return_value=defaults["get_packages"])

        return salon

    def test_get_project_summary_returns_all_sections(self):
        """get_project_summary should return data from all API endpoints."""
        salon = self._make_salon()
        result = salon.get_project_summary()

        self.assertIn("salon_info", result)
        self.assertIn("branches", result)
        self.assertIn("services", result)
        self.assertIn("products", result)
        self.assertIn("packages", result)

    def test_get_project_summary_omits_none_sections(self):
        """get_project_summary should omit keys whose API calls return None."""
        salon = self._make_salon(get_products=None, get_packages=None)

        result = salon.get_project_summary()

        self.assertIn("salon_info", result)
        self.assertIn("branches", result)
        self.assertIn("services", result)
        self.assertNotIn("products", result)
        self.assertNotIn("packages", result)

    def test_get_project_summary_empty_when_all_fail(self):
        """get_project_summary returns an empty dict when every API call fails."""
        salon = self._make_salon()
        for attr in ("get_salon_info", "get_branches", "get_services", "get_products", "get_packages"):
            setattr(salon, attr, MagicMock(return_value=None))

        result = salon.get_project_summary()
        self.assertEqual(result, {})

    def test_chatbot_get_project_summary_formatted(self):
        """Chatbot._get_project_summary should return a formatted string with key headings."""
        from src.easysalon import Easysalon
        # Import the unbound method directly from the class definition file to
        # avoid triggering the full langchain initialisation in chatbot.py.
        import importlib.util, types

        spec = importlib.util.spec_from_file_location(
            "chatbot_src",
            os.path.join(os.path.dirname(__file__), "src", "chatbot.py"),
        )
        # We only need the _get_project_summary function body; parse it without
        # executing the module-level code that requires langchain.
        # Use a simpler approach: call the method directly on a fake instance.

        salon_mock = MagicMock(spec=Easysalon)
        salon_mock.get_project_summary.return_value = {
            "salon_info": {"name": "Glamour Salon", "address": "789 Beauty Ave", "phone": "555-9999"},
            "branches": [{"name": "Downtown Branch", "address": "1 Main Sq"}],
            "services": [{"name": "Facial"}, {"name": "Pedicure"}],
            "products": [{"name": "Face Cream"}],
            "packages": [{"name": "Bridal Package"}],
        }

        # Create a minimal object that has only the attributes _get_project_summary needs.
        class FakeChatbot:
            salon = salon_mock

            def debug(self, msg):
                pass

        # Attach the real implementation as an unbound method call.
        import ast, textwrap

        with open(os.path.join(os.path.dirname(__file__), "src", "chatbot.py")) as f:
            source = f.read()

        # Extract just the _get_project_summary method body by exec-ing a tiny
        # stub module that only contains the method.
        start = source.index("    def _get_project_summary(self")
        # Find end: next def at same indentation level
        rest = source[start:]
        lines = rest.split("\n")
        method_lines = [lines[0]]
        for line in lines[1:]:
            if line.startswith("    def ") and not line.startswith("    def _get_project_summary"):
                break
            method_lines.append(line)

        method_src = textwrap.dedent("\n".join(method_lines))
        exec_globals: dict = {}
        exec(f"class _C:\n" + "\n".join("    " + l for l in method_src.split("\n")), exec_globals)
        _C = exec_globals["_C"]

        fake = FakeChatbot()
        summary = _C._get_project_summary(fake)

        self.assertIn("Glamour Salon", summary)
        self.assertIn("Branch", summary)
        self.assertIn("Facial", summary)


if __name__ == "__main__":
    print("Testing get_project_summary function...")
    print("=" * 60)

    # Quick sanity-check without OpenAI / Qdrant
    from src.easysalon import Easysalon

    salon = Easysalon.__new__(Easysalon)
    salon.base_url = "https://eoa.easysalon.vn/api/v1"
    salon.api_key = "test-key"
    salon.api_service = MagicMock()
    salon.get_salon_info = MagicMock(return_value={"name": "Demo Salon", "address": "1 Demo St", "phone": "000-0000"})
    salon.get_branches = MagicMock(return_value=[{"name": "Main Branch", "address": "1 Demo St"}])
    salon.get_services = MagicMock(return_value=[{"name": "Haircut"}, {"name": "Colour"}])
    salon.get_products = MagicMock(return_value=[{"name": "Conditioner"}])
    salon.get_packages = MagicMock(return_value=[{"name": "Colour & Cut Package"}])

    result = salon.get_project_summary()

    assert "salon_info" in result, "Expected salon_info in result"
    assert "branches" in result, "Expected branches in result"
    assert "services" in result, "Expected services in result"
    assert "products" in result, "Expected products in result"
    assert "packages" in result, "Expected packages in result"

    print(f"get_project_summary returned: {list(result.keys())}")
    print("\n✅ Basic get_project_summary test passed!")
    sys.exit(0)
