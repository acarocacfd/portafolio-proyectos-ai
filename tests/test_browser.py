from browser import app


class FakeTools:
    def search_web(self, query):
        return f"results for {query}"

    def click(self, selector):
        return f"clicked {selector}"

    def type_text(self, selector, text):
        return f"typed {text}"

    def read_page(self):
        return "page text"


def test_browser_tools_dispatch():
    tools = FakeTools()
    assert "free agents" in app.execute_action(tools, {"action": "search_web", "query": "free agents"})
    assert app.execute_action(tools, {"action": "click", "selector": "text=Unit 1"}) == "clicked text=Unit 1"
    assert app.execute_action(tools, {"action": "read_page"}) == "page text"


def test_unknown_action_is_rejected():
    try:
        app.execute_action(FakeTools(), {"action": "delete_everything"})
        assert False
    except ValueError as exc:
        assert "Unknown action" in str(exc)

