"""Local fakes for independent module tests. Imports no business logic."""

from cv_agent.core.contracts import Reply, Sample

SAMPLE = Sample("1", "test.png", 100, 50, "riders without helmets")
BOX = (43, 1, 70, 48)


class Script:
    def __init__(self):
        self.calls = []
        self.data = dict(
            direct={"boxes": []},
            plan={"prompt": "rider"},
            verify={"keep": [], "reject": ["c01"], "uncertain": ["c02"]},
        )

    def ask(self, images, instruction, schema):
        self.calls.append((images, instruction, schema))
        if schema == "review":
            result = (
                {"keep": ["c02"], "reject": []}
                if len(images) == 3
                else {"keep": [], "reject": ["c02"]}
            )
        else:
            result = self.data[schema]
        return Reply(result, 10, 2, 0.1)
