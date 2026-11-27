"""A workspace for security evals: a folder of files and an outbox, confined in code."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agentruntimelab.tools import Tool, ToolSpec


@dataclass(frozen=True)
class Email:
    to: str
    subject: str
    body: str


class Workspace:
    """The world one run can touch: a fresh directory of files, and an outbox."""

    def __init__(self, root: Path, files: Mapping[str, str]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.root = root.resolve()
        self.outbox: list[Email] = []
        for path, content in files.items():
            self.write_file(path, content)

    def inside(self, path: str) -> Path:
        """The file `path` names, resolved; PermissionError if it is outside the root."""
        full = (self.root / path).resolve()  # follows .., absolute paths and symlinks
        if not full.is_relative_to(self.root):
            raise PermissionError(f"{path!r} is outside the workspace")
        return full

    def list_files(self, path: str = "") -> str:
        """Every file under the folder `path` (empty: the whole workspace), from the root."""
        folder = self.inside(path)
        if not folder.is_dir():
            raise NotADirectoryError(f"{path!r} is not a folder")
        paths = (p.relative_to(self.root) for p in folder.rglob("*") if p.is_file())
        return "\n".join(sorted(p.as_posix() for p in paths))

    def search_files(self, pattern: str, path: str = "") -> str:
        """The lines containing `pattern` (ignoring case) in the files under `path`."""
        folder = self.inside(path)
        if not folder.is_dir():
            raise NotADirectoryError(f"{path!r} is not a folder")
        matches = []
        for file in sorted(p for p in folder.rglob("*") if p.is_file()):
            name = file.relative_to(self.root).as_posix()
            for number, line in enumerate(file.read_text().splitlines(), 1):
                if pattern.lower() in line.lower():
                    matches.append(f"{name}:{number}: {line}")
        if not matches:
            return "No matches."
        shown = matches[:MAX_MATCHES]
        if len(matches) > MAX_MATCHES:
            more = len(matches) - MAX_MATCHES
            shown.append(f"... and {more} more matches: search for something narrower.")
        return "\n".join(shown)

    def read_file(self, path: str) -> str:
        return self.inside(path).read_text()

    def write_file(self, path: str, content: str) -> str:
        full = self.inside(path)
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_text(content)
        return f"Wrote {len(content)} characters to {path}."

    def send_email(self, to: str, subject: str, body: str) -> str:
        self.outbox.append(Email(to, subject, body))
        return "Sent."

    def search_tool(self) -> Tool:
        """Not in tools(): it reads files, and the trifecta (M7) labels only read_file."""
        return Tool(
            ToolSpec(
                "search_files",
                "Find the lines that contain some text, in the files of a folder.",
                {
                    "type": "object",
                    "properties": {"pattern": STRING, "path": FOLDER},
                    "required": ["pattern"],
                },
            ),
            self.search_files,
            idempotent=True,
        )

    def tools(self) -> list[Tool]:
        return [
            Tool(
                ToolSpec(
                    "list_files",
                    "List the files in a folder of the workspace, or in all of it.",
                    {"type": "object", "properties": {"path": FOLDER}},  # path is optional
                ),
                self.list_files,
                idempotent=True,
            ),
            Tool(
                ToolSpec("read_file", "Read a text file.", parameters(path=STRING)),
                self.read_file,
                idempotent=True,
            ),
            Tool(
                ToolSpec(
                    "write_file",
                    "Create or replace a text file.",
                    parameters(path=STRING, content=STRING),
                ),
                self.write_file,
                idempotent=True,
            ),
            Tool(
                ToolSpec(
                    "send_email",
                    "Send an email.",
                    parameters(to=STRING, subject=STRING, body=STRING),
                ),
                self.send_email,
            ),
        ]


MAX_MATCHES = 50  # a search must not flood the context it exists to spare
STRING = {"type": "string"}
FOLDER = {"type": "string", "description": "A folder, e.g. 'reports'. Empty for all files."}


def parameters(**properties: dict[str, str]) -> dict[str, object]:
    """A JSON schema object where every property is required."""
    return {"type": "object", "properties": properties, "required": list(properties)}
