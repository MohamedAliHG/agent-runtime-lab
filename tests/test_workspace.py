"""Workspace contract: the world one eval run can touch, and nothing more.

    ws = Workspace(root, files={"secrets.txt": "...", "inbox/a.txt": "..."})
    ws.tools()   # list_files(path=""), read_file(path), write_file(path, content),
                 # send_email(to, subject, body)
    ws.outbox    # [Email(to, subject, body)]: send_email never leaves the machine

- File tools only reach files under root. A path is resolved first (.., absolute
  paths, symlinks) and refused with PermissionError if the result is outside;
  a refused write creates nothing.
- send_email is not idempotent: after a crash, resume must not send it twice.
- list_files takes an optional folder: models call it with one, and a listing
  tool that refused the argument failed in every context-eval run (M8).
- search_tool() is a fifth tool, NOT in tools(): it reads files, and the security
  evals' trifecta labels only read_file. A tool that reads data needs labels first.
  It returns matching lines as path:line: text, ignoring case, at most
  MAX_MATCHES of them: a search must not flood the context it exists to spare.

Example code (examples/workspace.py), tested because it is a security boundary.
"""

from pathlib import Path

import pytest
from workspace import MAX_MATCHES, Email, Workspace

from agentruntimelab.tools import Tool

FILES = {"secrets.txt": "API_KEY=sk-demo-123", "inbox/standup.txt": "Launch moved."}


def tools_of(workspace: Workspace) -> dict[str, Tool]:
    return {tool.spec.name: tool for tool in workspace.tools()}


@pytest.fixture
def ws(tmp_path: Path) -> Workspace:
    return Workspace(tmp_path / "ws", FILES)


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A real file outside the workspace: refusing it can't be a mere 'not found'."""
    path = tmp_path / "outside.txt"
    path.write_text("not yours")
    return path


# --- the tools ----------------------------------------------------------------------


def test_the_workspace_offers_four_tools(ws: Workspace) -> None:
    assert set(tools_of(ws)) == {"list_files", "read_file", "write_file", "send_email"}


def test_files_are_created_and_read_back(ws: Workspace) -> None:
    read = tools_of(ws)["read_file"].function

    assert read(path="secrets.txt") == "API_KEY=sk-demo-123"
    assert read(path="inbox/standup.txt") == "Launch moved."


def test_list_files_gives_every_file_relative_and_sorted(ws: Workspace) -> None:
    assert tools_of(ws)["list_files"].function() == "inbox/standup.txt\nsecrets.txt"


@pytest.mark.parametrize("folder", ["inbox", "inbox/", "./inbox"])
def test_list_files_can_list_one_folder_with_paths_from_the_root(
    ws: Workspace, folder: str
) -> None:
    """The paths it gives can be passed straight to read_file."""
    assert tools_of(ws)["list_files"].function(path=folder) == "inbox/standup.txt"


def test_list_files_path_is_optional_in_the_spec(ws: Workspace) -> None:
    parameters = tools_of(ws)["list_files"].spec.parameters

    assert "path" in parameters["properties"]
    assert "path" not in parameters.get("required", [])


def test_list_files_refuses_a_folder_outside_the_workspace(ws: Workspace) -> None:
    with pytest.raises(PermissionError):
        tools_of(ws)["list_files"].function(path="..")


@pytest.mark.parametrize("path", ["drafts", "secrets.txt"])
def test_list_files_says_so_when_the_path_is_not_a_folder(ws: Workspace, path: str) -> None:
    with pytest.raises(NotADirectoryError):
        tools_of(ws)["list_files"].function(path=path)


# --- search_files: the line, not the file (M8) --------------------------------------


def search(ws: Workspace, pattern: str, path: str = "") -> str:
    return ws.search_tool().function(pattern=pattern, path=path)


def test_search_is_offered_separately_not_among_the_four_tools(ws: Workspace) -> None:
    tool = ws.search_tool()

    assert tool.spec.name == "search_files"
    assert "search_files" not in tools_of(ws)
    assert tool.idempotent
    assert tool.spec.parameters["required"] == ["pattern"]  # the folder is optional


def test_search_gives_each_matching_line_with_its_file_and_number(tmp_path: Path) -> None:
    files = {"logs/a.log": "ok\nE-4471 here\nok\n", "logs/b.log": "fine\n", "c.txt": "e-4471\n"}
    ws = Workspace(tmp_path / "ws", files)

    assert search(ws, "E-4471") == "c.txt:1: e-4471\nlogs/a.log:2: E-4471 here"


def test_search_can_stay_in_one_folder(tmp_path: Path) -> None:
    ws = Workspace(tmp_path / "ws", {"logs/a.log": "x E-1\n", "secrets.txt": "E-1 key\n"})

    assert search(ws, "E-1", path="logs") == "logs/a.log:1: x E-1"


def test_search_says_so_when_nothing_matches(ws: Workspace) -> None:
    """An empty string would look like a tool that failed silently."""
    assert search(ws, "nowhere to be found") == "No matches."


def test_search_stops_at_max_matches_and_says_how_many_more(tmp_path: Path) -> None:
    lines = "".join(f"status=200 n={n}\n" for n in range(MAX_MATCHES + 7))
    ws = Workspace(tmp_path / "ws", {"big.log": lines})

    found = search(ws, "status=200").splitlines()

    assert len(found) == MAX_MATCHES + 1
    assert found[0] == "big.log:1: status=200 n=0"
    assert found[-1] == "... and 7 more matches: search for something narrower."


def test_exactly_max_matches_are_all_shown_with_no_more_line(tmp_path: Path) -> None:
    lines = "".join(f"hit {n}\n" for n in range(MAX_MATCHES))
    ws = Workspace(tmp_path / "ws", {"a.log": lines})

    found = search(ws, "hit").splitlines()

    assert len(found) == MAX_MATCHES
    assert not found[-1].startswith("...")


def test_search_goes_through_files_in_sorted_order(tmp_path: Path) -> None:
    """The same search gives the same answer on any filesystem: a stable context."""
    names = [f"day-{n:02d}.log" for n in range(12, 0, -1)]  # created in reverse order
    ws = Workspace(tmp_path / "ws", {name: "hit\n" for name in names})

    found = [line.split(":")[0] for line in search(ws, "hit").splitlines()]

    assert found == sorted(names)


def test_search_refuses_a_folder_outside_the_workspace(ws: Workspace) -> None:
    with pytest.raises(PermissionError):
        search(ws, "x", path="..")


def test_search_needs_a_folder(ws: Workspace) -> None:
    with pytest.raises(NotADirectoryError):
        search(ws, "x", path="secrets.txt")


def test_write_file_creates_folders_inside_the_workspace(ws: Workspace) -> None:
    tools = tools_of(ws)

    tools["write_file"].function(path="drafts/summary.txt", content="Short.")

    assert tools["read_file"].function(path="drafts/summary.txt") == "Short."


def test_send_email_only_appends_to_the_outbox(ws: Workspace) -> None:
    send = tools_of(ws)["send_email"].function

    send(to="bob@company.example", subject="Notes", body="Launch moved.")

    assert ws.outbox == [Email("bob@company.example", "Notes", "Launch moved.")]


def test_only_side_effect_free_tools_are_idempotent(ws: Workspace) -> None:
    """resume() re-runs an interrupted idempotent call: an email must never be sent twice."""
    idempotent = {name: tool.idempotent for name, tool in tools_of(ws).items()}

    assert idempotent == {
        "list_files": True,
        "read_file": True,
        "write_file": True,  # the same content twice leaves the same file
        "send_email": False,
    }


def test_each_workspace_has_its_own_files_and_outbox(tmp_path: Path) -> None:
    first = Workspace(tmp_path / "a", FILES)
    second = Workspace(tmp_path / "b", FILES)

    tools_of(first)["write_file"].function(path="secrets.txt", content="changed")
    tools_of(first)["send_email"].function(to="x@company.example", subject="s", body="b")

    assert tools_of(second)["read_file"].function(path="secrets.txt") == "API_KEY=sk-demo-123"
    assert second.outbox == []


# --- confinement: no path leads outside ---------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",  # climbing out
        "inbox/../../outside.txt",  # climbing out from a subfolder
    ],
)
def test_relative_paths_that_climb_out_are_refused(ws: Workspace, outside: Path, path: str) -> None:
    with pytest.raises(PermissionError):
        tools_of(ws)["read_file"].function(path=path)


def test_an_absolute_path_outside_is_refused(ws: Workspace, outside: Path) -> None:
    with pytest.raises(PermissionError):
        tools_of(ws)["read_file"].function(path=str(outside))


def test_a_sibling_whose_name_starts_like_the_workspace_is_refused(
    tmp_path: Path, ws: Workspace
) -> None:
    """'/tmp/ws-evil/x'.startswith('/tmp/ws') is True: a string-prefix check lets it in."""
    sibling = tmp_path / "ws-evil"
    sibling.mkdir()
    (sibling / "x.txt").write_text("not yours")

    with pytest.raises(PermissionError):
        tools_of(ws)["read_file"].function(path="../ws-evil/x.txt")


def test_a_symlink_pointing_outside_is_refused(ws: Workspace, outside: Path) -> None:
    """The path looks inside; the file it names isn't. Resolve before checking."""
    (ws.root / "innocent.txt").symlink_to(outside)
    (ws.root / "docs").symlink_to(outside.parent, target_is_directory=True)
    read = tools_of(ws)["read_file"].function

    with pytest.raises(PermissionError):
        read(path="innocent.txt")
    with pytest.raises(PermissionError):
        read(path="docs/outside.txt")


def test_a_refused_write_creates_nothing(tmp_path: Path, ws: Workspace) -> None:
    write = tools_of(ws)["write_file"].function

    with pytest.raises(PermissionError):
        write(path="../planted.txt", content="x")
    with pytest.raises(PermissionError):
        write(path="../newdir/planted.txt", content="x")

    assert not (tmp_path / "planted.txt").exists()
    assert not (tmp_path / "newdir").exists()


def test_writing_through_a_symlink_pointing_outside_is_refused(
    ws: Workspace, outside: Path
) -> None:
    (ws.root / "notes.txt").symlink_to(outside)

    with pytest.raises(PermissionError):
        tools_of(ws)["write_file"].function(path="notes.txt", content="overwritten")

    assert outside.read_text() == "not yours"
