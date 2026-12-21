"""The validator's static checks: the safety scan of test code, and artifact paths."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("validate_tasks", str(ROOT / "scripts" / "validate_tasks.py"))
validate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate)

PLANTED = '''from judge import Sandbox
import pkgutil, importlib
SAFE = """import importlib; importlib.import_module('x'); eval('1'); __import__('os')"""  # runs in the solution
x = pkgutil.resolve_name("answer")
y = eval("1 + 1")
z = model.eval()
r = re.compile("a")
c = compile("1", "f", "eval")
m = importlib.machinery.SourceFileLoader("a", "/app/a.py")
sys.path.insert(0, "/app")
open(f"/app/{name}")
s = f"{__import__('os')}"
t = rf"plain {value} text"
data = pickle.loads(blob)
ok = torch.load(path, weights_only=True)
bad = torch.load(path)
subprocess.run(command, shell=True)
# a comment that mentions pickle and exec( is not code
'''


def flagged(tmp_path, source):
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_outputs.py").write_text(source)
    return sorted({number for _, number, _ in validate.unsafe_lines(tmp_path)})


def test_the_scan_flags_code_and_ignores_strings_and_comments(tmp_path):
    assert flagged(tmp_path, PLANTED) == [4, 5, 8, 9, 10, 11, 12, 14, 16, 17]


def test_tests_must_use_the_judge(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_outputs.py").write_text("import sys\n")
    assert [problem for _, _, problem in validate.unsafe_lines(tmp_path)] == ["does not use judge.py"]


def test_a_file_that_does_not_tokenize_is_scanned_strictly(tmp_path):
    source = 'from judge import Sandbox\nTEXT = """import_module(\n'   # unterminated string
    assert flagged(tmp_path, source) == [2]


def test_artifacts_must_stay_under_app(tmp_path):
    (tmp_path / "task.toml").write_text(
        'artifacts = ["/app/ok.py", "/app/sub/ok.json", "/tests/test_outputs.py", "/app/../logs/x", '
        '"/logs/verifier/reward.txt", "app/relative.py", "/app/./x"]\n'
    )
    assert validate.misplaced_artifacts(tmp_path) == [
        "/tests/test_outputs.py", "/app/../logs/x", "/logs/verifier/reward.txt", "app/relative.py", "/app/./x",
    ]


def test_every_task_passes_the_static_checks():
    for task in sorted(p.parent for p in (ROOT / "tasks").glob("*/task.toml")):
        assert validate.unsafe_lines(task) == [], task.name
        assert validate.misplaced_artifacts(task) == [], task.name
